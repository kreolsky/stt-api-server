"""Конфигурация, каталог и псевдонимы. Работают без torch."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import catalog as catalog_module
from app.audio import PcmFile
from app.catalog import Catalog, ModelNotFoundError
from app.config import ConfigError, load_config
from app.transcript import Transcript

RAW = {
    "default_model": "gigaam",
    "engines": {
        "v4": {
            "backend": "gigaam",
            "enabled": True,
            "variant": "v4_rnnt",
            "device_id": 0,
            "models": {"gigaam": {"head": "e2e"}, "gigaam-raw": {"head": "raw"}},
        },
        "multi": {
            "backend": "gigaam",
            "enabled": False,
            "variant": "multilingual_v2_rnnt",
            "language": "ru",
            "models": {"gigaam-multilingual": {"head": "e2e"}},
        },
        "tiny": {"backend": "tinyasr", "enabled": True, "threads": 4, "models": {"tinyasr": {}}},
    },
    "aliases": {"whisper-1": "gigaam", "multi-alias": "gigaam-multilingual"},
}


def _changed(path: str, value: object) -> dict:
    """Копия RAW, где значение по пути через точку заменено; value=... удаляет ключ."""
    raw = copy.deepcopy(RAW)
    *parents, last = path.split(".")
    section = raw
    for key in parents:
        section = section[key]
    if value is ...:
        del section[last]
    else:
        section[last] = value
    return raw


def _load(tmp_path: Path, raw: dict | str):
    path = tmp_path / "config.json"
    path.write_text(raw if isinstance(raw, str) else json.dumps(raw))
    return load_config(path)


class FakeBackend:
    """Бэкенд-заглушка: проверяет голову, записывает аргументы; variant=broken не загружается."""

    def __init__(self, settings):
        if settings.get("variant") == "broken":
            raise RuntimeError("CUDA out of memory")
        self.calls = []

    def check_options(self, options):
        if options.get("head") not in (None, "e2e", "raw"):
            raise ConfigError("нет головы")

    def transcribe(self, pcm, language, words, options):
        self.calls.append((language, words, options))
        return Transcript("ok", None, None)


@pytest.fixture
def fake_backends(monkeypatch):
    monkeypatch.setattr(catalog_module.importlib, "import_module", lambda _: SimpleNamespace(BACKEND=FakeBackend))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("unknown_key", 1),
        ("default_model", ...),
        ("engines", ...),
        ("engines.v4.enabled", ...),
        ("engines.v4.enabled", "yes"),
        ("engines.v4.models", {}),
        ("engines.v4.models", ["gigaam"]),
        ("service_port", "5042"),
        ("max_queue", True),
        ("max_queue", 0),
        ("aliases.whisper-1", 5),
        ("request_logging", {"exclude": []}),
    ],
)
def test_bad_config_is_refused(tmp_path, path, value):
    with pytest.raises(ConfigError):
        _load(tmp_path, _changed(path, value))


def test_duplicate_json_key_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="повторяются"):
        _load(tmp_path, '{"default_model": "a", "default_model": "b", "engines": {}}')


def test_backend_settings_are_separated(tmp_path):
    engine = _load(tmp_path, RAW).engines["v4"]
    assert engine.settings == {"variant": "v4_rnnt", "device_id": 0}
    assert engine.models["gigaam-raw"] == {"head": "raw"}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("engines.tiny.models", {"gigaam": {}}),
        ("aliases.tinyasr", "gigaam"),
        ("aliases.dummy", "no-such-model"),
        ("default_model", "gigaam-multilingual"),
        ("default_model", "whisper-1"),
        ("engines.v4.models.gigaam-raw", {"head": "no-such-head"}),
    ],
)
def test_catalog_refuses_bad_names(tmp_path, fake_backends, path, value):
    config = _load(tmp_path, _changed(path, value))
    with pytest.raises(ConfigError):
        Catalog(config)


@pytest.mark.parametrize("backend", ["no_such_backend", "base", "device_id"])
def test_unknown_backend_is_refused(tmp_path, backend):
    with pytest.raises(ConfigError, match="неизвестный бэкенд"):
        Catalog(_load(tmp_path, _changed("engines.v4.backend", backend)))


@pytest.mark.parametrize("backend", ["gigaam", "tinyasr"])
def test_real_backends_refuse_unknown_settings(tmp_path, backend):
    raw = _changed("engines.v4.backend", backend)
    raw["engines"]["v4"]["typo"] = 1
    with pytest.raises(ConfigError, match="typo"):
        Catalog(_load(tmp_path, raw))


def test_resolve(tmp_path, fake_backends):
    catalog = Catalog(_load(tmp_path, RAW))
    assert list(catalog.models) == ["gigaam", "gigaam-raw", "tinyasr"]
    assert catalog.resolve(None).name == catalog.resolve("").name == catalog.resolve("whisper-1").name == "gigaam"
    assert catalog.resolve("gigaam-raw").engine is catalog.resolve("gigaam").engine
    for name in ("no-such-model", "gigaam-multilingual", "multi-alias"):
        with pytest.raises(ModelNotFoundError, match="gigaam, gigaam-raw, tinyasr"):
            catalog.resolve(name)


def test_failed_engine_is_skipped_unless_default(tmp_path, fake_backends):
    catalog = Catalog(_load(tmp_path, _changed("engines.tiny.variant", "broken")))
    assert catalog.failed == {"tiny": "CUDA out of memory"}
    with pytest.raises(ModelNotFoundError):
        catalog.resolve("tinyasr")
    with pytest.raises(RuntimeError, match="по умолчанию"):
        Catalog(_load(tmp_path, _changed("engines.v4.variant", "broken")))


def test_submit_passes_options_and_language(tmp_path, fake_backends):
    catalog = Catalog(_load(tmp_path, _changed("engines.multi.enabled", True)))
    pcm = PcmFile(Path("unused"), 1.0)
    model = catalog.resolve("gigaam-multilingual")
    for language in (None, "", "kk"):
        model.submit(pcm, language, True, "id", 0.0).result(5)
    options = {"head": "e2e"}
    assert model.backend.calls == [("ru", True, options), ("ru", True, options), ("kk", True, options)]


SPEAKERS = {
    "enabled": False,
    "weights_path": "/weights",
    "device_id": 1,
    "max_audio_hours": 3,
    "models": {"gigaam-speakers": "gigaam"},
}


@pytest.mark.parametrize(
    "changes",
    [
        {"speakers": None},
        {"speakers": {**SPEAKERS, "typo": 1}},
        {"speakers": {**SPEAKERS, "max_audio_hours": 0}},
        {"speakers": {**SPEAKERS, "models": {}}},
        {"speakers": {**SPEAKERS, "models": {"x": 1}}},
        {"speakers": {**SPEAKERS, "models": {"x": "no-such-model"}}},
        {"speakers": {**SPEAKERS, "models": {"x": "whisper-1"}}},
        {"speakers": {**SPEAKERS, "models": {"x": "gigaam", "y": "x"}}},
        {"speakers": {**SPEAKERS, "enabled": True, "models": {"x": "gigaam-multilingual"}}},
        {"speakers": {**SPEAKERS, "models": {"tinyasr": "gigaam"}}},
        {"speakers": {**SPEAKERS, "models": {"whisper-1": "gigaam"}}},
        {"speakers": SPEAKERS, "default_model": "gigaam-speakers"},
        {
            "speakers": SPEAKERS,
            "engines": {**RAW["engines"], "speakers": RAW["engines"]["multi"] | {"models": {"z": {}}}},
        },
    ],
)
def test_bad_speakers_section_is_refused(tmp_path, fake_backends, changes):
    with pytest.raises(ConfigError):
        Catalog(_load(tmp_path, {**RAW, **changes}))


EMOTION = {"enabled": True, "device_id": 1}


@pytest.mark.parametrize(
    "changes",
    [
        {"emotion": None},
        {"emotion": {"enabled": False}},
        {"emotion": {**EMOTION, "device_id": "1"}},
        {"emotion": {**EMOTION, "typo": 1}},
        {"emotion": EMOTION},
        {"emotion": EMOTION, "speakers": SPEAKERS},
        {
            "emotion": {**EMOTION, "enabled": False},
            "engines": {**RAW["engines"], "emotion": RAW["engines"]["multi"] | {"models": {"z": {}}}},
        },
    ],
)
def test_bad_emotion_section_is_refused(tmp_path, fake_backends, changes):
    with pytest.raises(ConfigError):
        Catalog(_load(tmp_path, {**RAW, **changes}))


def test_disabled_emotion_needs_no_speakers(tmp_path, fake_backends):
    assert Catalog(_load(tmp_path, {**RAW, "emotion": {**EMOTION, "enabled": False}})).failed == {}


def test_alias_may_point_to_a_speaker_model(tmp_path, fake_backends):
    Catalog(_load(tmp_path, {**RAW, "speakers": SPEAKERS, "aliases": {"alias": "gigaam-speakers"}}))


def test_speaker_model_needs_a_working_base(tmp_path, fake_backends, monkeypatch, caplog):
    disabled = {**SPEAKERS, "models": {"x": "gigaam-multilingual"}}
    assert "x" not in Catalog(_load(tmp_path, {**RAW, "speakers": disabled})).models

    monkeypatch.setattr(catalog_module, "Worker", lambda build: object())
    enabled = {**SPEAKERS, "enabled": True, "models": {"x": "tinyasr"}}
    raw = {**_changed("engines.tiny.variant", "broken"), "speakers": enabled}
    assert "x" not in Catalog(_load(tmp_path, raw)).models
    assert "Модель 'x' недоступна: не загрузилась модель 'tinyasr'" in caplog.text
