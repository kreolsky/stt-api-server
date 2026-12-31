"""Чистая логика бэкендов и сборка сегментов. Работают без torch и без библиотек моделей."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.audio import BYTES_PER_SECOND, PcmFile
from app.backends import gigaam as gigaam_module
from app.backends import tinyasr
from app.backends.gigaam import GigaAMBackend
from app.backends.tinyasr import TinyASRBackend
from app.config import ConfigError
from app.transcript import Segment, Transcript, Word, group_words, join_words


def _raw(text, start=0.0, end=1.0, words=None):
    return SimpleNamespace(text=text, start=start, end=end, words=words)


class FakeGigaAM:
    """Библиотечная модель с двумя головами; запоминает вызов."""

    def __init__(self, short=None, long=None):
        self.results = {"short": short, "long": long}

    def _answer(self, kind, kwargs):
        self.call = (kind, kwargs)
        return {"e2e": self.results[kind], "raw": SimpleNamespace(text="сырой", words=[], segments=[_raw("сырой")])}

    def transcribe(self, path, **kwargs):
        return self._answer("short", kwargs)

    def transcribe_longform(self, path, **kwargs):
        return self._answer("long", kwargs)


class TwoHeads:
    """Как GigaAMDualASR: оба пути зовут self._decode по позиции; decoded — какие головы декодированы."""

    _device = "cpu"
    language_embedding = None

    def __init__(self):
        self.heads = {"e2e": "e2e", "raw": "raw"}
        self.decodings = {"e2e": "dec-e2e", "raw": "dec-raw"}
        self.decoded = []

    def _decode_head(self, head, decoding, encoded, encoded_lengths, wav_lengths=None, word_timestamps=False):
        assert (encoded, encoded_lengths, wav_lengths, word_timestamps) == ("enc", "lens", "wavs", False)
        self.decoded.append(head)
        return [(f"{head} {decoding}", None)]

    def _decode(self, encoded, encoded_lengths, wav_lengths, word_timestamps=False):
        args = (encoded, encoded_lengths, wav_lengths, word_timestamps)
        return {name: self._decode_head(head, self.decodings[name], *args) for name, head in self.heads.items()}

    def transcribe(self, path, word_timestamps, language):
        decoded = self._decode("enc", "lens", "wavs", word_timestamps)
        return {name: _raw(items[0][0]) for name, items in decoded.items()}

    def transcribe_longform(self, path, word_timestamps, merge_gap, language):
        # Как в библиотеке: в ответе все головы, у недекодированных нет сегментов.
        segments = {name: [] for name in self.heads}
        for name, items in self._decode("enc", "lens", "wavs", word_timestamps).items():
            segments[name] += [_raw(text) for text, _ in items]
        return {name: SimpleNamespace(segments=found) for name, found in segments.items()}


def _gigaam(model, languages=()):
    backend = GigaAMBackend.__new__(GigaAMBackend)
    backend._model, backend._languages = model, set(languages)
    return backend


def _run(backend, duration=1.0, words=False, head="e2e", language=None):
    return backend.transcribe(PcmFile(Path("x"), duration), language, words, {"head": head})


def test_gigaam_threshold_and_head():
    model = FakeGigaAM(short=_raw("Привет."), long=SimpleNamespace(segments=[_raw("Длинный.")]))
    assert _run(_gigaam(model), 25.0).text == "Привет."
    assert model.call == ("short", {"word_timestamps": False, "language": None})
    assert _run(_gigaam(model), 25.01).text == "Длинный."
    assert model.call == ("long", {"word_timestamps": False, "merge_gap": 1.5, "language": None})
    assert _run(_gigaam(model), 1.0, head="raw").text == _run(_gigaam(model), 30.0, head="raw").text == "сырой"


def test_gigaam_too_short_audio_skips_the_model():
    model = FakeGigaAM(short=_raw("Привет.", words=[_raw("Привет.")]))
    assert _run(_gigaam(model, {"ru"}), 0.0999, language="ru") == Transcript("", None, None, "ru")
    assert _run(_gigaam(model), 0.01, words=True) == Transcript("", None, [])
    assert not hasattr(model, "call")
    assert _run(_gigaam(model), 0.1).text == "Привет."


@pytest.mark.parametrize(("language", "tag"), [(" RU ", "ru"), ("en", None), ("", None), (None, None)])
def test_gigaam_language(language, tag):
    model = FakeGigaAM(short=_raw(""))
    _run(_gigaam(model, {"ru", "kk"}), language=language)
    assert model.call[1]["language"] == tag


def test_gigaam_short_words_truncate_milliseconds():
    model = FakeGigaAM(short=_raw("a b", words=[_raw("a", 0.0, 0.57), _raw("b", 0.5796, 1.2)]))
    result = _run(_gigaam(model), words=True)
    assert result.segments is None
    # Старый API отдавал int(секунды * 1000).
    assert [(round(w.start * 1000), round(w.end * 1000)) for w in result.words] == [
        (int(0.0 * 1000), int(0.57 * 1000)),
        (int(0.5796 * 1000), int(1.2 * 1000)),
    ]


def test_gigaam_longform_lowercases_text_and_words_alike():
    segments = [
        _raw("Мы пошли", words=[_raw("Мы"), _raw("пошли")]),
        _raw("  ", words=[]),
        _raw("— Домой к", words=[_raw("—"), _raw("Домой"), _raw("к")]),
        _raw("США.", words=[_raw("США.")]),
        _raw("Потом", words=[_raw("Потом")]),
    ]
    result = _run(_gigaam(FakeGigaAM(long=SimpleNamespace(segments=segments))), 60, words=True)
    assert [s.text for s in result.segments] == ["Мы пошли", "— домой к", "США.", "Потом"]
    assert result.text == " ".join(w.text for w in result.words) == "Мы пошли — домой к США. Потом"


def test_gigaam_unknown_head_is_refused():
    backend = _gigaam(SimpleNamespace(heads={"e2e": 1, "raw": 1}))
    backend.variant = "v4_rnnt"
    backend.check_options({"head": "raw"})
    for options in ({"head": "x"}, {}, {"head": "raw", "typo": 1}):
        with pytest.raises(ValueError):
            backend.check_options(options)


class FakeLibrary:
    """Записывает размер порций; отдаёт слова после finish."""

    def __init__(self):
        self.pushed, self.ready = [], []

    def tinyasr_file_new(self, models, language, *_):
        self.language = language
        return 1

    def tinyasr_file_push(self, handle, audio, samples):
        assert len(audio) == samples * 4
        self.pushed.append(samples)

    def tinyasr_file_finish(self, handle):
        self.ready = [b'[{"text":"Hi","start":0.2,"end":0.9},{"text":",","start":0.9,"end":1.0004,"join":true}]']

    def tinyasr_file_next(self, handle):
        return self.ready.pop() if self.ready else None

    def tinyasr_file_free(self, handle):
        self.freed = True

    def tinylid_detect(self, lid, audio, samples, languages, detected, *_):
        detected.value = b"uk"
        return 1


@pytest.mark.parametrize(("language", "used"), [("ru", b"ru"), (None, b"uk"), ("auto", b"uk")])
def test_tinyasr_reads_pcm_in_chunks(tmp_path, language, used):
    path = tmp_path / "pcm"
    path.write_bytes(bytes(90 * BYTES_PER_SECOND))
    backend = TinyASRBackend.__new__(TinyASRBackend)
    backend._lib, backend._models, backend._lid, backend.languages = FakeLibrary(), 1, 1, ["ru", "uk"]
    result = backend.transcribe(PcmFile(path, 90.0), language, True, {})
    assert backend._lib.language == used
    assert backend._lib.pushed == [8000, 60 * 16000, 30 * 16000]
    assert backend._lib.freed
    assert result.text == "Hi,"
    assert result.segments is None
    assert result.words == [Word("Hi", 0.0, 0.4), Word(",", 0.4, 0.5, join=True)]
    assert backend.transcribe(PcmFile(path, 90.0), "ru", False, {}).words is None


def test_tinyasr_requires_every_setting():
    settings = {"lib_path": "a", "model_path": "b", "vad_path": "c", "lid_path": "d", "threads": 4}
    assert set(settings) == set(tinyasr._SETTINGS)
    for name in settings:
        with pytest.raises(ValueError, match=name):
            TinyASRBackend({key: value for key, value in settings.items() if key != name})


def test_group_words():
    words = [
        Word("Раз", 0, 1),
        Word(".", 1, 1.1, join=True),
        Word("Два", 1.2, 2),
        Word("три", 3.0, 3.5),
        *[Word(str(i), 3.5 + i, 4.5 + i) for i in range(6)],
    ]
    assert group_words(words) == [
        Segment("Раз.", 0, 1.1),
        Segment("Два", 1.2, 2),
        Segment("три 0 1 2 3 4", 3.0, 8.5),
        Segment("5", 8.5, 9.5),
    ]
    assert group_words([]) == []
    assert join_words([]) == ""


@pytest.mark.parametrize(
    ("language", "detected", "used"),
    [(" UK ", "en", "uk"), (None, "en", "en"), ("auto", "en", "en"), ("de", "en", "en"), ("auto", None, "ru")],
)
def test_tinyasr_language(monkeypatch, language, detected, used):
    backend = TinyASRBackend.__new__(TinyASRBackend)
    backend.languages = ["en", "ru", "uk"]
    monkeypatch.setattr(backend, "_detect_language", lambda audio: detected)
    assert backend._resolve_language(language, b"") == used


@pytest.mark.parametrize(
    ("device_id", "gpus", "device"),
    [(1, 2, "cuda:1"), (0, 1, "cuda:0"), (0, 0, "cpu"), (5, 2, None), (2, 2, None), (-1, 2, None)],
)
def test_resolve_device(monkeypatch, device_id, gpus, device):
    """device=None — такого GPU нет, отказ."""
    pytest.importorskip("torch")
    from app.backends import device as module

    fake = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: gpus > 0, device_count=lambda: gpus),
        backends=SimpleNamespace(),
        device=str,
    )
    monkeypatch.setattr(module, "torch", fake)
    if device is None:
        with pytest.raises(RuntimeError, match=f"индексом {device_id}, доступно GPU: {gpus}"):
            module.resolve_device(device_id)
        return
    assert module.resolve_device(device_id) == device


@pytest.fixture
def library(monkeypatch):
    """Подменяет torch, gigaam и выбор устройства; library.model — модель, которую вернёт load_model."""
    devices = []
    fake = SimpleNamespace(devices=devices, model=None)
    vad = SimpleNamespace(get_vad_model=lambda device: None)
    gigaam = SimpleNamespace(load_model=lambda variant, device: fake.model, vad_utils=vad)
    torch = SimpleNamespace(backends=SimpleNamespace(cudnn=SimpleNamespace(enabled=True)))
    device = SimpleNamespace(resolve_device=lambda device_id: devices.append(device_id) or "cpu")
    modules = {"gigaam": gigaam, "gigaam.vad_utils": vad, "torch": torch, "app.backends.device": device}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(gigaam_module, "_patch_load_audio", lambda: None)
    return fake


@pytest.mark.parametrize("device_id", [True, "1", 1.0, None])
def test_gigaam_refuses_a_device_id_of_a_wrong_type(library, device_id):
    with pytest.raises(ConfigError, match="gigaam.device_id"):
        GigaAMBackend({"variant": "v4_rnnt", "device_id": device_id})
    assert library.devices == []


@pytest.mark.parametrize(("settings", "used"), [({}, 0), ({"device_id": 1}, 1)])
def test_gigaam_device_id(library, settings, used):
    library.model = TwoHeads()
    GigaAMBackend({"variant": "v4_rnnt", **settings})
    assert library.devices == [used]


def test_gigaam_decodes_only_the_requested_head(library):
    library.model = TwoHeads()
    backend = GigaAMBackend({"variant": "v4_rnnt"})
    asked = [("e2e", 1.0), ("raw", 1.0), ("raw", 30.0), ("e2e", 30.0), ("raw", 1.0)]
    for head, duration in asked:
        assert _run(backend, duration, head=head).text == f"{head} dec-{head}"
    assert library.model.decoded == [head for head, _ in asked]


@pytest.mark.parametrize("missing", ["_decode", "_decode_head", "decodings"])
def test_gigaam_refuses_a_library_without_the_patched_names(library, missing):
    names = ("heads", "decodings", "_decode", "_decode_head", "language_embedding", "_device")
    model = TwoHeads()
    library.model = SimpleNamespace(**{name: getattr(model, name) for name in names if name != missing})
    with pytest.raises(RuntimeError, match=f"нет {missing}, несовместимая версия gigaam"):
        GigaAMBackend({"variant": "v4_rnnt"})


@pytest.mark.parametrize("name", ["config.json", "config.orange.json"])
def test_shipped_configs(monkeypatch, name):
    from app import catalog
    from app.config import load_config

    config = load_config(Path(__file__).parent.parent / name)
    catalog._check_names(config)
    assert config.aliases == {"whisper-1": "gigaam", "dummy": "gigaam"}
    for engine in config.engines.values():
        assert catalog._backend_class("e", engine.backend)
