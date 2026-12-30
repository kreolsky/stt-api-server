"""Типизированная конфигурация со строгой проверкой: лишний, пропущенный или неверный ключ останавливает запуск."""

import json
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Ошибка в конфигурации; сервис не должен запускаться."""


@dataclass(frozen=True)
class RequestLoggingConfig:
    exclude_endpoints: list[str] = field(default_factory=lambda: ["/health", "/static"])


@dataclass(frozen=True)
class EngineConfig:
    """Один набор весов. settings — ключи самого бэкенда, их проверяет он."""

    backend: str
    enabled: bool
    models: dict[str, dict[str, Any]]
    language: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeakersConfig:
    """Разделение по говорящим. models: имя модели с говорящими → модель, которая распознаёт слова."""

    enabled: bool
    weights_path: str
    device_id: int
    max_audio_hours: float
    models: dict[str, str]


@dataclass(frozen=True)
class EmotionConfig:
    """Эмоции реплик; нужны включённые speakers."""

    enabled: bool
    device_id: int


@dataclass(frozen=True)
class ServiceConfig:
    default_model: str
    engines: dict[str, EngineConfig]
    aliases: dict[str, str] = field(default_factory=dict)
    speakers: SpeakersConfig | None = None
    emotion: EmotionConfig | None = None
    version: str = "1.0.0"
    service_port: int = 5042
    max_file_size_mb: int = 500
    max_audio_hours: float = 12
    max_queue: int = 64
    transcription_timeout_s: int = 300
    shutdown_timeout_s: int = 110
    enable_history: bool = True
    # 0 — хранить историю бессрочно.
    max_history_days: int = 30
    log_level: str = "INFO"
    log_file: str = "logs/whisper_api.log"
    request_logging: RequestLoggingConfig = field(default_factory=RequestLoggingConfig)


_POSITIVE = (
    "service_port",
    "max_file_size_mb",
    "max_audio_hours",
    "max_queue",
    "transcription_timeout_s",
    "shutdown_timeout_s",
)


def check_keys(raw: dict[str, Any], required: set[str], optional: set[str], where: str) -> None:
    """Проверяет набор ключей секции; ConfigError на лишний или пропущенный."""
    if unknown := raw.keys() - required - optional:
        raise ConfigError(f"{where}: неизвестные ключи {sorted(unknown)}")
    if missing := required - raw.keys():
        raise ConfigError(f"{where}: не хватает ключей {sorted(missing)}")


def check_type(value: Any, expected: type | tuple[type, ...], where: str) -> None:
    """Проверяет тип значения; bool не считается числом, хотя в Python он подкласс int."""
    if not isinstance(value, expected) or (isinstance(value, bool) and expected is not bool):
        raise ConfigError(f"{where}: неверный тип {type(value).__name__} ({value!r})")


def load_config(path: str | Path) -> ServiceConfig:
    """Читает и проверяет конфигурацию; ConfigError с указанием места ошибки."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicates)
    _check_section(raw, ServiceConfig, "config")
    for name in _POSITIVE:
        if name in raw and raw[name] <= 0:
            raise ConfigError(f"config.{name}: значение должно быть больше нуля")

    values = dict(raw)
    values["engines"] = {name: _parse_engine(name, section) for name, section in raw["engines"].items()}
    for alias, target in raw.get("aliases", {}).items():
        check_type(target, str, f"aliases.{alias}")
    if "speakers" in raw:
        values["speakers"] = _parse_speakers(raw["speakers"])
    if "emotion" in raw:
        _check_section(raw["emotion"], EmotionConfig, "emotion")
        values["emotion"] = EmotionConfig(**raw["emotion"])
    if "request_logging" in raw:
        _check_section(raw["request_logging"], RequestLoggingConfig, "request_logging")
        values["request_logging"] = RequestLoggingConfig(**raw["request_logging"])
    return ServiceConfig(**values)


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # WHY: json молча оставляет последний из одинаковых ключей — дубль имени модели остался бы незамеченным.
    result = dict(pairs)
    if len(result) != len(pairs):
        names = [name for name, _ in pairs]
        raise ConfigError(f"config: повторяются ключи {sorted({n for n in names if names.count(n) > 1})}")
    return result


# Тип поля dataclass → допустимые типы значения в JSON.
_JSON_TYPES: dict[Any, type | tuple[type, ...]] = {
    str: str,
    int: int,
    bool: bool,
    float: (int, float),
    str | None: str,
    list[str]: list,
}


def _check_section(raw: Any, cls: type, where: str) -> None:
    """Сверяет секцию с полями dataclass; словари и вложенные секции — только как dict."""
    check_type(raw, dict, where)
    required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
    check_keys(raw, required, {f.name for f in fields(cls)}, where)
    for f in fields(cls):
        if f.name in raw:
            check_type(raw[f.name], _JSON_TYPES.get(f.type, dict), f"{where}.{f.name}")


def _parse_engine(name: str, raw: Any) -> EngineConfig:
    where = f"engines.{name}"
    check_type(raw, dict, where)
    common = {f.name for f in fields(EngineConfig)} - {"settings"}
    values = {key: value for key, value in raw.items() if key in common}
    _check_section(values, EngineConfig, where)
    if not values["models"]:
        raise ConfigError(f"{where}.models: нет ни одной модели")
    for model, options in values["models"].items():
        check_type(options, dict, f"{where}.models.{model}")
    return EngineConfig(**values, settings={key: value for key, value in raw.items() if key not in common})


def _parse_speakers(raw: Any) -> SpeakersConfig:
    _check_section(raw, SpeakersConfig, "speakers")
    if raw["max_audio_hours"] <= 0:
        raise ConfigError("speakers.max_audio_hours: значение должно быть больше нуля")
    if not raw["models"]:
        raise ConfigError("speakers.models: нет ни одной модели")
    for name, base in raw["models"].items():
        check_type(base, str, f"speakers.models.{name}")
    return SpeakersConfig(**raw)
