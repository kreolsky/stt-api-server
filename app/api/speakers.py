"""Параметры запроса, которые зависят от того, есть ли у модели говорящие."""

from starlette.datastructures import FormData, UploadFile

from ..catalog import Model
from .errors import ParameterError
from .formats import OutputOptions

_FORMATS = ("json", "text", "diarized_json", "srt", "vtt")
_COUNTS = ("num_speakers", "min_speakers", "max_speakers")
_MAX_SPEAKERS = 50


def read_emotion(fields: FormData, output: OutputOptions, model: Model) -> bool:
    """
    Запрошены ли эмоции; проверка для любой модели. Другие значения include не замечаются: их может прислать OpenAI SDK.

    Raises:
        ParameterError: Эмоции запрошены, но этот запрос их не получит.
    """
    if "emotion" not in fields.getlist("include[]") + fields.getlist("include"):
        return False
    if model.diarization is None:
        raise ParameterError("include", "emotion needs a model with speakers")
    if output.response_format != "diarized_json":
        raise ParameterError("include", "emotion needs response_format diarized_json")
    if model.emotion is None:
        raise ParameterError("include", "emotion is not available on this server")
    return True


def refuse_diarized(output: OutputOptions) -> None:
    """Проверка для обычной модели: остальные параметры говорящих, кроме include, она не замечает, даже неверные."""
    if output.response_format == "diarized_json":
        raise ParameterError("response_format", "diarized_json needs a model with speakers")


def read_speaker_counts(fields: FormData, output: OutputOptions) -> dict[str, int]:
    """
    Проверка для модели с говорящими; возвращает ограничения на их число.

    Raises:
        ParameterError: Параметр модели с говорящими не подходит.
    """
    accepted = f"models with speakers accept response_format {', '.join(_FORMATS)}"
    if output.response_format not in _FORMATS:
        raise ParameterError("response_format", accepted)
    if output.return_timestamps:
        raise ParameterError("return_timestamps", f"not supported, {accepted}")
    if str(fields.get("stream", "")).lower() not in ("false", "0", ""):
        raise ParameterError("stream", "streaming is not supported")
    # WHY: молча принятые имена хуже отказа: клиент решит, что метка A — имя из его списка.
    for name in ("known_speaker_names", "known_speaker_references"):
        if name in fields or f"{name}[]" in fields:
            raise ParameterError(name, "speaker names are not supported")

    counts = {name: _count(name, fields[name]) for name in _COUNTS if name in fields}
    if counts.get("min_speakers", 1) > counts.get("max_speakers", _MAX_SPEAKERS):
        raise ParameterError("min_speakers", "must not exceed max_speakers")
    return counts


def _count(name: str, value: str | UploadFile) -> int:
    # WHY: int() принял бы «1_0» и пробелы, а от тысяч цифр упал бы.
    if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) <= 3:
        if 1 <= int(value) <= _MAX_SPEAKERS:
            return int(value)
    raise ParameterError(name, f"must be a whole number from 1 to {_MAX_SPEAKERS}")
