"""HTTP-сервис gigaam-speakers: /v1/audio/transcriptions с репликами по говорящим."""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from audio import AudioError, decode
from flask import Flask, Response, jsonify, request
from turns import Recognition, build_segments, render_json, render_text
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

if TYPE_CHECKING:
    from engine import Engine

logger = logging.getLogger("speakers.server")

MODEL_ID = "gigaam-speakers"
PORT = 5053
DIARIZER_WEIGHTS = Path("/models/pyannote-community-1")

_MAX_FILE_BYTES = 500 * 1024 * 1024
# Запас на границы и остальные поля multipart.
_MAX_BODY_BYTES = _MAX_FILE_BYTES + 1024 * 1024
# WHY: с потоком на каждый ожидающий запрос очередь к моделям не задерживает /health.
_THREADS = 16

_MIN_AUDIO_S = 0.1
_FORMATS = ("json", "text", "diarized_json")
_SPEAKER_FIELDS = ("num_speakers", "min_speakers", "max_speakers")
# INVARIANT: не больше 50 говорящих. Why: pyannote выделяет окна × кадры × говорящие в памяти хоста, общей с продом.
_MAX_SPEAKERS = 50


class ApiError(Exception):
    """Отказ клиенту в формате OpenAI."""

    def __init__(self, status: int, message: str, param: str | None, code: str) -> None:
        super().__init__(message)
        self.status, self.param, self.code = status, param, code


def create_app(engine: Engine) -> Flask:
    """Собирает приложение; модели в engine уже загружены."""
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = _MAX_BODY_BYTES
    app.json.ensure_ascii = False
    app.json.sort_keys = False
    app.register_error_handler(Exception, _describe_error)

    model = {"id": MODEL_ID, "object": "model", "owned_by": "ai-sage", "permissions": []}

    @app.get("/health")
    def health() -> Response:
        return jsonify(status="ok", model=MODEL_ID)

    @app.get("/v1/models")
    def models() -> Response:
        return jsonify(object="list", data=[model])

    @app.post("/v1/audio/transcriptions")
    def transcriptions() -> Response:
        response_format, speakers = _parse_form(request.form)
        upload = request.files.get("file")
        if upload is None:
            raise ApiError(400, "Missing required field: file", "file", "missing_file")

        with tempfile.TemporaryDirectory(prefix="speakers-") as directory:
            source, wav = Path(directory, "upload"), Path(directory, "audio.wav")
            upload.save(source)
            if source.stat().st_size > _MAX_FILE_BYTES:
                raise RequestEntityTooLarge()
            duration = decode(source, wav)
            # WHY: на нескольких миллисекундах GigaAM падает (stft).
            silent = duration < _MIN_AUDIO_S
            recognition = Recognition() if silent else engine.transcribe(wav, duration, speakers)

        segments = build_segments(recognition)
        if response_format == "diarized_json":
            return jsonify(render_json(segments, duration))
        text = render_text(segments)
        if response_format == "text":
            return Response(text, content_type="text/plain; charset=utf-8")
        return jsonify(text=text)

    return app


def _parse_form(form: Mapping[str, str]) -> tuple[str, dict[str, int]]:
    """Формат ответа и ограничения на число говорящих; недопустимые параметры — ApiError."""
    model = form.get("model", MODEL_ID)
    if model != MODEL_ID:
        raise ApiError(404, f"Model not found: {model}. Available: {MODEL_ID}", "model", "model_not_found")

    response_format = form.get("response_format", "json")
    if response_format not in _FORMATS:
        raise _invalid("response_format", f"must be one of: {', '.join(_FORMATS)}")
    if form.get("stream", "false").lower() not in ("false", "0", ""):
        raise _invalid("stream", "streaming is not supported")
    # WHY: молча принятые имена хуже отказа: клиент решит, что метка A — имя из его списка.
    for name in ("known_speaker_names", "known_speaker_references"):
        if name in form or f"{name}[]" in form or name in request.files or f"{name}[]" in request.files:
            raise _invalid(name, "speaker names are not supported")

    speakers = {name: _speaker_count(name, form[name]) for name in _SPEAKER_FIELDS if name in form}
    if speakers.get("min_speakers", 1) > speakers.get("max_speakers", _MAX_SPEAKERS):
        raise _invalid("min_speakers", "must not exceed max_speakers")
    return response_format, speakers


def _speaker_count(name: str, value: str) -> int:
    # WHY: int() принял бы «1_0» и пробелы, а от тысяч цифр упал бы.
    if value.isascii() and value.isdigit() and len(value) <= 3 and 1 <= int(value) <= _MAX_SPEAKERS:
        return int(value)
    raise _invalid(name, f"must be a whole number from 1 to {_MAX_SPEAKERS}")


def _invalid(param: str, reason: str) -> ApiError:
    return ApiError(400, f"{param}: {reason}", param, "invalid_parameter")


def _describe_error(error: Exception) -> tuple[Response, int]:
    if isinstance(error, ApiError):
        return _error(error.status, str(error), error.param, error.code)
    if isinstance(error, AudioError):
        return _error(400, str(error), "file", "invalid_audio")
    if isinstance(error, RequestEntityTooLarge):
        return _error(413, f"File is larger than {_MAX_FILE_BYTES // 1024**2} MB", "file", "file_too_large")
    if isinstance(error, HTTPException) and error.code:
        return _error(error.code, str(error.description), None, None)
    logger.error("Непредвиденная ошибка: %s %s", request.method, request.path, exc_info=error)
    return _error(500, "Internal server error, see the service log", None, "internal_error")


def _error(status: int, message: str, param: str | None, code: str | None) -> tuple[Response, int]:
    kind = "invalid_request_error" if status < 500 else "server_error"
    body: dict[str, Any] = {"message": message, "type": kind, "param": param, "code": code}
    return jsonify(error=body), status


def main() -> None:
    """Загружает модели и только потом открывает порт."""
    import waitress
    from engine import Engine

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg не найден в PATH")
    engine = Engine(DIARIZER_WEIGHTS)
    # INVARIANT: порт открывается после загрузки моделей, её сбой завершает процесс.
    # Why: иначе контейнер работал бы, но не смог бы ответить ни на один запрос.
    engine.load().result()
    logger.info("Модели загружены, порт %d", PORT)
    waitress.serve(create_app(engine), host="0.0.0.0", port=PORT, threads=_THREADS)


if __name__ == "__main__":
    main()
