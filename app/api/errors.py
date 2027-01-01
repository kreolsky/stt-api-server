"""Ошибки API в формате OpenAI: {"error": {"message", "type", "param", "code"}}."""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..audio import AudioError
from ..catalog import ModelNotFoundError
from ..engine import EngineStoppedError, QueueFullError
from ..pipeline import TranscriptionTimeoutError

logger = logging.getLogger("app.errors")

_RETRY_AFTER_S = 10


class TaskNotFoundError(LookupError):
    """Нет задачи с таким идентификатором: не было, устарела или сервис перезапускался."""


class ParameterError(ValueError):
    """Параметр запроса не подходит выбранной модели."""

    def __init__(self, param: str, reason: str) -> None:
        super().__init__(f"{param}: {reason}")
        self.param = param


# Исключение → (HTTP-статус, param, code). Текст исключения уходит клиенту.
_KNOWN: dict[type[Exception], tuple[int, str | None, str]] = {
    AudioError: (400, "file", "invalid_audio"),
    ModelNotFoundError: (404, "model", "model_not_found"),
    TaskNotFoundError: (404, "task_id", "task_not_found"),
    QueueFullError: (503, None, "queue_full"),
    EngineStoppedError: (503, None, "shutting_down"),
    TranscriptionTimeoutError: (504, None, "timeout"),
}


def describe(error: Exception) -> tuple[int, dict[str, Any]]:
    """HTTP-статус и содержимое поля error для любого исключения."""
    if isinstance(error, RequestValidationError):
        first = error.errors()[0]
        param = str(first["loc"][-1])
        return 400, _body(400, f"{param}: {first['msg']}", param, "invalid_parameter")
    if isinstance(error, ParameterError):
        return 400, _body(400, str(error), error.param, "invalid_parameter")
    if isinstance(error, HTTPException):
        return error.status_code, _body(error.status_code, str(error.detail), None, None)
    if type(error) in _KNOWN:
        status, param, code = _KNOWN[type(error)]
        return status, _body(status, str(error), param, code)
    return 500, _body(500, "Internal server error, see the service log", None, "internal_error")


def _body(status: int, message: str, param: str | None, code: str | None) -> dict[str, Any]:
    kind = "invalid_request_error" if status < 500 else "server_error"
    return {"message": message, "type": kind, "param": param, "code": code}


async def _respond(request: Request, error: Exception) -> JSONResponse:
    response = _response(error)
    # WHY: %r — в тексте бывает ввод клиента, перенос строки в нём подделал бы запись лога.
    # Причина нужна для оборванной загрузки: FastAPI прячет её за общим "error parsing the body".
    logger.warning(
        "%s %s: %s %r, причина: %r, размер запроса: %s",
        request.method,
        request.url.path,
        response.status_code,
        describe(error)[1]["message"],
        error.__cause__,
        request.headers.get("content-length", "не указан"),
    )
    return response


def _response(error: Exception) -> JSONResponse:
    status, body = describe(error)
    headers = dict(getattr(error, "headers", None) or {})
    if status == 503:
        headers["Retry-After"] = str(_RETRY_AFTER_S)
    return JSONResponse({"error": body}, status, headers)


def install_error_handlers(app: FastAPI) -> None:
    """
    Все ошибки приложения, включая неизвестные адреса и сбои, получают общий формат.

    Вызывать до добавления других middleware: ответ о сбое должен пройти через них.
    """
    for error in (*_KNOWN, ParameterError, RequestValidationError, HTTPException):
        app.add_exception_handler(error, _respond)
    app.add_middleware(_UnexpectedErrorMiddleware)


class _UnexpectedErrorMiddleware:
    """Отвечает 500 на непредвиденное исключение."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        started = False

        async def watch(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self._app(scope, receive, watch)
        except Exception as e:
            # INVARIANT: сбой обрабатывается здесь, а не через add_exception_handler(Exception).
            # Why: Starlette после такого обработчика бросает исключение дальше, uvicorn молча рвёт соединение,
            # и следующий запрос клиента по нему падает; к тому же ответ идёт в обход CORS.
            if scope["type"] != "http" or started:
                raise
            logger.exception("Непредвиденная ошибка: %s %s", scope["method"], scope["path"])
            await _response(e)(scope, receive, send)
