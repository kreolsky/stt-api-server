"""Логи: консоль и файл с ротацией, строки о каждом HTTP-запросе."""

import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - [%(type)s] %(message)s"

logger = logging.getLogger("app.request")


def setup_logging(log_level: str, log_file: str) -> None:
    """Направляет все логи процесса в консоль и в log_file."""
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(),
        RotatingFileHandler(log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"),
    ]
    for handler in handlers:
        handler.setFormatter(logging.Formatter(_FORMAT, defaults={"type": "general"}))
    logging.basicConfig(level=log_level.upper(), handlers=handlers, force=True)


class RequestLogMiddleware:
    """Пишет строку о запросе с адресом клиента и строку об ответе со временем."""

    def __init__(self, app: ASGIApp, exclude: list[str]) -> None:
        self._app = app
        self._exclude = tuple(exclude)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].startswith(self._exclude):
            await self._app(scope, receive, send)
            return

        request = f"{scope['method']} {scope['path']}"
        started_at = time.monotonic()
        # Если приложение упало, не начав ответ, 500 отправит внешний обработчик.
        status = 500
        logger.info("%s от %s", request, _client_ip(scope), extra={"type": "request"})

        async def watch(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self._app(scope, receive, watch)
        finally:
            elapsed = time.monotonic() - started_at
            logger.info("%s за %.3f сек (%s)", status, elapsed, request, extra={"type": "response"})


def _client_ip(scope: Scope) -> str:
    headers = Headers(scope=scope)
    forwarded = headers.get("x-forwarded-for", "").split(",")[0].strip()
    direct = scope["client"][0] if scope.get("client") else "unknown"
    return forwarded or headers.get("x-real-ip") or direct
