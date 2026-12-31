"""Сборка приложения: загрузка моделей, маршруты, остановка."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .api.errors import describe, install_error_handlers
from .api.routes import create_router
from .audio import Decoder
from .catalog import Catalog
from .config import ServiceConfig
from .log import RequestLogMiddleware
from .pipeline import Pipeline
from .tasks import TaskStore

_MIB = 1024 * 1024
_STATIC = Path(__file__).parent / "static"


class BodyLimitMiddleware:
    """
    Прерывает чтение тела запроса с ответом 413, как только оно превысило предел.

    WHY: сам фреймворк сначала записал бы на диск файл любого размера.
    """

    def __init__(self, app: ASGIApp, max_file_mb: int) -> None:
        self._app = app
        self._max_file_mb = max_file_mb
        # Мегабайт сверху — на остальные поля формы.
        self._max_bytes = (max_file_mb + 1) * _MIB

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        received = 0

        async def limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self._max_bytes:
                raise HTTPException(413, f"File exceeds maximum size of {self._max_file_mb}MB")
            return message

        await self._app(scope, limited if scope["type"] == "http" else receive, send)


def create_app(config: ServiceConfig) -> FastAPI:
    """
    Загружает модели и собирает приложение. app.state.pipeline.stop начинает остановку.

    Raises:
        ConfigError, RuntimeError: Запускаться нельзя, см. Catalog и Decoder.
    """
    decoder = Decoder(config.max_audio_hours)
    catalog = Catalog(config)
    pipeline = Pipeline(catalog, decoder, config.transcription_timeout_s, config.shutdown_timeout_s)
    tasks = TaskStore(lambda error: describe(error)[1])

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await pipeline.close()
        await tasks.drain()

    app = FastAPI(lifespan=lifespan, openapi_url=None)
    app.state.pipeline = pipeline
    app.include_router(create_router(config, catalog, pipeline, tasks))
    app.mount("/static", StaticFiles(directory=_STATIC))
    install_error_handlers(app)
    # Последний добавленный — внешний.
    app.add_middleware(BodyLimitMiddleware, max_file_mb=config.max_file_size_mb)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(RequestLogMiddleware, exclude=config.request_logging.exclude_endpoints)
    return app
