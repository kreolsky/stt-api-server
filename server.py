"""Точка входа: локальный, совместимый с OpenAI сервис распознавания речи на моделях GigaAM и TinyASR."""

import argparse
import asyncio
import os
import socket
from collections.abc import Callable
from types import FrameType

import uvicorn

from app.config import ServiceConfig, load_config
from app.log import setup_logging
from app.main import create_app

# WHY: клиенты держат соединения открытыми; при 5 с по умолчанию сервер закрывал бы их в момент нового запроса.
_KEEP_ALIVE_S = 75


class Server(uvicorn.Server):
    """uvicorn, который по сигналу сразу вызывает on_stop."""

    def __init__(self, config: uvicorn.Config, on_stop: Callable[[], None]) -> None:
        super().__init__(config)
        self._on_stop = on_stop
        self._loop: asyncio.AbstractEventLoop | None = None

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        self._loop = asyncio.get_running_loop()
        await super().startup(sockets=sockets)

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        # INVARIANT: очередь отклоняется по сигналу, а не в завершении lifespan.
        # Why: до него uvicorn ждёт все открытые запросы, и очередь продолжала бы выполняться.
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._on_stop)
        super().handle_exit(sig, frame)


def create_server(config: ServiceConfig) -> Server:
    """Загружает модели и готовит сервер."""
    app = create_app(config)
    options = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=config.service_port,
        log_config=None,
        access_log=False,
        timeout_keep_alive=_KEEP_ALIVE_S,
        timeout_graceful_shutdown=config.shutdown_timeout_s,
    )
    return Server(options, app.state.pipeline.stop)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сервис распознавания речи")
    parser.add_argument("--config", help="Путь к файлу конфигурации", default="config.json")
    config = load_config(parser.parse_args().config)
    setup_logging(config.log_level, config.log_file)
    create_server(config).run()
    # WHY: обычный выход ждал бы зависшее декодирование, а поток движка мог бы упасть внутри torch.
    os._exit(0)


if __name__ == "__main__":
    main()
