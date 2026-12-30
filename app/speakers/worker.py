"""Дочерний процесс диаризации: запуск, вызов, перезапуск после гибели. Работает без torch."""

import logging
import multiprocessing
import os
import signal
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from ..audio import PcmFile
from .assembly import Turn

logger = logging.getLogger("app.speakers.worker")

Diarize = Callable[[PcmFile, dict[str, int]], list[Turn]]

_KILL_WAIT_S = 10


class WorkerError(RuntimeError):
    """Ошибка в дочернем процессе; текст содержит его traceback."""


class Worker:
    """
    Держит модель в дочернем процессе. Вызывать diarize только из одного потока.

    build загружает модель в дочернем процессе. Он передаётся по имени, поэтому это функция модуля
    или partial от неё, а не лямбда.

    Raises:
        WorkerError: Модель не загрузилась.
    """

    def __init__(self, build: Callable[[], Diarize]) -> None:
        self._build = build
        self._start()

    @property
    def pid(self) -> int | None:
        return self._process.pid

    def diarize(self, pcm: PcmFile, counts: dict[str, int]) -> list[Turn]:
        """
        Отрезки речи; counts — num_speakers, min_speakers, max_speakers.

        Raises:
            WorkerError: Сбой модели или гибель процесса. После гибели следующий вызов запустит новый процесс.
        """
        if not self._process.is_alive():
            logger.warning("Процесс диаризации не работает (код %s), запускаем новый", self._process.exitcode)
            self._start()
        return self._exchange((pcm, counts))

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        self._connection, child_end = context.Pipe()
        # INVARIANT: диаризация идёт в отдельном процессе, а не в потоке сервиса.
        # Why: cuDNN — один флаг на процесс. GigaAM нужен выключенный, а pyannote без него в 3,5 раза медленнее.
        self._process = context.Process(target=_serve, args=(child_end, self._build), name="speakers", daemon=True)
        self._process.start()
        # INVARIANT: родитель закрывает свою копию дочернего конца.
        # Why: иначе после гибели процесса recv не получит EOFError и будет ждать вечно.
        child_end.close()
        self._exchange(None)

    def _exchange(self, request: tuple[PcmFile, dict[str, int]] | None) -> Any:
        """Отправляет запрос и ждёт ответ; request=None — только ждёт сообщение о загрузке модели."""
        try:
            if request is not None:
                self._connection.send(request)
            result, error = self._connection.recv()
        except (EOFError, OSError) as e:
            self._bury()
            raise WorkerError(f"Процесс диаризации завершился, код {self._process.exitcode}") from e
        if error is not None:
            raise WorkerError(f"Ошибка в процессе диаризации:\n{error}")
        return result

    def _bury(self) -> None:
        """Дожидается конца процесса, чтобы следующий вызов увидел, что он мёртв."""
        self._connection.close()
        self._process.kill()
        self._process.join(_KILL_WAIT_S)


def load_pyannote(weights_path: Path, device_id: int) -> Diarize:
    """Загружает pyannote; выполняется только в дочернем процессе."""
    # WHY: обе переменные pyannote и huggingface_hub читают при импорте.
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from .pyannote import Diarizer

    return Diarizer(weights_path, device_id).diarize


def _serve(connection: Connection, build: Callable[[], Diarize]) -> None:
    """Главный цикл дочернего процесса. Каждый ответ — пара: результат и текст ошибки."""
    # WHY: Ctrl+C получает вся группа процессов, а остановкой управляет родитель.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            diarize = build()
        except Exception:
            connection.send((None, traceback.format_exc()))
            return
        connection.send((None, None))
        while True:
            connection.send(_call(diarize, *connection.recv()))
    except (EOFError, OSError):
        # INVARIANT: родителя нет — процесс завершается.
        # Why: сервис выходит через os._exit (server.py), и multiprocessing не останавливает дочерние процессы.
        return


def _call(diarize: Diarize, pcm: PcmFile, counts: dict[str, int]) -> tuple[list[Turn] | None, str | None]:
    # WHY: ошибка ловится здесь, чтобы OSError модели цикл не принял за обрыв связи.
    try:
        return diarize(pcm, counts), None
    except Exception:
        return None, traceback.format_exc()
