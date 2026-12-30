"""Движок: загруженная модель, один постоянный рабочий поток и ограниченная очередь заданий."""

import logging
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

from .audio_decode import PcmFile
from .backends.base import Backend
from .transcript import Transcript

logger = logging.getLogger("app.engine")


class QueueFullError(RuntimeError):
    """В очереди движка нет места."""


class EngineStoppedError(RuntimeError):
    """Сервис останавливается, задание не будет выполнено."""


@dataclass(frozen=True, eq=False)
class Job:
    request_id: str
    model: str
    pcm: PcmFile
    language: str | None
    words: bool
    options: dict[str, Any]
    decode_seconds: float
    future: Future[Transcript] = field(default_factory=Future)
    queued_at: float = field(default_factory=time.monotonic)


class Engine:
    """
    Выполняет задания бэкенда по одному, в порядке поступления.

    Отмена: future.cancel() убирает ждущее задание; начатое остановить нельзя, оно дорабатывает до конца.
    Файлы запроса удалять из future.add_done_callback: он сработает, только когда задание их уже не читает.
    """

    def __init__(self, name: str, backend: Backend, max_queue: int) -> None:
        self.name = name
        self._backend = backend
        self._max_queue = max_queue
        self._waiting: deque[Job] = deque()
        self._changed = threading.Condition()
        self._stopping = False
        self._started_at: float | None = None
        self._thread = threading.Thread(target=self._work, name=f"engine-{name}", daemon=True)
        self._thread.start()

    @property
    def queue_length(self) -> int:
        return len(self._waiting)

    @property
    def running_seconds(self) -> float | None:
        """Сколько выполняется текущее задание; None — движок свободен."""
        started_at = self._started_at
        return None if started_at is None else time.monotonic() - started_at

    def submit(self, job: Job) -> Future[Transcript]:
        """Ставит задание в очередь; QueueFullError или EngineStoppedError, если оно не принято."""
        with self._changed:
            if self._stopping:
                raise EngineStoppedError("Service is shutting down")
            if len(self._waiting) >= self._max_queue:
                raise QueueFullError(f"Too many requests are waiting for '{job.model}'")
            self._waiting.append(job)
            self._changed.notify()
        # WHY: отменённое задание освобождает место сразу, а не когда до него дойдёт поток.
        job.future.add_done_callback(lambda _: self._forget(job))
        return job.future

    def stop(self) -> None:
        """Отклоняет ждущие и новые задания; текущее дорабатывает, см. join."""
        with self._changed:
            self._stopping = True
            rejected = list(self._waiting)
            self._waiting.clear()
            self._changed.notify()
        for job in rejected:
            if job.future.set_running_or_notify_cancel():
                job.future.set_exception(EngineStoppedError("Service is shutting down"))

    def join(self, timeout: float) -> bool:
        """Ждёт текущее задание после stop; False — не успело."""
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _forget(self, job: Job) -> None:
        with self._changed:
            if job in self._waiting:
                self._waiting.remove(job)

    def _next(self) -> Job | None:
        """Следующее задание; None — движок остановлен."""
        with self._changed:
            self._changed.wait_for(lambda: self._waiting or self._stopping)
            return self._waiting.popleft() if self._waiting else None

    def _work(self) -> None:
        while (job := self._next()) is not None:
            if job.future.set_running_or_notify_cancel():
                self._run(job)

    def _run(self, job: Job) -> None:
        started_at = self._started_at = time.monotonic()
        result: Transcript | None = None
        error: Exception | None = None
        try:
            result = self._backend.transcribe(job.pcm, job.language, job.words, job.options)
        except Exception as e:
            error = e
            logger.exception("Запрос %s: ошибка распознавания моделью '%s'", job.request_id, job.model)
        finished_at = time.monotonic()
        self._started_at = None
        logger.info(
            "Запрос %s: модель %s, аудио %.1f с, декодирование %.2f с, очередь %.2f с, распознавание %.2f с%s",
            job.request_id,
            job.model,
            job.pcm.duration,
            job.decode_seconds,
            started_at - job.queued_at,
            finished_at - started_at,
            ", ошибка" if error else "",
        )
        if error is not None:
            job.future.set_exception(error)
        else:
            job.future.set_result(result)
