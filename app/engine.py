"""Движок: один постоянный рабочий поток и ограниченная очередь заданий."""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("app.engine")


class QueueFullError(RuntimeError):
    """В очереди движка нет места."""


class EngineStoppedError(RuntimeError):
    """Сервис останавливается, задание не будет выполнено."""


@dataclass(frozen=True, eq=False)
class Job[T]:
    """
    work — вызов модели, выполняется в потоке движка; duration — длина аудио в секундах, для журнала.

    after — задания других движков, которые должны закончиться до work; если одно из них не удалось, work не вызывается.
    """

    request_id: str
    model: str
    work: Callable[[], T]
    duration: float
    decode_seconds: float
    after: tuple[Future[Any], ...] = ()
    future: Future[T] = field(default_factory=Future)
    queued_at: float = field(default_factory=time.monotonic)


def _first_failure(futures: tuple[Future[Any], ...]) -> BaseException | None:
    """Ждёт задания по порядку; исключение первого неудачного или отменённого, None — все удались."""
    for future in futures:
        # WHY: не futures.wait() — он не видит отмену ждущего задания и завис бы навсегда. exception() при отмене
        # бросает CancelledError; выйдя из _run, она остановила бы единственный поток движка.
        try:
            error = future.exception()
        except CancelledError as e:
            error = e
        if error is not None:
            return error
    return None


class Engine:
    """
    Выполняет задания по одному, в порядке поступления.

    Отмена: future.cancel() убирает ждущее задание; начатое остановить нельзя, оно дорабатывает до конца.
    Файлы запроса удалять из future.add_done_callback: он сработает, только когда задание их уже не читает.
    """

    def __init__(self, name: str, max_queue: int) -> None:
        self.name = name
        self._max_queue = max_queue
        self._waiting: deque[Job[Any]] = deque()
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

    def submit[T](self, job: Job[T]) -> Future[T]:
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

    def _forget(self, job: Job[Any]) -> None:
        with self._changed:
            if job in self._waiting:
                self._waiting.remove(job)

    def _next(self) -> Job[Any] | None:
        """Следующее задание; None — движок остановлен."""
        with self._changed:
            self._changed.wait_for(lambda: self._waiting or self._stopping)
            return self._waiting.popleft() if self._waiting else None

    def _work(self) -> None:
        while (job := self._next()) is not None:
            if job.future.set_running_or_notify_cancel():
                self._run(job)

    def _run(self, job: Job[Any]) -> None:
        taken_at = self._started_at = time.monotonic()
        # WHY: ждём прямо в потоке движка: так файл, отмена, очередь и остановка работают как у остальных заданий.
        # Ожидание конечно: другие движки этот не ждут, а отменённое или отклонённое задание сразу даёт исключение.
        if (failure := _first_failure(job.after)) is not None:
            self._started_at = None
            logger.info(
                "Запрос %s: движок %s, модель %s, не выполнялось: другое задание запроса отменено или не удалось",
                job.request_id,
                self.name,
                job.model,
            )
            job.future.set_exception(failure)
            return

        started_at = time.monotonic()
        result: Any = None
        error: Exception | None = None
        try:
            result = job.work()
        except Exception as e:
            error = e
            logger.exception("Запрос %s: ошибка движка '%s', модель '%s'", job.request_id, self.name, job.model)
        finished_at = time.monotonic()
        self._started_at = None
        logger.info(
            "Запрос %s: движок %s, модель %s, аудио %.1f с, декодирование %.2f с, очередь %.2f с,%s выполнение %.2f с%s",
            job.request_id,
            self.name,
            job.model,
            job.duration,
            job.decode_seconds,
            taken_at - job.queued_at,
            f" ожидание {started_at - taken_at:.2f} с," if job.after else "",
            finished_at - started_at,
            ", ошибка" if error else "",
        )
        if error is not None:
            job.future.set_exception(error)
        else:
            job.future.set_result(result)
