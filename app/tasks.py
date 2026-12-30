"""Состояние асинхронных задач. Хранится в памяти: перезапуск сервиса его теряет."""

import asyncio
import logging
import time
import uuid
from collections.abc import Callable, Coroutine
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("app.tasks")

_TTL_S = 3600
_DRAIN_S = 5

Result = dict[str, Any] | str


@dataclass
class Task:
    """jobs — задания движков; result или error — итог, готовый для клиента."""

    jobs: tuple[Future[Any], ...]
    result: Result | None = None
    error: dict[str, Any] | None = None
    finished_at: float | None = None

    @property
    def status(self) -> str:
        if self.finished_at is not None:
            return "completed" if self.error is None else "failed"
        return "running" if any(job.running() or job.done() for job in self.jobs) else "pending"


class TaskStore:
    """Задачи по идентификатору; завершённые живут _TTL_S. Все методы вызываются из цикла событий."""

    def __init__(self, describe_error: Callable[[Exception], dict[str, Any]]) -> None:
        self._describe_error = describe_error
        self._tasks: dict[str, Task] = {}
        # WHY: цикл событий держит только слабые ссылки на свои задачи.
        self._running: set[asyncio.Task[None]] = set()

    def start(self, jobs: tuple[Future[Any], ...], outcome: Coroutine[Any, Any, Result]) -> str:
        """Запускает outcome — ожидание jobs и подготовку ответа; возвращает идентификатор задачи."""
        self._drop_expired()
        task_id = str(uuid.uuid4())
        task = self._tasks[task_id] = Task(jobs)
        running = asyncio.create_task(self._run(task_id, task, outcome))
        self._running.add(running)
        running.add_done_callback(self._running.discard)
        return task_id

    def get(self, task_id: str) -> Task | None:
        self._drop_expired()
        return self._tasks.get(task_id)

    async def drain(self) -> None:
        """Даёт задачам с готовым распознаванием записать историю перед остановкой."""
        if self._running:
            await asyncio.wait(self._running, timeout=_DRAIN_S)

    async def _run(self, task_id: str, task: Task, outcome: Coroutine[Any, Any, Result]) -> None:
        try:
            task.result = await outcome
        except Exception as e:
            task.error = self._describe_error(e)
            logger.error("Задача %s завершилась с ошибкой: %s", task_id, e)
        task.finished_at = time.monotonic()

    def _drop_expired(self) -> None:
        limit = time.monotonic() - _TTL_S
        self._tasks = {
            key: task for key, task in self._tasks.items() if task.finished_at is None or task.finished_at > limit
        }
