"""Путь запроса: файл → PCM → очередь движка → Transcript. Общий для синхронных и асинхронных запросов."""

import asyncio
import logging
import shutil
import tempfile
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from .audio import Decoder
from .catalog import Catalog, Model
from .transcript import Transcript

logger = logging.getLogger("app.pipeline")


class TranscriptionTimeoutError(RuntimeError):
    """Синхронный запрос не дождался результата."""


@dataclass(frozen=True)
class Submission:
    """Запрос, принятый в очередь движка."""

    request_id: str
    model: Model
    duration: float
    started_at: float
    future: Future[Transcript]


class Pipeline:
    """Принимает файлы, ждёт результаты и останавливает движки. Методы вызываются из цикла событий."""

    def __init__(self, catalog: Catalog, decoder: Decoder, timeout_s: float, shutdown_timeout_s: float) -> None:
        self._catalog = catalog
        self._decoder = decoder
        self._timeout_s = timeout_s
        self._shutdown_timeout_s = shutdown_timeout_s
        self._stop_deadline: float | None = None
        self._work_dir = Path(tempfile.mkdtemp(prefix="stt-"))

    async def submit(self, file: BinaryIO, model: Model, language: str | None, words: bool) -> Submission:
        """
        Декодирует файл и ставит его в очередь модели.

        Raises:
            AudioError, QueueFullError, EngineStoppedError: см. Decoder и Engine.
        """
        request_id = uuid.uuid4().hex[:12]
        started_at = time.monotonic()
        folder = Path(tempfile.mkdtemp(prefix=f"{request_id}-", dir=self._work_dir))
        try:
            source = folder / "input"
            await asyncio.to_thread(_copy, file, source)
            decode_started_at = time.monotonic()
            pcm = await asyncio.wrap_future(self._decoder.submit(source, folder / "pcm"))
            source.unlink()
            decode_seconds = time.monotonic() - decode_started_at
            future = model.submit(pcm, language, words, request_id, decode_seconds)
        except BaseException:
            _remove(folder)
            raise
        # INVARIANT: файлы принятого запроса удаляет завершение задания, а не уход клиента или таймаут.
        # Why: начатое задание не остановить, оно ещё читает PCM.
        future.add_done_callback(lambda _: _remove(folder))
        return Submission(request_id, model, pcm.duration, started_at, future)

    async def wait(self, submission: Submission) -> Transcript:
        """Ждёт результат не дольше таймаута; ждущее в очереди задание по таймауту отменяется."""
        result = asyncio.wrap_future(submission.future)
        done, _ = await asyncio.wait({result}, timeout=self._timeout_s)
        if not done:
            result.cancel()
            logger.error("Запрос %s: нет результата за %s с", submission.request_id, self._timeout_s)
            raise TranscriptionTimeoutError(f"Transcription timed out after {self._timeout_s:g}s")
        return result.result()

    def stop(self) -> None:
        """Отклоняет ждущие и новые задания; начатые дорабатывают, см. close."""
        if self._stop_deadline is not None:
            return
        self._stop_deadline = time.monotonic() + self._shutdown_timeout_s
        logger.info("Остановка: ждём начатые задания до %s с", self._shutdown_timeout_s)
        for engine in self._catalog.engines.values():
            engine.stop()

    async def close(self) -> None:
        """Дожидается начатых заданий в пределах срока, отсчитанного от stop, и удаляет временные файлы."""
        self.stop()
        for engine in self._catalog.engines.values():
            remaining = max(0.0, self._stop_deadline - time.monotonic())
            if not await asyncio.to_thread(engine.join, remaining):
                logger.warning("Движок '%s' не закончил задание к остановке", engine.name)
        _remove(self._work_dir)


def _copy(file: BinaryIO, target: Path) -> None:
    with target.open("wb") as output:
        shutil.copyfileobj(file, output, 1024 * 1024)


def _remove(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
