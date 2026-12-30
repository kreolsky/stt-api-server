"""Путь запроса: файл → PCM → очередь движков → Transcript. Общий для синхронных и асинхронных запросов."""

import asyncio
import logging
import shutil
import tempfile
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

from .audio import AudioError, Decoder
from .catalog import Catalog, Model
from .speakers.assembly import build_utterances
from .transcript import Transcript

logger = logging.getLogger("app.pipeline")


class TranscriptionTimeoutError(RuntimeError):
    """Синхронный запрос не дождался результата."""


@dataclass(frozen=True)
class Submission:
    """Запрос, принятый в очередь; jobs — его задания во всех движках."""

    request_id: str
    model: Model
    duration: float
    started_at: float
    jobs: tuple[Future[Any], ...]


class Pipeline:
    """Принимает файлы, ждёт результаты и останавливает движки. Методы вызываются из цикла событий."""

    def __init__(self, catalog: Catalog, decoder: Decoder, timeout_s: float, shutdown_timeout_s: float) -> None:
        self._catalog = catalog
        self._decoder = decoder
        self._timeout_s = timeout_s
        self._shutdown_timeout_s = shutdown_timeout_s
        self._stop_deadline: float | None = None
        self._work_dir = Path(tempfile.mkdtemp(prefix="stt-"))

    async def submit(
        self,
        file: BinaryIO,
        model: Model,
        language: str | None,
        words: bool,
        counts: dict[str, int],
        emotion: bool = False,
    ) -> Submission:
        """
        Декодирует файл и ставит его в очередь модели, а для модели с говорящими — и в очередь диаризации.

        counts — ограничения на число говорящих, см. Worker.diarize; обычной модели не нужны.
        emotion — оценить эмоции реплик; только для модели, у которой есть emotion.

        Raises:
            AudioError, QueueFullError, EngineStoppedError: см. Decoder и Engine.
        """
        request_id = uuid.uuid4().hex[:12]
        started_at = time.monotonic()
        folder = Path(tempfile.mkdtemp(prefix=f"{request_id}-", dir=self._work_dir))
        diarization = model.diarization
        jobs: list[Future[Any]] = []
        try:
            source = folder / "input"
            await asyncio.to_thread(_copy, file, source)
            decode_started_at = time.monotonic()
            pcm = await asyncio.wrap_future(self._decoder.submit(source, folder / "pcm"))
            source.unlink()
            decode_seconds = time.monotonic() - decode_started_at
            if diarization is not None and pcm.duration > diarization.max_audio_hours * 3600:
                raise AudioError(f"Audio is longer than {diarization.max_audio_hours:g} hours")
            jobs.append(model.submit(pcm, language, words or diarization is not None, request_id, decode_seconds))
            if diarization is not None:
                jobs.append(diarization.submit(pcm, counts, model.name, request_id, decode_seconds))
            if emotion:
                jobs.append(model.emotion.submit(pcm, *jobs, model.name, request_id, decode_seconds))
        except BaseException:
            _cancel(jobs)
            raise
        finally:
            # INVARIANT: папку удаляет завершение последнего принятого задания, а не уход клиента, таймаут или отказ.
            # Why: начатое задание не остановить, оно ещё читает PCM.
            _remove_after(jobs, folder)
        return Submission(request_id, model, pcm.duration, started_at, tuple(jobs))

    async def result(self, submission: Submission) -> Transcript:
        """Ждёт все задания запроса; сбой одного или отмена ожидания отменяет остальные."""
        try:
            transcript, *speakers = await asyncio.gather(*map(asyncio.wrap_future, submission.jobs))
        except BaseException:
            _cancel(submission.jobs)
            raise
        if submission.model.diarization is None:
            return transcript
        turns, *rated = speakers
        # Задание эмоций возвращает готовые реплики, см. EmotionRating.
        utterances = rated[0] if rated else build_utterances(transcript.words, turns)
        return replace(transcript, utterances=utterances)

    async def wait(self, submission: Submission) -> Transcript:
        """То же, что result, но не дольше таймаута: по нему ждущие в очереди задания отменяются."""
        # WHY: не wait_for — его TimeoutError не отличить от TimeoutError самой модели.
        try:
            async with asyncio.timeout(self._timeout_s) as limit:
                return await self.result(submission)
        except TimeoutError as e:
            if not limit.expired():
                raise
            logger.error("Запрос %s: нет результата за %s с", submission.request_id, self._timeout_s)
            raise TranscriptionTimeoutError(f"Transcription timed out after {self._timeout_s:g}s") from e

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


def _cancel(jobs: Sequence[Future[Any]]) -> None:
    for job in jobs:
        job.cancel()


def _remove_after(jobs: Sequence[Future[Any]], folder: Path) -> None:
    """Удаляет папку, когда завершено или отменено последнее из заданий; без заданий — сразу."""
    if not jobs:
        _remove(folder)

    def check(_: Future[Any]) -> None:
        if all(job.done() for job in jobs):
            _remove(folder)

    for job in jobs:
        job.add_done_callback(check)


def _remove(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
