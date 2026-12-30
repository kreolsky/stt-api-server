"""Обе модели — GigaAM и pyannote — в одном рабочем потоке."""

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import gigaam
import gigaam.vad_utils
import torch
from diarizer import Diarizer
from turns import Recognition, Turn, Word

logger = logging.getLogger("speakers.engine")

_VARIANT = "v4_rnnt"
_HEAD = "e2e"
_DEVICE = "cuda"
# Как в проде: порог longform и пауза, до которой фрагменты речи склеиваются в один кусок.
_LONGFORM_THRESHOLD_S = 25.0
_MERGE_GAP_S = 1.5


class Engine:
    """Распознаёт записи по одной. Модели доступны после load().result()."""

    def __init__(self, diarizer_weights: Path) -> None:
        self._weights = diarizer_weights
        # INVARIANT: загрузка и весь инференс идут в одном потоке.
        # Why: переключение cuDNN общее на процесс, параллельный GigaAM попал бы под включённый;
        # к тому же cuDNN утекает память в каждом новом потоке.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")

    def load(self) -> Future[None]:
        """Ставит загрузку моделей в рабочий поток."""
        return self._worker.submit(self._load)

    def transcribe(self, wav: Path, duration: float, speakers: dict[str, int]) -> Recognition:
        """Ждёт очереди и распознаёт запись; ошибки моделей пробрасываются."""
        return self._worker.submit(self._transcribe, wav, duration, speakers).result()

    def _load(self) -> None:
        torch.backends.cudnn.enabled = False
        self._model = gigaam.load_model(_VARIANT, device=_DEVICE)
        # WHY: VAD загружается при первом обращении; без этого за него платил бы первый длинный запрос.
        gigaam.vad_utils.get_vad_model(torch.device(_DEVICE))
        self._diarizer = Diarizer(self._weights)

    def _transcribe(self, wav: Path, duration: float, speakers: dict[str, int]) -> Recognition:
        started = time.monotonic()
        words = self._recognize(wav, duration)
        recognized = time.monotonic()
        # Без слов ответ пуст при любой разметке.
        turns: list[Turn] = self._diarizer.diarize(wav, speakers) if words else []
        finished = time.monotonic()
        logger.info(
            "аудио %.1f с | gigaam %.1f с | pyannote %.1f с | говорящих %d | RSS %d МБ",
            duration,
            recognized - started,
            finished - recognized,
            len({turn.speaker for turn in turns}),
            _rss_mb(),
        )
        return Recognition(words, turns)

    def _recognize(self, wav: Path, duration: float) -> list[Word]:
        if duration > _LONGFORM_THRESHOLD_S:
            result = self._model.transcribe_longform(str(wav), word_timestamps=True, merge_gap=_MERGE_GAP_S)
        else:
            result = self._model.transcribe(str(wav), word_timestamps=True)
        return [Word(word.text, word.start, word.end) for word in result[_HEAD].words or []]


def _rss_mb() -> int:
    """Память процесса на хосте: по ней видно, растёт ли она от переключений cuDNN."""
    status = Path("/proc/self/status").read_text()
    line = next(line for line in status.splitlines() if line.startswith("VmRSS:"))
    return int(line.split()[1]) // 1024
