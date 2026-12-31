"""Эмоции реплик по модели GigaAM emo. torch и gigaam загружает только конструктор EmotionRater."""

import logging
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from ..audio import SAMPLE_RATE, PcmFile
from ..transcript import Utterance

logger = logging.getLogger("app.speakers.emotion")

_MIN_TURN_MS = 1_000
_MAX_PART_MS = 10_000

# Меньше звука модель не принимает: stft падает на нескольких миллисекундах.
_MIN_SOUND_MS = 100

_SAMPLES_PER_MS = SAMPLE_RATE // 1000

Probabilities = Callable[[np.ndarray], dict[str, float]]


class EmotionRater:
    """Оценивает реплики. Вызывать из одного потока."""

    def __init__(self, device_id: int) -> None:
        """
        Raises:
            Exception: Нет GPU с индексом device_id или веса не загрузились.
        """
        import gigaam
        import torch

        from ..backends.device import resolve_device

        # Почему cuDNN выключен — см. INVARIANT в app/backends/gigaam.py.
        torch.backends.cudnn.enabled = False
        device = resolve_device(device_id)
        logger.info("Загрузка модели эмоций (device=%s)", device)
        self._model = gigaam.load_model("emo", device=str(device))
        self._names = [self._model.id2name[i] for i in range(len(self._model.id2name))]
        logger.info("Модель эмоций загружена (device=%s)", device)

    def rate(self, pcm: PcmFile, utterances: list[Utterance]) -> list[Utterance]:
        """Те же реплики с полем emotion; короче _MIN_TURN_MS — без него."""
        return rate_utterances(pcm, utterances, self._probabilities)

    def _probabilities(self, samples: np.ndarray) -> dict[str, float]:
        """То же, что get_probs библиотеки, но без записи фрагмента в файл."""
        import torch

        wave = torch.from_numpy(samples).to(self._model._device)[None]
        length = torch.tensor([wave.shape[-1]], device=wave.device)
        with torch.inference_mode():
            encoded, _ = self._model.forward(wave, length)
            values = torch.softmax(self._model.head(encoded.mean(-1))[0].float(), -1).tolist()
        return dict(zip(self._names, values, strict=True))


def rate_utterances(pcm: PcmFile, utterances: list[Utterance], probabilities: Probabilities) -> list[Utterance]:
    """Одна оценка на реплику: среднее по её частям, округлённое до трёх знаков."""
    if not utterances:
        return []
    # WHY: три часа — около 690 МБ, целиком в память их не читаем.
    samples = np.memmap(pcm.path, dtype=np.float32, mode="r")
    total_ms = round(pcm.duration * 1000)
    rated = []
    for utterance in utterances:
        parts = split_turn(utterance.start, utterance.end, total_ms)
        # WHY: по одному фрагменту — дополнение тишиной в общем пакете изменило бы среднее по времени.
        found = [probabilities(np.array(samples[a * _SAMPLES_PER_MS : b * _SAMPLES_PER_MS])) for a, b in parts]
        rated.append(replace(utterance, emotion=_mean(found) if found else None))
    return rated


def split_turn(start: float, end: float, total_ms: int) -> list[tuple[int, int]]:
    """
    Равные части реплики не длиннее _MAX_PART_MS, в миллисекундах от начала записи.

    Пустой список — реплику не оцениваем. Конец реплики может выйти за конец записи (total_ms): лишнее отрезается.
    """
    # WHY: сравниваем целые миллисекунды, 2.3 - 1.3 в числах с плавающей точкой меньше единицы.
    first, last = round(start * 1000), round(end * 1000)
    # INVARIANT: реплика короче секунды остаётся без оценки. Why: на «угу» и «себе» модель уверенно ошибается.
    if last - first < _MIN_TURN_MS:
        return []
    length = min(last, total_ms) - first
    if length < _MIN_SOUND_MS:
        return []
    count = -(-length // _MAX_PART_MS)
    edges = [first + length * i // count for i in range(count + 1)]
    return list(zip(edges, edges[1:]))


def _mean(found: list[dict[str, float]]) -> dict[str, float]:
    return {name: round(sum(part[name] for part in found) / len(found), 3) for name in found[0]}
