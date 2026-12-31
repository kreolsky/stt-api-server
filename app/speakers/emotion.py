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

_BATCH_PARTS = 8

# Фрагменты одной пачки → вероятности каждого, в том же порядке.
Probabilities = Callable[[list[np.ndarray]], list[dict[str, float]]]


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

    def _probabilities(self, parts: list[np.ndarray]) -> list[dict[str, float]]:
        """То же, что get_probs библиотеки, но пачкой и без записи фрагментов в файлы."""
        import torch

        device = self._model._device
        waves = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(part) for part in parts], batch_first=True).to(device)
        lengths = torch.tensor([len(part) for part in parts], device=device)
        with torch.inference_mode():
            encoded, sizes = self._model.forward(waves, lengths)
            # WHY: короткие фрагменты дополнены тишиной до длины самого длинного; среднее берём только
            # по настоящим кадрам, иначе тишина изменила бы оценку.
            mask = torch.arange(encoded.shape[-1], device=device)[None] < sizes[:, None]
            mean = (encoded.float() * mask[:, None]).sum(-1) / sizes[:, None]
            values = self._model.head(mean.to(next(self._model.head.parameters()).dtype))
            rows = torch.softmax(values.float(), -1).tolist()
        return [dict(zip(self._names, row, strict=True)) for row in rows]


def rate_utterances(pcm: PcmFile, utterances: list[Utterance], probabilities: Probabilities) -> list[Utterance]:
    """Одна оценка на реплику: среднее по её частям, округлённое до трёх знаков."""
    if not utterances:
        return []
    # WHY: три часа — около 690 МБ, целиком в память их не читаем.
    samples = np.memmap(pcm.path, dtype=np.float32, mode="r")
    total_ms = round(pcm.duration * 1000)
    turns = [split_turn(utterance.start, utterance.end, total_ms) for utterance in utterances]
    # WHY: в пачке все фрагменты дополняются до самого длинного; рядом по длине — меньше лишнего счёта.
    spans = sorted({span for parts in turns for span in parts}, key=lambda span: (span[1] - span[0], span))
    found: dict[tuple[int, int], dict[str, float]] = {}
    for first in range(0, len(spans), _BATCH_PARTS):
        batch = spans[first : first + _BATCH_PARTS]
        answers = probabilities([np.array(samples[a * _SAMPLES_PER_MS : b * _SAMPLES_PER_MS]) for a, b in batch])
        found.update(zip(batch, answers, strict=True))
    return [
        replace(utterance, emotion=_mean([found[span] for span in parts]) if parts else None)
        for utterance, parts in zip(utterances, turns, strict=True)
    ]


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
