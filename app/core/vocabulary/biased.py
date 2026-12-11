"""Транскрайбер со словарём: обычный проход + beam search, слитые в один текст."""

import copy
import logging
from importlib.metadata import distribution
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

from ..base import Transcriber
from .beam import BeamDecoding
from .phrase_tree import PhraseTree, encode_forms
from .two_pass import restore

logger = logging.getLogger("app.vocabulary")

GIGAAM_VERSION = "1.0.0"
GIGAAM_COMMIT = "e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"


def _check_gigaam_build() -> None:
    """Падает при другой сборке gigaam: beam search лезет во внутренности библиотеки."""
    dist = distribution("gigaam")
    build = dist.read_text("direct_url.json") or ""
    if dist.version != GIGAAM_VERSION or GIGAAM_COMMIT not in build:
        raise RuntimeError(f"gigaam {dist.version} {build}: словарь рассчитан на {GIGAAM_VERSION}@{GIGAAM_COMMIT}")


def _build_tree(processor, head: str, path: str, weight: float) -> PhraseTree:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    forms = [form for group in ("terms", "traps") for item in data[group] for form in item["forms"]]
    phrases, failed = encode_forms(forms, processor, head)
    if failed or not phrases:
        raise ValueError(f"Словарь {path}: фраз {len(phrases)}, не прошли токенизатор: {failed}")
    logger.info("Словарь %s (голова %s): фраз %d", path, head, len(phrases))
    return PhraseTree(phrases, [processor.IdToPiece(i) for i in range(len(processor))], weight)


class VocabularyTranscriber:
    """Обёртка над транскрайбером gigaam: два прохода на запрос, результат — только текст.

    Веса, GPU и inference-lock общие с базовой моделью. Любая ошибка в словаре,
    конфиге или версии gigaam — исключение при создании.
    """

    def __init__(self, base: Transcriber, head: str, vocabulary: Dict[str, Any]):
        _check_gigaam_build()
        self._regular = copy.copy(base)
        self._regular.head = head
        self._gap = vocabulary["restore_gap"]

        greedy = base.model.decodings[head]
        tree = _build_tree(greedy.tokenizer.model, head, vocabulary["path"], vocabulary["weight"])

        # INVARIANT: у beam-прохода своя копия модели и свой словарь decodings.
        # Why: копия транскрайбера поверхностная — подмена общего decodings включила бы словарь всем моделям.
        self._beam = copy.copy(self._regular)
        self._beam.model = copy.copy(base.model)
        self._beam.model.decodings = {
            **base.model.decodings,
            head: BeamDecoding(greedy, vocabulary["width"], tree),
        }

    @property
    def is_ready(self) -> bool:
        return self._regular.is_ready and self._beam.is_ready

    @staticmethod
    def _reject_timestamps(return_timestamps: bool | None) -> None:
        # WHY: слияние идёт по всему тексту, сегментов у результата нет; отдать неслитый текст — молча соврать.
        if return_timestamps:
            raise ValueError("Модель со словарём не поддерживает return_timestamps")

    def _merge(self, regular: str, beam: str) -> str:
        text, restored = restore(regular, beam, self._gap)
        logger.info("Два прохода слиты: возвращено фраз — %d", len(restored))
        return text

    def transcribe(self, audio_path: str, return_timestamps: bool = None, **kwargs) -> str:
        self._reject_timestamps(return_timestamps)
        regular = self._regular.transcribe(audio_path, return_timestamps=False, **kwargs)
        return self._merge(regular, self._beam.transcribe(audio_path, return_timestamps=False, **kwargs))

    def process_file(self, input_path: str, return_timestamps: bool = None, **kwargs) -> Tuple[str, float]:
        self._reject_timestamps(return_timestamps)
        regular, duration = self._regular.process_file(input_path, return_timestamps=False, **kwargs)
        beam, _ = self._beam.process_file(input_path, return_timestamps=False, **kwargs)
        return self._merge(regular, beam), duration
