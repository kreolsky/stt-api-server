"""Результат распознавания, общий для всех бэкендов, и сборка сегментов из слов."""

import re
from dataclasses import dataclass, field

SENTENCE_END = re.compile(r"[.?!…][\"')»]*$")

_MAX_SEGMENT_S = 6.0
_PAUSE_S = 1.0


@dataclass(frozen=True)
class Word:
    """Слово; join=True — примыкает к предыдущему без пробела."""

    text: str
    start: float
    end: float
    join: bool = False


@dataclass(frozen=True)
class Segment:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Utterance:
    """
    Реплика; speaker — номер по порядку появления в тексте, с нуля.

    emotion — вероятности эмоций; None — их не запрашивали или реплика слишком короткая для оценки.
    words — слова реплики, из них собираются субтитры; в сравнении реплик не участвуют.
    """

    speaker: int
    start: float
    end: float
    text: str
    emotion: dict[str, float] | None = None
    words: list[Word] = field(default_factory=list, compare=False, repr=False)


@dataclass(frozen=True)
class Transcript:
    """
    Результат распознавания. Время — в секундах, округлено до целых миллисекунд (см. ms_to_seconds).

    segments — собственные сегменты бэкенда, None — бэкенд их не делает (короткая запись GigaAM, TinyASR).
    words — None, если слова не запрашивали.
    utterances — реплики с говорящими; None — запрос к обычной модели.
    language — код языка, с которым распознавал бэкенд; None — бэкенд его не сообщает.
    """

    text: str
    segments: list[Segment] | None
    words: list[Word] | None
    language: str | None = None
    utterances: list[Utterance] | None = None


def ms_to_seconds(milliseconds: int) -> float:
    """
    Время для Word и Segment. Обратно в миллисекунды — только round(seconds * 1000).

    WHY: старый API отдаёт целые миллисекунды, причём GigaAM их отбрасывает (int), а TinyASR округляет.
    Поэтому до миллисекунд округляет сам бэкенд, а int(0.57 * 1000) дал бы 569.
    """
    return milliseconds / 1000


def join_words(words: list[Word]) -> str:
    """Склеивает слова пробелами; слово с join примыкает к предыдущему."""
    return "".join(word.text if word.join else " " + word.text for word in words).strip()


def group_words(words: list[Word]) -> list[Segment]:
    """Собирает слова в сегменты: граница — конец предложения, пауза или длина больше _MAX_SEGMENT_S."""
    groups: list[list[Word]] = []
    for word in words:
        if groups and not _starts_segment(groups[-1], word):
            groups[-1].append(word)
        else:
            groups.append([word])
    return [Segment(join_words(group), group[0].start, group[-1].end) for group in groups]


def _starts_segment(group: list[Word], word: Word) -> bool:
    # WHY: примыкающее слово (знак препинания, часть числа) нельзя отрывать от предыдущего.
    if word.join:
        return False
    return (
        SENTENCE_END.search(group[-1].text) is not None
        or word.start - group[-1].end >= _PAUSE_S
        or word.end - group[0].start > _MAX_SEGMENT_S
    )
