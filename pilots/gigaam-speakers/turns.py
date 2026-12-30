"""Сборка реплик: слово → говорящий → реплика, и два вида ответа — diarized_json и текст."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from itertools import groupby
from string import ascii_uppercase
from typing import Any


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Turn:
    """Отрезок речи одного говорящего; метка — та, что дал диаризатор."""

    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Recognition:
    """Результат моделей. Отрезки идут по времени и не пересекаются."""

    words: list[Word] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)


@dataclass(frozen=True)
class Segment:
    """Реплика; speaker — номер по порядку появления в тексте, с нуля."""

    speaker: int
    start: float
    end: float
    text: str


def build_segments(recognition: Recognition) -> list[Segment]:
    """Объединяет соседние слова одного говорящего. Если отрезков нет, говорящий один."""
    words = recognition.words
    labels = _assign(words, recognition.turns) if recognition.turns else [""] * len(words)
    numbers = {label: number for number, label in enumerate(dict.fromkeys(labels))}

    segments = []
    for label, pairs in groupby(zip(labels, words), key=lambda pair: pair[0]):
        group = [word for _, word in pairs]
        text = " ".join(word.text for word in group)
        segments.append(Segment(numbers[label], group[0].start, group[-1].end, text))
    return segments


def _assign(words: list[Word], turns: list[Turn]) -> list[str]:
    """
    Метка для каждого слова: наибольшее пересечение, а вне отрезков — ближайший; при равенстве первый.

    WHY: на трёх часах полный перебор — десятки миллионов сравнений. Отрезки не пересекаются, поэтому
    дальше соседа слева и соседа справа от слова лучшего отрезка быть не может.
    """
    starts = [turn.start for turn in turns]
    ends = [turn.end for turn in turns]
    labels = []
    for word in words:
        left = max(bisect_right(ends, word.start) - 1, 0)
        right = bisect_left(starts, word.end) + 1
        best = max(turns[left:right], key=lambda turn: min(word.end, turn.end) - max(word.start, turn.start))
        labels.append(best.speaker)
    return labels


def speaker_letter(number: int) -> str:
    """0 → A, 25 → Z, 26 → AA."""
    letters = ""
    number += 1
    while number:
        number, rest = divmod(number - 1, len(ascii_uppercase))
        letters = ascii_uppercase[rest] + letters
    return letters


def _clock(seconds: float) -> str:
    minutes, second = divmod(int(seconds), 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours}:{minute:02}:{second:02}" if hours else f"{minute:02}:{second:02}"


def render_text(segments: list[Segment]) -> str:
    """Реплики вида «[MM:SS–MM:SS] Говорящий N: …» через пустую строку."""
    return "\n\n".join(f"[{_clock(s.start)}–{_clock(s.end)}] Говорящий {s.speaker + 1}: {s.text}" for s in segments)


def render_json(segments: list[Segment], duration: float) -> dict[str, Any]:
    """Ответ diarized_json: поля TranscriptionDiarized из openai-python."""
    seconds = round(duration, 3)
    return {
        "task": "transcribe",
        "duration": seconds,
        "text": " ".join(s.text for s in segments),
        "segments": [
            {
                "type": "transcript.text.segment",
                "id": f"seg_{index}",
                "speaker": speaker_letter(s.speaker),
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "text": s.text,
            }
            for index, s in enumerate(segments)
        ],
        "usage": {"type": "duration", "seconds": seconds},
    }
