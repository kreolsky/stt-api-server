"""Сборка реплик: слово → говорящий → реплика. Работает без torch."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import groupby
from string import ascii_uppercase

from ..transcript import Utterance, Word, join_words


@dataclass(frozen=True)
class Turn:
    """Отрезок речи одного говорящего; метка — та, что дал диаризатор."""

    start: float
    end: float
    speaker: str


def build_utterances(words: list[Word], turns: list[Turn]) -> list[Utterance]:
    """
    Объединяет соседние слова одного говорящего. Отрезки идут по времени и не пересекаются.

    Если отрезков нет, говорящий один.
    """
    labels = _assign(words, turns) if turns else [""] * len(words)
    numbers = {label: number for number, label in enumerate(dict.fromkeys(labels))}

    utterances = []
    for label, pairs in groupby(zip(labels, words), key=lambda pair: pair[0]):
        group = [word for _, word in pairs]
        utterances.append(Utterance(numbers[label], group[0].start, group[-1].end, join_words(group), words=group))
    return utterances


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
