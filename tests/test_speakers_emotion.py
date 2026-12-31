"""Оценка реплик: нарезка, среднее, чтение PCM. Модель — заглушка, работают без torch."""

from dataclasses import replace

import numpy as np
import pytest

from app.audio import SAMPLE_RATE, PcmFile
from app.speakers.emotion import rate_utterances, split_turn
from app.transcript import Utterance

HOUR_MS = 3_600_000


@pytest.fixture
def ramp(tmp_path):
    """Запись 12 с, где каждый сэмпл равен своему номеру."""
    path = tmp_path / "audio.pcm"
    np.arange(12 * SAMPLE_RATE, dtype=np.float32).tofile(path)
    return PcmFile(path, 12.0)


@pytest.mark.parametrize(
    ("start", "end", "parts"),
    [
        (5.0, 5.9, []),
        (5.0, 5.999, []),
        (5.0, 6.0, [(5000, 6000)]),
        (1.3, 2.3, [(1300, 2300)]),
        (5.0, 15.0, [(5000, 15000)]),
        (5.0, 15.1, [(5000, 10050), (10050, 15100)]),
        (0.0, 20.0, [(0, 10000), (10000, 20000)]),
    ],
)
def test_split(start, end, parts):
    assert split_turn(start, end, HOUR_MS) == parts


def test_parts_cover_the_turn_and_fit_the_limit():
    for length in range(1000, 60_000, 37):
        parts = split_turn(7.0, 7.0 + length / 1000, HOUR_MS)
        sizes = [b - a for a, b in parts]
        assert (parts[0][0], parts[-1][1]) == (7000, 7000 + length)
        assert all(left[1] == right[0] for left, right in zip(parts, parts[1:]))
        assert max(sizes) <= 10_000 and max(sizes) - min(sizes) <= 1


def test_turn_past_the_end_of_the_file():
    assert split_turn(10.0, 12.5, 12_000) == [(10_000, 12_000)]
    # Реплика длиннее секунды, но звука в файле почти или совсем нет.
    assert split_turn(11.95, 13.0, 12_000) == []
    assert split_turn(13.0, 15.0, 12_000) == []


def test_model_gets_the_samples_of_the_turn(ramp):
    seen = []

    def probabilities(parts):
        seen.extend((part[0], part[-1], part.dtype, part.flags.writeable) for part in parts)
        return [{"angry": 1.0}] * len(parts)

    rate_utterances(ramp, [Utterance(0, 2.0, 3.5, "а"), Utterance(1, 11.0, 12.4, "б")], probabilities)
    # По длине: вторая реплика короче, её конец обрезан концом файла.
    assert seen == [(176_000, 191_999, np.float32, True), (32_000, 55_999, np.float32, True)]


def test_batches_are_sorted_and_answers_return_to_their_turns(ramp):
    """Ответ заглушки — номер первого сэмпла, по нему видно, чей он."""
    lengths = [3.0, 1.0, 0.5, 2.5, 11.0, 1.2, 4.0, 1.1, 2.0, 1.5]
    turns = [Utterance(i, i / 10, i / 10 + length, "а") for i, length in enumerate(lengths)]
    batches = []

    def probabilities(parts):
        batches.append([len(part) for part in parts])
        return [{"first": float(part[0])} for part in parts]

    rated = rate_utterances(ramp, turns, probabilities)
    assert [len(batch) for batch in batches] == [8, 2]
    assert sum(batches, []) == sorted(sum(batches, []))
    # Реплика 4 (с 0,4 с, 11 с) — две части по 5,5 с; реплика 2 короче секунды.
    expected = [i * 1600.0 for i in range(len(lengths))]
    expected[4] = (6_400 + 94_400) / 2
    assert [u.emotion and u.emotion["first"] for u in rated] == [None if i == 2 else e for i, e in enumerate(expected)]
    assert [replace(u, emotion=None) for u in rated] == turns


def test_mean_of_parts_is_rounded(ramp):
    answers = [{"angry": 0.9, "sad": 0.1}, {"angry": 0.2, "sad": 0.8001}]
    [rated] = rate_utterances(ramp, [Utterance(1, 0.0, 11.0, "а")], lambda _: answers)
    assert rated == Utterance(1, 0.0, 11.0, "а", {"angry": 0.55, "sad": 0.45})


def test_short_turn_stays_without_emotion(ramp):
    turns = [Utterance(0, 0.0, 0.9, "угу"), Utterance(1, 1.0, 2.0, "да")]
    rated = rate_utterances(ramp, turns, lambda parts: [{"angry": 0.5}] * len(parts))
    assert [u.emotion for u in rated] == [None, {"angry": 0.5}]
    assert rated[0] == turns[0]


def test_no_utterances(ramp):
    assert rate_utterances(ramp, [], lambda _: pytest.fail("модель не нужна")) == []
