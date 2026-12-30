"""Сборка реплик из слов и отрезков."""

import random

from app.speakers.assembly import Turn, _assign, build_utterances, speaker_letter
from app.transcript import Utterance, Word


def test_joins_neighbours_and_numbers_by_first_appearance():
    words = [Word("а", 0, 1), Word("б", 1, 2), Word("в", 5, 6), Word("г", 8, 9)]
    turns = [Turn(0, 3, "S7"), Turn(4, 7, "S2"), Turn(7, 9, "S7")]
    expected = [Utterance(0, 0, 2, "а б"), Utterance(1, 5, 6, "в"), Utterance(0, 8, 9, "г")]
    assert build_utterances(words, turns) == expected


def test_unheard_speaker_takes_no_number():
    [utterance] = build_utterances([Word("а", 5, 6)], [Turn(0, 1, "X"), Turn(5, 6, "Y")])
    assert utterance.speaker == 0


def test_largest_overlap_wins_and_first_wins_a_tie():
    turns = [Turn(0, 2, "X"), Turn(2, 10, "Y")]
    assert _assign([Word("а", 1.5, 3), Word("б", 1, 3)], turns) == ["Y", "X"]


def test_word_outside_turns_goes_to_nearest():
    turns = [Turn(1, 2, "X"), Turn(6, 7, "Y")]
    words = [Word("а", 0, 0.5), Word("б", 3, 3.5), Word("в", 5, 5.5), Word("г", 20, 21)]
    assert _assign(words, turns) == ["X", "X", "Y", "Y"]


def test_no_turns_means_one_speaker():
    assert build_utterances([Word("а", 0, 1), Word("б", 9, 10)], []) == [Utterance(0, 0, 10, "а б")]


def test_no_words():
    assert build_utterances([], [Turn(0, 1, "X")]) == []


def test_matches_full_search():
    rng = random.Random(1)
    for _ in range(300):
        points = sorted(rng.sample(range(200), 2 * rng.randint(1, 12)))
        turns = [Turn(a, b, str(i)) for i, (a, b) in enumerate(zip(points[::2], points[1::2]))]
        words = [Word("w", start, start + rng.randint(0, 15)) for start in (rng.randint(0, 200) for _ in range(20))]
        full = [max(turns, key=lambda t: min(word.end, t.end) - max(word.start, t.start)).speaker for word in words]
        assert _assign(words, turns) == full


def test_letters():
    assert [speaker_letter(n) for n in (0, 25, 26, 51, 52)] == ["A", "Z", "AA", "AZ", "BA"]
