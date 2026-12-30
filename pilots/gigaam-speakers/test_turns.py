"""Тесты сборки реплик."""

import random
import unittest

from turns import Recognition, Segment, Turn, Word, _assign, build_segments, render_json, render_text, speaker_letter


def segments(words: list[Word], turns: list[Turn]) -> list[Segment]:
    return build_segments(Recognition(words, turns))


class BuildSegmentsTest(unittest.TestCase):
    def test_joins_neighbours_and_numbers_by_first_appearance(self) -> None:
        words = [Word("а", 0, 1), Word("б", 1, 2), Word("в", 5, 6), Word("г", 8, 9)]
        turns = [Turn(0, 3, "S7"), Turn(4, 7, "S2"), Turn(7, 9, "S7")]
        expected = [Segment(0, 0, 2, "а б"), Segment(1, 5, 6, "в"), Segment(0, 8, 9, "г")]
        self.assertEqual(segments(words, turns), expected)

    def test_unheard_speaker_takes_no_number(self) -> None:
        result = segments([Word("а", 5, 6)], [Turn(0, 1, "X"), Turn(5, 6, "Y")])
        self.assertEqual([s.speaker for s in result], [0])

    def test_largest_overlap_wins_and_first_wins_a_tie(self) -> None:
        turns = [Turn(0, 2, "X"), Turn(2, 10, "Y")]
        self.assertEqual(_assign([Word("а", 1.5, 3), Word("б", 1, 3)], turns), ["Y", "X"])

    def test_word_outside_turns_goes_to_nearest(self) -> None:
        turns = [Turn(1, 2, "X"), Turn(6, 7, "Y")]
        words = [Word("а", 0, 0.5), Word("б", 3, 3.5), Word("в", 5, 5.5), Word("г", 20, 21)]
        self.assertEqual(_assign(words, turns), ["X", "X", "Y", "Y"])

    def test_no_turns_means_one_speaker(self) -> None:
        self.assertEqual(segments([Word("а", 0, 1), Word("б", 9, 10)], []), [Segment(0, 0, 10, "а б")])

    def test_no_words(self) -> None:
        self.assertEqual(segments([], [Turn(0, 1, "X")]), [])

    def test_matches_full_search(self) -> None:
        rng = random.Random(1)
        for _ in range(300):
            points = sorted(rng.sample(range(200), 2 * rng.randint(1, 12)))
            turns = [Turn(a, b, str(i)) for i, (a, b) in enumerate(zip(points[::2], points[1::2]))]
            words = [Word("w", start, start + rng.randint(0, 15)) for start in (rng.randint(0, 200) for _ in range(20))]
            full = [max(turns, key=lambda t: min(word.end, t.end) - max(word.start, t.start)).speaker for word in words]
            self.assertEqual(_assign(words, turns), full)


class RenderTest(unittest.TestCase):
    def test_letters(self) -> None:
        self.assertEqual([speaker_letter(n) for n in (0, 25, 26, 51, 52)], ["A", "Z", "AA", "AZ", "BA"])

    def test_text(self) -> None:
        result = render_text([Segment(0, 1.99, 59.9, "Да."), Segment(1, 3599.9, 3661, "Нет.")])
        self.assertEqual(result, "[00:01–00:59] Говорящий 1: Да.\n\n[59:59–1:01:01] Говорящий 2: Нет.")

    def test_json(self) -> None:
        result = render_json([Segment(0, 0.42, 1.31, "Добрый день."), Segment(1, 1.5, 2, "Да.")], 562.34)
        self.assertEqual(result["text"], "Добрый день. Да.")
        self.assertEqual((result["task"], result["duration"]), ("transcribe", 562.34))
        self.assertEqual(result["usage"], {"type": "duration", "seconds": 562.34})
        first = {"type": "transcript.text.segment", "id": "seg_0", "speaker": "A", "start": 0.42, "end": 1.31}
        self.assertEqual(result["segments"][0], {**first, "text": "Добрый день."})


if __name__ == "__main__":
    unittest.main()
