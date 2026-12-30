"""Сравнение ответа с эталоном: `compare.py ответ эталон`. Ответ — text или diarized_json, эталон — text."""

import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

_LINE = re.compile(r"^\[[\d:]+–[\d:]+\] Говорящий (\d+): (.*)$", re.MULTILINE)


def read_words(path: Path) -> list[tuple[str, str]]:
    """Пары (слово, говорящий) из файла любого из двух форматов."""
    content = path.read_text(encoding="utf-8")
    if content.lstrip().startswith("{"):
        turns = [(segment["speaker"], segment["text"]) for segment in json.loads(content)["segments"]]
    else:
        turns = _LINE.findall(content)
    return [(word, speaker) for speaker, text in turns for word in text.split()]


def compare(answer: list[tuple[str, str]], reference: list[tuple[str, str]]) -> tuple[float, float]:
    """Сходство текста и доля совпавших слов с тем же говорящим при лучшем соответствии меток."""
    matcher = SequenceMatcher(None, [word for word, _ in answer], [word for word, _ in reference], autojunk=False)
    pairs = [
        (answer[block.a + i][1], reference[block.b + i][1])
        for block in matcher.get_matching_blocks()
        for i in range(block.size)
    ]
    if not pairs:
        return matcher.ratio(), 0.0
    ours = {label: i for i, label in enumerate(dict.fromkeys(label for label, _ in pairs))}
    theirs = {label: i for i, label in enumerate(dict.fromkeys(label for _, label in pairs))}
    table = np.zeros((len(ours), len(theirs)), dtype=int)
    for a, b in pairs:
        table[ours[a], theirs[b]] += 1
    return matcher.ratio(), table[linear_sum_assignment(table, maximize=True)].sum() / len(pairs)


if __name__ == "__main__":
    answer, reference = (read_words(Path(arg)) for arg in sys.argv[1:3])
    text, speaker = compare(answer, reference)
    counts = " / ".join(str(len({label for _, label in words})) for words in (answer, reference))
    print(f"text {text:.3f} | speaker {speaker:.3f} | speakers {counts}")
