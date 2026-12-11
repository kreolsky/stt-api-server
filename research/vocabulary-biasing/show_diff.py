"""Отличия двух папок с текстами, с контекстом: show_diff.py <было> <стало> [--words]

--words сравнивает нормализованные слова (без регистра, пунктуации и записи чисел).
"""

import sys
from difflib import SequenceMatcher
from pathlib import Path

from normalize import normalize

CONTEXT = 4


def main(before: str, after: str, *flags: str) -> None:
    split = normalize if "--words" in flags else str.split
    total = 0
    for path in sorted(Path(before).glob("*.txt")):
        a = split(path.read_text(encoding="utf-8"))
        b = split((Path(after) / path.name).read_text(encoding="utf-8"))
        for tag, i, j, k, m in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            total += 1
            left, right = " ".join(a[max(0, i - CONTEXT) : i]), " ".join(a[j : j + CONTEXT])
            print(f"{path.stem}: … {left} [{' '.join(a[i:j])} → {' '.join(b[k:m])}] {right} …")
    print(f"отличий: {total}")


if __name__ == "__main__":
    main(*sys.argv[1:])
