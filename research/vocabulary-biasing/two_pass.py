"""Два прохода: two_pass.py <обычный> <beam> <результат> <N>.

Текст — из beam; место, где он короче обычного на N слов и больше, берётся из обычного.
"""

import re
import sys
from difflib import SequenceMatcher
from pathlib import Path


def restore(base: str, beam: str, gap: int) -> tuple[str, list[str]]:
    """Текст с возвращёнными фразами и список этих фраз."""
    a, b = base.split(), beam.split()
    key = [[re.sub(r"\W", "", w).lower().replace("ё", "е") for w in words] for words in (a, b)]
    out, restored = [], []
    for _, i, j, k, m in SequenceMatcher(None, *key, autojunk=False).get_opcodes():
        if (j - i) - (m - k) >= gap:
            out += a[i:j]
            restored.append(f"{' '.join(b[k:m])} → {' '.join(a[i:j])}")
        else:
            out += b[k:m]
    return " ".join(out), restored


if __name__ == "__main__":
    base, beam, dst, gap = sys.argv[1:]
    Path(dst).mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(base).glob("*.txt")):
        text, restored = restore(
            path.read_text(encoding="utf-8"), (Path(beam) / path.name).read_text(encoding="utf-8"), int(gap)
        )
        (Path(dst) / path.name).write_text(text, encoding="utf-8")
        for item in restored:
            print(f"{path.stem}: {item}")
