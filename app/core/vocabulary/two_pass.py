"""Слияние двух проходов: текст beam search с возвратом потерянных им фраз."""

import re
from difflib import SequenceMatcher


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
