"""Словарь замен: текст → текст. CLI: replace.py <vocab> <e2e|raw> <папка .txt> <папка результата>."""

import re
import sys
from pathlib import Path

import yaml


class Replacer:
    """Замены за один проход, чтобы результат одной не попал под другую."""

    def __init__(self, rules: dict[str, str], head: str):
        self._rules = []
        for wrong, right in rules.items():
            if right.endswith("*") and not wrong.endswith("*"):
                raise ValueError(f"«*» только справа: {wrong}: {right}")
            if head == "raw":  # raw не пишет заглавных, «ё» и дефиса
                right = right.lower().replace("ё", "е").replace("-", " ")
            stem = re.escape(wrong.removesuffix("*"))
            tail = r"(\w*)" if wrong.endswith("*") else "()"
            self._rules.append((re.compile(rf"{stem}{tail}", re.IGNORECASE), right))
        union = "|".join(rule.pattern.replace("(", "(?:", 1) for rule, _ in self._rules)
        self._any = re.compile(rf"(?<!\w)(?:{union})(?!\w)", re.IGNORECASE)

    def __call__(self, text: str) -> str:
        return self._any.sub(self._one, text)

    def _one(self, match: re.Match) -> str:
        word = match.group()
        for rule, right in self._rules:
            if found := rule.fullmatch(word):
                out = right.removesuffix("*") + (found.group(1) if right.endswith("*") else "")
                return out[0].upper() + out[1:] if word[0].isupper() else out
        raise AssertionError(word)


if __name__ == "__main__":
    vocab, head, src, dst = sys.argv[1:]
    replacer = Replacer(yaml.safe_load(Path(vocab).read_text(encoding="utf-8")), head)
    Path(dst).mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(src).glob("*.txt")):
        (Path(dst) / path.name).write_text(replacer(path.read_text(encoding="utf-8")), encoding="utf-8")
