"""Подсчёт по эталону: score.py <папка эталонов> <вариант=папка> [<вариант=папка> ...].

В папках — <код>.txt. Термин верен, если все его слова совпали с эталоном;
«форма» — тот же термин в другом падеже (отдельно, как верный не считается).
Ложная вставка — термин там, где в эталоне его нет ни в какой форме.
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from normalize import UNKNOWN, normalize

ROLES = {
    "подбор": ["402256", "392722"],
    "проверка": ["402693", "402280", "396079"],
    "контроль": ["402423", "395601"],
}


@dataclass
class Score:
    words: int = 0
    errors: int = 0
    terms: int = 0
    correct: int = 0
    other_form: int = 0
    false_terms: Counter = field(default_factory=Counter)
    missed: Counter = field(default_factory=Counter)

    def add(self, other: "Score") -> None:
        for name in ("words", "errors", "terms", "correct", "other_form", "false_terms", "missed"):
            setattr(self, name, getattr(self, name) + getattr(other, name))


def align(ref: list[str], hyp: list[str]) -> list[tuple[int | None, int | None]]:
    """Пары (индекс эталона, индекс гипотезы). [?] поглощает любые слова бесплатно."""
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        free = ref[i - 1] == UNKNOWN
        row, above = cost[i], cost[i - 1]
        row[0] = above[0] + (not free)
        for j in range(1, m + 1):
            if free:
                row[j] = min(above[j], row[j - 1], above[j - 1])
            else:
                row[j] = min(above[j - 1] + (ref[i - 1] != hyp[j - 1]), above[j] + 1, row[j - 1] + 1)
    pairs, i, j = [], n, m
    while i or j:
        free = i > 0 and ref[i - 1] == UNKNOWN
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (0 if free else ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif j and cost[i][j] == cost[i][j - 1] + (0 if free else 1):
            j -= 1
            pairs.append((i - 1 if free else None, j))
        else:
            i -= 1
            pairs.append((i, None))
    return pairs[::-1]


def load_terms(path: str) -> dict[tuple[str, ...], str]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {
        tuple(normalize(f)): item["term"] for group in ("terms", "traps") for item in data[group] for f in item["forms"]
    }


def find_terms(words: list[str], terms: dict[tuple[str, ...], str]) -> list[tuple[range, str]]:
    """Вхождения терминов слева направо, длинные фразы важнее."""
    found, i = [], 0
    longest = max(map(len, terms))
    while i < len(words):
        for size in range(longest, 0, -1):
            if name := terms.get(tuple(words[i : i + size])):
                if i + size <= len(words):
                    found.append((range(i, i + size), name))
                    i += size
                    break
        else:
            i += 1
    return found


def evaluate(ref: list[str], hyp: list[str], terms: dict[tuple[str, ...], str]) -> Score:
    pairs = align(ref, hyp)
    score = Score(words=sum(w != UNKNOWN for w in ref))
    to_hyp: dict[int, int | None] = {}
    to_ref: dict[int, int | None] = {}
    for i, j in pairs:
        if i is not None and ref[i] == UNKNOWN:
            if j is not None:
                to_ref[j] = i
            continue
        score.errors += i is None or j is None or ref[i] != hyp[j]
        if i is not None:
            to_hyp[i] = j
        if j is not None:
            to_ref[j] = i
    ref_terms, hyp_terms = find_terms(ref, terms), find_terms(hyp, terms)
    hyp_name = {j: name for span, name in hyp_terms for j in span}
    matched_hyp: set[int] = set()
    for span, name in ref_terms:
        score.terms += 1
        got = [to_hyp.get(i) for i in span]
        matched_hyp.update(j for j in got if j is not None and hyp_name.get(j) == name)
        if all(j is not None and hyp[j] == ref[i] for i, j in zip(span, got)):
            score.correct += 1
        elif any(j is not None and hyp_name.get(j) == name for j in got):
            score.other_form += 1
        else:
            said = " ".join(hyp[j] for j in got if j is not None) or "—"
            score.missed[f"{' '.join(ref[i] for i in span)} → {said}"] += 1
    for span, name in hyp_terms:
        if any(j in matched_hyp for j in span):
            continue
        if any(to_ref.get(j) is not None and ref[to_ref[j]] == UNKNOWN for j in span):
            continue
        score.false_terms[" ".join(hyp[j] for j in span)] += 1
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("variants", nargs="+", metavar="имя=папка")
    parser.add_argument("--vocab", default=str(Path(__file__).parent / "vocab" / "uzi.yaml"))
    args = parser.parse_args()
    terms = load_terms(args.vocab)
    refs = {p.stem: normalize(p.read_text(encoding="utf-8")) for p in sorted(Path(args.reference).glob("*.txt"))}
    expected = {rec for recs in ROLES.values() for rec in recs}
    if unknown := refs.keys() - expected:
        raise SystemExit(f"нет роли для записей: {sorted(unknown)}")
    if missing := expected - refs.keys():
        print(f"нет эталона: {sorted(missing)}\n")

    for role, recs in ROLES.items():
        recs = [rec for rec in recs if rec in refs]
        if not recs:
            continue
        print(f"## {role}: {', '.join(recs)}\n")
        print("| вариант | термины | другая форма | ложные вставки | WER | время, с |\n|---|---|---|---|---|---|")
        details = []
        for variant in args.variants:
            name, _, folder = variant.partition("=")
            total = Score()
            for rec in recs:
                hyp = normalize((Path(folder) / f"{rec}.txt").read_text(encoding="utf-8"))
                total.add(evaluate(refs[rec], hyp, terms))
            timing = Path(folder) / "time.json"
            seconds = json.loads(timing.read_text())["seconds"] if timing.exists() else None
            spent = f"{sum(seconds[rec] for rec in recs):.1f}" if seconds else "—"
            share = f" ({total.correct / total.terms:.0%})" if total.terms else ""
            print(
                f"| {name} | {total.correct}/{total.terms}{share} | {total.other_form} "
                f"| {total.false_terms.total()} | {total.errors / max(total.words, 1):.1%} | {spent} |"
            )
            details.append((name, total))
        print()
        for name, total in details:
            print(
                f"{name}: ошибки в терминах: {dict(total.missed) or 'нет'}; ложные: {dict(total.false_terms) or 'нет'}"
            )
        print()


if __name__ == "__main__":
    main()
