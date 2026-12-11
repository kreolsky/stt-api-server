"""Тесты текстовой части: замены, нормализация, подсчёт, дерево фраз, словарь. Запуск: pytest research/…"""

from pathlib import Path

import pytest
import yaml
from normalize import normalize
from phrase_tree import PhraseTree
from replace import Replacer
from score import evaluate, load_terms
from two_pass import restore

VOCAB = Path(__file__).parent / "vocab"
RULES = yaml.safe_load((VOCAB / "uzi_replace.yaml").read_text(encoding="utf-8"))
DO_NOT_REPLACE = ["биометрия плода", "Меха нет", "кисти рук", "плод принадлежит", "круглой формы"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Мэха 5 мм", "М-эхо 5 мм"),
        ("3 меомотозных узлов", "3 миоматозных узлов"),
        ("Меомотозный узел", "Миоматозный узел"),
        ("исключить полипэндометрия.", "исключить полип эндометрия."),
        ("приёма фемостана", "приёма Фемостона"),
        ("множественных гиперхогенных включений", "множественных гиперэхогенных включений"),
        ("форма алоидная, ", "форма овоидная, "),
    ],
)
def test_replace(text, expected):
    assert Replacer(RULES, "e2e")(text) == expected


def test_replace_raw_spelling():
    assert Replacer(RULES, "raw")("мэха три на фоне фемостана") == "м эхо три на фоне фемостона"


@pytest.mark.parametrize("text", [*DO_NOT_REPLACE, "мэхами", "смэха", "суперфалликул", "овоидная миоматозный"])
def test_replace_leaves_alone(text):
    assert Replacer(RULES, "e2e")(text) == text


def test_replace_results_are_stable():
    replacer = Replacer(RULES, "e2e")
    for right in RULES.values():
        word = right.replace("*", "ый")
        assert replacer(word) == word


@pytest.mark.parametrize(
    "e2e, raw",
    [
        ("размеры 61, 57. 63.", "размеры шестьдесят один пятьдесят семь шестьдесят три"),
        ("28-16. 18", "двадцать восемь шестнадцать восемнадцать"),
        ("25 07-го", "двадцать пятого ноль седьмого"),
        ("9 февраля 2026 года", "девятое февраля две тысячи двадцать шестого года"),
        ("3,8 мм", "три целых восемь десятых миллиметра"),
        ("6,5 мм", "шесть с половиной миллиметров"),
        ("Объём — 4 и 6", "объем четыре и шесть"),
        ("паравариальные кисты", "параовариальные кисты"),
        ("М-эхо 5 мм", "м эхо пять миллиметров"),
        ("125", "сто двадцать пять"),
    ],
)
def test_normalize_heads_agree(e2e, raw):
    assert normalize(e2e) == normalize(raw)


def test_normalize_refuses_unknown_tag():
    with pytest.raises(ValueError):
        normalize("киста [неразборчиво]")


@pytest.fixture(scope="module")
def terms():
    return load_terms(VOCAB / "uzi.yaml")


def run(ref, hyp, terms):
    return evaluate(normalize(ref), normalize(hyp), terms)


def test_score_exact(terms):
    s = run("М-эхо 5 мм, полип эндометрия", "мэхо пять миллиметров полип эндометрия", terms)
    assert (s.terms, s.correct, s.errors, s.false_terms.total()) == (2, 2, 0, 0)


def test_score_missed(terms):
    s = run("строение миометрия изменено", "строение биометрия изменено", terms)
    assert (s.terms, s.correct, s.other_form) == (1, 0, 0)
    assert s.missed == {"миометрия → биометрия": 1}


def test_score_other_form_is_neither_correct_nor_false(terms):
    s = run("строение миометрия", "строение миометрии", terms)
    assert (s.correct, s.other_form, s.false_terms.total()) == (0, 1, 0)


def test_score_false_insertion(terms):
    s = run("рядом есть что-то", "рядом есть асцит", terms)
    assert s.false_terms == {"асцит": 1}


def test_score_unknown_place_is_free(terms):
    s = run("матка [?] по линии", "матка в антефлексии по линии", terms)
    assert (s.errors, s.false_terms.total(), s.words) == (0, 0, 3)


# --- дерево фраз: токены 0.. ниже, вес 1 за токен
PIECES = ["▁по", "лип", "ы", "▁эн", "до", ",", "▁на", "М", "-"]
POLYP, POLYP_ENDO = [0, 1], [0, 1, 3, 4]


def walk(tree, tokens):
    node, total = 0, 0.0
    for token in tokens:
        total += tree.bonus(node)[token]
        node = tree.step(node, token)
    return total + tree.final(node)


@pytest.mark.parametrize(
    "phrases, tokens, bonus",
    [
        ([POLYP], [0, 1], 2),  # слово закончилось вместе с куском
        ([POLYP], [0, 1, 6], 2),
        ([POLYP], [0, 1, 5], 2),  # знак препинания тоже конец слова
        ([POLYP], [0, 1, 2], 0),  # «полипы»: слово продолжилось
        ([POLYP], [0, 6], 0),  # свернула посреди слова
        ([POLYP], [0, 0, 1], 2),  # неудачное начало не мешает второму
        ([POLYP], [0, 1, 0, 1], 4),
        ([POLYP_ENDO], [0, 1, 3, 4], 4),
        ([POLYP_ENDO], [0, 1, 6], 0),  # без короткой фразы «полип» сам не засчитан
        ([POLYP, POLYP_ENDO], [0, 1, 3, 4], 4),  # не 2 + 4
        ([POLYP, POLYP_ENDO], [0, 1, 3, 6], 2),  # закреплённое остаётся
        ([POLYP_ENDO, [3, 4]], [0, 1, 3, 4, 6], 4),
    ],
)
def test_tree_bonus(phrases, tokens, bonus):
    assert walk(PhraseTree(phrases, PIECES, 1.0), tokens) == pytest.approx(bonus)


def test_tree_zero_weight():
    tree = PhraseTree([POLYP, POLYP_ENDO], PIECES, 0.0)
    assert all(not tree.bonus(node).any() and tree.final(node) == 0 for node in range(5))


def test_two_pass_restores_only_long_gaps():
    base = "Один два, три четыре пять шесть. Меомотозный узел мэха"
    assert restore(base, "один шесть. Миоматозный узел", 4)[0] == "один два, три четыре пять шесть. Миоматозный узел"
    assert restore(base, "один шесть. Миоматозный узел", 5)[0] == "один шесть. Миоматозный узел"
