"""Приведение текстов эталона и распознавания к сравнимому виду: список слов."""

import re

UNKNOWN = "[?]"  # место эталона, которое не оцениваем

_UNITS = {
    "ноль": 0, "один": 1, "два": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30,
    "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    # формы, которые не выводятся обрезкой окончания
    "одна": 1, "одно": 1, "одного": 1, "одной": 1, "одному": 1, "одним": 1, "две": 2, "двух": 2, "двум": 2, "двумя": 2,
    "трех": 3, "трем": 3, "тремя": 3, "четырех": 4, "четырем": 4, "четырьмя": 4, "восьми": 8, "восемью": 8,
    "нуля": 0, "сорока": 40, "ста": 100, "пятидесяти": 50, "шестидесяти": 60, "семидесяти": 70, "восьмидесяти": 80,
}  # fmt: skip
for _w, _v in list(_UNITS.items()):  # пяти, двадцати, двадцатью …
    if _w.endswith("ть") and 5 <= _v <= 30:
        _UNITS[_w[:-1] + "и"] = _v
        _UNITS[_w + "ю"] = _v
_ORDINAL = {
    "перв": 1, "втор": 2, "четверт": 4, "пят": 5, "шест": 6, "седьм": 7, "восьм": 8, "девят": 9, "десят": 10,
    "одиннадцат": 11, "двенадцат": 12, "тринадцат": 13, "четырнадцат": 14, "пятнадцат": 15, "шестнадцат": 16,
    "семнадцат": 17, "восемнадцат": 18, "девятнадцат": 19, "двадцат": 20, "тридцат": 30, "сороков": 40, "нулев": 0,
}  # fmt: skip
_ENDINGS = ("ый", "ой", "ого", "ому", "ым", "ом", "ая", "ую", "ое", "ые", "ых", "ыми")
for _stem, _v in _ORDINAL.items():
    for _e in _ENDINGS:
        _UNITS[_stem + _e] = _v
_UNITS |= dict.fromkeys(
    ("третий", "третьего", "третьему", "третьим", "третьем", "третья", "третье", "третью", "третьей"), 3
)
_THOUSAND = {"тысяча", "тысячи", "тысяч"}

# Одно слово в разных написаниях: (шаблон целого слова, замена)
_SAME = [
    (re.compile(r"миллиметр\w*"), "мм"),
    (re.compile(r"сантиметр\w*"), "см"),
    (re.compile(r"парао?вариальн(\w*)"), r"параовариальн\1"),
]
_PHRASES = [(re.compile(r"\bм[ -]?[эе]хо\b"), "мэхо"), (re.compile(r"\bпозади маточн"), "позадиматочн")]
# пометка целиком заменяет слово, к которому приклеена
_TOKEN = re.compile(r"\w*\[\?\]|\d+[.,]\d+|\d+|[^\W\d_]+")
_TAG = re.compile(r"\[[^\]]*\]")


def _merge_numbers(words: list[str]) -> list[str]:
    """«двадцать три» → 23, «две тысячи двадцать шестого» → 2026, «три целых восемь десятых» → 3.8."""
    out: list[str] = []
    i = 0
    while i < len(words):
        if words[i] not in _UNITS:
            out.append(words[i])
            i += 1
            continue
        value, i = _UNITS[words[i]], i + 1
        if value == 0 and i < len(words) and 1 <= _UNITS.get(words[i], 0) <= 9:  # «ноль седьмого» = 07
            value, i = _UNITS[words[i]], i + 1
        scale = value  # последнее слагаемое: следующее должно быть меньше его разряда
        while i < len(words):
            if words[i] in _THOUSAND and value < 1000:
                value, scale, i = value * 1000, 1000, i + 1
                continue
            nxt = _UNITS.get(words[i])
            if not nxt or not (20 <= scale < 100 and nxt < 10 or 100 <= scale < 1000 and nxt < 100 or scale == 1000):
                break
            value, scale, i = value + nxt, nxt, i + 1
        fraction = words[i : i + 3]
        if len(fraction) == 3 and fraction[0] in ("целых", "целая") and fraction[2].startswith("десят"):
            if fraction[1] in _UNITS:
                out.append(f"{value}.{_UNITS[fraction[1]]}")
                i += 3
                continue
        if words[i : i + 2] == ["с", "половиной"]:
            out.append(f"{value}.5")
            i += 2
            continue
        out.append(str(value))
    return out


def normalize(text: str) -> list[str]:
    for tag in _TAG.findall(text):
        if tag != UNKNOWN:
            raise ValueError(f"непонятная пометка {tag}: поддержана только {UNKNOWN}")
    text = text.lower().replace("ё", "е")
    for pattern, same in _PHRASES:
        text = pattern.sub(same, text)
    # 07-го → 07: окончание порядкового не слово
    text = re.sub(r"(\d)-?(?:го|му|й|я|е|х|ти|м)\b", r"\1", text)
    words = []
    for word in _TOKEN.findall(text):
        if word.endswith(UNKNOWN):
            word = UNKNOWN
        elif word[0].isdigit():
            whole, _, part = word.replace(",", ".").partition(".")
            word = str(int(whole)) + (f".{part}" if part else "")
        else:
            for pattern, same in _SAME:
                word = pattern.sub(same, word) if pattern.fullmatch(word) else word
        words.append(word)
    return _merge_numbers(words)
