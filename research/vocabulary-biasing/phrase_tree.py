"""Дерево фраз (Ахо-Корасик по токенам) для усиления терминов в beam search."""

from collections import deque

import numpy as np

_RAW_REPLACE = str.maketrans({"ё": "е", "-": " "})


def spellings(form: str, head: str) -> list[str]:
    """Написания словоформы, которые голова вообще способна выдать."""
    if head == "raw":  # в токенизаторе raw нет заглавных, «ё» и дефиса
        return [form.lower().translate(_RAW_REPLACE)]
    capitalized = form[0].upper() + form[1:]
    return list(dict.fromkeys([form, capitalized]))


def encode_forms(forms: list[str], processor, head: str) -> tuple[list[list[int]], list[str]]:
    """Фразы в токенах + список написаний, не переживших «кодировать → раскодировать»."""
    phrases, failed = [], []
    for form in forms:
        for text in spellings(form, head):
            ids = processor.encode(text)
            if processor.unk_id() in ids or processor.decode(ids) != text:
                failed.append(text)
            else:
                phrases.append(ids)
    return phrases, failed


class PhraseTree:
    """Бонус гипотезе: weight за каждый токен фразы.

    Пока фраза не дописана, бонус временный. Он закрепляется, когда после
    последнего токена фразы началось новое слово (или кончился кусок), и
    снимается целиком, если гипотеза свернула или слово продолжилось: «полип»
    внутри «полипоз» бонуса не даёт.
    """

    def __init__(self, phrases: list[list[int]], pieces: list[str], weight: float, penalize: bool = True):
        self.weight = weight
        # WHY: при ширине 1 отзыв бонуса штрафует слова, но не blank — модель замолкает
        self._penalize = penalize
        self._word_end = np.array([p.startswith("▁") or not p[0].isalnum() for p in pieces])
        self._next: list[dict[int, int]] = [{}]
        self._fail = [0]
        self._depth = [0]
        self._confirmed = [0]  # сколько токенов пути уже закреплено более короткой фразой
        self._terminal = [False]
        for phrase in sorted(phrases, key=len):
            self._add(phrase)
        self._link()
        self._bonus: dict[int, np.ndarray] = {}

    def _add(self, phrase: list[int]) -> None:
        node = 0
        for token in phrase:
            child = self._next[node].get(token)
            if child is None:
                child = len(self._next)
                self._next[node][token] = child
                self._next.append({})
                self._fail.append(0)
                self._depth.append(self._depth[node] + 1)
                # Фразы добавляются от коротких к длинным: конец короткой уже отмечен.
                closed = self._terminal[node] and self._word_end[token]
                self._confirmed.append(self._depth[node] if closed else self._confirmed[node])
                self._terminal.append(False)
            node = child
        self._terminal[node] = True

    def _link(self) -> None:
        queue = deque(self._next[0].values())
        while queue:
            node = queue.popleft()
            for token, child in self._next[node].items():
                self._fail[child] = self.step(self._fail[node], token)
                queue.append(child)

    def _credit(self, node: int) -> float:
        return self.weight * (self._depth[node] - self._confirmed[node])

    def _earned(self, node: int) -> float:
        """Что закрепится, если слово закончилось в этом узле."""
        while node and not self._terminal[node]:
            node = self._fail[node]
        return self._credit(node)

    def step(self, node: int, token: int) -> int:
        while True:
            child = self._next[node].get(token)
            if child is not None:
                return child
            if node == 0:
                return 0
            node = self._fail[node]

    def _delta(self, node: int, token: int) -> float:
        delta = self._credit(self.step(node, token)) - self._credit(node)
        continues_phrase = token in self._next[node] and not self._terminal[node]
        if self._word_end[token] and not continues_phrase:
            delta += self._earned(node)
        return delta

    def bonus(self, node: int) -> np.ndarray:
        """Прибавка к счёту для каждого следующего токена."""
        if node not in self._bonus:
            back = -self._credit(node)
            row = np.where(self._word_end, back + self._earned(node), back).astype(np.float64)
            state = node
            while True:  # токены, ведущие не в корень
                for token in self._next[state]:
                    row[token] = self._delta(node, token)
                if state == 0:
                    break
                state = self._fail[state]
            self._bonus[node] = row if self._penalize else np.maximum(row, 0.0)
        return self._bonus[node]

    def final(self, node: int) -> float:
        """Поправка в конце куска: недописанная фраза теряет бонус."""
        return self._earned(node) - self._credit(node)
