"""Beam search для RNNT-голов gigaam с необязательным усилением по дереву фраз."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from .phrase_tree import PhraseTree


@dataclass(slots=True)
class _Hyp:
    tokens: tuple[int, ...]
    frames: tuple[int, ...]
    score: float  # log-вероятность модели
    boost: float  # бонус словаря
    node: int  # узел дерева фраз
    row: int  # строка с состоянием prediction-сети
    symbols: int = 0  # токенов на текущем кадре

    @property
    def total(self) -> float:
        return self.score + self.boost


class BeamDecoding:
    """Встаёт на место RNNTGreedyDecoding в model.decodings[head].

    Синхронный по кадрам: на каждом кадре гипотезы соревнуются, пока лучшие
    width из них не выдадут blank. INVARIANT: width=1 без словаря — это greedy.
    Why: иначе прирост декодера нельзя отделить от прироста словаря.
    """

    def __init__(self, greedy, width: int, tree: PhraseTree | None = None):
        if type(greedy).__name__ != "RNNTGreedyDecoding":
            raise TypeError(f"ожидался RNNTGreedyDecoding, получен {type(greedy).__name__}")
        self.tokenizer = greedy.tokenizer
        self.blank_id = greedy.blank_id
        self.max_symbols = greedy.max_symbols
        self.width = width
        self.tree = tree

    @torch.inference_mode()
    def decode(self, head, encoded, enc_len, states=None):
        if states is not None:
            raise NotImplementedError("потоковый режим не поддержан")
        projected = head.joint.enc(encoded.transpose(1, 2))  # [B, T, J]
        limits = enc_len.cpu().clamp(max=projected.shape[1]).tolist()
        batch = len(limits)

        g, (h, c) = head.decoder.predict(None, None, batch_size=1)
        bank = head.joint.pred(g[:, 0]), h, c
        beams = [[_Hyp((), (), 0.0, 0.0, 0, 0)] for _ in range(batch)]

        for t in range(max(limits)):
            alive = [b for b in range(batch) if t < limits[b]]
            bank, grown = self._frame(head, projected[:, t], t, alive, beams, bank)
            if grown:
                bank = self._compact(beams, bank)
        return [self._best(beam) for beam in beams]

    def _frame(self, head, frame, t, alive, beams, bank):
        """Один кадр: расширять гипотезы, пока весь луч не выдаст blank."""
        done = {b: [] for b in alive}
        active = [(b, hyp) for b in alive for hyp in beams[b]]
        for _, hyp in active:
            hyp.symbols = 0
        grown = False
        while active:
            logp = self._logp(head, frame, active, bank)
            survivors = self._prune(active, logp, done, t)
            if not survivors:
                break
            bank = self._predict(head, [hyp for _, hyp in survivors], bank)
            grown = True
            # greedy после max_symbols токенов уходит с кадра без blank
            for b, hyp in survivors:
                if hyp.symbols >= self.max_symbols:
                    self._merge(done[b], hyp)
            active = [(b, hyp) for b, hyp in survivors if hyp.symbols < self.max_symbols]
        for b in alive:
            beams[b] = sorted(done[b], key=lambda hyp: -hyp.total)[: self.width]
        return bank, grown

    @staticmethod
    def _logp(head, frame, active, bank) -> np.ndarray:
        index = torch.tensor([[b, hyp.row] for b, hyp in active], device=frame.device).T
        joined = frame[index[0]] + bank[0][index[1]]
        return head.joint.joint_net(joined).log_softmax(-1).double().cpu().numpy()

    def _prune(self, active, logp, done, t):
        """Оставить width лучших среди готовых и расширенных; готовые кладёт в done."""
        gain = logp.copy()
        if self.tree is not None:
            for i, (_, hyp) in enumerate(active):
                gain[i, : self.blank_id] += self.tree.bonus(hyp.node)
        gain[:, self.blank_id] = -np.inf
        k = min(self.width, self.blank_id)
        top = np.argpartition(-gain, k - 1, axis=1)[:, :k]

        # (счёт, строка active, токен); токен раньше blank — как argmax при равенстве
        pools: dict[int, list] = {}
        for i, (b, hyp) in enumerate(active):
            pool = pools.setdefault(b, [])
            pool += [(hyp.total + gain[i, k], i, int(k)) for k in top[i]]
            pool.append((hyp.total + logp[i, self.blank_id], i, self.blank_id))

        survivors = []
        for b, pool in pools.items():
            for i, token in self._select(pool, done[b]):
                hyp = active[i][1]
                if token == self.blank_id:
                    self._merge(done[b], self._finish(hyp, logp[i, token]))
                else:
                    survivors.append((b, self._extend(hyp, token, logp[i, token], t)))
        return survivors

    def _select(self, pool, done):
        ranked = sorted(pool, key=lambda item: -item[0])
        rivals = sorted((hyp.total for hyp in done), reverse=True)
        kept = []
        for score, i, token in ranked:
            better = sum(r >= score for r in rivals) + len(kept)
            if better >= self.width:
                break
            kept.append((i, token))
        return kept

    @staticmethod
    def _finish(hyp: _Hyp, logp: float) -> _Hyp:
        return _Hyp(hyp.tokens, hyp.frames, hyp.score + logp, hyp.boost, hyp.node, hyp.row)

    def _extend(self, hyp: _Hyp, token: int, logp: float, t: int) -> _Hyp:
        boost, node = hyp.boost, 0
        if self.tree is not None:
            boost += self.tree.bonus(hyp.node)[token]
            node = self.tree.step(hyp.node, token)
        return _Hyp(hyp.tokens + (token,), hyp.frames + (t,), hyp.score + logp, boost, node, hyp.row, hyp.symbols + 1)

    @staticmethod
    def _merge(done: list[_Hyp], hyp: _Hyp) -> None:
        """Одна и та же цепочка токенов с разными выравниваниями — одна гипотеза."""
        for i, other in enumerate(done):
            if other.tokens == hyp.tokens:
                best = max(hyp, other, key=lambda h: h.score)
                best.score = float(np.logaddexp(hyp.score, other.score))
                done[i] = best
                return
        done.append(hyp)

    @staticmethod
    def _predict(head, hyps, bank):
        pred, h, c = bank
        device = pred.device
        rows = torch.tensor([hyp.row for hyp in hyps], device=device)
        labels = torch.tensor([[hyp.tokens[-1]] for hyp in hyps], device=device)
        g, (h2, c2) = head.decoder.predict(labels, (h[:, rows], c[:, rows]), batch_size=len(hyps))
        for offset, hyp in enumerate(hyps):
            hyp.row = pred.shape[0] + offset
        return torch.cat([pred, head.joint.pred(g[:, 0])]), torch.cat([h, h2], 1), torch.cat([c, c2], 1)

    @staticmethod
    def _compact(beams, bank):
        rows = sorted({hyp.row for beam in beams for hyp in beam})
        place = {row: i for i, row in enumerate(rows)}
        for hyp in (hyp for beam in beams for hyp in beam):
            hyp.row = place[hyp.row]
        index = torch.tensor(rows, device=bank[0].device)
        return bank[0][index], bank[1][:, index], bank[2][:, index]

    def _best(self, beam):
        def total(hyp: _Hyp) -> float:
            return hyp.total + (self.tree.final(hyp.node) if self.tree else 0.0)

        best = max(beam, key=total)
        if not math.isfinite(best.score):
            raise RuntimeError("beam search выродился: счёт не конечен")
        tokens = list(best.tokens)
        return self.tokenizer.decode(tokens), tokens, list(best.frames)
