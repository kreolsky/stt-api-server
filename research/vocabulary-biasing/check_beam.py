"""Проверка beam search на игрушечной RNNT против полного перебора (нужен torch, идёт на orange).

Ширина 1 = greedy ничего не говорит о ширине 4 и 8; перебор — говорит.
"""

import math
from itertools import product
from types import SimpleNamespace

import torch
from beam import BeamDecoding
from phrase_tree import PhraseTree

VOCAB, FRAMES, MAX_SYMBOLS = 2, 3, 2


class RNNTGreedyDecoding:  # имя проверяет BeamDecoding
    tokenizer = SimpleNamespace(decode=str)
    blank_id = VOCAB
    max_symbols = MAX_SYMBOLS


def toy_head(seed: int):
    torch.manual_seed(seed)
    from gigaam.decoder import RNNTHead

    # резкие веса: иначе все цепочки почти равновероятны
    head = RNNTHead(
        dict(pred_hidden=8, pred_rnn_layers=1, num_classes=VOCAB + 1),
        dict(enc_hidden=8, pred_hidden=8, joint_hidden=8, num_classes=VOCAB + 1),
    ).eval()
    for p in head.parameters():
        p.data.mul_(3)
    return head


@torch.inference_mode()
def brute(head, x) -> dict[tuple, float]:
    """Точный log P(цепочка): сумма по всем выравниваниям, до MAX_SYMBOLS токенов на кадр."""
    cache, totals = {}, {}

    def logp(t, tokens):
        if (t, tokens) not in cache:
            g, state = head.decoder.predict(None, None, batch_size=1)
            for tok in tokens:
                g, state = head.decoder.predict(torch.tensor([[tok]]), state, batch_size=1)
            cache[t, tokens] = head.joint.joint(x[:, t : t + 1], g)[0, 0, 0].double()
        return cache[t, tokens]

    per_frame = [c for n in range(MAX_SYMBOLS + 1) for c in product(range(VOCAB), repeat=n)]
    for path in product(per_frame, repeat=FRAMES):
        tokens, score = (), 0.0
        for t, chunk in enumerate(path):
            for tok in chunk:
                score += logp(t, tokens)[tok].item()
                tokens += (tok,)
            if len(chunk) < MAX_SYMBOLS:  # после предела кадр кончается без blank
                score += logp(t, tokens)[VOCAB].item()
        totals[tokens] = float(torch.logaddexp(torch.tensor(totals.get(tokens, -math.inf)), torch.tensor(score)))
    return totals


def main() -> None:
    pieces = ["▁а", "б"]
    phrase = [0, 1]
    differs = 0
    for seed in range(30):
        head = toy_head(seed)
        x = torch.randn(1, FRAMES, 8) * 3
        totals = brute(head, x)
        for tree in (None, PhraseTree([phrase], pieces, 2.0)):

            def total(tokens):
                bonus, node = 0.0, 0
                for tok in tokens if tree else ():
                    bonus += tree.bonus(node)[tok]
                    node = tree.step(node, tok)
                return totals[tokens] + bonus + (tree.final(node) if tree else 0)

            exact = max(totals, key=total)
            [(_, found, frames)] = BeamDecoding(RNNTGreedyDecoding(), 400, tree).decode(
                head, x.transpose(1, 2), torch.tensor([FRAMES])
            )
            assert tuple(found) == exact, (seed, tree is not None, found, exact)
            assert len(frames) == len(found) and frames == sorted(frames)
            if tree:
                differs += exact != max(totals, key=totals.get)
    assert differs, "словарь ни разу не изменил ответ — проверка бессильна"
    print(f"ok: 30 сетей, полный перебор совпал; словарь изменил ответ в {differs}")


if __name__ == "__main__":
    main()
