"""Прогон beam search по записям: run_beam.py /audio /out <вариант> [<вариант> ...].

Вариант — голова:ширина[:сила[:plus]], например e2e:1, raw:4, e2e:4:1.5; plus — без штрафа за уход с фразы. Сила есть —
значит со словарём (--vocab). Тексты ложатся в /out/<вариант>/<код>.txt.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from beam import BeamDecoding
from common import audio_files, load_transcriber
from phrase_tree import PhraseTree, encode_forms


def build_tree(decoding, head: str, vocab: str, weight: float, penalize: bool) -> PhraseTree:
    data = yaml.safe_load(Path(vocab).read_text(encoding="utf-8"))
    forms = [form for group in ("terms", "traps") for item in data[group] for form in item["forms"]]
    processor = decoding.tokenizer.model
    phrases, failed = encode_forms(forms, processor, head)
    print(f"словарь {head}: фраз {len(phrases)}, не прошли токенизатор: {failed or 'нет'}", flush=True)
    return PhraseTree(phrases, [processor.IdToPiece(i) for i in range(len(processor))], weight, penalize)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("out")
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--vocab", default="/code/vocab/uzi.yaml")
    args = parser.parse_args()

    t = load_transcriber()
    greedy = dict(t.model.decodings)
    files = audio_files(args.audio)
    t.process_file(str(next(iter(files.values()))), return_timestamps=False)  # прогрев
    for variant in args.variants:
        head, width, *weight = variant.split(":")
        if weight[1:] not in ([], ["plus"]):
            raise ValueError(f"непонятный вариант: {variant}")
        tree = build_tree(greedy[head], head, args.vocab, float(weight[0]), weight[1:] != ["plus"]) if weight else None
        t.model.decodings = dict(greedy)
        if width != "greedy":
            t.model.decodings[head] = BeamDecoding(greedy[head], int(width), tree)
        t.head = head
        folder = Path(args.out) / variant.replace(":", "_")
        folder.mkdir(parents=True, exist_ok=True)
        seconds = {}
        torch.cuda.reset_peak_memory_stats(t.device)
        for rec, path in files.items():
            start = time.time()
            text, _ = t.process_file(str(path), return_timestamps=False)
            seconds[rec] = round(time.time() - start, 2)
            (folder / f"{rec}.txt").write_text(text, encoding="utf-8")
        peak = torch.cuda.max_memory_allocated(t.device) // 2**20
        (folder / "time.json").write_text(json.dumps({"seconds": seconds, "peak_gpu_mib": peak}))
        print(variant, f"всего {sum(seconds.values()):.1f}s", seconds, f"пик {peak} МиБ", flush=True)


if __name__ == "__main__":
    main()
