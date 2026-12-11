"""Точка отсчёта вне сервиса: <audio> <out> — обе головы, два прогона, merge_gap 1.5 и 0.7."""

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch
from common import HEADS, audio_files, gigaam_build, load_transcriber


def main(audio_dir: str, out_dir: str) -> None:
    out = Path(out_dir)
    t = load_transcriber()
    for gap in (1.5, 0.7):
        t._merge_gap_s = gap
        for run in (1, 2):
            for model, head in HEADS.items():
                t.head = head
                for rec, path in audio_files(audio_dir).items():
                    start = time.time()
                    text, duration = t.process_file(str(path), return_timestamps=False)
                    name = f"gap{gap}/{rec}.{model}.run{run}"
                    target = out / f"{name}.txt"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text, encoding="utf-8")
                    print(name, f"{time.time() - start:.2f}s dur={duration:.1f}", len(text), flush=True)
    cache = Path("~/.cache/gigaam").expanduser()
    meta = {
        "gigaam": gigaam_build(),
        "variant": t.variant,
        "device": torch.cuda.get_device_name(t.device),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "peak_gpu_mib": torch.cuda.max_memory_allocated(t.device) // 2**20,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(cache.glob("v4_rnnt*"))},
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
