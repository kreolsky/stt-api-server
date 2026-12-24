#!/usr/bin/env python3
"""
Лайт-бенчмарк: один прогон на модель на файл.
Выводит таблицу скорости + полные транскрипции для сравнения качества.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac"}
AUDIO_DIR = "/home/text-generation/bench/whisper"
CT2_MODEL_BASE = "/home/text-generation/models/whisper"
HF_MODELS = {
    "podlodka-turbo": (
        "/home/text-generation/models/whisper/podlodka-turbo",
        "russian",
    ),
}


def get_audio_files():
    return sorted(
        str(p)
        for p in Path(AUDIO_DIR).iterdir()
        if p.suffix.lower() in AUDIO_EXTENSIONS
    )


def get_gpu_memory_mb(device_id=0):
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
         f"--id={device_id}"],
        capture_output=True, text=True,
    )
    return float(r.stdout.strip())


def benchmark_ct2(ct2_path, audio_files, language="ru"):
    from faster_whisper import WhisperModel

    name = os.path.basename(ct2_path)
    print(f"\n{'='*80}\n[{name}] CT2  loading...")
    vram0 = get_gpu_memory_mb()
    t0 = time.time()
    model = WhisperModel(ct2_path, device="cuda", compute_type="auto", local_files_only=True)
    load_s = time.time() - t0
    load_vram = (get_gpu_memory_mb() - vram0) / 1024
    print(f"  loaded in {load_s:.1f}s | VRAM {load_vram:.2f} GB")

    results = {"_type": "ct2", "_load_s": load_s, "_load_vram_gb": load_vram}
    for af in audio_files:
        fname = os.path.basename(af)
        t0 = time.time()
        segs, info = model.transcribe(af, language=language, beam_size=1, vad_filter=False, temperature=0.0)
        text = " ".join(s.text for s in segs).strip()
        elapsed = time.time() - t0
        dur = info.duration
        print(f"  {fname}: {elapsed:.2f}s (dur={dur:.0f}s, RTF={elapsed/dur:.3f})")
        results[fname] = {"time_s": elapsed, "duration_s": dur, "rtf": elapsed / dur, "text": text}

    del model
    return results


def benchmark_hf(model_path, audio_files, language="russian"):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
    import numpy as np

    name = os.path.basename(model_path)
    print(f"\n{'='*80}\n[{name}] HF  loading...")
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    vram0 = get_gpu_memory_mb()
    t0 = time.time()
    model = WhisperForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
    ).to(device)
    processor = WhisperProcessor.from_pretrained(model_path)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model, tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=28, batch_size=6, torch_dtype=dtype, device=device,
    )
    load_s = time.time() - t0
    load_vram = (get_gpu_memory_mb() - vram0) / 1024
    print(f"  loaded in {load_s:.1f}s | VRAM {load_vram:.2f} GB")

    results = {"_type": "hf", "_load_s": load_s, "_load_vram_gb": load_vram}

    for af in audio_files:
        fname = os.path.basename(af)
        r = subprocess.run(
            ["ffmpeg", "-i", af, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
            capture_output=True,
        )
        audio_np = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        dur = len(audio_np) / 16000.0

        t0 = time.time()
        out = pipe(
            {"raw": audio_np.copy(), "sampling_rate": 16000},
            generate_kwargs={"language": language, "max_new_tokens": 384, "temperature": 0.01},
        )
        elapsed = time.time() - t0
        text = out.get("text", "").strip()
        print(f"  {fname}: {elapsed:.2f}s (dur={dur:.0f}s, RTF={elapsed/dur:.3f})")
        results[fname] = {"time_s": elapsed, "duration_s": dur, "rtf": elapsed / dur, "text": text}

    del model, pipe
    torch.cuda.empty_cache()
    return results


def main():
    audio_files = get_audio_files()
    if not audio_files:
        print(f"Нет аудиофайлов в {AUDIO_DIR}")
        return
    print(f"Аудиофайлов: {len(audio_files)}")
    for f in audio_files:
        print(f"  {f}")

    ct2_quants = ["float16", "int8_float16", "int8", "int8_bfloat16"]
    src_model_name = "antony-ties-podlodka-v1.2"

    all_results = {}

    # CT2 models
    for q in ct2_quants:
        ct2_path = os.path.join(CT2_MODEL_BASE, f"{src_model_name}-ct2-{q}")
        if not os.path.isdir(ct2_path):
            print(f"  SKIP {q}: {ct2_path} not found")
            continue
        try:
            all_results[f"ct2-{q}"] = benchmark_ct2(ct2_path, audio_files)
        except Exception as e:
            print(f"  ERROR {q}: {e}")
            import traceback; traceback.print_exc()

    # HF models
    for hf_name, (hf_path, hf_lang) in HF_MODELS.items():
        if not os.path.isdir(hf_path):
            print(f"  SKIP {hf_name}: {hf_path} not found")
            continue
        try:
            all_results[hf_name] = benchmark_hf(hf_path, audio_files, hf_lang)
        except Exception as e:
            print(f"  ERROR {hf_name}: {e}")
            import traceback; traceback.print_exc()

    if not all_results:
        print("Нет результатов")
        return

    # Summary table
    print("\n\n" + "=" * 100)
    print("  СВОДНАЯ ТАБЛИЦА")
    print("=" * 100)
    print(f"  {'Модель':<25} {'Файл':<35} {'Время':>8} {'Длит.':>8} {'RTF':>8} {'VRAM':>8}")
    print("-" * 100)

    file_names = [os.path.basename(f) for f in audio_files]
    for mname, data in all_results.items():
        vram = data.get("_load_vram_gb", 0)
        for fname in file_names:
            r = data.get(fname, {})
            t = r.get("time_s", 0)
            d = r.get("duration_s", 0)
            rtf = r.get("rtf", 0)
            print(f"  {mname:<25} {fname:<35} {t:>7.2f}s {d:>7.0f}s {rtf:>8.3f} {vram:>7.2f}GB")
        print()

    # Transcripts comparison
    print("\n" + "=" * 100)
    print("  ТРАНСКРИПЦИИ")
    print("=" * 100)
    for fname in file_names:
        print(f"\n--- {fname} ---")
        for mname, data in all_results.items():
            r = data.get(fname, {})
            text = r.get("text", "")
            print(f"  [{mname}]  {text[:400]}")

    # Save JSON
    out_path = os.path.join(AUDIO_DIR, "results_lite.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nJSON: {out_path}")


if __name__ == "__main__":
    main()
