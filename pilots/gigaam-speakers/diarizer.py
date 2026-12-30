"""Диаризация pyannote community-1 с общим проходом сети эмбеддингов и fp16."""

import math
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from audio import SAMPLE_RATE
from pyannote.audio import Pipeline
from turns import Turn

_BATCH_WINDOWS = 32
_WINDOW_STEP_S = 1.0


class Diarizer:
    """Определяет, кто и когда говорил. Вызывать только из рабочего потока Engine."""

    def __init__(self, weights: Path) -> None:
        self._pipeline = Pipeline.from_pretrained(str(weights)).to(torch.device("cuda"))
        # WHY: _shared_embeddings повторяет только ветку exclude_overlap=True; с другим конфигом весов разметка разойдётся.
        if not self._pipeline.embedding_exclude_overlap:
            raise RuntimeError("Конфиг pyannote: ожидается embedding_exclude_overlap=true")
        self._pipeline._segmentation.step = _WINDOW_STEP_S
        self._pipeline.get_embeddings = self._shared_embeddings

    def diarize(self, wav: Path, speakers: dict[str, int]) -> list[Turn]:
        """Отрезки по времени без пересечений; speakers — num_speakers, min_speakers, max_speakers."""
        file = {"waveform": _read_waveform(wav), "sample_rate": SAMPLE_RATE, "uri": "request"}
        with _fast_flags():
            output = self._pipeline(file, **speakers)
        tracks = output.exclusive_speaker_diarization.itertracks(yield_label=True)
        return [Turn(segment.start, segment.end, label) for segment, _, label in tracks]

    def _shared_embeddings(self, file: Any, segmentations: Any, exclude_overlap: bool = True, hook: Any = None) -> Any:
        """
        Замена SpeakerDiarization.get_embeddings: массив (окна, говорящие, размерность).

        WHY: исходный метод прогоняет каждое окно через сеть по разу на говорящего. Кадры от маски
        не зависят, поэтому хватает одного прохода и пулинга по всем маскам; разметка не меняется.
        """
        window = segmentations.sliding_window
        chunks, frames, _ = segmentations.data.shape
        window_samples = round(window.duration * SAMPLE_RATE)
        embedding = self._pipeline._embedding
        resnet = embedding.model_.resnet

        active = np.nan_to_num(segmentations.data, nan=0.0).astype(np.float32)
        clean = active * (active.sum(2, keepdims=True) < 2)
        min_frames = math.ceil(frames * embedding.min_num_samples / (window.duration * SAMPLE_RATE))
        masks = np.where(clean.sum(1, keepdims=True) > min_frames, clean, active)
        weights = torch.from_numpy(masks).permute(0, 2, 1).cuda()

        samples = file["waveform"][0].cuda()
        starts = [round((window.start + chunk * window.step) * SAMPLE_RATE) for chunk in range(chunks)]
        samples = torch.nn.functional.pad(samples, (0, max(0, starts[-1] + window_samples - len(samples))))

        batches = []
        with torch.inference_mode():
            for first in range(0, chunks, _BATCH_WINDOWS):
                batch = slice(first, first + _BATCH_WINDOWS)
                waveforms = torch.stack([samples[start : start + window_samples] for start in starts[batch]])[:, None]
                features = embedding.model_.compute_fbank(waveforms)
                with torch.autocast("cuda", torch.float16):
                    shared = resnet.forward_frames(features)
                batches.append(resnet.forward_embedding(shared.float(), weights=weights[batch])[1])
        return torch.cat(batches).cpu().numpy()


@contextmanager
def _fast_flags() -> Iterator[None]:
    """Включает cuDNN и TF32 на время pyannote и возвращает прежние значения."""
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    saved = cudnn.enabled, cudnn.allow_tf32, matmul.allow_tf32
    cudnn.enabled = cudnn.allow_tf32 = matmul.allow_tf32 = True
    try:
        yield
    finally:
        # INVARIANT: флаги возвращаются при любом исходе.
        # Why: они общие на процесс, а у GigaAM cuDNN утекает память на каждой новой длине аудио.
        cudnn.enabled, cudnn.allow_tf32, matmul.allow_tf32 = saved


def _read_waveform(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return torch.from_numpy(samples.astype(np.float32) / 32768)[None]
