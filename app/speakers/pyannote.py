"""Диаризация pyannote community-1 с общим проходом сети эмбеддингов и fp16. Только для дочернего процесса."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pyannote.audio import Pipeline

from ..audio import SAMPLE_RATE, PcmFile
from ..backends.device import resolve_device
from .assembly import Turn

_BATCH_WINDOWS = 32
_WINDOW_STEP_S = 1.0
_MIN_AUDIO_S = 0.1


class Diarizer:
    """Определяет, кто и когда говорил. Вызывать из одного потока."""

    def __init__(self, weights: Path, device_id: int) -> None:
        # INVARIANT: этот модуль не загружается в процессе сервиса, только в дочернем, см. worker.py.
        # Why: флаг общий на процесс, а у GigaAM с cuDNN утекает память на каждой новой длине аудио.
        torch.backends.cudnn.enabled = True
        self._device = resolve_device({"device_id": device_id})
        self._pipeline = Pipeline.from_pretrained(str(weights)).to(self._device)
        # WHY: _shared_embeddings повторяет только ветку exclude_overlap=True; с другим конфигом весов разметка разойдётся.
        if not self._pipeline.embedding_exclude_overlap:
            raise RuntimeError("Конфиг pyannote: ожидается embedding_exclude_overlap=true")
        self._pipeline._segmentation.step = _WINDOW_STEP_S
        self._pipeline.get_embeddings = self._shared_embeddings

    def diarize(self, pcm: PcmFile, counts: dict[str, int]) -> list[Turn]:
        """Отрезки по времени без пересечений; counts — num_speakers, min_speakers, max_speakers."""
        if pcm.duration < _MIN_AUDIO_S:
            return []
        waveform = torch.from_numpy(np.fromfile(pcm.path, dtype=np.float32))[None]
        output = self._pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE, "uri": "request"}, **counts)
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
        weights = torch.from_numpy(masks).permute(0, 2, 1).to(self._device)

        samples = file["waveform"][0].to(self._device)
        starts = [round((window.start + chunk * window.step) * SAMPLE_RATE) for chunk in range(chunks)]
        samples = torch.nn.functional.pad(samples, (0, max(0, starts[-1] + window_samples - len(samples))))

        fp16 = torch.autocast(self._device.type, torch.float16, enabled=self._device.type == "cuda")
        batches = []
        with torch.inference_mode():
            for first in range(0, chunks, _BATCH_WINDOWS):
                batch = slice(first, first + _BATCH_WINDOWS)
                waveforms = torch.stack([samples[start : start + window_samples] for start in starts[batch]])[:, None]
                features = embedding.model_.compute_fbank(waveforms)
                with fp16:
                    shared = resnet.forward_frames(features)
                batches.append(resnet.forward_embedding(shared.float(), weights=weights[batch])[1])
        return torch.cat(batches).cpu().numpy()
