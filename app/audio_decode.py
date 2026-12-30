"""Декодирование загруженного файла в PCM: моно float32 16 кГц. Формат определяет только ffmpeg."""

import errno
import os
import shutil
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16_000
BYTES_PER_SAMPLE = 4
BYTES_PER_SECOND = SAMPLE_RATE * BYTES_PER_SAMPLE

_MAX_PARALLEL = 4

# WHY: зависший ffmpeg занял бы место декодирования до перезапуска. 12 часов аудио занимают около минуты.
_TIMEOUT_S = 600

_DEMUXERS = "wav,mp3,ogg,flac,aac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm"


class AudioError(ValueError):
    """Файл не удалось принять как аудио — ошибка клиента."""


@dataclass(frozen=True)
class PcmFile:
    """Файл с сэмплами без заголовка и его точная длительность в секундах."""

    path: Path
    duration: float


class Decoder:
    """Декодирует файлы, не больше _MAX_PARALLEL одновременно."""

    def __init__(self, max_audio_hours: float) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg не найден в PATH")
        self._max_seconds = max_audio_hours * 3600
        self._pool = ThreadPoolExecutor(_MAX_PARALLEL, thread_name_prefix="decode")

    def submit(self, source: Path, target: Path) -> Future[PcmFile]:
        """Ставит файл в очередь на декодирование; ошибки — см. decode."""
        return self._pool.submit(decode, source, target, self._max_seconds)


def decode(source: Path, target: Path, max_seconds: float) -> PcmFile:
    """
    Декодирует source в target.

    Raises:
        AudioError: Файл не аудио, пуст, без звука, длиннее max_seconds или декодируется дольше _TIMEOUT_S.
        OSError: Кончилось место на диске или нет ffmpeg.
    """
    # INVARIANT: списки демультиплексоров и протоколов заданы всегда.
    # Why: иначе плейлист из запроса заставит ffmpeg читать локальные файлы и адреса в сети.
    guard = ["-format_whitelist", _DEMUXERS, "-protocol_whitelist", "file"]
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        # WHY: без -y ffmpeg не трогает существующий файл и всё равно завершается с кодом 0.
        "-y",
        *guard, "-i", str(source),
        "-vn", "-ac", "1", "-acodec", "pcm_f32le", "-ar", str(SAMPLE_RATE),
        # WHY: 500 МБ сжатого аудио могут развернуться в десятки гигабайт; секунда сверху отличает «ровно предел».
        "-t", str(max_seconds + 1),
        "-f", "f32le", str(target),
    ]  # fmt: skip
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise AudioError(f"Cannot decode audio: not finished in {_TIMEOUT_S} seconds") from e
    if os.strerror(errno.ENOSPC) in result.stderr:
        raise OSError(errno.ENOSPC, "ffmpeg: кончилось место на диске", str(target))

    size = target.stat().st_size if target.exists() else 0
    if result.returncode != 0 or size == 0:
        reason = result.stderr.strip().splitlines()[-1:] or ["no audio samples"]
        raise AudioError(f"Cannot decode audio: {reason[0].replace(str(source), 'input')}")
    if size > max_seconds * BYTES_PER_SECOND:
        raise AudioError(f"Audio is longer than {max_seconds / 3600:g} hours")
    return PcmFile(target, size / BYTES_PER_SECOND)
