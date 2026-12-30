"""Декодирование загруженного файла в WAV: моно, 16 бит, 16 кГц. Формат определяет только ffmpeg."""

import errno
import os
import subprocess
import wave
from pathlib import Path

SAMPLE_RATE = 16_000
MAX_SECONDS = 3 * 3600

# WHY: зависший ffmpeg держал бы поток сервера до перезапуска.
_TIMEOUT_S = 600

_DEMUXERS = "wav,mp3,ogg,flac,aac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm"


class AudioError(ValueError):
    """Файл не удалось принять как аудио — ошибка клиента."""


def decode(source: Path, target: Path) -> float:
    """
    Декодирует source в WAV target и возвращает длительность в секундах.

    Raises:
        AudioError: Файл не аудио, пуст, без звука, длиннее MAX_SECONDS или декодируется дольше _TIMEOUT_S.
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
        # WHY: 16 бит, а не float32 как в проде: эталонные тексты получены так, float32 меняет одно-два слова.
        "-vn", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE),
        # WHY: 500 МБ сжатого аудио могут развернуться в десятки гигабайт; секунда сверху отличает «ровно предел».
        "-t", str(MAX_SECONDS + 1),
        "-f", "wav", str(target),
    ]  # fmt: skip
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise AudioError(f"Cannot decode audio: not finished in {_TIMEOUT_S} seconds") from e
    if os.strerror(errno.ENOSPC) in result.stderr:
        raise OSError(errno.ENOSPC, "ffmpeg: кончилось место на диске", str(target))
    if result.returncode != 0:
        reason = result.stderr.strip().splitlines()[-1:] or ["unknown ffmpeg error"]
        raise AudioError(f"Cannot decode audio: {reason[0].replace(str(source), 'input')}")

    with wave.open(str(target), "rb") as wav:
        frames = wav.getnframes()
    if frames == 0:
        raise AudioError("Cannot decode audio: no audio samples")
    if frames > MAX_SECONDS * SAMPLE_RATE:
        raise AudioError(f"Audio is longer than {MAX_SECONDS // 3600} hours")
    return frames / SAMPLE_RATE
