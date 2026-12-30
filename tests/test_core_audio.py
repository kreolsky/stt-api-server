"""Декодирование настоящим ffmpeg на созданных файлах. Работают без torch."""

import array
import os
import subprocess

import pytest

from app import audio_decode
from app.audio_decode import AudioError, Decoder, decode

TONE = ["-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=44100"]
VIDEO = ["-f", "lavfi", "-i", "color=size=64x64:duration=2:rate=5"]
FORMATS = {
    "wav": [],
    "mp3": ["-c:a", "libmp3lame"],
    "flac": [],
    "ogg": ["-c:a", "libopus", "-ar", "48000"],
    "opus": ["-c:a", "libopus", "-ar", "48000"],
    "webm": ["-c:a", "libopus", "-ar", "48000"],
    "m4a": ["-c:a", "aac"],
    "aac": ["-c:a", "aac"],
    "3gp": ["-c:a", "aac"],
}


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


@pytest.mark.parametrize("name", FORMATS)
def test_formats(tmp_path, name):
    source = tmp_path / f"in.{name}"
    _ffmpeg(*TONE, *FORMATS[name], str(source))
    # Имя без расширения: формат определяется по содержимому.
    source = source.rename(tmp_path / "input")
    target = tmp_path / "out"
    target.write_bytes(b"old")
    pcm = decode(source, target, 60)
    assert pcm.duration == pytest.approx(2, abs=0.15)
    samples = array.array("f", target.read_bytes())
    assert len(samples) == round(pcm.duration * audio_decode.SAMPLE_RATE)
    assert 0.05 < max(samples) <= 1


def test_video_with_sound(tmp_path):
    source = tmp_path / "in.mp4"
    _ffmpeg(*VIDEO, *TONE, "-c:v", "mpeg4", "-c:a", "aac", str(source))
    assert decode(source, tmp_path / "out", 60).duration == pytest.approx(2, abs=0.15)


@pytest.mark.parametrize("name", ["text", "empty", "silent_video", "playlist", "concat"])
def test_refused(tmp_path, name):
    source, sound = tmp_path / "input", tmp_path / "sound.wav"
    _ffmpeg(*TONE, str(sound))
    if name == "silent_video":
        _ffmpeg(*VIDEO, "-c:v", "mpeg4", "-f", "mp4", str(source))
    else:
        source.write_text(
            {
                "text": "просто текст\n" * 100,
                "empty": "",
                "playlist": f"#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\n{sound}\n#EXT-X-ENDLIST\n",
                "concat": f"ffconcat version 1.0\nfile '{sound}'\n",
            }[name]
        )
    with pytest.raises(AudioError) as refused:
        decode(source, tmp_path / "out", 60)
    assert str(tmp_path) not in str(refused.value)


def test_duration_limit(tmp_path):
    source = tmp_path / "in.wav"
    _ffmpeg(*TONE, str(source))
    assert decode(source, tmp_path / "out", 2).duration == 2
    with pytest.raises(AudioError, match="longer"):
        decode(source, tmp_path / "out", 1.9)
    with pytest.raises(AudioError, match="longer"):
        decode(source, tmp_path / "out", 0.5)
    # -t останавливает ffmpeg через секунду после предела.
    assert (tmp_path / "out").stat().st_size == 1.5 * audio_decode.BYTES_PER_SECOND


def test_decoder(tmp_path, monkeypatch):
    source = tmp_path / "in.wav"
    _ffmpeg(*TONE, str(source))
    assert Decoder(1).submit(source, tmp_path / "out").result(10).duration == 2
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="ffmpeg"):
        Decoder(1)
    with pytest.raises(FileNotFoundError):
        decode(source, tmp_path / "out", 60)


def test_hung_ffmpeg_is_killed(tmp_path, monkeypatch):
    fake = tmp_path / "ffmpeg"
    fake.write_text(f"#!/bin/sh\n[ $1 = warm-up ] && exit\necho $$ > {tmp_path}/pid\nexec /bin/sleep 30\n")
    fake.chmod(0o755)
    # WHY: первый запуск нового файла на macOS может занять больше секунды.
    subprocess.run([fake, "warm-up"], check=True)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(audio_decode, "_TIMEOUT_S", 1)
    with pytest.raises(AudioError, match="not finished"):
        decode(tmp_path / "input", tmp_path / "out", 60)
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)
