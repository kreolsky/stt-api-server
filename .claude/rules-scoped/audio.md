# Audio — read before editing `app/audio.py`

## One decoder for everything

`decode()` turns any upload into a PCM file (mono float32, 16 kHz, no header) with one `ffmpeg` run. Backends, diarization and
emotion read that file and never see the original. Do not decode anywhere else.

* `ffmpeg` is the only judge of the format: there is no extension or MIME check. What it cannot decode is `AudioError` -> 400.
* `_DEMUXERS` is a security boundary, not a format list for convenience: see the INVARIANT in `decode()`. Never add a
  demuxer that can refer to other files or addresses (`hls`, `concat`, `dash`).
* Client errors are `AudioError`; an environment failure (no space, no `ffmpeg`) must stay another exception and give a 500.
* A missing `ffmpeg` stops the start. Keep it that way.

## New formats

3gp and opus each once shipped as their own patch. Before a per-format branch, apply the "name the class" rule
(`workflow.md`): normalize in `decode()`. A new container = its demuxer in `_DEMUXERS`, then a real transcription of such a file
against the running service. The `ffmpeg` on the Mac is not the one in the image (pinned in the `Dockerfile`), so format bugs are
reproduced on the server.

## Temp files

`Pipeline` owns them: one folder per request inside its work directory, removed when the last job ends. Write intermediate files
only there; nothing else cleans up.

Test the file that must be **refused**: text, an empty file, a playlist, a video without sound.
