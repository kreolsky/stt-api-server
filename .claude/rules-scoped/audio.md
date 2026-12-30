# Audio pipeline — read before editing `app/audio/**`

## Decoding

Backends decode the audio themselves: GigaAM through its library, TinyASR through its own `ffmpeg` pipe.
Both need 16 kHz mono. `utils.py` only measures the duration with `ffprobe`.

## External binaries

`ffmpeg` and `ffprobe` are external processes, not libraries.

* **Always check return codes.** `check=True` raises `CalledProcessError`; catch it and
  surface `e.stderr` — a bare "conversion failed" with the actual ffmpeg message discarded
  is the single most common way to lose an hour here.
* Their absence is an environment failure, not a request failure: crash loudly rather than
  degrading.
* A working local ffmpeg does not imply the same version/codecs on orange. Format bugs are
  reproduced on the server.

## Temp files

**Always** `create_temp_file()` from `app/infrastructure/storage.py` — never raw
`tempfile.mktemp` / `NamedTemporaryFile`. Every intermediate path must end up in the cleanup
list; a leaked temp file per request fills the disk slowly enough that nobody notices until
the service dies.

## The format trap

3gp and opus each shipped as their own patch. Before writing per-format branch #3, apply the
"name the class" rule (`workflow.md`): if the class of inputs that breaks has more than two
members, the fix is a normalization at the conversion boundary, not another `if`.

New format support = a validator entry (`app/infrastructure/validation.py`, extension + MIME)
AND a real transcription test of that format against the running service. Extension checks
pass trivially; MIME detection via python-magic is where reality intervenes.

## Sources

New input method → a `get_*_file()` function in `app/audio/sources.py` returning the
`(temp_path, filename, error)` triple. Keep the triple: routes branch on `error` being
non-None. Enforce the size limit inside the source function (`_check_size`).
