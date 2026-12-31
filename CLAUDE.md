# STT API Server -- Project Bible

Local, OpenAI-compatible speech recognition API service. ASR backends GigaAM and TinyASR, speaker diarization and emotion of speaker turns, hardware acceleration (CUDA/MPS/CPU), async transcription.

**Development rules and coding standards: see `RULES.md`**

**Agent language: chat replies to the user in Russian; files (rules, plans, docs, commit messages) in English, except concepts in `docs/features/`, which are in Russian; code comments and docstrings in Russian.**

## Tech Stack

* **Backend**: Python 3.12+, FastAPI on uvicorn. Entry: `server.py`.
* **ML**: PyTorch, GigaAM (with its built-in VAD), pyannote community-1 for speakers. TinyASR: Rust, CPU only, `libtinyasr.so` built in the `Dockerfile` and called through ctypes.
* **Audio**: `ffmpeg` (external) decodes every upload; there is no other format check.
* **Environment**: Docker in prod; `server.sh` sets up a conda environment for a run without Docker.
* **Tooling**: ruff (format + lint, config in `pyproject.toml`), pytest.
* **Language**: Code comments and docstrings in Russian (project convention).

## Architecture

All code is in `app/`:

| Path | What it holds |
|---|---|
| `main.py` | builds the app: decoder, catalog, pipeline, middlewares, shutdown |
| `config.py` | typed config; an unknown, missing or wrong key stops the start |
| `catalog.py` | public model name -> engine, backend and options; aliases; loading |
| `engine.py` | one worker thread and a bounded queue per set of weights |
| `pipeline.py` | the path of a request, sync and async alike; temp files, timeout, shutdown |
| `audio.py` | upload -> PCM file, mono float32 16 kHz |
| `transcript.py` | the result type shared by all backends |
| `api/` | routes, form checks, response formats, errors in the OpenAI shape |
| `backends/` | `base.py` is the contract, then one file per backend |
| `speakers/` | diarization in a child process, assembly of turns, emotion |
| `tasks.py`, `history.py`, `log.py` | async task state, saved results, logs |
| `static/` | the web client: `index.html`, `app.js` (page), `api.js` (requests), `style.css`; no build step |

* **Request flow**: form -> `Catalog.resolve()` -> `Pipeline.submit()` (copy, decode to PCM, queue in the engines) ->
  `Pipeline.wait()` -> `render()` -> history -> response.
* **Engines and models**: an entry of `engines` in the config is one set of weights with one thread and one queue; it serves one
  or more public models (`gigaam` and `gigaam-raw` are two heads of the same weights). An unknown `model` gives 404; only
  `aliases` (`whisper-1`, `dummy`) are accepted besides model names.
* **A model with speakers** (`speakers.models`) is another model plus the `speakers` engine, and the `emotion` engine when asked for.
* **Failed load**: the default model's engine stops the start; any other one is skipped and listed in `/health` -> `failed_engines`.
* **Adding a backend** = one file in `app/backends/` plus an entry in `engines`: `.claude/rules-scoped/transcribers.md`.

## Deployment

Prod runs on host `orange` (2× RTX 3090) via Docker Compose (`docker-compose.yml`) with the
NVIDIA Container Toolkit — the unit is `whisper-api-whisper-api-1`. Both GPUs are exposed
(`count: all`): `gigaam` runs on GPU 0, speakers and emotion on GPU 1, `tinyasr` on the CPU, while
`gigaam-multilingual` stays in `config.orange.json` disabled, for rollback. The gigaam weights cache
(`~/.cache/gigaam`) and model dirs are bind-mounted.
The legacy `whisper.service` systemd unit is disabled and cannot start the current code. Code is mounted
as a volume (`.:/app`) so most updates need only `git pull && docker compose restart`; a change of
`requirements*.txt`, `constraints.txt` (pinned transitive versions) or `Dockerfile` needs a new image.
Full procedures: `/deploy` skill.

## Tests

`tests/`: `test_core_*` (audio, backends, config, engine), `test_api`, `test_speakers_*`, `test_emotion_api`. Models are
stubs, `ffmpeg` is real. Commands and the "green tests are not evidence" caveat: `.claude/rules/testing.md`.
