# Service layer v2: new Python shell, existing GigaAM and TinyASR adapters

**Date:** 2026-12-30 · **Status:** phases 0-5 done, prod runs the new service, phase 6 (documentation) done 2026-12-31, left: the one-day check · **Size:** L, branch `feat/service-layer` from `dev`

## Start here (new session)

- Everything needed is in this file. Read it, `.claude/rules/workflow.md` and `.claude/rules-scoped/*`, then continue
  from the end of Progress.
- Baseline is commit `ac5a30f`, which is what prod runs. This plan was untracked when written.
- `docs/features/speaker-diarization-concept.md` belongs to another session. Do not edit or commit it.
- Phase 0 waits for the user's recordings. It does not block phases 1-3, but phase 4 cannot be accepted and phase 5
  cannot start without it.
- `CLAUDE.md`, `RULES.md` and `.claude/` may hold uncommitted process changes from another session. If they are still
  uncommitted when a phase has to commit one of these files, ask the user first.
- Before ANY image build on orange, give the current `whisper-api:latest` (`cfd12085f377`) its own tag: compose reuses
  the name, and phase 0 needs that image.
- Commit, push and deploy only when the user asks.
- The torch-dependent tests do not run on the Mac; see `.claude/rules/testing.md`. Prod is `ssh orange`.

## Goal

Replace the HTTP, audio, job and config code around the models. Keep the model logic that works.
Text from every model must stay the same as today.

## Decisions

Made by the user:

- Whisper and the vocabulary experiment are deleted.
- An unknown `model` is an error. Accepted substitutes are listed explicitly in the config.
- Both GigaAM heads, normal (`e2e`) and `raw`, are available for both GigaAM models. The multilingual model
  stays switched off on orange, but must keep working when switched on.
- Aliases are exactly `whisper-1` and `dummy`, both to `gigaam`.
- `/url`, `/base64` and `/config` are deleted.
- `srt` and `vtt` are needed: the user has a small subtitle service.
- Two rules are pinned in the code as `INVARIANT:` + `Why:`, in Russian, on the lines that enforce them:
  1. An unknown model is an error; substitutes come only from the alias list (`catalog.py`, name resolution).
     Why: the client must learn that the name is wrong.
  2. Both heads, `e2e` and `raw`, are available for both GigaAM models (`backends/gigaam.py`, choosing the head).
     Why: clients use both the formatted and the raw text.

  The user confirmed both, and a third one in `catalog.py`: if the default model fails to load, the service does not
  start. Why: the failure must be visible at once.

Part of the approved design, not discussed separately:

- FastAPI + uvicorn replace Flask + waitress. A waiting request then holds no thread, so long jobs cannot
  block `/health`.
- Errors use the OpenAI shape. This changes the current `{"error": "<string>"}`.
- If the default model fails to load, the service does not start. Today another model silently takes its place,
  which contradicts the rule on unknown names.
- New response formats `verbose_json` and `text`, for OpenAI compatibility.
- New refusals: recordings over 12 h (`max_audio_hours`), and 503 when 64 jobs wait for one engine (`max_queue`).
- `ffmpeg` is a pinned static build instead of the Ubuntu package; see Audio.
- CORS stays open to every origin, as now (`CORSMiddleware`).

review: r1 — findings checked and applied, 1 step removed (the page already shows object errors); r2 — 2 blockers and 2 nits, all applied

## Facts this design rests on

Checked on orange, 2026-12-30:

- Load over a month: about 7,600 successful requests, 175 h of audio, median 10 s, longest 9.1 h (99 s to
  process). At most 4 ran at once, but waitress has only 4 threads, so real demand may be higher.
- Since July the logs show no calls to `/url`, `/base64` or `/config`, and no `/async` calls except our own test.
- Unknown names seen since July: `dummy` (1,628 times, last on 2026-10-07); `whisper-1`, `gigaam-uzi` and two
  test names once each. No request for a multilingual name has failed since that model was switched off.
- `gigaam` calls `load_audio(path)` in exactly two places, `prepare_wav` and `segment_audio_file`. Our existing
  patch already covers both.
- The library decodes **both** heads on every request, so `raw` costs no extra memory or model load.
- One `ffmpeg` call with a demuxer whitelist decoded wav, mp3, flac, ogg, opus, m4a, aac, webm, 3gp and mp4 with
  video. It refused text, an empty file, a video without sound, a playlist and a concat script. For mp3, webm and
  m4a the output was byte-identical to gigaam's own decode.
- Most of a short decode is `ffmpeg` starting up: in the prod container `ffmpeg -version` takes 73 ms and decoding a
  10 s file 79-115 ms; the Ubuntu binary loads over 200 shared libraries. `ffprobe` costs another 70-80 ms.
- On `gray` (synthetic noise), Ubuntu / static `ffmpeg` / PyAV inside the process: 10 s webm 53 / 20 / 22 ms, 10 min webm
  900 / 528 / 1227 ms. Static wins overall and keeps a decoder crash outside the service.
- The subtitle service, `home-lab-assistant/services/video-tools/app.py:47-55`, sends `return_timestamps=true` and treats
  every segment as a word.
- `transformers`, `accelerate` and `scipy` are required by no other installed package.
- `/home/text-generation/bench` is empty: there is no reference audio on the server.

## Layout

```text
server.py               entry point: read config, run uvicorn
app/
  main.py               create_app(): startup, shutdown, wiring
  config.py             typed config, strict validation
  catalog.py            public model name -> engine + options; aliases
  audio.py              upload -> decoded PCM file
  engine.py             one worker thread and one bounded queue per loaded model
  tasks.py              state of async tasks
  transcript.py         Transcript, Segment, Word; grouping words into segments
  history.py            history files and rotation
  log.py                from infrastructure/log.py: rotating file, request log with client IP
  api/routes.py         endpoints
  api/errors.py         error classes and the OpenAI error shape
  api/formats.py        json, text, verbose_json, srt, vtt
  backends/base.py      Backend protocol
  backends/device.py    from core/device.py
  backends/gigaam.py    from gigaam_transcriber.py + gigaam_patches.py
  backends/tinyasr.py   from tinyasr_transcriber.py
```

A new backend is still one file: `"backend": "<name>"` in the config imports `app/backends/<name>.py`. The
decorator registry and its discovery step go away.

## Request flow

```text
upload -> temp file -> ffmpeg -> PCM file -> engine queue -> backend -> Transcript -> response format
                       (400 if not audio)    (503 if full)                         -> history
```

Sync and async requests share this path. The only difference is who waits for the job.

## Models, heads and aliases

```json
{
  "default_model": "gigaam",
  "engines": {
    "gigaam": {
      "backend": "gigaam", "enabled": true,
      "variant": "v4_rnnt", "device_id": 0,
      "models": {
        "gigaam":     { "head": "e2e" },
        "gigaam-raw": { "head": "raw" }
      }
    },
    "gigaam-multilingual": {
      "backend": "gigaam", "enabled": false,
      "variant": "multilingual_v2_rnnt", "device_id": 1, "language": "ru",
      "models": {
        "gigaam-multilingual":     { "head": "e2e" },
        "gigaam-multilingual-raw": { "head": "raw" }
      }
    },
    "tinyasr": {
      "backend": "tinyasr", "enabled": true,
      "lib_path": "...", "model_path": "...", "vad_path": "...", "lid_path": "...", "threads": 4,
      "models": { "tinyasr": {} }
    }
  },
  "aliases": { "whisper-1": "gigaam", "dummy": "gigaam" }
}
```

An **engine** is one set of loaded weights with one queue. A **model** is a public name: an engine plus options
passed with each request. The head becomes a request option, so the `copy.copy(transcriber)` trick goes away, and
two heads can never load the weights twice.

Name resolution, in order:

1. No `model`, or an empty one: `default_model`.
2. A public name of an enabled engine: that model.
3. A key in `aliases`: its target. The response shows the real model name.
4. Anything else: 404 `model_not_found`, with the available names in the message. This includes the names of
   disabled engines.

Startup fails on: a duplicate name, an alias that shadows a model or points to an unknown one, a head the weights
do not have, a default model that is disabled or failed to load, an unknown config key. An alias to a disabled
engine is allowed and gives 404. A non-default engine that fails to load is skipped, its names give 404, and
`/health` lists it.

`/v1/models` lists only the names that work. Aliases are not listed.

## Backend contract

```python
class Backend(Protocol):
    def __init__(self, settings: dict[str, Any]) -> None: ...
    def check_options(self, options: dict[str, Any]) -> None: ...
    def transcribe(self, pcm: PcmFile, language: str | None, words: bool, options: dict[str, Any]) -> Transcript: ...
```

- `PcmFile` is the path to mono float32 16 kHz samples plus the exact duration, which is file size / 64,000.
- `Transcript` holds `text`, `segments` and `words` (`None` if not requested), with times in seconds.
- Backends no longer deal with formats, locks, timeouts, durations or HTTP.
- `language` is the request value, then the engine setting, then `None`. The current fallback to `'en'` goes away:
  the multilingual engine sets `ru`, v4 ignores the language, TinyASR detects it.

### GigaAM

- Kept as is: cuDNN off, loading on the chosen device, the 25 s longform threshold, `merge_gap` 1.5,
  `_join_segments`, language tags, VAD warm-up. Existing INVARIANT comments move with their lines.
- `load_audio` is patched to read the PCM file instead of running `ffmpeg`. That removes the second decode and
  `ffprobe`, about 0.08 s each per request.
- Longform now keeps word timestamps, which today are dropped. When `_join_segments` lowercases the start of a
  segment, the first word gets the same change, so words and text agree.
- The 25 s switch now uses the exact PCM length instead of `ffprobe`, so a file right at the threshold may take the other
  branch.

### TinyASR

- Kept: ctypes signatures, language detection from the first minute, 500 ms of leading silence, reading in chunks.
- The source of the chunks changes from an `ffmpeg` pipe to the PCM file.
- `Word` carries TinyASR's `join` flag, or text built from words gets wrong spaces.

## Audio

- `ffmpeg` is the only judge of the format. The extension list, the MIME list and the equivalence table are
  replaced by one demuxer whitelist in `audio.py`, and `python-magic` goes away. The command that passed the checks:

  ```bash
  ffmpeg -nostdin -v error -y \
    -format_whitelist wav,mp3,ogg,flac,aac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm -protocol_whitelist file \
    -i INPUT -vn -ac 1 -acodec pcm_f32le -ar 16000 -t LIMIT -f f32le OUTPUT
  ```
- `-y` is required: without it `ffmpeg` leaves an existing output file untouched and still exits with 0.
- `LIMIT` is `max_audio_hours` plus one second; output longer than `max_audio_hours` gives 400. Without `-t`, 500 MB of
  6 kbit/s Opus decodes to about 85 GB, and orange has 49 GB free.
- The binary is a static build, pinned by version and checksum, installed in the `Dockerfile` in place of the apt package.
  Before adopting it, compare its PCM with the Ubuntu build on the reference set; a difference must not change text.
  Then drop the apt `ffmpeg` if nothing else in the image calls it.
- INVARIANT: demuxer and protocol whitelists are always set. Why: a playlist can make `ffmpeg` read local files or
  URLs.
- `ffmpeg` failing on the input, or producing no samples, gives 400 with the last line of its stderr. A full disk
  or a missing binary gives 500; the binary is also checked at startup.
- `ffmpeg` is killed after 10 minutes and the client gets 400, so a hung decode does not hold one of the 4 places.
- Limits: upload size (500 MB, checked while reading) and decoded duration (`max_audio_hours`, 12, about 2.8 GB on disk).
- Decoding runs before the queue, at most 4 at a time, so a slow decode does not hold the GPU.
- Temp files live in one directory per request, which the job deletes when it is truly finished, not when the client
  leaves.

## Queue, timeouts, shutdown

- One permanent worker thread per engine takes jobs in order. `max_concurrent_inference` goes away: prod uses 1.
- The queue is bounded (`max_queue`, 64). When full: 503 with `Retry-After`.
- The sync timeout stays 300 s and covers queue plus inference. A job still in the queue is cancelled. A running
  job cannot be stopped: the client gets 504, the job finishes and its result is dropped.
- An async request is decoded before `task_id` is returned, so bad audio gives 400 at once, as now.
- Async jobs have no 300 s limit. This suits the 3-hour recordings in
  `docs/features/speaker-diarization-concept.md`.
- Shutdown starts in the SIGTERM handler, not in the app's shutdown hook: `uvicorn` runs that hook only after all open
  requests finish, so the queue would keep draining. The handler marks engines as stopping and fails queued jobs (503),
  then lets `uvicorn` stop. Install it by subclassing `uvicorn.Server` in `server.py`: `handle_exit` schedules that work
  with `loop.call_soon_threadsafe` and calls `super().handle_exit()`. A plain `signal.signal` does not work, `uvicorn`
  replaces it while serving. New connections are refused; running jobs get up to 110 s. `stop_grace_period: 120s` is
  added to `docker-compose.yml`; today Docker kills the container after 10 s.
- Each job logs one line: request id, model, duration, and the time spent on decoding, queueing and inference.

Not included: priorities, job storage that survives a restart, cancelling when a client disconnects, live streaming.

## API

| Endpoint | Change |
|---|---|
| `POST /v1/audio/transcriptions` | `response_format` works; bad parameters give 400 |
| `POST /v1/audio/transcriptions/async` | Same parameters; still returns `task_id` |
| `GET /v1/tasks/<id>` | `result` is an object, as the README already says, not `[object, 200]`; errors give `failed` |
| `GET /v1/models`, `/v1/models/<id>`, `/` | Unchanged, except that a 404 uses the new error shape |
| `GET /health` | Same fields, plus failed engines, queue length and age of the running job |
| `/url`, `/base64`, `/config` | Deleted in phase 1 |

Response formats:

- `json` (default): today's fields unchanged: `text`, `duration_seconds`, `processing_time`, `model`.
- `return_timestamps=true`: today's shape unchanged, per backend. GigaAM: one entry per word up to 25 s, one per segment
  above that. TinyASR: always one per word. `video-tools` depends on this; for words on long files it should move to
  `verbose_json`, which is a separate task in that project.
- `verbose_json`: OpenAI fields, with `segments` and `words` chosen by `timestamp_granularities[]`.
- `text`, `srt`, `vtt`: plain text. Cues are built from words, split at sentence ends, pauses, or after 6 s.
- Any other value: 400.

`temperature` must be a number and `prompt` is accepted. Neither affects these models.

Errors: `{"error": {"message", "type", "param", "code"}}` with status 400, 404, 413, 503, 504 or 500.

## Phases

Each phase ends in a working state. Commits and deploys happen only on request.

**0. Reference set (waiting for the user).** The user provides 30-50 real recordings: wav, webm, m4a, mp3, 3gp; short, around 25 s, long; silence.
Record the output of the **current** code for `gigaam`, `gigaam-raw`, both multilingual names and `tinyasr`, with
and without timestamps, twice, to learn whether output varies between runs. Multilingual runs in a temporary
container on GPU 1. The current code is commit `ac5a30f` with image `whisper-api:latest` (`cfd12085f377`). Before any
rebuild on orange, give that image its own tag, or the reference can no longer be recorded. No config at that commit
serves all five names, so use a temporary one.

**1. Removal, straight to `dev`.** Whisper: transcriber, `audio/processor.py`, `load_audio`, its config sections,
`scripts/benchmark_lite.py`, `transformers`, `accelerate`, `scipy`, `sox`. Vocabulary: `app/core/vocabulary/`,
`vocab/`, `research/vocabulary-biasing/`, `config.uzi-test.json`, its alias code, `PyYAML`, and all
`docs/vocabulary-biasing-*` except the concept and results. Endpoints: `/url`, `/base64`, `/config` with `get_url_file`, `get_base64_file`,
`config_to_public_dict` and `requests`. Also update what refers to them: tests, README, `CLAUDE.md`, scoped rules, and
the `"whisper"` default for `model_type` in `config.py`. Keep the service, container and repo names that contain
"whisper". Do not touch model weights on the server. Check with `pip check` in the built image.

**2. Core, next to the old code.** `config`, `catalog`, `audio`, `engine`, `transcript`, both backends, as new files. Copy
the adapters, do not move them. `app/audio.py` cannot coexist with the `app/audio/` package, so it is
`app/audio_decode.py` until phase 3. `app/core`, `app/infrastructure`, `app/audio/`, `app/routes.py` and
both configs stay untouched, so the old service still runs. The one exception is `app/__init__.py`: move its code to
`app/service.py` and point `server.py` there, because its imports (`waitress` and others) run on any `import app.*` and
would stop the torch-free tests on the Mac. Add the new paths to `SCOPED_RULES` in
`.claude/scripts/agent_hooks.py`.

**3. API and changeover in the branch.** Routes, errors, formats, tasks, history, logging. Convert `config.json` and
`config.orange.json` to the new schema and switch `server.py`. Delete `app/core`, `app/infrastructure`, `app/audio/`
`app/service.py` and `app/routes.py`, then rename `audio_decode.py` to `audio.py`. `requirements.txt` and `constraints.txt`: add fastapi,
uvicorn, python-multipart; remove Flask, flask-cors, waitress, python-magic. `Dockerfile`: static `ffmpeg`, no
`libmagic1`. `docker-compose.yml`: the grace period.

**4. Side by side on orange.** Separate checkout, compose project and image tag, port 5043, GPU 1. Run the reference
set through both services, and the OpenAI Python SDK against the new one.

**5. Switch.** Tag the current image for rollback, deploy, transcribe a real file, watch for a day. Rollback: the
previous commit and the tagged image; the config is in the same commit, so they match.

**6. Documentation.** `CLAUDE.md`, `RULES.md`, `README.md`, `.claude/rules-scoped/*`, the deploy skill. In
particular `api.md` now says unknown models must not fail. Remove the README parts on Whisper and pyannote.

## Acceptance

- **Text:** same as the current code for all five names on the whole reference set, apart from any variation
  measured between two runs of the old code and files within 0.1 s of the 25 s threshold.
- **Timestamps:** `return_timestamps=true` gives the same entries as the old code, for short and long files, with the same
  exception at the threshold. A real video
  goes through `video-tools`. `srt` and `vtt` open in a player.
- **Heads:** for each GigaAM model, `raw` and `e2e` return different text on a phrase with numbers and punctuation,
  and both names use one copy of the weights in GPU memory. Multilingual is tested switched on, then off.
- **Names:** `whisper-1` and `dummy` work; `no-such-model` and disabled names give 404.
- **Refused input:** text, empty file, playlist, video without sound, `temperature=abc`: all 400.
- **Load:** 20 parallel requests all finish while `/health` answers in under 1 s. A full queue gives 503.
- **Shutdown:** on the port 5043 stack, `docker compose stop` during a job lets it finish and fails queued jobs. The user
  runs this command: the repo's hook refuses it to an agent.
- **Speed:** median for short files is lower than now; decoding a 10 s file takes under 50 ms on orange.
- **Memory:** two readings a day apart after the switch.

Tests: unit tests for config, catalog, formats and the queue run without torch, so they also work on the Mac.
Decode tests use real `ffmpeg` and generated files.

## Risks

- **Clients that relied on the silent fallback** will get 404. The logs show only `dummy`, which is now an alias.
- **Clients that parse `error` as a string** will see an object. The router on 10.10.1.50 sends most of the traffic
  and must be checked before phase 5. Also check that it passes `response_format` through: today the service ignores it, so
  a client that already sends `text`, `srt` or `verbose_json` will start getting something other than JSON.
- **GPU 1 memory** is shared with other services: 11.6 GB was free on 2026-12-30. Check again before phases 0 and 4.
- **`gigaam` internals:** the `load_audio` patch depends on the pinned commit. As now, a mismatch must stop startup.

## Progress

- 2026-12-30 · **Phase 1 done**, committed to `dev`, not pushed or deployed. 59 tests pass on orange. The new code, mounted
  into the current prod image on port 5043, gave the same answers as prod in 48 of 48 requests: two synthetic recordings
  (7 s, 41 s) as wav, mp3, webm, m4a; `gigaam`, `gigaam-raw`, `tinyasr`; with and without timestamps.
- Not proven for phase 1: `pip check` and a live run in the rebuilt image (`stt-api-server:phase1`, was still building at the
  commit), and the multilingual model.
- The current prod image has its own tag, `whisper-api:pre-service-v2` (`cfd12085f377`).
- Scratch copy for tests on orange: `~/stt-v2-phase1`, outside the prod checkout.
- 2026-12-30 · **Phase 2 done**, committed to the branch, not pushed. Worktree
  `../stt-api-server-service-layer`, branch `feat/service-layer` from `aa37a21`. 63 new tests (`tests/test_core_*.py`) pass on the Mac and, with the 59 old ones, on orange.
  Old and new adapters gave identical text and `return_timestamps` entries in 260 of 260 requests on real models: 13 files
  (9 synthetic, 4 from the podlodka model folder), all five names, with and without timestamps, language unset and `ru`.
  Two runs of the old code did not differ. A full disk gives `OSError`, not a client error. The old service still starts
  from this branch and transcribes.
- Choices made in phase 2 that phase 3 relies on:
  - Word and segment times are seconds rounded to whole ms; `return_timestamps` must use `round(s * 1000)`, never `int`.
  - `Transcript.segments` is `None` when the backend has no segments of its own: `return_timestamps` then lists words.
  - `Engine.submit` returns a `concurrent.futures.Future`: use `asyncio.wrap_future`; delete the request directory in
    `add_done_callback`, and by hand if `submit` raises. Status codes: `AudioError` 400, `ModelNotFoundError` 404,
    `QueueFullError` and `EngineStoppedError` 503.
  - `config.py` has no global `return_timestamps`, `channel_timeout_s`, `max_concurrent_inference` or
    `longform_threshold_s`; `file_validation` became `max_file_size_mb`. `enabled` is required for every engine.
  - `group_words` also splits at pauses of 1.0 s; the plan gave no number.
- Not proven for phase 2: real recordings (phase 0), files near 25 s, records over 2.5 min, memory on 3-hour files.
- Test copy on orange: `~/stt-v2-phase2` (`bench/compare.py`, `run.sh`). The conda env there has an older `gigaam`, so
  only the container checks real inference.
- 2026-12-30 · **Phase 3: code written.** Verification is in the next entry.
  - Done: old code and `tests/test_all.py` deleted; `app/audio.py`, `api/{routes,errors,formats}.py`, `main.py`, `tasks.py`,
    `log.py`, `history.py`, `server.py`, both configs, requirements, `Dockerfile`, compose, `SCOPED_RULES`. The tests of
    history, device choice and TinyASR language were rewritten in `tests/test_api.py` and `tests/test_core_backends.py`.
  - Not in the layout above: `app/pipeline.py` (upload -> decode -> queue, sync timeout, shutdown), shared by both endpoints.
  - Choices: an upload over the limit gives 413 (was 400); `return_timestamps` acts only on `json`; an async `result` is a string
    for `text`/`srt`/`vtt`; `verbose_json` omits Whisper decoder statistics; its `language` is `""` when the backend reports none
    (v4); `Transcript` got a `language` field; keep-alive is 75 s; no `/docs`.
  - Static `ffmpeg`: BtbN `autobuild-2026-11-30-12-45`, n8.1 lgpl, sha256 in the `Dockerfile`. PCM comparison: next entry.
  - `pip check` in `stt-api-server:phase1` is clean, which closes that open point of phase 1.
- 2026-12-30 · **Phase 3 done**, committed to the branch, not pushed or deployed.
  - The hanging tests: the fixture replaced `importlib.import_module` for the whole process, and `uvicorn` loads its protocols
    through it. The fixture now uses `sys.modules`, and every wait has a limit.
  - The failed image builds: orange loses 15-30% of connections to github.com. Retrying `docker build` is enough; downloads took
    about 35 minutes. Image `stt-api-server:phase3`, `pip check` clean.
  - 96 tests pass in the image (90 on the Mac with the pinned versions, 6 need torch). With the older fastapi 0.111 in the Mac's
    `dev` environment 2 of them fail. The conda environment on orange has no fastapi.
  - Both `ffmpeg` builds give byte-identical PCM on 19 files (wav, mp3, webm, m4a, 3gp, aac, opus, ogg, flac; 8-48 kHz). A 10-12 s
    file takes 30-51 ms instead of 93-126 ms.
  - `bench/compare3.py new` against `bench/old.json`: 260 of 260 identical, all five names.
  - Live on port 5043, GPU 1, `config.orange.json`: 78 of 78 answers equal to prod; aliases, 404, 400, async, all formats and
    the OpenAI SDK 3.76.1 work; 20 parallel requests finish, `/health` answers within 18 ms; on SIGTERM the running job got 200, three
    waiting ones 503, exit code 0.
  - `constraints.txt` got 10 transitive packages after the build. `pip install --dry-run` accepts them, but the image was not
    rebuilt with the final file; phase 4 does that.
  - Review finding, fixed with the user's approval: after an unexpected exception (500) the connection was closed without
    warning, so the next request on it could fail, and the 500 had no CORS header. Such errors are now answered by a middleware in
    `api/errors.py`. Checked live by disabling `ffmpeg` in the test container: 500 with CORS, then 200 on the same connection.
  - Not proven: real recordings (phase 0), files near 25 s, 3-hour files, `video-tools`, multilingual over HTTP, AMR inside 3gp.
  - For phase 6: `whisper.service` (the old conda rollback) cannot start the new code, and `.claude/rules/testing.md` must describe
    running the tests inside the image.
- 2026-12-30 · **Phases 0 and 4 done** on the user's 11 real recordings (4.5-43 min, m4a). Nothing is deployed.
  - The recordings had no short files, other formats or silence. These were cut and re-encoded from them (4-150 s; wav, mp3,
    webm, m4a, 3gp with AAC and AMR, opus, flac; several near 25 s), plus two synthetic silences.
  - Old: code `ac5a30f`, image `whisper-api:pre-service-v2`, port 5044. New: image `stt-api-server:phase4`, built from
    `03cd7e9` with the final `constraints.txt`, `pip check` clean, port 5043. Both on GPU 1, all five models.
  - Two passes of the old code: 580 of 580 identical. Old against new: 517 of 517 identical in text, segments and model name.
    90 more requests hit 9 cuts that came out empty by mistake: the old code gave 500 or an empty text, the new one 400.
  - Median time, old and new, before another load started on GPU 1: `gigaam` up to 16 s 0.35 and 0.17 s, 20-26 s 0.53 and
    0.34 s; `tinyasr` about the same.
  - Passed: aliases, 404, seven refused inputs, all formats, different heads for both GigaAM models, OpenAI SDK 3.76.1, async, 20
    parallel requests (`/health` within 17 ms).
  - Passed with `config.orange.json`: multilingual names give 404; of 75 async requests 66 were accepted and 9 got 503. On
    `docker stop` the running job finished, 64 queued ones failed, exit code 0 after 5 s.
  - Not proven: only 1 of the 8 other recordings was compared in full (43 min, without `tinyasr`), besides three of 9-13 min; 3-hour
    files (dropped by the user); `video-tools`; `srt` and `vtt` in a player; stopping through compose, which the user runs.
  - The user considers 30-50 requests enough for such a comparison.
  - The user set backward compatibility as the only goal here: no checks of `video-tools` or players.
  - Left on orange: `~/stt-v2-phase4` (mode 700) with copies of the recordings and transcripts, and two stopped containers.
- 2026-12-30 · **Router checked** (`server-ai-api` on 10.10.1.50, `~/docker/server-ai-api`, read-only, over ssh; the `-ext`
  instance forwards to the first one).
  - Safe: it already expects `error` as an object (`src/providers/base.py:193`), and sends only `gigaam`, `gigaam-raw`, `tinyasr`.
  - **Incompatible, blocks phase 5:** for `return_timestamps=true` it drops that field and sends `response_format=verbose_json`
    (`base.py:536-538`). The old service ignored it and returned plain `json`; the new one returns `segments`, but without
    `duration_seconds`, `processing_time` and `model`. Proposed fix: add these three fields to `verbose_json` (`app/api/formats.py`).
  - **Open:** it passes the client's `text`, `srt`, `vtt` on and then calls `response.json()` (`base.py:307`), which fails on plain text.
    Before, such clients got JSON. Next step: look in the router's logs for `response_format` values in real requests.
- 2026-12-30 · **Router, continued.** Nothing is deployed; prod and the router were not touched.
  - Logs do not answer the open question: the router runs at `LOG_LEVEL=INFO` and writes form parameters only at debug. Its
    `usage.db` has clients and models, but no `response_format`. The old service does not log it either.
  - Client sources: `lore` (`backend/transcription.py:82-94`) sends only `file` and `model`; `video-tools` calls orange directly by
    default. Not checked, the source is not on the Mac: `dead-internet`, `cir-code`/`code.cir`, `cir-dsh`, `school`, external `panda`.
  - Done: `verbose_json` now also has `duration_seconds`, `processing_time` and `model`, pinned as INVARIANT; `test_verbose_json`
    updated. 90 tests pass on the Mac, 6 need torch.
  - Checked with the router's own `Provider.transcriptions` (`base.py` identical to the deployed file) against port 5043, 4 requests,
    code `03cd7e9` WITHOUT the new fields: `return_timestamps=true` works; `text`, `srt`, `vtt` give the client 502
    `provider_invalid_response`. With the old service the same requests return JSON.
  - Then, with the new `formats.py` on the test stand, 6 requests through the same router class: `duration_seconds`,
    `processing_time` and `model` are present for `gigaam`, `gigaam-raw` and `tinyasr`, 5 s and 25 s files.
  - **Router fixed** in `../llm-api-gateway` (branch `dev`, not deployed): a plain-text answer to `text`/`srt`/`vtt`
    is passed on as text; a JSON answer stays JSON, so it works with the old service too. 817 unit tests and all gates pass.
    Driven locally over HTTP, ext router -> main router -> new service with a stub model: all five formats give 200.
  - **Before phase 5:** deploy the router fix to BOTH instances, `server-ai-api` and `server-ai-api-ext`.
  - Not proven: the fixed router with the new service and a real model; new fields on a file over 25 s; what formats
    the unchecked clients send. After phase 5 a client that asked for `text`, `srt` or `vtt` gets that format, not JSON.
  - The test containers are removed; `~/stt-v2-phase4/src` on orange holds the new `formats.py`.
- 2026-12-30 · **Review of both changes done, no code findings**; committed here and in `../llm-api-gateway` (`dev`), not pushed or
  deployed.
  - Tests: 817 in the router (its `.venv`), 90 here with the pinned FastAPI, 6 need torch.
  - The fixed `Provider` class, run on the Mac against the running old service: `json`, `text`, `srt`, `vtt` and `return_timestamps`
    all return JSON, as before. Against the `gigaam-speakers` pilot (port 5053) `text` returns plain text; the deployed router
    parses every answer as JSON, so it should give 502 there now (not checked on prod).
  - Both router instances run `c2a9091`. Deploying `dev` also ships `8dee789` (non-streaming chat completions for anthropic-type
    models).
  - Before phase 5: merge `dev` into this branch, it is 6 commits behind. The only conflict is `plans/BACKLOG.md`, keep both sides.
- 2026-12-30 · **Router fix deployed to both instances**, `v1.4.0-2-gc538d02` (router commit `c538d02`, local, not pushed). It also
  shipped `8dee789`.
  - Main, 6 requests: `stt/gigaam` with `json`, `srt`, `text` and `return_timestamps` returns JSON, as before; `stt/gigaam/speakers`
    with `text` returns plain text; chat gives 200. Ext, 2 requests through main (`json`, `srt`): JSON.
  - 15 minutes later: every POST on both gave 200 (278 and 5), no restarts. The only errors are the model-list polls of `embedding`
    and `deepseek-anthropic`, which failed before the deploy too.
  - Rollback: `src/` from `c2a9091`, ext first, then main. The router works with the old and the new STT service.
  - Not proven: the new service with a real model through the deployed routers (first check of phase 5); the anthropic chat
    from `8dee789`.
  - **Next:** merge `dev` into this branch (conflict only in `plans/BACKLOG.md`, keep both sides), run the tests, then propose
    phase 5 and wait for the user.
- 2026-12-30 · **Phase 5: switched**, on the user's word. `dev` is merged into the branch (`cfca9af`), the branch into `dev` (`bda868b`,
  pushed). Prod runs `bda868b` since 14:39 UTC with image `stt-api-server:phase4`, retagged `whisper-api:latest`: its build inputs equal
  the merged ones, so nothing was rebuilt. `/health` answered 19 s after the switch began.
  - Tests after the merge: 90 pass on the Mac with the pinned versions, 6 need torch and were not rerun.
  - Direct, real model: 6 of 6 requests equal to the old code in text and segments (webm, mp3, 3gp; three models); `whisper-1`
    and `srt` work; an unknown model gives 404, a non-audio file 400.
  - Through the routers: 5 requests on main, 3 on ext, all 200; `text` and `srt` arrive as plain text, the rest as JSON.
  - After 16 minutes: no restarts, no warnings, 1994756 kB. Only one successful transcription in that time was not ours.
  - Rollback on orange: `git switch -c rollback-v1 ac5a30f`, `docker tag whisper-api:pre-service-v2 whisper-api:latest`,
    `docker compose up -d --no-build`. The routers stay as they are.
  - Not proven: a day of real traffic, memory growth, long files on prod, what formats the unchecked clients send.
  - **Next:** the one-day check (`plans/BACKLOG.md`), then phase 6.
- 2026-12-31 · **Phase 6 done**, before the one-day check, on the user's word: `CLAUDE.md`, `RULES.md`, `README.md`, the rules, the scoped rules
  and the skills describe the new code. Tests in a throwaway container from `whisper-api:latest`: 171 passed. Not run: the image build in
  `/deploy` (rewritten from `plans/speakers-in-service.md`).
