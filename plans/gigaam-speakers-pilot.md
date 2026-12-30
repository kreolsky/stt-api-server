# Pilot `gigaam-speakers`: transcripts with speakers, in a container of its own

**Date:** 2026-12-30 · **Size:** L · **Status:** approved by the user on 2026-12-30; steps 1-5 and the router done

## Intent

- An API client sends a recording to port 5053 on orange and gets the text split into turns by speaker.
- Two answers: `diarized_json` and plain text with turns. API only, no upload page.
- The pilot stands apart from the service. Moving it into the service is separate work, not planned here.
- Ruled out: any effect on prod (5042), stt-v3-live (5043), `feat/service-layer`, `plans/service-layer-v2.md`.
- No real long recording exists yet; that does not block the pilot.

## Read first

- `/Users/serge/Develop/stt-api-server/docs/features/speaker-diarization-concept.md` (untracked, only in the main checkout; do not copy or
  commit it) — sections «Результаты сравнения», «Пилот», «Предлагаемая схема», «API».
- `orange:~/bench/diarization/scripts/bench_fast.py:8` — `shared()`, the speed-up to port; `run()` below it sets the flags
  of the `shared_fp16` variant. Window step 1.0 s.
- `orange:~/bench/diarization/scripts/run_words.py:7` — GigaAM words with timestamps; the head is `e2e`.
- `app/core/gigaam_transcriber.py:114` — the INVARIANT on cuDNN: it leaks host memory per audio length **and per thread**.
- `/Users/serge/Downloads/stt/*.pyannote.txt` — the expected text of the three recordings: a header, then the turns.
- In `../stt-api-server-service-layer` (read only, another session's worktree): `app/audio.py` (the guarded `ffmpeg` call),
  `app/transcript.py` (`Word`), `app/api/errors.py` (error shape).

## Decisions

The user's:

- Container on orange, GPU 1, port 5053, with its own GigaAM and pyannote.
- `POST /v1/audio/transcriptions` with model `gigaam-speakers`, `/health`, `/v1/models`. The user sets up the router name
  `stt/gigaam/speakers`.
- pyannote `community-1`, variant `shared_fp16`. cuDNN is off for GigaAM and on for pyannote; one recording at a time.
- The base image gets its own tag. Commit and deploy only when the user asks.
- No integration at this stage; take the neighbouring session's work into account.

The author's:

- **Place:** everything is in a new directory `pilots/gigaam-speakers/`. It imports nothing from `app/`, which the neighbouring
  session is rewriting. Branch `feat/gigaam-speakers` from `dev`, in its own worktree `../stt-api-server-gigaam-speakers`: the main
  one holds other people's uncommitted edits. Move this plan, untracked when written, into it: two copies would
  drift and block the merge.
- **Code is copied into the image**, not mounted. On orange it is built from `~/gigaam-speakers/`, sent there with `rsync`. The prod
  checkout is not touched: it is mounted into prod, and a `git pull` there would change prod at its next restart.
- **Base image:** tag `gigaam-speakers-base:cfd12085f377` on image `cfd12085f377` (today both `whisper-api:latest` and
  `whisper-api:pre-service-v2`; both names belong to others). It already has Flask and waitress, so the pilot uses them.
- **One worker thread** (`ThreadPoolExecutor(max_workers=1)`) loads the models and does all inference. It is the shared lock,
  and it keeps cuDNN to a single thread. Mark it `INVARIANT:` + `Why:`. `server.py` waits for the load with `.result()` before it opens
  the port, so a failed load ends the process with an error instead of leaving a container that never works.
- **Flags:** a context manager around pyannote sets `cudnn.enabled` and both `allow_tf32` flags as `run()` does, and restores them on
  exit, so GigaAM runs with prod's flags. pyannote itself turns `allow_tf32` off during a call (`utils/reproducibility.py:70`).
- **Decode once, to 16-bit WAV**, 16 kHz mono, for both models. With 16-bit the three source m4a files reproduce the
  reference exactly; with float32, used by prod and by service v2, one or two words differ. Expect that when the pilot moves.
- **`ffmpeg` is the only judge of the format**, with the demuxer and protocol whitelists, `-y`, `-t` and the timeout of the
  neighbours' `app/audio.py`. Its size arithmetic is for headerless float32: here count the WAV frames instead. Limits: 500 MB, 3 hours.
- **One `TemporaryDirectory` per request** holds the upload and the WAV until inference ends, whatever the outcome.
- **Up to 25 s use `transcribe()`, longer use `transcribe_longform(merge_gap=1.5)`**, as prod does.
- **Case at chunk joins stays as the model wrote it** (no `_join_segments`): the reference files were made that way.
- **Unknown `model` gives 404; an absent one means `gigaam-speakers`.** Errors have the OpenAI shape. Both as in service v2;
  the fallback rule in `.claude/rules-scoped/api.md` covers `app/` only.
- **`json`, the OpenAI default, returns `{"text": <turns>}`** so that clients which send no `response_format` also work.
- **`num_speakers`, `min_speakers`, `max_speakers`** are accepted; they come from the concept, section «API».
- **No text is stored or logged.** One log line per request: audio length, time per stage, speakers, host memory.

review: r1 — 12 applied, 0 dropped; r2 — 2, both applied

## Facts measured on orange, 2026-12-30

Throwaway runs in `diar-bench:pyannote`, GPU 1, both models in one process, cuDNN switched for each call.

- The assembly rule below, applied to the saved bench words and turns, gives the three `*.pyannote.txt` character for character.
- Repeated runs are identical. GigaAM takes 1.7-3.0 s and pyannote 2.9-3.6 s per recording.
- Lossy copies against the reference (text = `SequenceMatcher` ratio over words; speaker = share of matched words with the
  same speaker, after the best mapping of labels):

| Format | Text | Speaker | Speakers found (reference 11 / 3 / 12) |
|---|---|---|---|
| mp3 64k | 0.963-0.984 | 0.956-0.996 | 10 / 2 / 11 |
| opus 32k | 0.929-0.962 | 0.969-0.995 | 11 / 2 / 10 |
| 3gp, AAC 32k 16 kHz | 0.935-0.951 | 0.947-0.976 | 11 / 2 / 10 |

- Clips of 1-24 s work with `shared()`, also when shorter than its 10 s window.
- At 0.5 s GigaAM found one word and pyannote no speech, so words without any turns do happen.
- At 0.01 s `transcribe()` raises (`stft`); at 0.1 s it returns no words. Silence gives no words and no turns.
- With no speech pyannote never calls the `embeddings` hook, so the timing code of `run()` raises `KeyError`. Do not port the hook.

## Behaviour

**Assembly** (`turns.py`, no torch). Turns come from `exclusive_speaker_diarization`; the full one gives other text.

1. A word gets the turn with the largest `min(word.end, turn.end) - max(word.start, turn.start)`; the first one wins a tie. A negative
   value is the distance, so a word outside all turns goes to the nearest one.
2. No turns but some words: all words belong to one speaker.
3. Neighbouring words of one speaker form a segment, joined with spaces. Start is the first word's, end is the last word's.
4. Speakers are numbered by first appearance: `A`…`Z`, `AA`… in JSON, 1, 2… in text.

**`diarized_json`**, checked against `TranscriptionDiarized` and `TranscriptionDiarizedSegment` in `openai-python` (main, 2026-12-30):

```json
{"task": "transcribe", "duration": 562.34, "text": "Добрый день. Здравствуйте.",
 "segments": [{"type": "transcript.text.segment", "id": "seg_0", "speaker": "A", "start": 0.42, "end": 1.31, "text": "Добрый день."}],
 "usage": {"type": "duration", "seconds": 562.34}}
```

The concept's example lacks `task`, `duration`, `type` and `id`; the SDK types require them. `text` is all words without labels.

**`text`** is `text/plain; charset=utf-8`: segments as `[MM:SS–MM:SS] Говорящий N: …`, times cut to whole seconds, a blank line between
segments, `H:MM:SS` from one hour on. This is the body of the reference files.

| Input | Answer |
|---|---|
| No speech, or shorter than 0.1 s | 200, empty text and segments; models are not called below 0.1 s |
| Not audio, empty file, playlist, over 3 h, no `file` | 400 |
| Over 500 MB | 413 |
| Other `response_format`; `stream=true`; speaker counts not whole, outside 1-50, or min > max | 400 |
| `known_speaker_names[]` or `known_speaker_references[]` | 400: a client would take `A` for a name it gave |
| `language`, `prompt`, `temperature`, `chunking_strategy` | accepted, no effect |

The cap of 50 speakers protects host memory, which prod shares: pyannote allocates windows × frames × speakers.

Waitress gets 16 threads, so waiting uploads do not block `/health`, which returns `{"status": "ok", "model": "gigaam-speakers"}`.
`/v1/models` has prod's shape (`_model_info` in `app/routes.py`) with one entry.

## Risks

- **Host memory grows** from switching cuDNN. Seen in step 5. If it does, stop and show the numbers; the choices are cuDNN off for
  pyannote (slower) or a scheduled restart, and the user picks.
- **GPU 1 is shared.** About 11.8 GB was free. Check `nvidia-smi` before each start; out of memory gives 500 for that request.
- **The router or a client may time out** before a long recording is done: three hours took 95 s for pyannote alone. Tell the user
  the measured times; the pilot has no async endpoint.

## Order

No step commits by itself. After step 3 offer the commit; after step 5 offer a second one.

1. **Code and tests** in `pilots/gigaam-speakers/`: `audio.py`, `diarizer.py` (port of `shared()`), `engine.py` (worker, both models),
   `turns.py`, `server.py`, `compare.py` (the two measures above, from a saved answer and a reference file), `test_turns.py`,
   `test_api.py` (fake engine: every row of the table above). Tests use `unittest`: the image has no pytest. Comments in Russian. `ruff check` and `ruff format --check` on the directory.
2. **Image.** `Dockerfile` from the pinned tag: `pip install pyannote.audio==4.2.0 -c constraints.txt`, copy the code, and override
   the inherited `CMD` and `HEALTHCHECK` (they point to prod's `server.py` and port 5042). `constraints.txt` is `pip freeze` of
   `diar-bench:pyannote` without the ` @ ` lines. `docker-compose.yml`: project and `container_name` `gigaam-speakers`, `5053:5053`,
   `device_ids: ["1"]`, `restart: unless-stopped`, log rotation, `PYANNOTE_METRICS_ENABLED=0`, `HF_HUB_OFFLINE=1`; read-only mounts of
   `/home/text-generation/.cache/gigaam` at `/root/.cache/gigaam` and of the pyannote weights. Copy the weights without `.git` to
   `/home/text-generation/models/pyannote-community-1`, so that they outlive the bench directory. Build, `pip check`, run
   `python -m unittest` in the image without a port or GPU. `HEALTHCHECK` allows 180 s for loading, as prod does.
3. **`/review`**, then fixes the user approves.
4. **Start on 5053 — only after the user says so.** Check that the port and GPU memory are free, `docker compose up -d`, and confirm
   that prod's `/health` and `StartedAt` have not changed.
5. **Acceptance** (below). Write the numbers into Progress. Add two lines to `plans/BACKLOG.md`: memory after a week of use, with the
   baseline; and the first real recording over an hour.

Removal: `docker rm -f gigaam-speakers`, then its image, tag and `~/gigaam-speakers/`. The repo hook blocks `docker compose down`.

## Not doing

- Anything in `app/`, both configs, the root `Dockerfile` and compose file, `CLAUDE.md`, or the neighbours' worktree.
- Async endpoint, history, upload page, streaming, `srt`/`vtt`, speaker names, separate channels, authorization (prod has none).
- Quality work on speakers: the known mistakes in the concept stay.

## Validation

The agent runs all of it against `http://10.10.1.20:5053` from the Mac and quotes the output.

1. The three m4a files from `/Users/serge/Downloads/stt`, `response_format=text`: `diff` with the matching `*.pyannote.txt`
   is empty once its two header lines and the blank lines at both ends are stripped. `diarized_json` for the same files: 11 / 3 / 12 speakers, 69 / 41 / 70 segments, the same words.
2. mp3, opus and 3gp made from each file with `-b:a 64k`; `-c:a libopus -b:a 32k`; `-c:a aac -ar 16000 -ac 1 -b:a 32k`. `compare.py`:
   text ≥ 0.92, speaker ≥ 0.94, just below the measured minimum. Also one 3gp with AMR-NB, as phones record (`-c:a libopencore_amrnb -ar 8000 -ac 1
   -b:a 12.2k`): it has never been measured, so report its numbers, no threshold.
3. Clips of 0.05, 0.5, 1, 3, 12, 24 and 26 s and 15 s of silence: 200 each. `num_speakers=5` on the 3 s clip: 200 with fewer
   speakers, because pyannote caps the number itself.
4. Every refusal in the table, plus an unknown `model` (404).
5. The OpenAI Python SDK, in a throwaway `python:3.12-slim` container on orange: `create(model="gigaam-speakers",
   response_format="diarized_json")` returns `TranscriptionDiarized` with typed segments; also `text` and no format.
6. Four requests at once: all succeed, `/health` answers in under 1 s meanwhile.
7. Time of each request, and the container's peak GPU memory from `nvidia-smi`.
8. Host memory: `VmRSS` after a warm-up of 20 requests, then every 20 up to 300, mixing the three recordings with clips of random length.
   Pass: under 100 MB of growth over the last 150. This shows no fast leak; a slow one needs the week of use.

Not proven by this: a real recording over an hour, and speaker accuracy, which has no manual markup.

## Progress

- 2026-12-30 · Plan written and reviewed. No code, branch, worktree, image or container exists yet.
- 2026-12-30 · The user approved the plan. Next: step 1. Commit and the start on 5044 still need the user's word.
- 2026-12-30 · Steps 1-2 done in worktree `../stt-api-server-gigaam-speakers` (branch `feat/gigaam-speakers`), nothing committed. Image
  `gigaam-speakers:latest` is built from `orange:~/gigaam-speakers/`; `pip check` clean, 23 unit tests pass in the image. Weights copied.
  The code in `engine.py` and `diarizer.py` has not run on a GPU yet.
- 2026-12-30 · `/review` done: no must-fix in the pilot. The engine skips pyannote when there are no words.
- 2026-12-30 · The user gave the word for step 4 (start on 5044) and asked for more: a new router provider, and the model
  `stt/gigaam/speakers` for keys `lore-dev` and `lore-prod`. Commit still needs the user's word.
- 2026-12-30 13:17 UTC · Step 4 is blocked: session "План service-layer-v2, фазы 0–4" holds 127.0.0.1:5044 (`stt-phase4-old-1`) and GPU 1
  (3.4 GB free) for timing runs, for 1-1.5 hours. It will stop its container itself. No start and no GPU 1 load before that.
- Next: step 4, step 5, then the router. Prod baseline: `StartedAt` 2026-12-28T18:35:07.391782722Z.
- Router: `ssh docker`, `/home/serge/docker/server-ai-api/config/` (the live copy is authoritative, hot reload every 5 s; back up into
  `config/.backups` first). `providers.yaml`: a provider like `transcriber` with port 5053. `models.yaml`: `stt/gigaam/speakers` ->
  `gigaam-speakers`, `is_hidden: true` like its neighbours. `user_keys.yaml`: only `lore-prod` and `lore-dev`. The ext router stays as is.
- Router limits, read in its code, not yet tried: `response_format=text` gives 502 (`_send_once` always parses JSON); `num_speakers`,
  `min_speakers`, `max_speakers`, `known_speaker_names[]` and `stream` are dropped silently (`create_transcription` in `src/api/main.py`).
  `json` and `diarized_json` should pass. Changing the router's code was not asked for.
- 2026-12-30 13:25 UTC · The user moved the pilot to port 5053 and said to start now, without waiting for the neighbours.
- 2026-12-30 · Container `gigaam-speakers` runs on 5053. Validation 1-7 passed: the three m4a match the references exactly (11 / 3 / 12 speakers,
  69 / 41 / 70 segments); mp3, opus, 3gp AAC text 0.929-0.984, speaker 0.947-0.995. AMR-NB (no threshold): text 0.826-0.860, speaker 0.827-0.965,
  speakers 5 / 2 / 6. All refusals as in the table; the SDK returns `TranscriptionDiarized`; four at once took 6.6-24.4 s, `/health` 2 ms.
- Time on orange: 5.5-10.8 s per recording. From the Mac about a minute, all of it upload. GPU 1: 2.5 GB used, 0.9 GB left while the neighbours run.
- Router done: `transcriber-speakers`, `stt/gigaam/speakers`, keys `lore-dev` and `lore-prod`. Backups in `config/.backups/*.20261230-133546-speakers`.
  Tried with both keys: `json` and `diarized_json` 200, another key 403, `text` 502, `num_speakers=2` ignored (11 speakers).
  Lore sends only `model` and reads `text`, so it needs no change.
- Validation 8 was stopped early by the user, who finds 30-40 requests enough: over 260 requests, all 200, RSS went 2411 -> 2478 MB and stayed
  flat for the last 120. Two lines added to `plans/BACKLOG.md`; the temporary recordings on orange are deleted.
- 2026-12-30 · The neighbours finished; GPU 1 has 9 GB free. The pilot stays on 5053.
- 2026-12-30 · Committed on the user's word, not pushed. Next: the deferred checks in `plans/BACKLOG.md`.
