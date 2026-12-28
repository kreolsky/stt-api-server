# TinyASR backend: serve `stt/tg`, retire `gigaam-multilingual`

**Date:** 2026-12-28 · **Status:** phases 1-2 done, **start at Phase 3** · **Size:** M
**For:** a separate release session. Everything needed is in this file.

## Goal

1. New backend `tinyasr` (TelegramMessenger/TinyASR, pack `en-ru-uk`) in this service.
2. It runs in prod on orange, next to `gigaam`.
3. Clients reach it through the router as `stt/tg`.
4. `gigaam-multilingual` is switched off on orange, which frees about 1.9 GB on GPU 1.

## Decisions

Made by the user:
- `gigaam-multilingual` ("big") goes off; the new model is `stt/tg`.
- No quality benchmark before rollout. Quality against GigaAM is therefore **unmeasured**;
  do not describe `stt/tg` as better or worse than anything.
- Never build or run TinyASR on the user's Mac. Use `gray` for tests, orange for prod.

- After the switch-off, `stt/gigaam/big` and `stt/gigaam/big/raw` return an **error**. No redirect to
  another model: delete both names from the routers.

Proposed defaults, change if the user objects:
- **Language:** a supported `language` in the request wins. Missing or unsupported: detect with
  `tinylid` among en/ru/uk. No speech detected: `ru`.
- **No paragraph splitting** (`tinypar`): it puts newlines in the text, which GigaAM never does.
- **`prompt` and `temperature` are ignored**, as in GigaAM. The library supports context biasing; later.

## Facts

### Library
- Source `github.com/dkaraush/tinyasr`, pin **`39021c5372df3d311c9968583c60331e03ab097b`** (2026-12-23).
  That commit broke the API (exactly one language per recognition), so never track HEAD.
- CPU only, Rust, no dependencies. The manifest has no `cdylib`, but
  `cargo rustc --release --features c-api --crate-type cdylib` yields `libtinyasr.so`.
- The contract is the header `include/tinyasr.h` (and `tinylid.h`) at the pinned commit. Read it first.
- GPL-3.0-or-later. Fine for internal use; do not vendor its source into this repo.
- Built with `panic = "abort"`: a Rust panic kills the whole process, GigaAM included. Accepted:
  Docker restarts the container.
- Not using the PyPI package `tinyasr`: it is third-party, built on the older language API, and
  rejects files with discontinuous timestamps.

### Models
HF repo `TelegramMessenger/TinyASR`, revision `7a22af6ecb5b28aab96afb92be6b528b079a4d7d`, folder `models/`.
`tinyasr_load_file` needs them **unpacked**.

| File | sha256 of the `.gz` |
|---|---|
| `en-ru-uk.tzf.gz` | `5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53` |
| `silero_vad.onnx.gz` | `4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13` |
| `tinylid.bin.gz` | `40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876` |

### Measured on gray (Ryzen 5 5600U, 4 cores, synthetic voices, Python 3.12 + ctypes)
- ru, uk, en and Russian with English terms: correct text, punctuation, numbers as digits.
- 10 s of audio: 0.49 s on 1 thread, 0.22 s on 4. A 412 s file: 14.5 s and 6.7 s.
- Process memory: 66 MB after load, 107 MB after the 412 s file.
- **Speech starting at sample 0 can lose its first word** ("Привет!" vanished). 0.1 s of leading
  silence was enough to fix it.
- **A wrong but supported language loses text silently:** Russian audio with `en` gave an empty
  string, English audio with `ru` lost its first sentence.
- `tinylid` was right on 4 of 4 clips in 0.04-0.11 s and reported no speech on silence.
- Speed on orange is **unknown**: its Xeon E5-2680 v4 is also AVX2 without VNNI, but older.

### Traps in our own code
- `TranscriptionService` resolves language as `params["language"] or model_config["language"] or "en"`.
  Without `"language": "auto"` in the model config, every request would arrive as `en`.
- `ModelManager` skips a model that fails to load, and `resolve()` answers an unknown name with
  `gigaam` and HTTP 200. **The response field `model` is the only proof that TinyASR answered.**
- `discover_transcribers()` imports every backend at startup and in tests, so the `.so` must be
  loaded in the constructor, not at module import.
- The registry key must equal the config name: `@register_model("tinyasr")` and `models.tinyasr`.

## Phases 1-2: done 2026-12-28

Code: `app/core/tinyasr_transcriber.py`, `Dockerfile` build stage, `config.orange.json` (`tinyasr`
added, `gigaam-multilingual` still loaded), owner lookup in `app/routes.py`, tests, docs. `/review`
found nothing that must be fixed.

Checked on gray, no network, Ubuntu 24.04, synthetic voices:
- The real service over HTTP with only `tinyasr` loaded: wav, mp3, opus, 3gp returned 200 and
  `"model":"tinyasr"`; a file of random bytes returned 400 from the validator.
- The class itself: correct text for ru, uk, en and mixed; language `ru`, `de` and missing; first
  word kept when speech starts at sample 0; silence gives `""`; a broken file raises at once.
- 10 s of audio in 0.4 s, 412 s in 7.3 s (4 threads). Memory levels off at 190-227 MB over 60 long files.
- The Rust stage builds from `rust:1.100.1-bookworm`; its `.so` is byte-identical to the tested one.

Not checked: the test suite with torch (52 passed on gray, the 7 failures all need torch), the
complete image build, speed on orange, TinyASR next to GigaAM in one process, quality on real speech.

Known behaviour: a client that sends `language=en` with Russian speech can silently lose text.
GigaAM (`stt/gigaam`) ignores the parameter, so this may first show up on `stt/tg`.

## Phase 3: deploy to orange, both models running

1. The code is committed locally on `dev`; push it (needs the user's go-ahead). On the server: `git status` first, then
   `git pull --ff-only`. Run the test suite there (`.claude/rules/testing.md`).
2. **Done 2026-12-28:** the three models are unpacked in `/home/text-generation/models/tinyasr/`,
   sha256 verified, visible inside the running container.
3. Keep a rollback image: `docker tag whisper-api:latest whisper-api:pre-tinyasr`.
4. Record the current state: `VmRSS` (backlog item 1) and one saved `gigaam` answer for comparison.
   Readings of 2026-12-28 ~11:00 and 12:32 UTC: 6411676 kB both times, against the 5605740 kB baseline, same container start.
   Also on 2026-12-28 12:32 UTC: server tree clean at 1f02aa8 on `dev`, 55 GB free on `/`, where images live.
5. **`docker compose build` while the old container keeps serving.** This reinstalls all Python
   packages (about 5 GB): `requirements.txt` gained PyYAML after the current image was built.
   Compare `pip freeze` between the old and new images; stop and report if anything besides
   PyYAML changed.
6. `docker compose up -d`. This interrupts running requests and drops `/async` tasks. It is also
   the first prod start of the vocabulary code from 3bb1e8a (backlog item 2).
7. Verify, quoting output:
   - `/health` lists `tinyasr`, `gigaam` and `gigaam-multilingual`.
   - A real recording with `model=tinyasr` returns `"model": "tinyasr"` and sensible text. Repeat
     for mp3, opus and 3gp, and for one long file; note `processing_time`.
   - `gigaam` still gives the answer saved in step 4.

**Rollback:** `git revert` + push, `git pull --ff-only` on the server,
`docker tag whisper-api:pre-tinyasr whisper-api:latest`, `docker compose up -d`.

## Phase 4: router, then switch big off

Routers live on `ssh docker`: main `/home/serge/docker/server-ai-api` (8777), ext
`/home/serge/docker/server-ai-api-ext` (8778). Configs are edited on the host and hot-reload; an
invalid one keeps the old config live. Do this only after Phase 3 passes, otherwise `stt/tg` would
silently return GigaAM text.

1. Back up `models.yaml` and `user_keys.yaml` of each router outside `config/`. `user_keys.yaml`
   holds secrets: keep the copy's permissions tight and never print the file.
2. Main, `config/models.yaml`:
   ```yaml
     stt/tg:
       provider: transcriber
       provider_model_name: tinyasr
       is_hidden: true
   ```
   In the same edit delete `stt/gigaam/big` and `stt/gigaam/big/raw`.
3. Ext, `config/models.yaml`: the same entry with `provider: main`, `provider_model_name: stt/tg`;
   delete `stt/gigaam/big`.
4. `user_keys.yaml`: a key with a non-empty `allowed_models` cannot use `stt/tg` until it is listed.
   Seven restricted keys in main and two in ext allow `stt/gigaam/big`; propose granting `stt/tg` to
   the same keys and confirm with the user. The key ext uses for main must allow it too.
   Remove `stt/gigaam/big` from every list, otherwise each reload logs an unknown-model warning.
   Never leave a list empty: an empty `allowed_models` means no restriction.
5. Verify through 8777, then 8778, with a real file: `.model` is `tinyasr` for `stt/tg`; `stt/gigaam`
   is unchanged; `stt/gigaam/big` and `stt/gigaam/big/raw` return an
   error, not a transcript (quote status and body); a key without the grant is refused.
6. Check the service log for `gigaam-multilingual` requests that arrive after step 5. Those clients
   call orange directly, and after the switch-off `resolve()` would answer them with `gigaam` and
   HTTP 200, not an error. If there are any, stop and ask the user. Do not make unknown models fail
   in general: OpenAI SDK clients send `whisper-1` and rely on the fallback.
7. Switch big off: in `config.orange.json` remove `gigaam-multilingual` from `loaded_models` **and**
   delete the `gigaam-multilingual-raw` alias, which would otherwise log an error at every start.
   Keep the `gigaam-multilingual` section and the weights for rollback. Commit, pull, restart.
8. Verify: `/health` lists `gigaam`, `gigaam-raw`, `tinyasr`; `nvidia-smi` shows GPU 1 released;
   one request per remaining model. Then fix the stale "both GPUs" and `loaded_models` mentions in
   `docker-compose.yml` (comment only), `README.md` and `CLAUDE.md`.

**Rollback:** restore the router backups; for step 7, revert the commit and restart.

## Finish

- Close or re-date the two backlog items: the Phase 3 restart resets the memory baseline.
- Delete `gray:/home/serge/tinyasr-smoke.VpoQuc` and the images `rust:1-slim-bookworm` and
  `python:3.12-slim-bookworm` pulled there for the smoke test.
- State in the final report that quality on real speech was not measured against GigaAM.
- Delete this plan in the last commit; git keeps the history.

## Not doing

- Rewriting the service in Rust. Revisit only if TinyASR replaces GigaAM entirely.
- Streaming, paragraph splitting, context biasing, running TinyASR in its own process.
