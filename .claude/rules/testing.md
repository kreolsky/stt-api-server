---
alwaysApply: true
---

# Testing

`tests/` — config, engines, backends, audio, API, speakers, emotion. Models are replaced with stubs; `ffmpeg` is real.

## Where tests run

**On orange, in a throwaway container from the prod image**, so the library versions are those of prod:

```bash
ssh orange 'cd /home/text-generation/servers/whisper-api && \
  docker run --rm -v "$PWD":/app:ro -w /app whisper-api:latest sh -c \
  "pip install -q --root-user-action=ignore pytest httpx && python -m pytest tests -q -p no:cacheprovider"'
```

Baseline 2027-01-01: `189 passed in 26.55s`. The container gets no GPU and loads no weights. The conda env `whisper-api` on
orange is the old runtime: it cannot run this code.

**Trap: this runs the code checked out ON THE SERVER, not your working tree.** Push and
`git pull` on the server first, or you are testing the previous commit and will draw the
wrong conclusion. Verify with `git log --oneline -1` on the server when a result surprises you.

On the Mac, before a push (needs `ffmpeg`; a venv outside the repo):

```bash
python3.12 -m venv <venv>
<venv>/bin/pip install pytest httpx numpy fastapi==0.170.5 uvicorn==0.58.0 python-multipart==0.0.37
<venv>/bin/python -m pytest tests -q     # 183 passed, 6 skipped: no torch
ruff check app/                          # lint
ruff format --check app/                 # formatting (the hook normally handles this)
```

## A green test is not evidence

A test written from the implementation, by its author, asserts what the code already does.
Our suite has no real model, so passing means "the stubs agree with themselves" — it
does not mean transcription works. Hence the reality-facing acceptance rule in `workflow.md`.

* **Assert over the DERIVED source, not a literal.** Walk the real thing —
  the fields of `ServiceConfig`, the app's routes, `_RENDERERS` —
  so the assertion binds two components and covers the next member. A literal in the test
  mirroring a literal in the code drifts WITH it and never fails.
* **A test with no failing branch is not a test.** `if x: assert A else: assert B` passes on
  every outcome. If unsure which branch runs, print it once, then assert that one
  unconditionally.
* **Test the input that must be REFUSED.** A validator exercised only with valid audio is
  untested — half the point of `decode()` is the file it rejects.
* **Verify with a different tool than you built with.** curl-ing your own endpoint the way
  you wrote it proves your path, not the one the OpenAI SDK client actually sends.
* **Never modify an existing test to make failing code pass.**

## Manual verification

For anything touching audio or inference, tests are not sufficient. Run a real transcription
against the running service and quote the output:

```bash
curl -s -X POST http://10.10.1.20:5042/v1/audio/transcriptions \
  -F "file=@test.wav" -F "model=gigaam"
```

Cover the formats the change could plausibly affect (wav / mp3 / opus / 3gp) — the audio
pipeline has a history of per-format breakage.

**Load, soak and memory runs: 30-40 requests, never 100 or more.** This holds for the validation section of a plan too.
Why: on 2026-12-30 a 320-request memory run was stopped by the user; growth had already settled, and the service has
about 5 users. A slow leak goes to `plans/BACKLOG.md` as a deferred check with a baseline, not into a longer run.
