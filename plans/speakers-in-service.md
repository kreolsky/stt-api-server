# Speaker separation inside the service

**Date:** 2026-12-30 · **Size:** L, branch `feat/speakers` from `dev` · **Status:** approved by the user on 2026-12-30, done on 2027-01-01, see `## Progress`

## Intent

- The speaker separation of the pilot (`gigaam-speakers`, port 5053) becomes part of the new service on port 5042.
- Refactoring the architecture is allowed where it makes sense.

## Read first

- `app/engine.py`, `app/pipeline.py`, `app/catalog.py` — whole files; the plan changes all three.
- `app/transcript.py:12` (`Word.join`), `:28` (`Transcript`); `app/api/formats.py`; `app/api/routes.py:42` (`_read_form`).
- `pilots/gigaam-speakers/diarizer.py`, `turns.py` — the code to move; `server.py:109` (`_parse_form`) — refusals to keep.
- `app/backends/gigaam.py:123` — the INVARIANT that cuDNN is off.
- `plans/gigaam-speakers-pilot.md`, section Behaviour — the answer shapes and the assembly rule.
- `.claude/rules-scoped/*`, `CLAUDE.md` and `.claude/rules/testing.md` still describe the code deleted by service v2. Where they differ, the code
  is right. Tests run on the Mac with the pinned versions; those that need torch run on orange in a throwaway
  container of the image, after `pip install pytest` in it.

## Facts, measured 2026-12-30

Throwaway container from `whisper-api:latest` (`eea1b5002b00`) on GPU 1, the pilot's `Diarizer`, three recordings, two copies of each:

| cuDNN | 9.4 min | 12.6 min | 9.5 min | Turns |
|---|---|---|---|---|
| on | 2.9 s | 3.6 s | 2.9 s | reference |
| off | 10.3 s | 13.4 s | 10.2 s | identical |

- The `allow_tf32` flags change neither time nor turns. Peak GPU memory is 1.4 GB (reserved by torch).
- `pyannote.audio==4.2.0` installs into the current image, `pip check` is clean, and it runs with the static `ffmpeg`.
- `cudnn.enabled` is one flag for the whole process.
- A 0.01 s file gives 500 on port 5042 (`gigaam`) and 200 with empty text on 5053. 0.05 s and 0.12 s give 200 on both.
- Three hours took pyannote 95 s with cuDNN on (concept). Off, at the same ratio, it would exceed the 300 s sync limit.

## Decisions

The user's: move the feature into the new service; refactoring is allowed. From the pilot: pyannote `community-1`, variant `shared_fp16`,
the name `gigaam-speakers`, `diarized_json` and plain text with turns. Keeping these transcripts in
history (7) and not waiting for the week of pilot use (8). Everything else below is the author's.

**1. The diarizer is a second engine, not a part of the GigaAM backend.** Both engines get the same PCM file at the same time and work in
parallel; the pipeline joins the words with the turns. GigaAM is not loaded twice, and ordinary requests wait for recognition only.

```text
upload -> PCM -+-> engine gigaam   -> words -+-> assembly -> Transcript.utterances -> format
               +-> engine speakers -> turns -+
```

**2. pyannote runs in a child process.** The parent keeps cuDNN off for GigaAM, the child keeps it on. In one process it is either 3.5 times
slower, or the engines must exclude each other and short requests wait for long recordings. Two more gains: clustering does not hold the
parent's GIL, and an out-of-memory kill of the child does not stop the service. The price: about 1.7 GB of host memory and one small module.

**3. `Engine` stops knowing about transcripts.** `Job` carries `work: Callable[[], T]` and the audio duration (for the log line) instead of `pcm`, `language`, `words`, `options`; `Engine(name,
max_queue)` is one thread plus one bounded queue. `Model.submit` builds the call to the backend. The `Backend` protocol does not change.

**4. A speaker model is a name over another model**, so any backend with word times can get speakers through the config:

```json
"speakers": {
  "enabled": true, "weights_path": "/home/text-generation/models/pyannote-community-1",
  "device_id": 1, "max_audio_hours": 3,
  "models": { "gigaam-speakers": "gigaam" }
}
```

- The section is optional; `config.json` does not get it. Only `gigaam-speakers` is enabled.
- Startup fails on: an unknown base, a name that repeats a model or an alias, an engine called `speakers`, a speaker model as `default_model`.
  Aliases may point to speaker models.
- Diarizer failed to load: the service starts, the names give 404, `speakers` is listed in `failed_engines`. This is the v2 rule for
  non-default engines; the concept says "do not start", which would stop `gigaam` too.

**5. The 3 hour limit stays, for speaker models only** (400 `invalid_audio`), as in the pilot. Clustering keeps a distance for each pair of windows, so memory
grows with the square of the length, on a host shared with other services.

**6. Answers of a speaker model:**

| `response_format` | Answer |
|---|---|
| `json` (default) | `text` holds the turns, as in the pilot (Lore reads it), plus the usual `duration_seconds`, `processing_time`, `model` |
| `text` | the turns |
| `diarized_json` | the pilot's shape, plus the same three fields |
| `verbose_json`, `srt`, `vtt`, `return_timestamps=true` | 400: the message names the accepted formats |

- `num_speakers`, `min_speakers`, `max_speakers`: whole numbers 1-50, min ≤ max, otherwise 400.
- `stream=true` and `known_speaker_names` / `known_speaker_references` (with or without `[]`): 400 for speaker models. For other models all of
  these fields are ignored, as today, even with a bad value: take them from `await request.form()`, not from typed `Form`
  parameters (a file part would fail there too), and check them once the model is known. `diarized_json` with another model: 400.

**7. Expected differences from the pilot:** one or two words (float32 PCM instead of 16-bit), lower case at chunk joins (`_join_segments`),
times in whole milliseconds, a newline at the end of `text`, and 504 for a sync request after 300 s including the queue (async has no limit). History keeps these transcripts for 30 days like all others; the pilot stored nothing. **Confirmed by the user on 2026-12-30.**
On lossy files the float32 difference is larger, see Validation 2 in `## Progress`. The user accepted it on 2026-12-30.
The history record carries the segments with speakers whatever the `response_format`; `Transcript.text` itself is the words without labels.

**8. The transfer does not wait for the week of pilot use** that the concept planned (section «План», item 3): the pilot stays available until step 9.
**Confirmed by the user on 2026-12-30.**

review: r1 — 3 blockers and 12 smaller findings applied, 1 dropped (the map of names stays: the concept asks not to tie speakers to GigaAM); r2 — clean, 4 nits applied

## Layout

```text
app/speakers/__init__.py
app/speakers/assembly.py    Turn, Utterance, assign words to turns, speaker letters   (from turns.py; no torch)
app/speakers/worker.py      child process: start, call, restart                        (no torch)
app/speakers/pyannote.py    Diarizer with the shared embedding pass                    (from diarizer.py; runs only in the child)
```

**`worker.py`.** `multiprocessing.get_context("spawn")`, `Process(daemon=True)`, one `Pipe`. Not `ProcessPoolExecutor`: it stays broken after a
crash. Not `multiprocessing.Pool`: a job of a killed worker never ends.

- The constructor starts the child and waits for "ready" or the load error, which it raises.
- `diarize(pcm, counts)` sends the path and returns the turns; an error in the child arrives as an exception with its traceback text.
- `EOFError` or a broken pipe means that the child died: this job fails (500), the next one starts a new child.
- The parent closes its copy of the child's end, otherwise `EOFError` never comes. The child leaves its loop on `EOFError`, because
  `server.py:62` ends the parent with `os._exit`, which skips the cleanup of `multiprocessing`.
- The child ignores SIGINT. Heavy imports happen in the child only. The function that builds the model is a parameter, so tests pass a stub.
  `spawn` pickles it by module name, so it is a small function in `worker.py` that sets the environment variables and only then imports `pyannote.py`;
  passing `Diarizer` itself would import pyannote in the parent.

**`pyannote.py`.** `cudnn.enabled = True` once at the start, with an `INVARIANT:` + `Why:` that this module never loads in the parent.
`_fast_flags` and the TF32 flags go away. `resolve_device` replaces `.cuda()`. Read float32 PCM instead of WAV. Keep the check
of `embedding_exclude_overlap` and the `WHY:` comments. `PYANNOTE_METRICS_ENABLED=0` and `HF_HUB_OFFLINE=1` are set in the child before
the import. Below 0.1 s return no turns.

**`assembly.py`.** Uses `transcript.Word` and `join_words`. The assembly rule is the pilot's. TinyASR's `join` words need a rule of their own when that
model gets speakers, not now.

**`pipeline.py`.**

- `Submission.future` becomes `jobs: tuple[Future, ...]`. `Pipeline.result(submission)` waits for all of them, cancels the rest when one fails, and
  returns the `Transcript`; `wait` is `result` with the timeout and cancels every job. Both routes use these two.
- INVARIANT to keep: the request folder is deleted when the **last** job no longer reads the file, whatever the client does. That includes
  the case where the first job is accepted and the second queue is full: cancel the first, and delete after it ends.
- A task is `running` as soon as one of its jobs is; `TaskStore.start` takes the tuple of jobs.
- Words are always requested for a speaker model.

**`formats.py`, `errors.py`.** `Transcript` gets `utterances: list[Utterance] | None`. Parameters that do not suit the model raise `ParameterError(param,
message)` → 400 `invalid_parameter`, before the file is decoded.

## Order

1. **Short audio.** Below 0.1 s the GigaAM backend returns an empty `Transcript` without calling the model. Test.
2. **Refactoring without new behaviour:** decision 3 and the `jobs` tuple. In existing tests only the construction of `Engine` and `Job` changes, the
   assertions stay. Compare with prod as in Validation 1 before going on.
   **Stand on orange:** repeat the setup of the stopped container `stt-phase4-new-1` (`orange:/home/serge/stt-v2-phase4/compose.yml`, service `new`): only GPU 1 visible, `127.0.0.1:5043` → 5042, code from
   a separate checkout, config from a separate mounted directory. Do not touch `config.orange.json`: the hook refuses edits of it on the server, and a
   committed edit would move prod. With one visible card use `device_id` 0 for `gigaam` and `speakers`. No `--rm`: the hook takes it for `rm` (`plans/BACKLOG.md`).
3. **`app/speakers/`** with tests: move `test_turns.py`; `worker.py` with a stub model: answer, exception, killed child and restart, exit of
   the child when the parent disappears.
4. **Config, catalog, pipeline, API**, and tests over real uvicorn as in `tests/test_api.py`: every row and refusal of decision 6, one failed job of
   two, a full second queue, timeout, folder deletion, over 3 h. Add `app/speakers/` to `SCOPED_RULES` in `.claude/scripts/agent_hooks.py`.
5. **Image.** `requirements.txt`: `pyannote.audio==4.2.0`. `constraints.txt`: add the pins of `pilots/gigaam-speakers/constraints.txt` that are missing,
   except leftovers of the old image (`accelerate`, `blinker`, `Flask`, `Flask-Cors`, `itsdangerous`, `python-magic`, `regex`, `tokenizers`, `transformers`,
   `waitress`, `Werkzeug`); existing pins win. Correct the comment above `gigaam` in `requirements.txt`: it says pyannote is not needed. Build as `stt-api-server:speakers`, not `whisper-api:latest`. Then `pip check`.
6. **`/review`, then Validation** on the stand of step 2 with the new image and the `speakers` section.
7. **Switch, on the user's word,** and not before the one-day check of v2 in `plans/BACKLOG.md` (2026-12-31 14:40 UTC): a restart would erase its
   baseline. Add the `speakers` section to `config.orange.json`, merge into `dev`, push. On orange:
   `docker tag whisper-api:latest whisper-api:pre-speakers`, `docker tag stt-api-server:speakers whisper-api:latest`, `git pull --ff-only`,
   `docker compose up -d --no-build`. Neither procedure of the `/deploy` skill fits: `restart` keeps the old image, where the service looks healthy but
   `gigaam-speakers` gives 404; `--build` replaces the tested image. Then check that `failed_engines` is empty. The pilot keeps running.
8. **Router, on the user's word.** `ssh docker`, `/home/serge/docker/server-ai-api/config/models.yaml`: `stt/gigaam/speakers` → provider `transcriber`.
   Back up into `config/.backups` first; hot reload takes 5 s. Check with both Lore keys.
9. **After a few days, on the user's word:** remove the pilot container, its images, `~/gigaam-speakers`, the provider `transcriber-speakers` and
   `pilots/gigaam-speakers/`. Delete its two lines from `plans/BACKLOG.md`; carry the check of a real recording over an hour to the service, and
   add a memory check of parent and child. README: the model and its parameters. Close the concept through `/concept`.

Rollback: step 8 back to `transcriber-speakers`; step 7 by `git switch -c rollback-speakers <previous commit>`,
`docker tag whisper-api:pre-speakers whisper-api:latest`, `docker compose up -d --no-build`; before the next pull, `git switch dev`. Until step 9 the pilot is ready to take over.

## Risks

- **GPU 1 is shared:** 9.5 GB was free with the pilot running. Check `nvidia-smi` before steps 6 and 7.
- **Host memory:** the child adds about 1.7 GB; 77 GB is available.
- **A long recording still holds the GigaAM queue** for its recognition time, as it does today.
- **The image build** depends on github.com, which orange reaches badly. Repeat the build.

## Not doing

- Speakers for `gigaam-raw`, `tinyasr`, multilingual; separate channels; speaker names; subtitles with speakers; streaming.
- Changes in the router's code: it still drops `num_speakers`, `min_speakers`, `max_speakers`. Phase 6 (documentation) of service v2.

## Validation

The agent runs it on orange, 30-40 requests per comparison at most, and quotes the output.

1. **Ordinary requests did not change:** `gigaam`, `gigaam-raw`, `tinyasr` on short and long files in wav, mp3, opus, 3gp, new service against port 5042:
   equal text, segments and model name. Repeat a few while a recording is being diarized: same text, and note the time.
2. **Speakers against the pilot on 5053:** three recordings, m4a, mp3, opus, 3gp, `diarized_json`. Both services get the same file; lower-case the
   saved answers, then `compare.py`. Text and speaker ≥ 0.99 for every format, m4a also 11 / 3 / 12 speakers. If a lossy file misses the
   threshold, show the user the numbers and the differing words; do not lower it.
3. **Time:** a 10 minute recording takes no longer than in the pilot (5.5-10.8 s). `/health` under 1 s meanwhile.
4. **Three hours:** one glued file, sync and async; it supports the 3 hour limit. Record time and the memory of parent and child.
5. **Refusals** of decision 6, 0.01 s, silence, `no-such-model`. The OpenAI SDK gets `TranscriptionDiarized`.
6. **Child killed** (`docker exec … kill -9`): this request gives 500, `gigaam` keeps answering, the next speaker request succeeds.
7. **`docker stop` during a speaker request:** it finishes with 200, exit code 0.

Not proven by this: a real recording over an hour; accuracy of speakers (no manual markup); memory over days.

## Progress

- 2026-12-30 · Plan written, reviewed and approved by the user, with decisions 7 and 8. The user approved one commit per step on
  `feat/speakers` (not pushed yet); steps 7, 8 and 9 still need the user's word.
- 2026-12-30 · **Step 1 done.** 91 passed, 6 skipped on the Mac with the pinned versions. Not proven: the real model was not called, so check a 0.01 s
  file on the stand of step 2 (port 5042 gives 500 on it). **Next: step 2**, nothing of it is started.
  - Tests on the Mac: `python3 -m venv <scratchpad>/venv`, then `pip install fastapi==0.170.5 uvicorn==0.58.0 python-multipart==0.0.37 httpx pytest
    -c constraints.txt`. In the `dev` conda environment 2 tests of `tests/test_api.py` fail because of its older FastAPI, not because of the code.
  - Orange, seen this day: `stt-phase4-new-1` is stopped, its image `stt-api-server:phase4` is the same as `whisper-api:latest` (`eea1b5002b00`);
    recordings in `/home/serge/stt-v2-phase4/rec` and `rec2`, comparison scripts `cmp4.py` and `live4.py` beside them. GPU 1 had 9.1 GB free. The prod checkout is at `bda868b`.
  - Read files one at a time: `app/`, the pilot, the tests and the lock files together took about 100k tokens of context.
- 2026-12-30 · **Step 2 done, step 1 proven.** Stand: container `stt-speakers-new-1`, `orange:/home/serge/stt-speakers/` (`compose.yml`, `src`, `cfg`,
  `cmp.py`), port 5043, GPU 1; code goes there by `rsync` of `app/ server.py client.png` into `src/`, then `docker restart`. `cmp.py` against prod: `same 17/17`
  (wav, mp3, opus, 3gp, webm, m4a; 4 s to 12.6 min; three models). A 0.01 s file: 500 on 5042, 200 with `"text":""` on 5043.
- 2026-12-30 · **Step 3 done.** 106 passed, 6 skipped on the Mac. `Utterance` lives in `app/transcript.py`, not in `assembly.py`: otherwise the two modules import
  each other. Not proven: `app/speakers/pyannote.py` has not run yet, that needs the image of step 5.
- 2026-12-30 · **Step 4 done.** 130 passed, 6 skipped on the Mac; models are stubs there. The checks of the form for speaker models are in the new
  `app/api/speakers.py`. The engine's log line now names the engine too, because a speaker request writes two of them.
- 2026-12-30 · **Step 5 done.** Image `stt-api-server:speakers` (`f4f2c06a53b8`, 8.84 GB; prod's is 8.31), built in 37.5 min at about 1 MB/s; `pip check`: no broken
  requirements. It runs on the stand with the `speakers` section on (`device_id` 0; `~/stt-speakers/.env` names the image). First run of the real
  diarizer: `rec1_60s.mp3`, `diarized_json`, ports 5053 and 5043: same 7 segments, speakers, times and text; 0.92 and 1.35 s. 0.01 s: 200, empty text.
  RSS: parent 1973016 kB, child 1676820 kB. **Next: step 6**, `/review` first (`git diff 2a66509..HEAD`), then Validation 1-7.
  - After that build, at the user's request, the `Dockerfile` was changed so that a rebuild does not download everything: torch with CUDA is a layer of its own
    (`requirements-torch.txt`), the other packages use a pip cache mount. A cache mount alone is not enough: BuildKit on orange drops cache mounts over
    1.287 GB after 48 h unused. Not proven: only `docker build --check` passed. The first build with it still downloads everything, and needs disk space:
    `/` on orange had 25 GB free, and below 18.63 GB BuildKit starts to drop its cache. `f4f2c06a53b8` comes from the previous `Dockerfile`.
- 2026-12-30 · **The stand now sees both cards**, at the user's request, as prod will: `gigaam` on GPU 0, `speakers` on GPU 1 (`device_id` 1). Time after warm-up, 60 s / 9.4 min:
  pilot 0.84-0.93 / 5.9-6.0 s; new on one card 0.56-0.61 / 4.3-4.4 s; new on two cards 0.41-0.43 / 3.4-3.6 s. `rec1.m4a` against the pilot: 0.9971 by word and
  speaker, 11 speakers in both, 4 words differ; repeated runs of each service are identical.
  - Builder with its cache on `/home` (approved by the user): container `stt-buildkitd` (privileged, storage `/home/serge/buildkit`, limit 100 GB), scripts
    `builder.sh`, `build-test.sh` in `~/stt-speakers`; use it as `docker buildx build --builder stt`. No Docker image or layer was deleted, the user wants them kept.
- 2026-12-30 · **Step 6, review done:** no must-fix findings. Two fixes in `99a6f78`, approved by the user: a speaker model over a disabled engine stops the start
  (over a failed one: a warning); the second pip step in the `Dockerfile` no longer includes torch, because pip downloads direct-URL wheels again (531 MB) even when
  they are installed. 132 passed, 6 skipped on the Mac. `app/` on the stand is at `99a6f78`; its `Dockerfile` is **not**, on purpose: the first build was still running.
- 2026-12-30 · **Step 6, Validation, in progress.** Scripts and answers: `orange:~/stt-speakers/val`, run with `~/.miniconda/envs/whisper-api/bin/python`.
  - **1, first half: passed**, `cmp.py`: `same 17/17`. The repeat during a diarization is not done.
  - **2: threshold missed by 6 of 12 files; the user accepted the differences on 2026-12-30, float32 stays.** Text / speaker, speakers new/pilot. m4a: 0.9987/0.9983 11/11, 0.9933/0.9983 3/3, 1.0000/1.0000 12/12.
    mp3: **0.9839**/0.9957 11/12, **0.9288**/0.9974 2/2, 0.9942/0.9975 11/11. opus: 0.9975/0.9992 10/10, **0.9870**/1.0000 2/2, 0.9992/1.0000 9/9.
    3gp (AMR 12.2k): **0.9506/0.9883** 5/5, **0.9566**/0.9961 2/2, **0.9615/0.9469** 8/7. Cause: float32 PCM against the pilot's 16-bit. The same 16-bit WAV of each of the
    six files gives equal text on both services (1.0000; for the 3gp ones speakers too, 1.0000), and the text of the new service on the original files equals prod's `gigaam`
    (1.0000). So this branch did not cause it; decision 7 ("one or two words") underestimates it for lossy files. Which of the two texts is better is not known.
  - **3, partly:** a 9.4-12.6 min m4a took 3.7-4.5 s, the pilot 6.2-8.7 s (a build was downloading meanwhile). `/health` during a request is not measured.
  - GPU memory after these runs: stand 1590 MiB on GPU 0 and 1708 MiB on GPU 1, prod 1786 MiB on GPU 0. Not a peak and not on long recordings.
- 2026-12-30 · **Step 6, Validation 1-7 done** (`val4.py sync|async`, `val5.py`, `sdk.py`, `val6.sh`; `long3h.m4a` is eight real recordings glued, 10790 s).
  - **1, second half, and `/health` of 3:** during the diarization of the three hours, `gigaam`, `gigaam-raw`, `tinyasr` on wav, mp3, opus, 3gp gave the text and segments of prod, 4 of 4,
    in the same time (0.14 / 0.15, 0.18 / 0.19, 0.37 / 0.38, 0.60 / 0.60 s). `/health`: 419 calls in both runs, 0.015 s at most.
  - **4:** sync 200 in 108.5 s, async `completed` in 101.8 s; 805 segments, 16 speakers, 22832 words, segments equal. GPU 0 (parent): 1590 MiB before and at the peak. GPU 1 (child): 1708 -> 3058 MiB, and it
    keeps them. RSS peak: parent 2680 MiB, child 3659 MiB (2018 and 1807 between the runs). The peaks were sampled every 0.5 s.
  - **5:** every refusal of decision 6 as planned; 0.01 s and silence: 200, empty text; `no-such-model`: 404. `openai` 3.76.1 returns `TranscriptionDiarized`.
  - **6:** the request with the killed child: 500 after 4.9 s; `gigaam` 200 (4.5 s: it waited for the recognition of that same 43 min recording); the next speaker request: 200 in 7.7 s, a new child included.
  - **7:** `docker stop` during a 43 min speaker request: 200 after 15.9 s, stopped in 12 s, exit code 0. The stand is running again.
  - Not proven: a full queue and the 504 on the real service (stubs only), speaker accuracy on the glued file, memory over days.
- 2026-12-30 · **Test build with the `stt` builder:** the first one (`~/stt-speakers/build-test.log`) was still downloading the CUDA base image at 18:52 UTC; nobody has started the
  second one. After `=== BUILD OK`: `mv build-test.log build-test-1.log`, copy the `Dockerfile` of the branch to `src/`, append `# проверка кэша` to `src/constraints.txt`,
  run `./build-test.sh > build-test-2.log 2>&1`, then remove that line. Expected: the torch layer is CACHED, no `Downloading` of torch, the other packages come from the pip
  cache. Then propose to the user how to build the prod image with `stt`.
- 2026-12-30 · **The second build is queued, do not start it by hand.** `val/chain.sh` runs on orange under `nohup`: it waits for `=== BUILD OK`, renames the log to `build-test-1.log`, puts the
  `Dockerfile` of the branch into `src/`, runs the second build into `build-test-2.log` and restores `src/constraints.txt` (copy: `val/constraints.orig`). The end is a line `CHAIN: ...` in
  `val/chain.log`. At 19:01 UTC the first build was downloading the CUDA packages of torch. **Left in step 6:** read the result, then propose how to build the prod image with `stt`.
  The image tested in Validation, `f4f2c06a53b8`, comes from the older `Dockerfile`; an image from the new one has not run yet.
- 2026-12-30 · **Step 7 approved by the user, with conditions:** not before 2026-12-31 14:40 UTC, and only if the one-day check of v2 (`plans/BACKLOG.md`) is clean; if it shows a leak or errors, stop and ask.
  The image for prod is the validated `f4f2c06a53b8`, not one from the new `Dockerfile`: the code is mounted, so a new image is needed only when the packages change. After the switch, besides `failed_engines`,
  send a real recording to `gigaam-speakers` and to `gigaam`. Steps 8 and 9 still need the user's word.
- 2026-12-30 · **Cache of the `stt` builder proven, step 6 finished.** First build: 18:30-19:33 UTC. Second, with the `Dockerfile` of the branch and a changed `constraints.txt`: 3 min 35 s with one failed attempt, the successful
  attempt 68 s. In `build-test-2.log`: `RUN pip install --no-cache-dir -r requirements-torch.txt` → `CACHED`; no `Downloading` line at all, 209 `Using cached`. The test line is gone from `src/constraints.txt`.
  - The failed attempt: `Failed to connect to github.com port 443 after 134949 ms`, the clone of GigaAM. pip clones it again whenever `requirements*.txt` or `constraints.txt` change; the cache does not help, so keep the retries.
  - The new image against `f4f2c06a53b8` (`val/freeze`, built on top of the cache, not loaded into Docker): `pip freeze --all` equal, 134 of 134 lines; `pip check` clean; the same ffmpeg release; `libtinyasr.so` finds its libraries.
    Not proven: the service has not run in the new image, neither GPU nor recognition.
- **Building a prod image with `stt` (proposal, for the next change of packages; step 7 does not need it):**
  1. In a clean checkout of the commit: `docker buildx build --builder stt --progress=plain --load -t stt-api-server:<date> .`, repeated on failure as `build.sh` does. A new tag each time, never `whisper-api:latest` directly: the build must not replace a tested image.
  2. Before `--load`, look at `df -h /`: the image adds about 5.9 GB there, more while it is being loaded. On 2026-12-30 24 GB were free, so about 18.5 GiB would remain, under the 18.63 GiB where Docker's own BuildKit starts to drop its cache.
     The user wants the layers kept: ask first.
  3. On the stand (`STT_IMAGE` in `.env`): `pip check`, `pip freeze` against the running image, empty `failed_engines`, `cmp.py` against prod (17/17), one speaker recording against the saved answer, the 0.01 s file, `docker stop` with exit code 0.
     If the packages differ in torch, pyannote or gigaam: the whole Validation.
  4. Tag the old image for rollback, the new one as `whisper-api:latest`, `docker compose up -d --no-build`.
  - The builder reads `~/stt-speakers/buildkitd.toml`: do not delete that folder with the stand. `docker compose --build` without `--builder stt` uses the ordinary builder, where the torch layer is not cached.
- **Next: step 7** on the conditions recorded above.
- 2026-12-30 · **Step 7 done**, 19:41 UTC; the user lifted the wait for the one-day check of v2. Last reading of v2: 2133276 kB after 5 hours (1994756 at the start); the only errors were two 500 on our own 0.01 s test files.
  Its log: `~/stt-speakers/val/v2log/prod-v2.log`. `dev` = `ffaf084`, image `f4f2c06a53b8`, rollback tag `whisper-api:pre-speakers` (`eea1b5002b00`). Healthy after 17 s, `failed_engines` empty.
  On prod: `rec1.m4a`, `diarized_json`: 200 in 4.4 s, 69 segments, 11 speakers, equal to the stand; `gigaam` and `tinyasr` on m4a, mp3, opus, 3gp, wav: 10 of 10 texts equal to the stand; 0.01 s: 200; `srt` with speakers: 400.
- 2026-12-30 · **Step 8 done**, 19:47 UTC, on the user's word: `stt/gigaam/speakers` → `transcriber`. Backup: `config/.backups/models.yaml.20261230-194737-speakers-service`. Both Lore keys: 200 in about 0.4 s on 60 s of audio, seen in the
  prod log; the pilot got nothing. Not checked: a recording sent from Lore itself.
- **Next: step 9** after a few days, on the user's word. The one-day memory check is in `plans/BACKLOG.md`. The stand `stt-speakers-new-1` is stopped, not removed, at the user's request; `docker start stt-speakers-new-1` brings it back.
- 2026-12-31 · **Pilot stopped, not removed**, on the user's word: only the service on 5042 stays. Before that: no requests to the pilot since step 8, no router model points at it.
  `docker stop gigaam-speakers` (exit code 137: it did not finish within 10 s). GPU 1: 17793 -> 15274 MiB. Then `rec1.m4a` on 5042 with `include[]=emotion`: 200 in 6.4 s, 69 segments, 11 speakers, 61 rated, segments equal to the saved answer.
  Rollback of step 8 now needs `docker start gigaam-speakers` first. **Left of step 9:** the container, its images, `~/gigaam-speakers`, the provider `transcriber-speakers`, `pilots/gigaam-speakers/`.
- 2027-01-01 · **Step 9 done**, on the user's word. Memory check first: 23.5 h after the start the parent is at 3249248 kB (was 3241876), the child at 1723628 (was 1723156); no restarts, no 5xx. At most 125 responses in that time.
  Removed: container `gigaam-speakers`, images `gigaam-speakers:latest` and `gigaam-speakers-base:cfd12085f377` (only a tag, the image stays as `whisper-api:pre-service-v2`), `~/gigaam-speakers` (identical to git), `pilots/gigaam-speakers/`,
  the provider `transcriber-speakers` (backup `config/.backups/providers.yaml.20270101-070019-pilot-removed`). Afterwards `rec1.m4a` on 5042: 200 in 3.5 s, 69 segments, 11 speakers, equal to the saved answer. The pilot is no longer a rollback.
  Then, on the user's word: containers `stt-phase4-old-1`, `stt-phase4-new-1`, images `stt-api-server:phase1`, `phase3`, `phase4`, `whisper-api:v3-rollback`, `pre-speakers`, `pre-service-v2`. The image rollbacks above no longer work.
  Last: container `stt-speakers-new-1` (`compose.yml` in `~/stt-speakers` creates it again), images `diar-bench:*`, `~/stt-v2-phase1`, `-phase2`, and all of `~/stt-v2-phase4` except `ref`, `rec`, `rec2`.
  **Keep on orange:** `~/stt-v2-phase4` (`cmp.py` and `val/` of the stand read the recordings there), `~/stt-speakers` with `test-audio` (the only copy of the `test_sound_*` files), `stt-buildkitd`; for the ultrasound experiment
  `stt-uzi-test`, `whisper-api:pre-tinyasr`, `~/vocab-bias` and the router provider `transcriber-uzi`.
