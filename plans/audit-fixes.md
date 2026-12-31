# Fixes from the audit of 2026-12-31

Size L: five independent fixes in `app/backends`, `app/speakers`, `app/engine.py`, `app/catalog.py`, configs and docs. Branch
`feat/audit-fixes` from `dev`.

## Intent

- Recognition with GigaAM and rating of emotions answer faster.
- Normal and raw text both stay available, each through its own model name; one request needs only one of them.
- The leftovers and the misleading behaviour found by the audit are gone.
- Ruled out by the user: the web client, it will be redone separately.

## Read first

- `app/backends/gigaam.py:103-164` — the constructor with `_patch_load_audio()`, and the INVARIANT about both heads.
- `app/engine.py:64-134` — `submit`, `_forget` (a cancelled waiting job leaves the queue at once), `_run` (the log line).
- `app/catalog.py:45-68` — `EmotionRating`, which waits for the two other jobs inside the engine thread.
- `app/catalog.py:113-127, 159-179` — `ConfigError` always stops the start; any other error only skips an engine that is not the default one.
- `app/speakers/emotion.py` — whole file, 98 lines.
- `app/backends/device.py` — whole file, 59 lines.
- `.claude/rules-scoped/transcribers.md` — backend contract, concurrency, devices.
- In the image, `/opt/venv/lib/python3.12/site-packages/gigaam/model.py` — `_LongformASR._decode_head`, `GigaAMDualASR._decode`.

## Decisions

By the user:

1. All findings of the audit go into this one epic, except the web client. The user had been told that batches move the
   probabilities of emotions in the third decimal, and that a wrong `device_id` would stop the start, `config.json` included on a
   machine with one GPU. Decision 5 is milder than that.
2. Both heads stay, `raw` through its own model name (`gigaam-raw`).

By the author:

3. **One head per request.** Today `GigaAMDualASR._decode` decodes every head and `gigaam.py:162` drops one. The backend
   replaces `_decode` on its model instance with a method that calls the library's `_decode_head` for the requested head only and returns
   `{head: result}`. Both callers in the library, `transcribe` and `transcribe_longform`, accept a dict with one head. The head
   travels in an attribute set at the start of `transcribe`: all calls come from one thread (`base.py`). Both heads stay in memory.
4. **Emotion in batches of 8.** The WHY at `emotion.py:72` (padding would change the mean) stops being true when the mean is taken over
   real frames only. Batches are formed from fragments of the whole request sorted by length.
5. **Wrong `device_id`.** A value that is not an integer is a `ConfigError`. An index with no such GPU is a `RuntimeError`, so the existing
   rule for a failed load applies: the default model's engine stops the start, any other one is listed in `failed_engines`. One lost GPU must
   not stop the models on the other. On prod this also covers speakers and emotion: without GPU 1, `speakers` becomes a failed
   engine and emotion is not loaded (`catalog.py:130`); today both move to GPU 0. `config.json` stays as is: with one GPU the service starts without `gigaam-multilingual`. No CUDA
   still means MPS, then CPU; a missing `device_id` still means 0.
6. **Waiting moves from `EmotionRating._rate` into `Engine`**: `Job` gets `after`, the futures it needs. Only the engine can log
   the wait apart from the work, and tell another job's failure from its own.

Measured on orange, GPU 0, rec1 (562 s): both heads 1.51 s, one head 1.01 s; first 20 s of it: 0.197 and 0.120 s; the text, words and
segments are equal. 70 fragments: one by one 2.28 s, by 8 0.44 s, by 16 0.45 s; largest difference 0.003, top emotion equal in all 70.
Not measured: head `raw`, `multilingual_v2_rnnt`, fragments cut by real speaker turns.

review: r1 — 4 blockers, 1 drift, 1 contradiction and 4 nits, all applied; r2 — 1 contradiction and 1 nit, both applied

## Risks

- **`concurrent.futures.wait()` hangs forever on a job cancelled while waiting**: it wants `CANCELLED_AND_NOTIFIED`, and `_forget`
  drops the job before anyone notifies. Use `future.exception()`: it does not hang on plain `CANCELLED`, it **raises** `CancelledError`, which is an `Exception`. Catch it as
  that dependency's failure; escaping from `_run`, it would kill the engine's only thread. Guarded by
  `test_timeout_releases_the_waiting_rating`.
- A new `gigaam` version renames `_decode` or `_decode_head`: the constructor must fail, as `_patch_load_audio` does. A silently unused
  patch would only cost speed, so nobody would notice.
- Removing the MPS workaround cannot be checked on orange. If MPS breaks, the load fails with an error from `torch.distributed`.
- The deploy restarts the container, and the memory check in `plans/BACKLOG.md` needs a day without restarts. See step 7.

## Order

Each step ends with `ruff check app/`, `ruff format --check app/` and the tests on the Mac (`testing.md`). Until step 2,
`ruff format` rejects `device.py`: that is today's state.

1. **Start.** Create the branch. Commit this plan, and delete from `plans/BACKLOG.md` the five `audit` lines of 2026-12-31 it takes (heads,
   emotion batches, `device_id`, emotion log, leftovers). The web client line stays.

2. **Strict `device_id`** (`app/backends/device.py`). New signature `resolve_device(device_id: int) -> torch.device`; three callers:
   `gigaam.py:124`, `emotion.py:40`, `pyannote.py:27`. An index outside `0..device_count-1` raises `RuntimeError` naming the index and the
   number of GPUs. In the `GigaAMBackend` constructor, `check_type` the value before the heavy imports; the default 0 for a missing
   key moves there too. Delete the MPS workaround (its TODO
   says torch 2.5, we run 2.11). Rewrite the docstring in the style of the other modules.
   Tests: `test_resolve_device` (`test_core_backends.py:187`) asserts the old fallback, so its cases 5 and -1 become refusals, `True`, `"1"` and
   the missing key move to a test of the constructor, and the rest pass an `int`; keep the CPU case as
   `resolve_device(0)` with no GPU. This is a changed contract, not a test bent to pass.
   Docs: "Device placement" in `transcribers.md`; `README.md:109` and `:350`: a missing GPU is a failed engine.

3. **One head** (`app/backends/gigaam.py`). Add a method that checks that the model has `_decode`, `_decode_head` and `decodings`
   (`RuntimeError` if not, worded like `_patch_load_audio`) and then sets `self._model._decode`. Call it in the constructor after the check
   of `heads`. The replacement keeps the library's signature `(encoded, encoded_lengths, wav_lengths, word_timestamps=False)`; the library
   passes the arguments by position. Add a `WHY:` with the reason and the measured gain. The INVARIANT at line 160 stays.
   Tests: a stub model whose `transcribe` calls `self._decode`; for each head only that head is decoded, also when the requests
   alternate; a model without `_decode_head` is refused. Docs: add the patch to "Library patches" in `transcribers.md`.

4. **Waiting in the engine** (`app/engine.py`, `app/catalog.py`).
   - `Job.after: tuple[Future[Any], ...] = ()`. Before `work`, `_run` calls `exception()` on each future in order, inside a `try` that catches
     `CancelledError` (see Risks).
   - One of them failed or was cancelled: `work` is not called, the job's future gets that same exception (as today), and the log gets
     one INFO line without a traceback saying that another job of the request failed or was cancelled.
   - All are done: log the wait as a separate value, `ожидание %.2f с`, only for jobs with `after`; `выполнение` counts `work` alone.
   - `_started_at` is still set when the thread takes the job, so `running_seconds` in `/health` does not change.
   - `EmotionRating.submit` passes `after=(recognition, diarization)`; `_rate` keeps only the rating. Move its WHY to the wait in the
     engine, and fix the reference to it in `transcribers.md` (Concurrency).
   Tests: a cancelled, a failed and a successful dependency; `work` is not called in the first two, and `caplog` has no ERROR from this
   engine. The existing emotion tests pass unchanged.

5. **Emotion in batches** (`app/speakers/emotion.py`). `Probabilities` becomes `Callable[[list[np.ndarray]], list[dict[str, float]]]`.
   `rate_utterances` collects the spans of all turns, sorts them by length, cuts into groups of 8, and reads the samples of one group at a
   time: the file must not be read whole (WHY at line 66). Results go back to their turns; the mean over the parts and the rounding do
   not change. In `_probabilities`, pad with zeros and then:

   ```python
   encoded, sizes = self._model.forward(waves, lengths)
   mask = torch.arange(encoded.shape[-1], device=encoded.device)[None] < sizes[:, None]
   mean = (encoded.float() * mask[:, None]).sum(-1) / sizes[:, None]
   values = self._model.head(mean.to(next(self._model.head.parameters()).dtype))
   ```

   As today, `torch.softmax(values.float(), -1)` and the names follow, now one dict per row. Replace the WHY about single fragments with one about the mask and the sorting.
   Tests: the stubs in `test_speakers_emotion.py` and `test_emotion_api.py:42` take a list now; `test_model_gets_the_samples_of_the_turn`
   expects the order by length. New: turns of mixed lengths, more than 8 fragments, every turn gets its own answer; no group is larger than 8.

6. **Leftovers.** Remove `/static` from `app/config.py:15`, `config.json`, `config.orange.json` and `README.md:92`: there is no such route.
   `git rm` the three files in `.kilo/plans/` and drop their mention in `RULES.md`; other files in the local `.kilo/` are untracked,
   leave them.

7. **Acceptance.** Validation 1-4, `/review`, then ask the user to confirm the merge into `dev`. Deploy only on the user's word, in this order: take the
   memory reading from `plans/BACKLOG.md`, or ask whether to restart its day; send the "before" requests of Validation 5 and save the
   answers; `/deploy`; the "after" requests and Validation 6; put the new container start time and memory baseline into that backlog line.

## Not doing

- The web client: a separate task by the user's decision, its findings stay in the backlog.
- More TinyASR threads: 8 instead of 4 gave 14%, 12 gave no more.
- Both texts in one response, new request parameters, new config keys.
- Other backlog lines: removing the pilot (waits for the memory check) and `constraints.txt` in `server.sh`.

## Validation

Run by the executor. 1-4 use a copy of the branch, not the prod checkout:
`git archive HEAD | ssh orange 'mkdir -p ~/stt-audit && tar -x -C ~/stt-audit'`. Scripts run in
`docker run --rm --gpus all` from `whisper-api:latest`, with the code at `/app:ro`, recordings `~/stt-speakers/val` at `/val:ro`, and
`/home/text-generation/.cache/gigaam` at `/root/.cache/gigaam:ro`, and `/home/text-generation/models` at the same path, `:ro`. Remove `~/stt-audit` at the end. Each run is 30-40 requests at most.

1. The test command of `testing.md` with `~/stt-audit` mounted: everything passes, nothing is skipped for lack of torch.
2. Heads: `v4_rnnt` and `multilingual_v2_rnnt`, both heads, rec1 and its first 20 s, with words. Compare the backend from the prod checkout
   with the branch: `Transcript` is equal in all 8 cases, and `v4_rnnt` is about a third faster.
3. Emotion: turns from the real diarization of rec1 and rec2, old and new `rate_utterances`. No probability differs by more than 0.01; the top
   emotion is the same, except where the first two are within 0.01.
4. Devices, a real start of `server.py` with copies of `config.json` whose `log_file` is under `/tmp` (the code is read-only, and
   `logs/` could not be created): `device_id` 7 on the default engine stops the start with the message; on `gigaam-multilingual` the
   service starts and `/health` lists it in `failed_engines`; `"1"` stops the start.
5. On prod, before and after the deploy: rec1 to `gigaam`, `gigaam-raw`, `gigaam-speakers` (json, srt, and `diarized_json` with
   `include[]=emotion`), `tinyasr`; and rec1 as wav, mp3, opus and 3gp to `gigaam`. Answers are equal apart from
   `processing_time`, and `emotion` within 0.01. Quote one answer and the timings.
6. In the prod log, the emotion line shows `ожидание` and `выполнение` apart; for rec1 `выполнение` is well below the 3 s of today.

Not proven by any of this: MPS.

## Progress

Done: steps 1-6, Validation 1-4 and the self-review, 2026-12-31. On orange:

- Tests: 187 passed, nothing skipped.
- Heads: all 8 transcripts equal; rec1 `v4_rnnt` e2e 1.51 -> 1.01 s, `multilingual_v2_rnnt` e2e 2.65 -> 1.91 s.
- Emotion, only the rating: rec1 3.90 -> 0.64 s, rec2 4.44 -> 0.73 s; largest difference 0.010, no change of the top emotion.
- Devices: all three cases behave as in Validation 4.
- Extra: the branch in a throwaway container with `config.orange.json` answered 200 to the requests of Validation 5; the log line shows
  `ожидание 3.02 с, выполнение 0.79 с`. Answers were not compared with prod.

In prod since 2026-12-31 07:22 UTC (`9ad524b`). Validation 5, same 10 requests before and after: texts, words, speakers and subtitles are
equal. **Emotion is outside the 0.01 limit** on 1 of 61 rated turns of rec1: 0.057 on the turn 543.36-544.92 s (neutral 0.678 -> 0.628),
the rest within 0.008, no change of the top emotion. Cause: the padding of the batch, it changes what the encoder returns for the real
frames. A batch of one gives the old answer exactly, and float32 gives the same 0.058, so neither the mask nor fp16 is to blame.
Validation 6: `ожидание 2.95 с, выполнение 0.74 с`, before it was `выполнение 5.78 с` for both together.

Memory check of `plans/BACKLOG.md`: last reading of the old container 3053248 kB parent, 1791064 kB child at 07:21 UTC. New baseline
3241876 kB parent, 1723156 kB child at 07:23 UTC after 10 requests, container started 07:22:19 UTC; return no earlier than
2027-01-01 07:25 UTC.

Next: the user decides whether the emotion difference stays or `269bc67` is reverted; move the new baseline into the backlog line, which has
uncommitted edits of another session. Nothing is broken.
