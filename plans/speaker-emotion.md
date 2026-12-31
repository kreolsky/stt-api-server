# Emotion of each speaker turn

**Date:** 2026-12-30 · **Size:** M · **Status:** decisions agreed with the user on 2026-12-30, all steps done, in prod since 2026-12-30, on port 5042 and through the router; the one-day memory check is still open (`plans/BACKLOG.md`)

## Intent

- In a transcript with speakers, a client can also get the emotion of each turn, as the GigaAM emotion model gives it.
- Only for models with speakers; the audio is divided by the turns of the speakers.
- It works through the router too, not only on port 5042. The router also passes the number of speakers.

## Read first

- `app/pipeline.py:49` (`submit`), `:86` (`result`): jobs of one request, the folder INVARIANT, `build_utterances(transcript.words, *turns)`.
- `app/engine.py:36` (`Engine`): one thread, bounded queue, what `cancel` and `stop` do.
- `app/catalog.py:29` (`Diarization`), `:69` (`Catalog.__init__`), `:121` (`_load_speakers`): the pattern to repeat.
- `app/api/speakers.py`, `app/api/formats.py` (`_diarized_segment`), `app/transcript.py` (`Utterance`).
- `app/backends/gigaam.py`: the INVARIANT that cuDNN is off, and `_MIN_AUDIO_S`.
- `tests/test_speakers_api.py`: stubs over a real uvicorn; the new tests extend it.
- `plans/speakers-in-service.md`, `## Progress`: the stand on orange (`~/stt-speakers`, port 5043).

## Facts, measured 2026-12-30

Throwaway container from `whisper-api:latest`, GPU 1; scripts, weights and logs in `orange:~/bench/emotion`.

- `gigaam.load_model("emo")` gives a separate model: 484 MB of weights, four probabilities with the sum 1: `angry`, `sad`, `neutral`, `positive`.
- A tensor given to the model directly returns what `get_probs(file)` returns (largest difference 1.5e-7 on 76 fragments), in 2.9 s instead of 6.3 s:
  38 ms per fragment, 654 MB of GPU memory. The working call is `direct()` in `scripts/emo2.py`.
- RESD test set (acted Russian speech), 198 clips that map to the four classes: 53 % right. Found: neutral 34/38, angry 25/44, positive 38/84,
  **sad 7/32**. A label other than neutral is right in 70 of 89 cases. With a probability above 0.9 the label is right in 60 %.
- Three real calls, 279 fragments: 244 neutral, 32 positive, 2 angry, 1 sad. No manual markup, so accuracy there is unknown.
  Fragments of 0.3-0.4 s («угу», «себе») got `positive` ≥ 0.97.

## Decisions

The user's: only models with speakers, divided by speaker turns; available through the router, together with the number of speakers; emotions are kept in history (7). The rest is the author's.

**1. Request:** `include[]=emotion` (also `include=emotion`) with `response_format=diarized_json`. Without it answers do not change.

| Case | Answer |
|---|---|
| emotion, model without speakers | 400, `param` = `include` |
| emotion, `response_format` other than `diarized_json` | 400, `include` |
| emotion is not configured or did not load | 400, `include`, the message says it is not available |
| any other value of `include` (the OpenAI SDK may send `logprobs`) | ignored, as today |

The docstring of `refuse_diarized` says that an ordinary model ignores the other speaker parameters; the first row changes that, so change it too.

**2. Answer:** a segment gets one more field. A turn shorter than 1 s has no field: there the model is confidently wrong. Compare this limit and
the 10 s one in whole milliseconds, `round(x * 1000)`: in floats some exact one-second turns come out shorter (`2.3 - 1.3`).

```json
{"type": "transcript.text.segment", "id": "seg_3", "speaker": "B", "start": 12.4, "end": 15.1, "text": "...",
 "emotion": {"angry": 0.91, "sad": 0.0, "neutral": 0.08, "positive": 0.0}}
```

All four numbers, rounded to 3 digits, and no "winner": the probabilities are not calibrated, so the client picks the threshold.

**3. One rating per turn.** A turn over 10 s is cut into equal parts of at most 10 s, and the field is their mean. The measurements used the same cut.
The price: a short outburst inside a long monologue is smoothed out.

**4. A third engine, `emotion`, whose job waits for the other two.** The turns exist only after recognition and diarization. The job is queued
together with them, and its `work` takes `.result()` of both futures, builds the utterances and rates them. So the file lifetime, cancellation,
full queue and shutdown keep working through the `jobs` tuple. The waiting thread delays nobody but later emotion requests, and those
wait for the same diarization queue anyway. Ordinary requests and speaker requests without `include` never enter this engine.
Side effects, accepted: `running_seconds` in `/health` and the time in the log line include the waiting; an async task may
show `running` while its other jobs are still queued; a failed recognition is logged by two engines; after a timeout the waiting job
still rates the whole recording if the other two had started; otherwise it ends with a logged `CancelledError`.

**5. The model runs in the service process,** not in the child: like recognition, it is GigaAM and works with cuDNN off. Turn that flag off in the new module too, with
a reference to the INVARIANT in `app/backends/gigaam.py`. Read the PCM through `np.memmap`: three hours are about 690 MB. Fragments go one by one: padding a batch would change the mean over time.

**6. Config:** an optional section; without it nothing is loaded. `emotion.enabled` without enabled `speakers`, or an engine named `emotion`, stops the start.

```json
"emotion": { "enabled": true, "device_id": 1 }
```

If the weights fail to load, the service starts, `failed_engines` lists `emotion`, and speaker models work without it.
If diarization itself did not load, the emotion model is not loaded either.

**7. History** (confirmed by the user on 2026-12-30) keeps the emotions of requests that asked for them, for the usual 30 days: the record is the same `diarized_json`.

**8. Router** (`../llm-api-gateway`, runs on host `docker` as `~/docker/server-ai-api`). Today it drops `include` silently: `src/api/main.py:274` declares a
fixed set of form fields, `src/services/transcription_service.py:73` forwards four of them. It will accept `include[]` and `include` and send every value on as `include[]`,
knowing nothing about emotions. The same for `num_speakers`, `min_speakers`, `max_speakers`: they are dropped today, and will be sent on as the strings
the client gave, because the service checks them itself (`app/api/speakers.py`). A field the client did not send is not added to `params`, so
the request to the provider keeps the same fields as today. The answer already passes through as is.

- Declare both list fields as `list[str] = Form([], alias="include[]")` and `list[str] = Form([])`, never `list[str] | None`: FastAPI 0.111.0, pinned there, answers 422 to the latter
  (probed on 2026-12-30). Join the two lists in the service, not in the route: `TestRoute` calls the route directly, without the new arguments.
- An empty `num_speakers=` becomes `None` in FastAPI and is dropped: 200 through the router, 400 on port 5042. Accepted.
- Both instances get the code, as the router's deploy rule requires (approved by the user on 2026-12-30). `server-ai-api-ext` publishes no speaker model, so nothing changes for its clients.

review: r1 — 1 blocker, 1 unreached goal and 6 nits applied, 0 dropped; r2 — clean, 2 nits applied; the router part (decision 8, step 6, Validation 7) was added later at the user's word; its own r1 — 2 blockers, 1 contradiction and 7 nits applied, 0 dropped; r2 — 1 applied

## Risks

- **Until step 6 the router drops `include` silently,** with 200 and no field: do not announce the feature to its clients before that.
- **The numbers look more certain than they are.** README must say: a hint, sadness is mostly missed, a neutral rating does not mean calm speech.
- **A wrong speaker gives a wrong owner of the emotion.** Nothing here corrects that.
- **GPU 1 is shared:** 8.7 GB was free on 2026-12-30; check `nvidia-smi` before each start.
- **Time:** three hours give roughly 1500 fragments, about 60 s on top of the measured 108 s; the sync limit is 300 s.

## Order

Work in `dev`.

1. **Rating.** `app/speakers/emotion.py`: class `EmotionRater(device_id)` with `rate(pcm, utterances) -> list[Utterance]`; torch and gigaam are imported in the
   constructor, as in `GigaAMBackend`. `Utterance` gets `emotion: dict[str, float] | None = None`. The cutting into parts is a separate
   function without torch. Tests: 0.9 s, 1 s, 10 s, 10.1 s; a turn that ends past the end of the file; the mean.
2. **Service.** `EmotionConfig` in `app/config.py`; engine, name checks and failed load in `app/catalog.py`; in `app/pipeline.py` the third job, and `result` takes the utterances
   from it (today's `*turns` would pass three arguments to `build_utterances`). `include` is read from the raw form in
   `app/api/speakers.py`; `_diarized_segment` adds the field. Tests with a stub: every row of decision 1; unchanged answer without `include`; failed
   recognition, failed diarization, failed rating → 500; full third queue → 503 (hold the emotion stub and leave the diarization stub free, otherwise the second queue refuses first); timeout; the folder is deleted in each case; shutdown while the rating waits.
3. **`/review`, then Validation on the stand.** First give the stand a weights directory of its own: it mounts prod's `~/.cache/gigaam` read-only, and `emo.ckpt` is
   not there. Copy `v4_rnnt*`, `vad.ckpt` and `~/bench/emotion/weights/emo.ckpt` into `~/stt-speakers/gigaam-cache`, change that mount in `~/stt-speakers/compose.yml`
   (keep `:ro`), add the `emotion` section to its config, copy the code into `src/` by `rsync` (recipe: `plans/speakers-in-service.md`, Progress, step 2),
   apply with `docker compose up -d`. After a later change of the config or of a weights file: `docker restart`.
4. **README and concept:** the parameter, its limits from Risks; in `docs/features/paralinguistics-concept.md` add the measured accuracy and
   correct "Весов `emo` в кэше на orange нет" after step 5.
5. **Prod, on the user's word,** and not before the one-day memory check in `plans/BACKLOG.md` (2026-12-31 20:00 UTC). `cp ~/bench/emotion/weights/emo.ckpt ~/.cache/gigaam/` on orange (otherwise the first start downloads it), the `emotion` section in
   `config.orange.json`, push, then `restart` by the `/deploy` skill: no new dependencies, so no image build.
   Rollback: remove the section and restart.
6. **Router, on the user's word,** after step 5. Read `CLAUDE.md` and `RULES.md` of `../llm-api-gateway` first and work in its `dev`.
   - Change the two files of decision 8 and the list of `params` in the docstring of `Provider.transcriptions` (`src/providers/base.py`). `create_transcription` in the service
     is exactly at the 50-line limit of `.claude/scripts/pre-commit-gates.sh`: move both the building of `params` and the "Transcription Request Parameters" debug log into a helper.
   - Tests send real multipart through the ASGI app and check the body that reaches the provider (`httpx.MockTransport`, as `_transcribe` in `tests/unit/test_transcription_formats.py`):
     `include[]` once and twice, `include`, each of the three counts, a bad count passed on unchanged, none of them. Then its full unit suite and `/review`.
   - Before the deploy save the router's answers for `stt/gigaam/speakers` (`diarized_json`) and `stt/gigaam` on `rec1.m4a`, for Validation 7. Check what else `dev` would ship:
     on 2026-12-30 it equals the deployed `c538d02`.
   - Deploy both instances by `.claude/skills/deploy-server/SKILL.md` of the router, code only. Rollback: `src/` from `c538d02`, ext first, then main. Then Validation 7.

## Not doing

- Emotions for models without speakers, in `json`, `text` or subtitles; a label or threshold chosen by the service.
- Laughter, sighs, pauses, pace, loudness (see the concept); a mood of the whole recording.
- Changes in clients: Lore sends only `file` and `model`, so it will not get emotions
  until it asks for them and for `diarized_json` itself.

## Validation

The agent runs items 1-6 on the stand on orange and item 7 through the deployed router, 30-40 requests in total, and quotes the output.

1. `rec1.m4a`, `rec2.m4a`, `rec3.m4a` from `~/bench/diarization/audio` with `include[]=emotion`: the segments without the new field equal the answer without `include`; every
   turn of 1 s or longer has four numbers with the sum 1 ± 0.002, every shorter one has no field. Repeat one recording as mp3, opus and 3gp.
2. Independent check: for ten turns of `rec1`, up to 10 s long, cut them with `ffmpeg` and call the library's own `get_probs`; the difference is at most 0.02.
3. Time with and without `include` for the three recordings; expected about 4 s more per 10 minutes. `gigaam` on a short file meanwhile answers as before.
4. `~/stt-speakers/val/long3h.m4a`, sync: 200 within 300 s; memory of both cards before and after.
5. The refusals of decision 1; a start with a failed load (`emo.ckpt` renamed in `~/stt-speakers/gigaam-cache`, never in prod's cache): `failed_engines` has `emotion`, speakers work.
6. The OpenAI SDK with `include=["emotion"]` returns `TranscriptionDiarized`, and the field is readable on a segment.
7. After step 6, on `rec1.m4a`, with a router key whose `allowed_models` has `stt/gigaam/speakers` (never print it): `diarized_json` with `include[]=emotion` gives the same segments and
   emotions as port 5042 of prod; without `include` the answers of both models equal the ones saved before the deploy; `include[]=emotion` with `json` gives a 400 with the message of the service.
   `num_speakers=2` gives the same speakers as port 5042 with it, and not the 11 found without it; `num_speakers=0`, and `min_speakers=3` with `max_speakers=2`, give a 400 with the message of the service.

Not proven by this: accuracy on real calls. For that the user would mark 20-30 turns by ear.

## Progress

- 2026-12-30 · **Step 1 done:** `app/speakers/emotion.py`, `Utterance.emotion`, `tests/test_speakers_emotion.py` (13 tests). A turn is judged by its own length; the part past the end of
  the file is cut off, and a turn with less than 0.1 s of sound left gets no field, because the model cannot take it.
  - On orange, in a throwaway container from `whisper-api:latest`, GPU 1 (`~/bench/emotion/step1/check_rater.py`), 11 turns of `rec1.m4a`: largest difference from the library's `get_probs` 0.0005, which is the rounding;
    100 turns in 3.5 s. Not proven: work inside the service, next to recognition and diarization.
  - The suite on the Mac: 143 passed, 6 skipped, 2 failed (`test_verbose_json`, `test_bad_parameters[fields1-400-temperature]`). The same two fail on `48afc1d` without this change;
    probably because the Mac has FastAPI 0.111.0 and `requirements.txt` pins 0.170.5 (not checked with the pinned version).
- 2026-12-30 · **Step 2 done:** `EmotionConfig`, `EmotionRating` in `app/catalog.py`, the third job in `app/pipeline.py`, `read_emotion` in `app/api/speakers.py`,
  `tests/test_emotion_api.py` (12 tests) and 8 config tests. The suite on the Mac: 163 passed, 6 skipped, the same 2 failed. Not proven: anything with the real model, all of Validation.
- 2026-12-30 · **Step 3 done:** the `/review` finding is fixed, the stand has its own weights (`~/stt-speakers/gigaam-cache`, old files kept as `compose.yml.before-emotion` and
  `val/config.before-emotion.json`), Validation 1-6 passed in about 30 requests. Scripts and answers: `orange:~/stt-speakers/val/emotion`.
  - **1:** `rec1`-`rec3` in m4a, `rec1` in mp3, opus, 3gp: segments equal the answer without `include`; rated / short turns 61/8, 36/7, 58/12, 59/9, 61/8, 60/15; no turn breaks the 1 s rule, the sum is off by at most 0.001.
  - **2:** ten turns of `rec1` against `get_probs`: largest difference 0.0042.
  - **3:** without and with `include`: 3.65 / 6.54 s, 4.54 / 7.41 s, 3.69 / 6.68 s. `gigaam` on 8 s of audio: 0.16 s idle, 0.15-0.23 s during the rating, 1.17 s once behind the recognition of the long file (one queue, as before).
  - **4:** `long3h.m4a`, sync: 200 in 155.5 s, 805 segments, 645 rated, the rest equal to the answer saved before this feature. GPU 0: 17134 -> 17136 MiB, GPU 1: 19508 -> 20862 MiB (whole cards, shared with others);
    the main process, which holds the emotion model, takes 1040 MiB on GPU 1. Host memory of the main process: 3216 -> 3245 MB.
  - **5:** the refusals as in decision 1; with `emo.ckpt` renamed: `failed_engines` is `["emotion"]`, `include` gives 400 "not available", speakers answer 200.
  - **6:** `openai` 3.76.1: `TranscriptionDiarized`, `segments[0].emotion` is readable.
  - Not proven: accuracy on real calls; several emotion requests at once with the real model; memory over a day.
- The stand is stopped again.
- 2026-12-30 · **Step 4 done:** README has a section "Speakers and emotion" (parameter, answer, limits, refusals, config); the concept has the measured accuracy and its line in `INDEX.md` is updated.
  The rest of README still describes the old service: that is phase 6 of `plans/service-layer-v2.md`. The sentence "Весов `emo` в кэше на orange нет" is left as is, it is still true: correct it
  after step 5, together with "в прод они ещё не включены", "В конфиге прода это пока не включено", "в проде пока не включены" (plan item 5) and the line in `INDEX.md`. These phrases were corrected after step 5.
- 2026-12-30 · **Step 5 done** (`1a5e743`), before the one-day memory check, on the user's word ("Не ждем"). `emo.ckpt` is in prod's cache, the container restarted at 20:32 UTC, `failed_engines` is empty.
  Before the restart the suite passed in a throwaway container from `whisper-api:latest`: 171 passed, including the two tests that fail on the Mac.
  - `rec1.m4a` in prod: text of `gigaam` and segments of `gigaam-speakers` equal the answers saved before the deploy; with `include[]=emotion` 61 rated / 8 short, no turn breaks the 1 s rule,
    the sum is off by at most 0.001; 4.26 s without and 6.62 s with it. Two refusals of decision 1 give 400 with `param` = `include`; `tinyasr` answers 200. Answers: `orange:~/stt-speakers/val/prod-emotion`.
  - Memory of the main process: 2137 -> 3254 MB on the host, as on the stand; GPU 1: 16754 -> 17793 MiB, 6332 MiB free.
  - Not proven: memory over a day (new baseline in `plans/BACKLOG.md`); accuracy on real calls. In prod only `rec1.m4a` was sent, the other formats and three hours were checked on the stand.
  - **Next: step 6**, the router, only on the user's word. Until then it drops `include` silently.
- 2026-12-30 · **Step 6 done:** router commit `c140df3`, pushed to its `dev`; both instances show `v1.4.0-3-gc140df3` in `/health`. Before the deploy `src/` on both equalled `c538d02`, so nothing else was shipped.
  10 new tests, 9 of them red on the old code (the tenth pins the request without the new fields); its unit suite: 827 passed. `/review`: no defects; its one nit is fixed on 2026-12-31: the router's README names the new fields.
  - **Validation 7** passed on `rec1.m4a` through the main router, port 8777, 13 requests in total. Every comparison is of the whole answer; only `processing_time` differs.
    Answers and scripts: `orange:~/stt-speakers/val/router-emotion`.
    - Without `include`: `stt/gigaam/speakers` and `stt/gigaam` equal the answers saved before the deploy.
    - `include[]=emotion`: equals port 5042, 69 segments, 61 rated; `include=emotion` gives the same.
    - `num_speakers=2`: equals port 5042, 2 speakers and 62 segments instead of 11 and 69.
    - 400 with the message of the service: `include: emotion needs response_format diarized_json`, `num_speakers: must be a whole number from 1 to 50`, `min_speakers: must not exceed max_speakers`.
  - If `num_speakers` comes twice, the router sends only the last value.
  - Not proven: transcription through `server-ai-api-ext` (only its start and `/health`); the router's `tests/api`, which need a local container; the OpenAI SDK through the router; valid `min_speakers` / `max_speakers`
    on a real recording (only the unit tests and the refusal); other formats and long files through the router.
