# Plan: test endpoint `gigaam-uzi`

**Date:** 2026-12-11 · **Size:** M · **Status:** built and run on orange, now stopped (see `vocabulary-biasing-handoff.md`)
**For:** a cold session in this repo. Read this first; numbers are in `vocabulary-biasing-results.md`.

## Goal

The operator wants to run the tuned variant through their own pipeline, on their own data and against
the gold transcripts, to find leads worth a closer look. Extra test recordings come after that.
This is an experiment, not the production rollout: the strict threshold is not met (control WER 50.0 %
vs 48.1 %), and nothing has been confirmed on new recordings.

## What the endpoint does (settings are frozen)

1. Regular recognition: `gigaam`, head `e2e`, exactly as production.
2. Beam search with the vocabulary: head `e2e`, width 8, strength 2, `vocab/uzi.yaml`.
3. `two_pass.restore(regular, beam, gap=4)`: text from step 2; where it is at least 4 words shorter than
   step 1, the words from step 1.

No audio preprocessing (tested, no gain) and no replacement dictionary (not tested in this combination).
Do not retune on the seven recordings. The `plus` option (`penalize=False`) is a failed experiment; leave it out.

## Approach

A second container on orange, port **5043** (free on 2026-12-11), next to production on 5042.
Production is neither edited nor restarted. The test service serves both `gigaam` and `gigaam-uzi`, for A/B.

Not through a production alias: that needs a restart for all users before anything is confirmed.

## Ask the operator first

How does the pipeline reach STT: a base URL it can change, or only the router?

- **Base URL:** point it at `http://10.10.1.20:5043`, `model=gigaam-uzi`. Nothing else to do.
- **Router only:** the router needs a provider for port 5043 and a model entry. That is shared production
  config on `ssh docker`; do it only with the operator's explicit approval. `vocabulary-biasing-router-plan.md`
  describes a single model entry and assumes `gigaam-uzi` lives on 5042, so it does not cover this case.

## Steps

### 1. Code
- Port `beam.py`, `phrase_tree.py`, `two_pass.py` from `research/vocabulary-biasing/` into
  `app/core/vocabulary/`, and the vocabulary to `vocab/uzi.yaml`. Keep the research copies: they reproduce the numbers.
- Alias key in `ModelManager._register_aliases()`, no defaults, crash if a value is missing:

  ```json
  "gigaam-uzi": {
      "alias_of": "gigaam", "head": "e2e",
      "vocabulary": {"path": "vocab/uzi.yaml", "width": 8, "weight": 2, "restore_gap": 4}
  }
  ```

- The alias wraps the base transcriber: `process_file` runs it twice and merges the texts.
- Add PyYAML to `requirements.txt` (the image already has 6.0.4, so no rebuild is needed for the test).

### 2. Test config and container
- `config.uzi-test.json`: `config.orange.json` with only `gigaam` loaded, the alias above, and
  `"enable_history": false` so patient transcripts are not stored.
- Code goes to its own directory on orange (e.g. `~/vocab-bias/service`), never into
  `/home/text-generation/servers/whisper-api`. Image: the running one, as in `orange_run.sh`.
- GPU 0 needs about 1 GB; 5.4 GB was free. Check again before starting; the host is shared.

### 3. Acceptance
1. `/v1/models` on 5043 lists `gigaam-uzi`.
2. For all seven recordings the response has `model: gigaam-uzi` and the text equals
   `~/Downloads/cir-stt-test/results/beam/e2e_8_2_two_pass/<code>.txt` byte for byte.
   Send the original files: re-encoded audio gives slightly different text.
3. `model=gigaam` on 5043 equals `results/beam/e2e_greedy/<code>.txt`.
4. After `gigaam-uzi` requests, step 3 still holds: the vocabulary has not leaked into the base model.
5. Production on 5042 is healthy and was not restarted.
6. `/review` before any commit (new module). Commit only when the operator asks.

### 4. Hand over
Give the operator the address, the model name, and the stop command. Then, on what their pipeline produced,
look at: missing phrases, vocabulary terms that were not said, terms still wrong. These choose the next recordings.

## Traps

- **Unknown model is silent.** The server answers 200 with the default model. A typo looks like "the vocabulary
  changes nothing". Always check the `model` field. For the same reason a vocabulary that fails to load must
  crash the start, not be skipped like other aliases.
- **`decodings` is shared.** An alias copies the transcriber shallowly, so `model.decodings` is the same dict for
  all aliases. Copy the model object too (`copy.copy`) and give the copy its own `decodings` dict.
- **Protocol.** Wrap `process_file`, `transcribe` and `is_ready` (`app/core/base.py`); the service calls `process_file`.
- **Timestamps.** Two-pass works on the whole text and yields no segments. With `return_timestamps` fail with a
  clear error instead of returning unmerged text.
- **Version pin.** The code uses gigaam internals. Keep the check from `common.gigaam_build()` (1.0.0, `e9bbf2e`).
- **File name.** Not `*_transcriber.py` in `app/core/`: `discover_transcribers()` would import it.
- **Speed.** Regular plus beam took about 50 s for all 40 minutes; the request timeout is 300 s.
- **Deploy skill is outdated:** it describes systemd; production is Docker Compose.
- Audio and transcripts contain names. Keep them out of git.

## State of things

- Local branch `dev` at `04d83d6`. Uncommitted: `docs/vocabulary-biasing-*.md` (this plan included) and `research/`.
- Production on orange: commit `2f5702c`, with a locally modified `config.json` — leave it alone.
- Gold transcripts: `~/Downloads/cir-stt-test/gold/<code>.<ext>.md`. `score.py` wants `<code>.txt`: copy them.
- Operator's scoring rule: a term is right in any case form; `антефлексио` and `антефлексия` are one term.
