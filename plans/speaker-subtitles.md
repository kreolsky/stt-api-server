# Subtitles with speakers

**Date:** 2026-12-31 · **Status:** in prod since 2026-12-31 06:50 UTC (`7eab6ff`); on the
43-minute recording ordinary `srt` is unchanged byte for byte, `srt` and `vtt` with speakers give 657 cues, none longer than 6 s, with the
speakers and texts of `diarized_json`; emotion with `srt` gives 400. Left: the user looks at the marks in a player · **Size:** M, straight to `dev`

## Intent

A user asks `gigaam-speakers` for `srt` or `vtt` and gets subtitles that show who is speaking.
A subtitle never mixes the words of two speakers.

## Read first

- `app/api/formats.py:116` — `_srt` and `_vtt`: today's cues, made by `group_words()` over all words, without speakers.
- `app/api/formats.py:80` — `_plain_text`: the existing `Говорящий N` label.
- `app/speakers/assembly.py:20` — `build_utterances()`: the only place in `app/` that creates an `Utterance`; it has the words of each turn
  and keeps only their joined text.
- `app/transcript.py:77` — `group_words()`: a cue ends at the end of a sentence, at a pause of 1 s, or at 6 s.
- `app/api/speakers.py:38` — `read_speaker_counts()`: refuses the formats that are not in `_FORMATS`.
- `.claude/rules-scoped/api.md` and `transcribers.md` — required before editing these files.

## Decisions

From the backlog line of 2026-12-30:

- Speaker mark: `<v Говорящий 1>` in VTT, the prefix `Говорящий 1: ` in SRT. A cue ends where the speaker changes.

By the author of the plan:

- `Utterance` gets the words of its turn, and the renderer runs the unchanged `group_words()` on each turn separately. So a change of
  speaker always ends a cue, and the limits of a cue stay the same as in ordinary subtitles.
- The new field has a default and `compare=False`: existing tests compare utterances without words and must keep passing unedited.
- Every cue carries the mark, not only the first one of a turn: a cue is shown alone, and a turn can last minutes.
- `include[]=emotion` with `srt` or `vtt` stays a 400 (`app/api/speakers.py:25`); so do `verbose_json` and `return_timestamps=true`.
- Nothing changes in the router: it already passes a plain-text answer to `srt` and `vtt` through
  (`../llm-api-gateway/src/providers/base.py:23`). Nor in history: speaker models always save the `diarized_json` form
  (INVARIANT in `app/api/routes.py:87`).

Tried on 2026-12-31 on a real recording of 43 minutes with two speakers (prod words, prod turns, grouped as above): 6216 words, all
matched to 98 turns; 657 cues against 630 without speakers; longest 6.0 s and 150 characters; 38 cues shorter than 0.5 s.

review: r1 — 2 blockers and 6 nits, all applied; r2 — 1 drift and 2 nits, all applied

## Risks

- Short replies such as «угу» become cues of a fraction of a second. Accepted: merging them would mix speakers.
- A word given to the wrong speaker now also splits a cue. Seen as a one-word cue in the middle of a sentence.

## Order

If `git status` shows this plan, `plans/BACKLOG.md` or `docs/features/speaker-diarization-concept.md` as uncommitted, those edits come from the
planning session: on the user's word, commit them first as a separate `docs:` commit.

1. **Code, tests, documents**, then `/review`, then one commit on the user's word (`feat: subtitles with speakers`).
   - `app/transcript.py`: `Utterance.words: list[Word] = field(default_factory=list, compare=False, repr=False)`; describe it in the docstring.
   - `app/speakers/assembly.py`: pass `group` as `words` in `build_utterances()`. `rate_utterances()` copies turns with `replace()`, so
     it needs no change.
   - `app/api/formats.py`: one helper returns pairs (speaker number or `None`, `Segment`): for `utterances is None`, `group_words()` over
     `transcript.words`; otherwise `group_words()` over the words of each utterance. `_srt` and `_vtt` use it. One helper makes
     the `Говорящий N` label for `_plain_text`, `_srt` and `_vtt`. In VTT only the text is escaped, not the `<v …>` tag. Correct the
     module docstring.
   - `app/api/speakers.py`: `_FORMATS = ("json", "text", "diarized_json", "srt", "vtt")`. Keep this order: a test looks for
     `json, text, diarized_json` in the error text.
   - `tests/test_speakers_api.py`: delete the `srt` and `vtt` rows from `REFUSED` (the contract changes on purpose, this is not a fix of a
     failing test). Add a test of the full `srt` and `vtt` answers of `m-speakers`. `TURNS` changes speaker at the end of a
     sentence, where a cue ends anyway, so add a case where the speaker changes inside a sentence without a pause: two cues, two
     speakers. Check there that `<` in the text is escaped in VTT and the tag is not.
   - `README.md`, "Speakers and emotion": the list of accepted formats, with "In the first two" reworded, and an example of each mark.
     `docs/features/speaker-diarization-concept.md:135`: `srt` and `vtt` are supported.
   - `plans/BACKLOG.md`: delete the line about subtitles that show who is speaking.
2. **Baseline, then push and deploy**: take `before.srt` (first request of Validation) while prod still runs the old code, then push and
   deploy (`/deploy`, procedure 1: restart only), each on the user's word.
3. **The rest of Validation**; write the result into the Status line of this plan.

## Not doing

- Names instead of numbers, colours, positions on the screen, a setting for the language of the mark.
- Subtitles in the web page: it has no choice of format.
- Neighbouring cues that overlap by about 40 ms: the word times of GigaAM do. Ordinary subtitles have it too (5 cases in the same
  recording, 6 with speakers), and a fix would change their output.
- Line breaks inside a cue.

## Validation

Tests: the commands in `.claude/rules/testing.md`, on the Mac before the push and on orange after `git pull`; `ruff check app/`.
The models are stubs there, so the proof is these requests to prod, 6 in total, run by the executor. The recording is private: keep
answers in the scratchpad, quote only counts and at most two cues. Shell state is lost between tool calls: repeat the first four lines in each.

```bash
cd <scratchpad>        # not the repo: these files are not ignored by git
F="$HOME/Downloads/stt/widget-2026-12-25 08:15:55.m4a"; U=http://10.10.1.20:5042/v1/audio/transcriptions
cp "$F" rec.m4a        # curl -F reads ; and , in a path as syntax
ask() { curl -s -X POST $U -F file=@rec.m4a -F model=$1 -F response_format=$2 > $3; }
ask gigaam srt before.srt                      # BEFORE the deploy
ask gigaam srt after.srt                       # the rest after it
ask gigaam-speakers srt s.srt; ask gigaam-speakers vtt s.vtt; ask gigaam-speakers diarized_json s.json
curl -s -w '%{http_code}' -X POST $U -F file=@rec.m4a -F model=gigaam-speakers -F response_format=srt -F 'include[]=emotion'
```

- `cmp before.srt after.srt` is silent: ordinary subtitles did not change. If it is not, repeat the request on the same
  code first: if two runs of the new code differ too, the output is unstable; compare the differing cues by hand before accepting.
- `s.srt`, with consecutive cues of one speaker joined by spaces, gives the same speakers and texts as `segments` of `s.json` (`A` is
  `Говорящий 1`). Same for `s.vtt` after `html.unescape`. Expect about 657 cues, none longer than 6 s unless it is one word.
- The last request gives 400 with `param` = `include`.
- The user opens `s.vtt` or `s.srt` with the recording in a player and confirms that the marks are readable.

Rollback: `git revert` and a restart. Not covered: a request through the router, unless the user gives a key for it.
