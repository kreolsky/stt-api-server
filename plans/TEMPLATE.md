# <title>

Copy the sections below. Risks, Read first, Validation and Progress may be left out when empty; the rest are required.
Aim for 150 lines. A longer plan usually means the task should be split; do not shave lines to fit.

## Intent

Up to 5 short lines: what a person can do when this is finished, and what the user ruled out. Taken from the user's
messages, no mechanisms and no files. Changed only on the user's word.

## Read first

3-10 bullets `path:line — what it tells the executor`. The executor reads these instead of repeating the discovery.

## Decisions

Why the chosen design is shaped this way. Mark which decisions are the user's and which are yours. Name today's
behaviour by the `file:line` that produces it. Last line: `review: …` (see `.claude/agents/plan-reviewer.md`).

## Risks

What may go wrong, and how it would be noticed.

## Order

Numbered steps, each one a commit. A step that leaves something broken says what, and which step repairs it.

## Not doing

Consciously ruled out.

## Validation

The real requests that prove it works, where they run, who runs them, and the expected output.

## Progress

Multi-session work only: done, next, what is broken right now. This is where a new session resumes.

---

Rules for the text:

- It is written for a session with an empty context: nothing may depend on the chat that produced it.
- It is an instruction, not a record of the thinking. Rejected alternatives are deleted.
- When the understanding changes, rewrite the plan; do not append to it.
