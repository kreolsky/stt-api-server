---
name: backlog
description: >
  Triage the backlog in plans/BACKLOG.md and turn the user's pick into a plan, or add a line to it.
  Use when: user says "разбери беклог", "бэклог", "что в беклоге", "техдолг", "что взять следующим",
  "добавь в беклог", "backlog triage".
  Do NOT use for: work that is being done in the current session.
---

# Backlog triage

`plans/BACKLOG.md` holds one line per out-of-scope finding or deferred check (format in its
header). Capture is manual: there is no hook here. This skill adds lines and empties them.

**Adding**: append one line in the header's format. A deferred check states when to return, how
to measure, the baseline, and what result closes it.

**Triage**:

1. Read `plans/BACKLOG.md`. Empty ⇒ say so and stop.
2. For each line, check the cited `file:line` / grep still resolves. Gone ⇒ delete the line
   (the defect left with the code) and say which.
3. Lines with a return date: due ⇒ list them first; not due ⇒ mention the date, do not recommend.
4. Group the rest by area: `app/api`, `app/backends`, `app/speakers`, the rest of `app/`, deploy,
   process.
5. Recommend the top 3 as user scenarios or concrete defects, each with a size S/M/L and the
   one-line reason it ranks there. A product question is brought to the user with a
   recommendation, not decided.
6. On the user's pick: follow the sizing in `workflow.md` and DELETE the line from
   `plans/BACKLOG.md` in the first commit of that work — git is the history. A check that
   produces no commit: delete the line once the result is reported and accepted.
