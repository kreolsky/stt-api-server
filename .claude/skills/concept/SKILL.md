---
name: concept
description: >
  Examine a feature idea against the code and prod, then write or maintain its concept in docs/features/.
  Use when: user says "глянь концепт", "разбери идею", "сохрани в концепт", "запиши концепт",
  "обнови концепт", "закрой концепт", "отклони концепт", "что в концептах", "concept".
  Do NOT use for: an implementation plan (plans/TEMPLATE.md) or a one-line finding (/backlog).
---

# Concept

A concept records what we want, why, and what was ruled out, before anyone commits to building it.
It describes intent; the code is the source of truth for what exists. No code is written here.

`docs/features/INDEX.md` lists every concept. Active ones sit next to it, finished ones in
`done/`, rejected ones in `cancel/` (create the folder on first use).

## Examine an idea

1. Read `INDEX.md` and any related concept. An existing one is updated, not duplicated.
2. Check the idea's premises against the code, `config.orange.json` and, read-only, the prod
   container: named libraries, models, formats, limits. A pasted spec may describe another stack.
3. Name the main risk first: usually an untested assumption that the feature helps at all. If a
   cheap experiment outside the service can test it, propose that before any endpoint.
4. Ask only what the user alone can decide. Put all questions that can be answered now in one
   message, each with your recommendation. Questions that hang on those answers wait for the next
   round. What a command can answer is not a question.

An opinion on an idea goes to chat. Write the file when the user asks to save it.

## Write

File: `docs/features/<slug>-concept.md`, in Russian, readable without the chat that produced it.

- **Header:** title, `**Дата:**`, `**Статус:**` (what has been done or run, what it waits for).
- **Required:** `Задача` · `Вывод` · `Рассмотренные варианты` (rejected ones with the reason) ·
  `Текущее состояние (проверено <date>)` · `Риски` · `План` · `Открытые вопросы`.
- **When relevant:** place in the system, API, privacy, sources.

Separate what was checked from what is assumed: a model that was not run has unknown quality, and
the text says so. Link shared work to the other concept instead of repeating it. Then add or
update the line in `INDEX.md`: link, one-sentence essence, status, what it waits for.

## Maintain

- **Update:** re-check the claims you touch, rewrite the text in place, refresh the status and date.
- **Start work:** size it by `.claude/rules/workflow.md`. A plan goes to `plans/`; the concept's
  status links to it. The concept keeps the why, the plan holds the steps.
- **Close or reject:** only on the user's word. Add `**Закрыто:** <date>, <what shipped or why
  not>` to the header, move the file to `done/` or `cancel/`, move its line in `INDEX.md`, and fix
  links to the old path (`grep -rn "<slug>-concept" --include="*.md" .`) and relative links inside.
