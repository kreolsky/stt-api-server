# Development Rules — Index

**Two tiers.** `.claude/rules/` is injected into every session — only process-wide rules live
there, keep it lean. `.claude/rules-scoped/` is NOT auto-loaded: each file is read on demand
when its path trigger fires (a PreToolUse hook reminds once per session on the first matching
edit). One concept = one file; pointers, not restatement.

## Always loaded (`.claude/rules/`)

- **`workflow.md`** — sizing (S/M/L) + model-choice axis, plans, session size, review gate, reality-facing
  acceptance, self-review, error-recovery ladder, **debugging intake**, hard rules,
  auto-lessons. *Single source of truth for the process.*
- **`coding-constraints.md`** — stdlib preference, no over-engineering, crash-on-missing-config,
  surgical changes, read-the-entry-file, anti-mirage validation.
- **`testing.md`** — where tests run (a throwaway container on orange, or the Mac without torch) and why a green run is not evidence.
- **`documentation.md`** — `INVARIANT:`+`Why:` and `WHY:` markers, doc tiers, decision pinning.
- **`git-strategy.md`** — S/M straight to `dev`, branch only for L, pre-merge audit,
  `dev→main` only on explicit request.

## On demand (`.claude/rules-scoped/`) — READ BEFORE editing matching paths

| Trigger (files you are about to touch) | Read first |
|---|---|
| `app/audio.py` | `audio.md` — ffmpeg, refused input, temp files, new formats |
| `app/api/**`, `app/{main,pipeline,tasks,history,log}.py` | `api.md` — route rules, OpenAI contract, errors, async tasks |
| `app/backends/**`, `app/speakers/**`, `app/{config,catalog,engine,transcript}.py` | `transcribers.md` — backend contract, engines, speakers, devices |

## Skills (invoke via `/command`)

- `/deploy` — deploy, restart, status, logs, rollback on orange (Docker Compose).
- `/review` — post-implementation self-review. Presents findings; never auto-fixes.
- `/retro` — session retrospective; writes a lesson only when a trigger fired.
- `/reality-audit` — verify these docs against the code and prod (~monthly).
- `/backlog` — triage `plans/BACKLOG.md`, or add a line to it.
- `/concept` — examine a feature idea, write or maintain its concept in `docs/features/`.

## Agents (`.claude/agents/`)

- `plan-reviewer` — cold review of an M or L plan before the user gets it. Its input comes from
  `.claude/scripts/operator_messages.py`. When to run it: `workflow.md` → Plans.

## Artifacts

- `lessons/` — actionable rules extracted from real iterations (triggers in `workflow.md`).
  Flat folder, no index script. Each lesson's rule gets folded into the matching rules file.
- `plans/` — implementation plans, in the shape of `plans/TEMPLATE.md`. `.kilo/plans/` holds only old ones.
- `plans/BACKLOG.md` — out-of-scope findings and deferred checks (format in its header);
  append a line instead of leaving a finding in chat. Triage: `/backlog`.

## Tooling

- **Format/lint**: `ruff` (config in `pyproject.toml`, line-length 120). A PostToolUse
  hook formats new files and files already formatted in HEAD; older ones are left alone, so a
  one-line fix stays one line. Lint manually with `ruff check app/`.
- **Agent hooks**: `.claude/scripts/agent_hooks.py` (guards, scoped-rule reminder, format, backlog count, context-size warning), wired
  in `.claude/settings.json`. After a change run `--self-test`, then probe live: `echo "<trigger>"`
  must be refused. A hook nobody has seen refuse is prose: a dead one looks just like a quiet one.
  Guards match command text, so a quoted trigger is refused too; put such text in a file.
- **Tests**: see `testing.md`.

## Environment facts

- Prod: host `orange` (10.10.1.20), Docker Compose, container `whisper-api-whisper-api-1`,
  port 5042, config `config.orange.json`. `ssh orange` (user `serge`) is enough, root is not needed.
- The systemd unit `whisper.service` is legacy and disabled. Never start or restart it: its conda
  environment lacks the packages of the current code.
- Never edit `config.json` on the server — it legitimately differs from the local copy.
