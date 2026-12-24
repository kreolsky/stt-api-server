---
name: reality-audit
description: >
  Verify CLAUDE.md, RULES.md, rules and skills against the actual code and prod.
  Use when: user says "аудит реальности", "сверь документацию", "проверь CLAUDE.md",
  "актуальны ли правила", "reality audit"; roughly monthly, or after a runtime migration.
  Do NOT use for: reviewing a code change (that is /review).
---

# Reality Audit

Read-only. Check prose against the code and the running service, never against other prose.

1. **Prod facts** (`CLAUDE.md` → Deployment, `RULES.md` → Environment facts, `/deploy`): runtime,
   container name, config file, port, address, paths. Check with `docker compose ps`,
   `docker inspect` and `systemctl is-active whisper.service` over `ssh orange`, and `/health`.
2. **Code facts** (`CLAUDE.md` → Tech Stack and Architecture, `rules-scoped/*.md`): modules,
   endpoints, function names, registered backends. Check with grep in `app/`.
3. **Commands** quoted in rules and skills: read-only ones are run; mutating ones are checked
   only for existing paths, services and flags.
4. **Routing**: every file and skill named in `RULES.md` exists, and every trigger path matches
   real files.
5. **Hooks**: `python3 .claude/scripts/agent_hooks.py --self-test`, then one live probe per guard
   (`echo "<trigger>"` is refused) and one advice probe.
6. **Markers**: each `INVARIANT:` in `app/` has a `Why:` and still matches the code next to it.
7. **Backlog**: cited files still exist; deferred checks that are due get listed.

Report one line per mismatch: `WAS (doc): … / NOW (fact): … / evidence: <command or file:line>`.
Then say what was not checked. **Wait for approval**: a mismatch means one side is wrong, and
the user decides which.
