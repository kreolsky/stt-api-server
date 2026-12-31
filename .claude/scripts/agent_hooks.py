#!/usr/bin/env python3
"""Хуки Claude Code: `agent_hooks.py guard|rules|format|backlog|context`, проверка — `--self-test`.

Контракт: данные приходят JSON-ом на stdin; отказ = stderr + код 2;
совет агенту = hookSpecificOutput.additionalContext на stdout + код 0.
"""

from __future__ import annotations

import datetime
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKLOG = ROOT / "plans" / "BACKLOG.md"

RM_RF = re.compile(r"\brm\s+(?:-\w+\s+)*-(?:\w*[rR]\w*f|\w*f\w*[rR])\w*\s+([^;&|)\n]+)")
DISPOSABLE = re.compile(r"^(/private)?/tmp/.|(^|/)(node_modules|__pycache__|\.cache|\.pytest_cache|\.ruff_cache)(/|$)")
FORCE_PUSH = re.compile(r"\bgit\b[^;&|\n]*\bpush\b[^;&|\n]*\s(--force\S*|-\w*f\w*|\+\S+)(?=[\s'\"]|$)")
LEGACY_UNIT = re.compile(
    r"\bsystemctl\s+(?:-\S+\s+)*(start|restart|enable|reenable|try-restart)\s+(?:-\S+\s+)*whisper\b"
)
ORANGE = re.compile(r"\borange\b|10\.10\.1\.20\b")
STOP_PROD = re.compile(
    r"\bdocker[ -]compose\s+(?:-\S+\s+)*(down|stop|kill|rm)\b"
    r"|\bdocker\s+(?:container\s+)?(stop|kill|rm)\s+[^;&|\n]*whisper-api"
)
CONFIG = r"[^\s;&|'\"]*\bconfig(?:\.orange)?\.json\b"
# WHY: (?<![\w-]), а не \b: иначе флаг --rm у docker run считается командой rm.
CONFIG_WRITE = re.compile(
    rf">\s*{CONFIG}|\bsed\s+[^;&|\n]*-i[^;&|\n]*{CONFIG}|(?<![\w-])(?:tee|rm)\s+[^;&|\n]*{CONFIG}"
)
SCP_TO_ORANGE = re.compile(r"\bscp\s+([^;&|\n]*?)\s\S*(?:orange|10\.10\.1\.20):\S*\s*(?:$|[;&|\n])")

SCOPED_RULES = (
    (re.compile(r"\bapp/audio\.py"), "audio.md"),
    (re.compile(r"\bapp/(?:(?:backends|speakers)/|(?:config|catalog|engine|transcript)\.py)"), "transcribers.md"),
    (re.compile(r"\bapp/(?:api/|(?:main|pipeline|tasks|history|log)\.py)"), "api.md"),
)
SHELL_WRITE = re.compile(r"\bsed\s+[^;&|\n]*-i|\btee\s|>\s*\S*app/|write_text\(|open\([^)\n]*,\s*['\"][wa]")
ITEM = re.compile(r"^- (\d{4}-\d{2}-\d{2}) · ")
RETURN_DATE = re.compile(r"Return no earlier than (\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}(?= UTC))?)")

# WHY: абсолютные токены, не доля окна. Замер 2026-12-30: из 12 сессий проекта 7 перевалили за 150k,
# 3 за 200k, а новая сессия начинается с ~41k, то есть дальше каждый вызов перечитывает лишние 100k+.
CONTEXT_SOFT = 150_000
CONTEXT_HARD = 200_000
TRANSCRIPT_TAIL = 256 * 1024
CONTEXT_AGENT = {
    "soft": "Context ~{k}k >= 150k. A short remainder: finish here. Otherwise finish the current step, then hand off: "
    "update the plan's `## Progress` (no plan: done / next / files in chat) and give the user the exact prompt "
    "for a new session.",
    "hard": "Context ~{k}k >= 200k. Do not start a new step: write the handoff now (plan `## Progress`, or "
    "done / next / files in chat) and give the user the exact prompt for a new session.",
}
CONTEXT_USER = {
    "soft": "Контекст ~{k}k (порог 150k): короткий остаток закончим здесь, длинный лучше перенести в новую сессию.",
    "hard": "Контекст ~{k}k (порог 200k): пора начинать новую сессию.",
}


def refusal(command: str) -> str | None:
    """Причина отказа или None. Сравнивается текст команды, поэтому цитата тоже отклоняется."""
    for match in RM_RF.finditer(command):
        targets = [t.strip("'\"") for t in match.group(1).split()]
        if any(".." in t or not DISPOSABLE.search(t) for t in targets if not t.startswith("-")):
            return "BLOCKED: rm -rf is destructive. Use targeted removal."
    if FORCE_PUSH.search(command):
        return "BLOCKED: force push. Rebase and push normally, or ask the user."
    if LEGACY_UNIT.search(command):
        return "BLOCKED: whisper.service is the disabled legacy unit; prod is the Docker container (see /deploy)."
    if ORANGE.search(command) and STOP_PROD.search(command):
        return "BLOCKED: this takes prod STT down. Use `docker compose restart`, or ask the user first."
    scp = SCP_TO_ORANGE.search(command)
    if (ORANGE.search(command) and CONFIG_WRITE.search(command)) or (scp and re.search(CONFIG, scp.group(1))):
        return "BLOCKED: never edit configs on the server; config.orange.json changes go through git (see /deploy)."
    if scp and re.search(r"\bapp/", scp.group(1)):
        return "BLOCKED: deploy is git pull on the server, not scp (see /deploy)."
    return None


def scoped_rules(tool_input: dict) -> list[str]:
    """Файлы rules-scoped, которые относятся к правке (Write/Edit или пишущая Bash-команда)."""
    text = str(tool_input.get("file_path") or "")
    command = str(tool_input.get("command") or "")
    if not text and SHELL_WRITE.search(command) and not re.match(r"\s*(ssh|scp)\s", command):
        text = command
    return [name for pattern, name in SCOPED_RULES if pattern.search(text)]


def first_time(session: str, name: str) -> bool:
    """True один раз за сессию для каждого имени (файл правил или порог контекста)."""
    latch = Path(tempfile.gettempdir()) / f"stt-rules-{re.sub(r'[^A-Za-z0-9_-]', '_', session)}-{name}"
    if latch.exists():
        return False
    latch.touch()
    return True


def run_rules(payload: dict) -> int:
    due = [n for n in scoped_rules(payload.get("tool_input") or {}) if first_time(str(payload.get("session_id")), n)]
    if due:
        files = ", ".join(f".claude/rules-scoped/{n}" for n in due)
        text = f"Path-scoped rules apply — READ {files} (reminder fires once per session)."
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": text}}))
    return 0


def run_format(payload: dict) -> int:
    path = Path(str((payload.get("tool_input") or {}).get("file_path") or ""))
    if path.suffix != ".py" or not path.is_file() or ROOT not in path.resolve().parents:
        return 0
    rel = path.resolve().relative_to(ROOT).as_posix()
    head = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], capture_output=True)
    # INVARIANT: файл, не отформатированный в HEAD, не форматируем.
    # Why: иначе правка одной строки переписывает весь файл (так устроено большинство старых).
    if head.returncode == 0:
        check = ["ruff", "format", "--check", "--stdin-filename", str(path), "-"]
        if subprocess.run(check, input=head.stdout, capture_output=True, cwd=ROOT).returncode != 0:
            return 0
    subprocess.run(["ruff", "format", str(path)], capture_output=True, cwd=ROOT)
    return 0


def backlog_line(text: str, now: str) -> str:
    """Строка для старта сессии; `now` — `YYYY-MM-DD HH:MM` в UTC, сравнивается как текст."""
    items = [line for line in text.splitlines() if ITEM.match(line)]
    if not items:
        return ""
    due = [m.group(1) for line in items if (m := RETURN_DATE.search(line)) and m.group(1) <= now]
    waiting = [m.group(1) for line in items if (m := RETURN_DATE.search(line)) and m.group(1) > now]
    line = f"backlog: {len(items)} item(s) in plans/BACKLOG.md, triage: /backlog"
    if due:
        line += f"; DUE NOW: {len(due)} deferred check(s), tell the user"
    if waiting:
        line += f"; next deferred check: {min(waiting)}"
    return line


def context_tokens(transcript: Path) -> int | None:
    """Размер контекста по последнему ответу основной сессии (не субагента)."""
    with transcript.open("rb") as f:
        f.seek(max(0, transcript.stat().st_size - TRANSCRIPT_TAIL))
        lines = f.read().decode(errors="replace").splitlines()
    for line in reversed(lines):
        if '"usage"' not in line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:  # хвост файла может начаться с середины строки
            continue
        if entry.get("type") != "assistant" or entry.get("isSidechain"):
            continue
        usage = entry["message"]["usage"]
        keys = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        return sum(usage.get(key) or 0 for key in keys)
    return None


def context_level(tokens: int) -> str | None:
    if tokens >= CONTEXT_HARD:
        return "hard"
    return "soft" if tokens >= CONTEXT_SOFT else None


def run_context(payload: dict) -> int:
    """Предупреждает о большом контексте, по разу за сессию на каждый порог; ничего не блокирует."""
    transcript = Path(str(payload.get("transcript_path") or ""))
    # WHY: внутри субагента путь ведёт к транскрипту основной сессии, и совет ушёл бы не тому агенту.
    if payload.get("agent_id") or not transcript.is_file():
        return 0
    tokens = context_tokens(transcript) or 0
    level = context_level(tokens)
    session = str(payload.get("session_id"))
    if not level or not first_time(session, f"context-{level}"):
        return 0
    if level == "hard":
        first_time(session, "context-soft")  # после сжатия контекста мягкий порог уже не нужен
    k = round(tokens / 1000)
    output = {"hookEventName": payload["hook_event_name"], "additionalContext": CONTEXT_AGENT[level].format(k=k)}
    print(json.dumps({"systemMessage": CONTEXT_USER[level].format(k=k), "hookSpecificOutput": output}))
    return 0


def newest_transcript_tokens() -> int | None:
    """Проверка на настоящем транскрипте: переименованное поле usage иначе молча выключит хук."""
    folder = Path.home() / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(ROOT))
    return context_tokens(max(folder.glob("*.jsonl"), key=lambda p: p.stat().st_mtime))


def self_test() -> int:
    blocked = [
        "rm -rf app/",
        "rm -fr /tmp/../Users/x",
        "rm -rf /tmp/x app",
        "git push --force",
        "git push origin dev -f",
        "git push origin +dev",
        "ssh root@orange 'systemctl restart whisper.service'",
        "ssh orange 'cd x && docker compose down'",
        "ssh orange 'docker stop whisper-api-whisper-api-1'",
        "ssh orange 'sed -i s/a/b/ config.orange.json'",
        "ssh orange 'echo {} > /srv/config.json'",
        "ssh orange 'rm -f /srv/config.orange.json'",
        "ssh orange 'docker run --rm x; rm config.json'",
        "ssh orange 'echo {} | tee config.json'",
        "scp config.json orange:/srv/",
        "scp app/routes.py orange:/srv/app/",
    ]
    allowed = [
        "rm -rf /tmp/x app/__pycache__",
        "rm file.txt",
        "git push origin dev",
        "git push -q origin dev && rm -f x",
        "git push origin fix-foo",
        "ssh orange 'cd x && docker compose restart'",
        "ssh orange 'docker compose up -d --build'",
        "docker compose down",
        "ssh orange 'systemctl status whisper.service'",
        "ssh orange 'cat config.orange.json'",
        "ssh orange 'docker run --rm x python server.py --config config.orange.json'",
        "scp orange:/srv/config.json /tmp/x/",
        "sed -i '' s/a/b/ config.json",
    ]
    item = "- 2026-01-01 · session · Return no earlier than 2026-01-05 14:00 UTC: x · y · S"
    checks = [(f"must block: {c}", refusal(c) is not None) for c in blocked]
    checks += [(f"must allow: {c}", refusal(c) is None) for c in allowed]
    checks += [
        ("rules: edit", scoped_rules({"file_path": "/r/app/backends/x.py"}) == ["transcribers.md"]),
        ("rules: core", scoped_rules({"file_path": "/r/app/engine.py"}) == ["transcribers.md"]),
        ("rules: audio", scoped_rules({"file_path": "/r/app/audio.py"}) == ["audio.md"]),
        ("rules: bash write", scoped_rules({"command": "sed -i '' s/a/b/ app/api/routes.py"}) == ["api.md"]),
        ("rules: bash read", scoped_rules({"command": "cat app/backends/x.py"}) == []),
        ("rules: unrelated", scoped_rules({"file_path": "/r/server.py"}) == []),
        ("backlog: due", "DUE NOW: 1" in backlog_line(item, "2026-01-05 14:00")),
        ("backlog: waiting", "next deferred check: 2026-01-05 14:00" in backlog_line(item, "2026-01-05 13:59")),
        ("backlog: date only", "DUE NOW: 1" in backlog_line(item.replace(" 14:00 UTC", ""), "2026-01-05 00:00")),
        ("backlog: empty", backlog_line("# Backlog", "2026-01-01 00:00") == ""),
        ("context: below", context_level(CONTEXT_SOFT - 1) is None),
        ("context: soft", context_level(CONTEXT_SOFT) == "soft"),
        ("context: hard", context_level(CONTEXT_HARD) == "hard"),
        ("context: real transcript", bool(newest_transcript_tokens())),
    ]
    failed = [name for name, ok in checks if not ok]
    print("\n".join(failed) or f"self-test: {len(checks)} cases ok")
    return 1 if failed else 0


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "--self-test":
        return self_test()
    if mode == "backlog":
        line = backlog_line(
            BACKLOG.read_text(encoding="utf-8"), f"{datetime.datetime.now(datetime.UTC):%Y-%m-%d %H:%M}"
        )
        if line:
            print(line)
        return 0
    payload = json.load(sys.stdin)
    if mode == "rules":
        return run_rules(payload)
    if mode == "format":
        return run_format(payload)
    if mode == "context":
        return run_context(payload)
    if mode == "guard":
        reason = refusal(str((payload.get("tool_input") or {}).get("command") or ""))
        if reason:
            print(reason, file=sys.stderr)
            # INVARIANT: код отказа — 2. Why: код 1 Claude Code считает сбоем хука и команду выполняет.
            return 2
        return 0
    print(__doc__, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
