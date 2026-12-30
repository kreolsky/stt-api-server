#!/usr/bin/env python3
"""Печатает сообщения самого пользователя из транскрипта сессии: вход для агента plan-reviewer.

Перед каждым сообщением идёт конец ответа агента, на который оно отвечает: без него «1. Да» не прочитать.

`operator_messages.py <transcript.jsonl>`; проверка — `--self-test`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NOISE = re.compile(
    r"<(system-reminder|local-command-stdout|local-command-caveat|task-notification|agent-message|ide_\w+)\b[^>]*>"
    r".*?</\1>",
    re.S,
)
REPLY_TAIL = 1500
SKIP = ("[Request interrupted", "Caveat:")


def message_text(entry: dict) -> str:
    """Текст пользователя или '' (результат инструмента, тело скилла, сводка сжатия, субагент)."""
    if entry.get("type") != "user" or any(entry.get(k) for k in ("isMeta", "isCompactSummary", "isSidechain")):
        return ""
    content = entry["message"]["content"]
    parts = [content] if isinstance(content, str) else [p["text"] for p in content if p.get("type") == "text"]
    text = NOISE.sub("", "\n".join(parts)).strip()
    return "" if text.startswith(SKIP) else text


def question_answers(entry: dict) -> str:
    """Ответы на AskUserQuestion: решения пользователя, которые приходят как результат инструмента."""
    result = entry.get("toolUseResult")
    answers = result.get("answers") if isinstance(result, dict) else None
    if not isinstance(answers, dict):
        return ""
    return "\n".join(f"[answer] {question} -> {answer}" for question, answer in answers.items())


def reply_text(entry: dict) -> str:
    """Видимый текст ответа агента или ''."""
    if entry.get("type") != "assistant" or entry.get("isSidechain"):
        return ""
    return "\n".join(p["text"] for p in entry["message"]["content"] if p.get("type") == "text").strip()


def operator_messages(lines: list[str]) -> list[tuple[str, str]]:
    """Пары (конец предыдущего ответа агента, сообщение пользователя) по порядку."""
    pairs, reply = [], ""
    for line in lines:
        entry = json.loads(line)
        reply = reply_text(entry) or reply
        if text := message_text(entry) or question_answers(entry):
            pairs.append((reply[-REPLY_TAIL:], text))
            reply = ""
    return pairs


def self_test() -> int:
    rows = [
        {"type": "user", "message": {"content": "make it"}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "noise"}]}},
        {"type": "user", "isMeta": True, "message": {"content": "skill body"}},
        {"type": "user", "message": {"content": [{"type": "text", "text": "ok <system-reminder>r</system-reminder>"}]}},
        {"type": "user", "message": {"content": "[Request interrupted by user]"}},
        {"type": "user", "toolUseResult": {"answers": {"Which?": "A"}}, "message": {"content": []}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Delete it?"}]}},
        {"type": "user", "message": {"content": "yes"}},
    ]
    got = operator_messages([json.dumps(row) for row in rows])
    ok = got == [("", "make it"), ("", "ok"), ("", "[answer] Which? -> A"), ("Delete it?", "yes")]
    print("self-test: ok" if ok else f"self-test: FAIL {got}")
    return 0 if ok else 1


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 1
    if sys.argv[1] == "--self-test":
        return self_test()
    messages = operator_messages(Path(sys.argv[1]).read_text(encoding="utf-8").splitlines())
    if not messages:
        print(f"no user messages in {sys.argv[1]}", file=sys.stderr)
        return 1
    for i, (reply, text) in enumerate(messages, 1):
        if reply:
            print(f"--- agent's reply before message {i} (tail, context only)\n{reply}\n")
        print(f"### USER MESSAGE {i}\n{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
