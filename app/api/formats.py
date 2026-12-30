"""Форматы ответа: json, text, verbose_json, srt, vtt."""

import html
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from ..transcript import Segment, Transcript, Word, group_words

ResponseFormat = Literal["json", "text", "verbose_json", "srt", "vtt"]
Granularity = Literal["word", "segment"]


@dataclass(frozen=True)
class OutputOptions:
    """Что клиент хочет получить. return_timestamps действует только на json, granularities — на verbose_json."""

    response_format: ResponseFormat = "json"
    return_timestamps: bool = False
    granularities: frozenset[Granularity] = frozenset()

    @property
    def needs_words(self) -> bool:
        if self.response_format == "json":
            return self.return_timestamps
        return self.response_format != "text"


def render(transcript: Transcript, options: OutputOptions, info: dict[str, Any]) -> dict[str, Any] | str:
    """Тело ответа; info — поля json-ответа, не зависящие от текста: длительность, модель, время обработки."""
    return _RENDERERS[options.response_format](transcript, options, info)


def _json(transcript: Transcript, options: OutputOptions, info: dict[str, Any]) -> dict[str, Any]:
    body = {"text": transcript.text, **info}
    if not options.return_timestamps:
        return body
    # WHY: сегменты бэкенда, а если их нет — слова: так отвечал старый API, и video-tools на это рассчитывает.
    entries = transcript.segments if transcript.segments is not None else transcript.words or []
    segments = [{"start_time_ms": _ms(e.start), "end_time_ms": _ms(e.end), "text": e.text} for e in entries]
    return {"segments": segments, **body}


def _verbose_json(transcript: Transcript, options: OutputOptions, info: dict[str, Any]) -> dict[str, Any]:
    """Поля OpenAI, кроме статистики декодера Whisper (tokens, avg_logprob и прочее): у этих моделей её нет."""
    # INVARIANT: verbose_json содержит все поля json-ответа (info).
    # Why: роутер заменяет return_timestamps=true на verbose_json, а его клиенты раньше получали обычный json.
    body: dict[str, Any] = {
        "task": "transcribe",
        "language": transcript.language or "",
        "duration": info["duration_seconds"],
        "text": transcript.text,
        **info,
    }
    words = transcript.words or []
    if not options.granularities or "segment" in options.granularities:
        segments = transcript.segments if transcript.segments is not None else group_words(words)
        body["segments"] = [{"id": i, "start": s.start, "end": s.end, "text": s.text} for i, s in enumerate(segments)]
    if "word" in options.granularities:
        body["words"] = [{"word": w.text, "start": w.start, "end": w.end} for w in _merge_joined(words)]
    return body


def _merge_joined(words: list[Word]) -> list[Word]:
    """Присоединяет примыкающие слова к предыдущим: признака join в ответе нет, клиент вставил бы лишние пробелы."""
    merged: list[Word] = []
    for word in words:
        if word.join and merged:
            merged[-1] = replace(merged[-1], text=merged[-1].text + word.text, end=word.end)
        else:
            merged.append(word)
    return merged


def _text(transcript: Transcript, options: OutputOptions, info: dict[str, Any]) -> str:
    return transcript.text + "\n"


def _srt(transcript: Transcript, options: OutputOptions, info: dict[str, Any]) -> str:
    cues = enumerate(group_words(transcript.words or []), 1)
    return "".join(f"{i}\n{_interval(cue, ',')}\n{cue.text}\n\n" for i, cue in cues)


def _vtt(transcript: Transcript, options: OutputOptions, info: dict[str, Any]) -> str:
    # WHY: в WebVTT символы & и < начинают разметку, а строка с --> — новую реплику.
    cues = (
        f"{_interval(cue, '.')}\n{html.escape(cue.text, quote=False)}\n\n"
        for cue in group_words(transcript.words or [])
    )
    return "WEBVTT\n\n" + "".join(cues)


def _interval(cue: Segment, separator: str) -> str:
    return f"{_clock(cue.start, separator)} --> {_clock(cue.end, separator)}"


def _clock(seconds: float, separator: str) -> str:
    rest, ms = divmod(_ms(seconds), 1000)
    minutes, s = divmod(rest, 60)
    hours, m = divmod(minutes, 60)
    return f"{hours:02}:{m:02}:{s:02}{separator}{ms:03}"


def _ms(seconds: float) -> int:
    # WHY: round, а не int — см. ms_to_seconds.
    return round(seconds * 1000)


_RENDERERS: dict[ResponseFormat, Callable[[Transcript, OutputOptions, dict[str, Any]], dict[str, Any] | str]] = {
    "json": _json,
    "text": _text,
    "verbose_json": _verbose_json,
    "srt": _srt,
    "vtt": _vtt,
}
