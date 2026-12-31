"""Форматы ответа: json, text, verbose_json, srt, vtt, а для моделей с говорящими — json, text, srt, vtt, diarized_json."""

import html
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from ..speakers.assembly import speaker_letter
from ..transcript import Segment, Transcript, Utterance, Word, group_words

ResponseFormat = Literal["json", "text", "verbose_json", "srt", "vtt", "diarized_json"]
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
    body = {"text": _plain_text(transcript), **info}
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
    return _plain_text(transcript) + "\n"


def _plain_text(transcript: Transcript) -> str:
    """Текст, а у модели с говорящими — реплики вида «[MM:SS–MM:SS] Говорящий N: …» через пустую строку."""
    if transcript.utterances is None:
        return transcript.text
    return "\n\n".join(
        f"[{_short_clock(u.start)}–{_short_clock(u.end)}] {_speaker_label(u.speaker)}: {u.text}"
        for u in transcript.utterances
    )


def _speaker_label(number: int) -> str:
    return f"Говорящий {number + 1}"


def _diarized_json(transcript: Transcript, options: OutputOptions, info: dict[str, Any]) -> dict[str, Any]:
    """Поля TranscriptionDiarized из openai-python и поля json-ответа (info)."""
    utterances = transcript.utterances or []
    seconds = round(info["duration_seconds"], 3)
    return {
        "task": "transcribe",
        "duration": seconds,
        "text": " ".join(u.text for u in utterances),
        "segments": [_diarized_segment(i, u) for i, u in enumerate(utterances)],
        "usage": {"type": "duration", "seconds": seconds},
        **info,
    }


def _diarized_segment(index: int, utterance: Utterance) -> dict[str, Any]:
    segment = {
        "type": "transcript.text.segment",
        "id": f"seg_{index}",
        "speaker": speaker_letter(utterance.speaker),
        "start": utterance.start,
        "end": utterance.end,
        "text": utterance.text,
    }
    return segment if utterance.emotion is None else {**segment, "emotion": utterance.emotion}


def _cues(transcript: Transcript) -> list[tuple[int | None, Segment]]:
    """Субтитры с номером говорящего; None — запрос к обычной модели."""
    if transcript.utterances is None:
        return [(None, cue) for cue in group_words(transcript.words or [])]
    # INVARIANT: в одном субтитре не бывает слов двух говорящих, даже если реплика длится доли секунды.
    # Why: метка в субтитре одна, и чужие слова были бы приписаны не тому человеку.
    return [(u.speaker, cue) for u in transcript.utterances for cue in group_words(u.words)]


def _srt(transcript: Transcript, options: OutputOptions, info: dict[str, Any]) -> str:
    blocks = []
    for i, (speaker, cue) in enumerate(_cues(transcript), 1):
        mark = "" if speaker is None else f"{_speaker_label(speaker)}: "
        blocks.append(f"{i}\n{_interval(cue, ',')}\n{mark}{cue.text}\n\n")
    return "".join(blocks)


def _vtt(transcript: Transcript, options: OutputOptions, info: dict[str, Any]) -> str:
    blocks = []
    for speaker, cue in _cues(transcript):
        mark = "" if speaker is None else f"<v {_speaker_label(speaker)}>"
        # WHY: в WebVTT символы & и < начинают разметку, а строка с --> — новую реплику.
        blocks.append(f"{_interval(cue, '.')}\n{mark}{html.escape(cue.text, quote=False)}\n\n")
    return "WEBVTT\n\n" + "".join(blocks)


def _interval(cue: Segment, separator: str) -> str:
    return f"{_clock(cue.start, separator)} --> {_clock(cue.end, separator)}"


def _clock(seconds: float, separator: str) -> str:
    rest, ms = divmod(_ms(seconds), 1000)
    minutes, s = divmod(rest, 60)
    hours, m = divmod(minutes, 60)
    return f"{hours:02}:{m:02}:{s:02}{separator}{ms:03}"


def _short_clock(seconds: float) -> str:
    minutes, second = divmod(int(seconds), 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours}:{minute:02}:{second:02}" if hours else f"{minute:02}:{second:02}"


def _ms(seconds: float) -> int:
    # WHY: round, а не int — см. ms_to_seconds.
    return round(seconds * 1000)


_RENDERERS: dict[ResponseFormat, Callable[[Transcript, OutputOptions, dict[str, Any]], dict[str, Any] | str]] = {
    "json": _json,
    "text": _text,
    "verbose_json": _verbose_json,
    "srt": _srt,
    "vtt": _vtt,
    "diarized_json": _diarized_json,
}
