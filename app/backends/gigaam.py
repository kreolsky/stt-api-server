"""Бэкенд GigaAM: модели с двумя головами (v4_rnnt, multilingual_v2_rnnt)."""

import logging
import re
from dataclasses import replace
from typing import Any

from ..audio import BYTES_PER_SAMPLE, SAMPLE_RATE, PcmFile
from ..config import ConfigError, check_keys, check_type
from ..transcript import SENTENCE_END, Segment, Transcript, Word, ms_to_seconds

logger = logging.getLogger("app.backends.gigaam")

# Записи короче (с) не распознаются: ответ — пустой текст.
_MIN_AUDIO_S = 0.1

# Записи длиннее (с) распознаются кусками через transcribe_longform.
_LONGFORM_THRESHOLD_S = 25.0

# Пауза (с), до которой соседние фрагменты речи склеиваются в один кусок
# longform. В gigaam по умолчанию 0.7 — рвёт речь на паузах раздумья.
_MERGE_GAP_S = 1.5

_FIRST_LETTER = re.compile(r"[^\W\d_]")


def _patch_load_audio() -> None:
    """
    Заменяет gigaam.load_audio чтением готового PCM-файла, без второго запуска ffmpeg.

    RuntimeError — у модулей библиотеки нет load_audio: её версия не та, под которую написан патч.
    """
    import gigaam.model
    import gigaam.preprocess
    import gigaam.vad_utils
    import torch

    def load_pcm(audio_path: str, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"PCM-файл всегда {SAMPLE_RATE} Гц, запрошено {sample_rate}")
        with open(audio_path, "rb") as f:
            samples = f.seek(0, 2) // BYTES_PER_SAMPLE
        return torch.from_file(audio_path, shared=False, size=samples, dtype=torch.float32)

    # WHY: model и vad_utils импортируют load_audio по имени — подменяем и там.
    for module in (gigaam.preprocess, gigaam.model, gigaam.vad_utils):
        if not hasattr(module, "load_audio"):
            raise RuntimeError(f"{module.__name__}: нет load_audio, несовместимая версия gigaam")
        module.load_audio = load_pcm


def _continues(previous: str, text: str) -> bool:
    """Продолжает ли text фразу previous, начавшись с заглавной буквы (не аббревиатуры)."""
    first = _FIRST_LETTER.search(text)
    if SENTENCE_END.search(previous) or not first or not first.group().isupper():
        return False
    return not text[first.end() : first.end() + 1].isupper()


def _lower_first_letter(text: str) -> str:
    return _FIRST_LETTER.sub(lambda m: m.group().lower(), text, count=1)


def _lower_first_word(words: list[Word]) -> list[Word]:
    """То же изменение, что _lower_first_letter делает с текстом: первая буква среди всех слов."""
    for i, word in enumerate(words):
        if _FIRST_LETTER.search(word.text):
            return [*words[:i], replace(word, text=_lower_first_letter(word.text)), *words[i + 1 :]]
    return words


def _join_segments(parts: list[tuple[Segment, list[Word]]]) -> list[tuple[Segment, list[Word]]]:
    """Выравнивает регистр на стыках независимо распознанных кусков longform.

    Голова e2e пишет каждый кусок как отдельное предложение — первое слово с
    заглавной. Если предыдущий кусок не закончился знаком конца предложения,
    это продолжение фразы: первую букву делаем строчной, в тексте и в словах.
    Аббревиатуры (вторая буква тоже заглавная) не трогаем. Имя собственное на
    стыке станет строчным — осознанный компромисс.
    """
    out: list[tuple[Segment, list[Word]]] = []
    for segment, words in parts:
        text = segment.text.strip()
        if not text:
            continue
        if out and _continues(out[-1][0].text, text):
            text, words = _lower_first_letter(text), _lower_first_word(words)
        out.append((replace(segment, text=text), words))
    return out


def _seconds(value: float) -> float:
    return ms_to_seconds(int(value * 1000))


def _to_words(words: list[Any] | None) -> list[Word]:
    return [Word(w.text, _seconds(w.start), _seconds(w.end)) for w in words or []]


class GigaAMBackend:
    """Реализация Backend на GigaAM."""

    def __init__(self, settings: dict[str, Any]) -> None:
        """
        Raises:
            ConfigError: Неверные ключи или типы settings или у модели нет голов.
            Exception: Нет GPU с индексом device_id, веса не загрузились или версия gigaam не подходит патчу.
        """
        check_keys(settings, {"variant"}, {"device_id"}, "gigaam")
        check_type(settings["variant"], str, "gigaam.variant")
        device_id = settings.get("device_id", 0)
        check_type(device_id, int, "gigaam.device_id")

        import gigaam
        import gigaam.vad_utils
        import torch

        from .device import resolve_device

        # INVARIANT: cuDNN выключен. Why: он компилирует ядра под каждую новую длину
        # аудио и в каждом новом потоке, не освобождая их исходники (~2 ГБ RAM в день).
        torch.backends.cudnn.enabled = False
        _patch_load_audio()

        self.variant = settings["variant"]
        device = resolve_device(device_id)
        logger.info("Загрузка модели GigaAM: %s (device=%s)", self.variant, device)
        self._model = gigaam.load_model(self.variant, device=str(device))
        if not hasattr(self._model, "heads"):
            raise ConfigError(f"gigaam: у модели {self.variant} нет голов e2e и raw")
        self._patch_decode()

        # WHY: get_vad_model кэширует модель по устройству; прогреваем на загрузке, чтобы первый
        # longform-запрос не платил за скачивание и инициализацию. Ключ кэша — тот же объект, что у longform.
        gigaam.vad_utils.get_vad_model(self._model._device)

        embedding = self._model.language_embedding
        self._languages = set(embedding.languages) if embedding is not None else set()
        logger.info("Модель GigaAM загружена: %s (device=%s)", self.variant, device)

    def _patch_decode(self) -> None:
        """
        Заменяет _decode модели: декодируется только голова self._head, а не все.

        RuntimeError — у модели нет нужных методов: версия gigaam не та, под которую написан патч.
        """
        model = self._model
        for name in ("_decode", "_decode_head", "decodings"):
            if not hasattr(model, name):
                raise RuntimeError(f"{type(model).__name__}: нет {name}, несовместимая версия gigaam")

        def decode(encoded: Any, encoded_lengths: Any, wav_lengths: Any, word_timestamps: bool = False) -> Any:
            name = self._head
            head, decoding = model.heads[name], model.decodings[name]
            return {name: model._decode_head(head, decoding, encoded, encoded_lengths, wav_lengths, word_timestamps)}

        # WHY: библиотека декодирует обе головы, а запросу нужна одна. Без второй 562 с аудио занимают
        # 1,01 с вместо 1,51, а 20 с — 0,120 вместо 0,197 (RTX 3090); текст, слова и сегменты те же.
        model._decode = decode

    def check_options(self, options: dict[str, Any]) -> None:
        check_keys(options, {"head"}, set(), f"gigaam ({self.variant})")
        if options["head"] not in self._model.heads:
            raise ConfigError(
                f"gigaam: у модели {self.variant} нет головы {options['head']!r}, есть {list(self._model.heads)}"
            )

    def transcribe(self, pcm: PcmFile, language: str | None, words: bool, options: dict[str, Any]) -> Transcript:
        """Короткая запись — без сегментов, длинная — по сегменту на кусок longform, короче _MIN_AUDIO_S — пустой текст."""
        code = (language or "").strip().lower()
        tag = code if code in self._languages else None
        # WHY: на нескольких миллисекундах GigaAM падает (stft).
        if pcm.duration < _MIN_AUDIO_S:
            return Transcript("", None, [] if words else None, tag)
        # WHY: голову читает замена _decode; атрибута достаточно — все вызовы идут из одного потока (base.py).
        self._head = options["head"]
        longform = pcm.duration > _LONGFORM_THRESHOLD_S
        if longform:
            heads = self._model.transcribe_longform(
                str(pcm.path), word_timestamps=words, merge_gap=_MERGE_GAP_S, language=tag
            )
        else:
            heads = self._model.transcribe(str(pcm.path), word_timestamps=words, language=tag)

        # INVARIANT: обе головы, e2e и raw, доступны у обеих моделей GigaAM; голову выбирает запрос.
        # Why: клиентам нужен и оформленный, и сырой текст.
        result = heads[self._head]
        transcript = self._from_longform(result, words) if longform else self._from_short(result, words)
        return replace(transcript, language=tag)

    @staticmethod
    def _from_short(result: Any, words: bool) -> Transcript:
        if not words:
            return Transcript(result.text, None, None)
        found = _to_words(result.words)
        return Transcript(" ".join(word.text for word in found), None, found)

    @staticmethod
    def _from_longform(result: Any, words: bool) -> Transcript:
        parts = _join_segments(
            [(Segment(s.text, _seconds(s.start), _seconds(s.end)), _to_words(s.words)) for s in result.segments]
        )
        return Transcript(
            text=" ".join(segment.text for segment, _ in parts),
            segments=[segment for segment, _ in parts],
            words=[word for _, found in parts for word in found] if words else None,
        )


BACKEND = GigaAMBackend
