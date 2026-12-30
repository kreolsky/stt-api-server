"""
Бэкенд TinyASR (Rust, только CPU) через ctypes.
Контракт библиотеки — заголовки tinyasr.h и tinylid.h на коммите, закреплённом в Dockerfile.
"""

import ctypes
import json
import logging
from pathlib import Path
from typing import Any

from ..audio import BYTES_PER_SAMPLE, BYTES_PER_SECOND, SAMPLE_RATE, PcmFile
from ..config import ConfigError, check_keys, check_type
from ..transcript import Transcript, Word, join_words, ms_to_seconds

logger = logging.getLogger("app.backends.tinyasr")

_SETTINGS = {"lib_path": str, "model_path": str, "vad_path": str, "lid_path": str, "threads": int}

# По первой порции определяется язык: tinylid.h советует для этого минуту от начала записи.
_CHUNK_BYTES = 60 * BYTES_PER_SECOND

_PADDING_MS = 500
_PADDING = bytes(_PADDING_MS * SAMPLE_RATE // 1000 * BYTES_PER_SAMPLE)

_NO_SPEECH_LANGUAGE = "ru"
_DEFAULT_BEAM = 0

_ERROR_LEN = 512
_LANG_LEN = 32

_ptr = ctypes.c_void_p
_str = ctypes.c_char_p
_size = ctypes.c_size_t

# Имя функции → (restype, argtypes). Аудио (const float *) передаётся как bytes.
_PROTOTYPES = {
    "tinyasr_load_file": (_ptr, [_str, _str, _str, _size]),
    "tinyasr_set_threads": (None, [_ptr, ctypes.c_uint32]),
    "tinyasr_lang_count": (ctypes.c_uint32, [_ptr]),
    "tinyasr_lang": (_str, [_ptr, ctypes.c_uint32]),
    "tinyasr_file_new": (_ptr, [_ptr, _str, ctypes.c_uint32, _str, _size]),
    "tinyasr_file_push": (None, [_ptr, _str, _size]),
    "tinyasr_file_finish": (None, [_ptr]),
    "tinyasr_file_next": (_str, [_ptr]),
    "tinyasr_file_free": (None, [_ptr]),
    "tinylid_load": (_ptr, [_str, _size]),
    "tinylid_set_vad": (ctypes.c_int32, [_ptr, _str, _size]),
    "tinylid_detect": (ctypes.c_int32, [_ptr, _str, _size, _str, _str, _size, ctypes.POINTER(ctypes.c_float)]),
}


def _load_library(lib_path: str) -> ctypes.CDLL:
    """Загружает libtinyasr.so и объявляет сигнатуры используемых функций."""
    lib = ctypes.CDLL(lib_path)
    for name, (restype, argtypes) in _PROTOTYPES.items():
        function = getattr(lib, name)
        # WHY: без restype/argtypes ctypes обрезает 64-битные указатели до int.
        function.restype = restype
        function.argtypes = argtypes
    return lib


def _to_word(raw: dict[str, Any]) -> Word:
    """Слово библиотеки → Word; время — от начала записи, без добавленной тишины."""

    def shift(seconds: float) -> float:
        return ms_to_seconds(max(0, round(seconds * 1000) - _PADDING_MS))

    return Word(raw["text"], shift(raw["start"]), shift(raw["end"]), bool(raw.get("join")))


class TinyASRBackend:
    """Реализация Backend на TinyASR; язык без указания определяется по аудио."""

    def __init__(self, settings: dict[str, Any]) -> None:
        """
        Raises:
            ConfigError: Неверные ключи settings.
            OSError: Не найдена библиотека или файл модели.
            RuntimeError: Библиотека отвергла файл модели.
        """
        check_keys(settings, set(_SETTINGS), set(), "tinyasr")
        for name, expected in _SETTINGS.items():
            check_type(settings[name], expected, f"tinyasr.{name}")

        self._lib = _load_library(settings["lib_path"])
        self._load_models(settings["model_path"], settings["vad_path"], settings["lid_path"], settings["threads"])
        self.languages = [
            self._lib.tinyasr_lang(self._models, i).decode() for i in range(self._lib.tinyasr_lang_count(self._models))
        ]
        logger.info("Модель TinyASR загружена: %s (языки: %s)", settings["model_path"], self.languages)

    def _load_models(self, model_path: str, vad_path: str, lid_path: str, threads: int) -> None:
        """Загружает распознаватель и определитель языка (tinylid)."""
        error = ctypes.create_string_buffer(_ERROR_LEN)
        self._models = self._lib.tinyasr_load_file(model_path.encode(), vad_path.encode(), error, _ERROR_LEN)
        if self._models is None:
            raise RuntimeError(f"TinyASR не загрузил модель {model_path}: {error.value.decode()}")
        self._lib.tinyasr_set_threads(self._models, threads)

        lid = Path(lid_path).read_bytes()
        self._lid = self._lib.tinylid_load(lid, len(lid))
        if self._lid is None:
            raise RuntimeError(f"TinyASR не загрузил модель определения языка {lid_path}")

        vad = Path(vad_path).read_bytes()
        if self._lib.tinylid_set_vad(self._lid, vad, len(vad)) != 0:
            raise RuntimeError(f"tinylid не принял модель VAD {vad_path}")

    def check_options(self, options: dict[str, Any]) -> None:
        if options:
            raise ConfigError(f"tinyasr: у модели нет параметров, получено {sorted(options)}")

    def transcribe(self, pcm: PcmFile, language: str | None, words: bool, options: dict[str, Any]) -> Transcript:
        """Распознаёт файл порциями, не держа всё аудио в памяти."""
        raw_words, used_language = self._recognize(pcm.path, language)
        found = [_to_word(raw) for raw in raw_words]
        return Transcript(join_words(found), None, found if words else None, used_language)

    def _resolve_language(self, language: str | None, audio: bytes) -> str:
        """Поддерживаемый язык запроса, иначе — определённый по аудио, без речи — _NO_SPEECH_LANGUAGE."""
        code = (language or "").strip().lower()
        if code in self.languages:
            return code
        detected = self._detect_language(audio)
        logger.info("Язык запроса: %s, определён по аудио: %s", language, detected or "нет речи")
        return detected or _NO_SPEECH_LANGUAGE

    def _detect_language(self, audio: bytes) -> str | None:
        """Определяет язык среди языков модели; None — речи нет."""
        detected = ctypes.create_string_buffer(_LANG_LEN)
        status = self._lib.tinylid_detect(
            self._lid,
            audio,
            len(audio) // BYTES_PER_SAMPLE,
            ",".join(self.languages).encode(),
            detected,
            _LANG_LEN,
            None,
        )
        if status < 0:
            raise RuntimeError("tinylid_detect: недопустимые аргументы")
        return detected.value.decode() if status == 1 else None

    def _drain(self, handle: int) -> list[dict[str, Any]]:
        """Забирает все готовые слова."""
        words = []
        while (piece := self._lib.tinyasr_file_next(handle)) is not None:
            words.extend(json.loads(piece))
        return words

    def _recognize(self, path: Path, language: str | None) -> tuple[list[dict[str, Any]], str]:
        """Слова библиотеки (время — от начала добавленной тишины) и язык распознавания."""
        with path.open("rb") as audio:
            chunk = audio.read(_CHUNK_BYTES)
            # INVARIANT: язык определён до начала распознавания, неизвестный не подменяется языком по умолчанию.
            # Why: с неверным, но поддерживаемым языком TinyASR молча теряет текст, вплоть до пустой строки.
            resolved = self._resolve_language(language, chunk)

            error = ctypes.create_string_buffer(_ERROR_LEN)
            handle = self._lib.tinyasr_file_new(self._models, resolved.encode(), _DEFAULT_BEAM, error, _ERROR_LEN)
            if handle is None:
                raise RuntimeError(f"TinyASR не начал распознавание: {error.value.decode()}")
            try:
                # INVARIANT: перед аудио всегда идёт тишина.
                # Why: если речь начинается с первого сэмпла, TinyASR может потерять первое слово.
                self._lib.tinyasr_file_push(handle, _PADDING, len(_PADDING) // BYTES_PER_SAMPLE)

                words = []
                while chunk:
                    self._lib.tinyasr_file_push(handle, chunk, len(chunk) // BYTES_PER_SAMPLE)
                    words.extend(self._drain(handle))
                    chunk = audio.read(_CHUNK_BYTES)

                self._lib.tinyasr_file_finish(handle)
                words.extend(self._drain(handle))
                return words, resolved
            finally:
                self._lib.tinyasr_file_free(handle)


BACKEND = TinyASRBackend
