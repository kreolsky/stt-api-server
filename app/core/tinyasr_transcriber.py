"""
Модуль tinyasr_transcriber.py — транскрайбер на основе TinyASR (Rust, только CPU) через ctypes.
Контракт библиотеки — заголовки tinyasr.h и tinylid.h на коммите, закреплённом в Dockerfile.
"""

import ctypes
import json
import logging
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import IO, Dict, List, Optional, Tuple, Union

from .config import AppConfig
from .registry import register_model

logger = logging.getLogger("app.tinyasr_transcriber")

# Библиотека принимает только моно float32 16 кГц.
_SAMPLE_RATE = 16000
_BYTES_PER_SAMPLE = ctypes.sizeof(ctypes.c_float)

# Порция чтения из ffmpeg. По первой порции определяется язык: tinylid.h
# советует для этого минуту от начала записи.
_CHUNK_BYTES = 60 * _SAMPLE_RATE * _BYTES_PER_SAMPLE

_PADDING_MS = 500
_PADDING = bytes(_PADDING_MS * _SAMPLE_RATE // 1000 * _BYTES_PER_SAMPLE)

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


def _join_words(words: List[Dict]) -> str:
    """Склеивает слова пробелами; слово с join=true примыкает к предыдущему."""
    return "".join(word["text"] if word.get("join") else " " + word["text"] for word in words).strip()


def _to_segments(words: List[Dict]) -> List[Dict]:
    """Один сегмент на слово, время — от начала исходного файла (без добавленной тишины)."""

    def to_ms(seconds: float) -> int:
        return max(0, round(seconds * 1000) - _PADDING_MS)

    return [
        {"start_time_ms": to_ms(word["start"]), "end_time_ms": to_ms(word["end"]), "text": word["text"]}
        for word in words
    ]


@register_model("tinyasr")
class TinyASRTranscriber:
    """
    Класс для распознавания речи с помощью TinyASR.

    Attributes:
        config (AppConfig): Типизированная конфигурация приложения.
        return_timestamps (bool): Флаг возврата временных меток по умолчанию.
        languages (List[str]): Коды языков загруженной модели.
    """

    def __init__(self, config: AppConfig):
        """
        Загружает библиотеку и модели.

        Args:
            config: Типизированная конфигурация приложения.

        Raises:
            KeyError: В секции модели нет обязательного ключа.
            OSError: Не найдена библиотека или файл модели.
            RuntimeError: Библиотека отвергла файл модели.
        """
        self.config = config
        self.return_timestamps = config.return_timestamps
        self._inference_lock = threading.Semaphore(config.max_concurrent_inference)
        self._models = None
        self._lid = None

        lib_path = config.model["lib_path"]
        model_path = config.model["model_path"]
        vad_path = config.model["vad_path"]
        lid_path = config.model["lid_path"]
        threads = config.model["threads"]

        self._lib = _load_library(lib_path)
        self._load_models(model_path, vad_path, lid_path, threads)
        self.languages = [
            self._lib.tinyasr_lang(self._models, i).decode() for i in range(self._lib.tinyasr_lang_count(self._models))
        ]
        logger.info("Модель TinyASR загружена: %s (языки: %s, потоков: %d)", model_path, self.languages, threads)

    @property
    def is_ready(self) -> bool:
        return self._models is not None and self._lid is not None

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

    def _resolve_language(self, language: Optional[str], audio: bytes) -> str:
        """Поддерживаемый язык запроса, иначе — определённый по аудио, без речи — _NO_SPEECH_LANGUAGE."""
        code = (language or "").strip().lower()
        if code in self.languages:
            return code
        detected = self._detect_language(audio)
        logger.info("Язык запроса: %s, определён по аудио: %s", language, detected or "нет речи")
        return detected or _NO_SPEECH_LANGUAGE

    def _detect_language(self, audio: bytes) -> Optional[str]:
        """Определяет язык среди языков модели; None — речи нет."""
        detected = ctypes.create_string_buffer(_LANG_LEN)
        status = self._lib.tinylid_detect(
            self._lid,
            audio,
            len(audio) // _BYTES_PER_SAMPLE,
            ",".join(self.languages).encode(),
            detected,
            _LANG_LEN,
            None,
        )
        if status < 0:
            raise RuntimeError("tinylid_detect: недопустимые аргументы")
        return detected.value.decode() if status == 1 else None

    def _drain(self, handle: int) -> List[Dict]:
        """Забирает все готовые слова."""
        words = []
        while (piece := self._lib.tinyasr_file_next(handle)) is not None:
            words.extend(json.loads(piece))
        return words

    def _recognize(self, input_path: str, language: Optional[str]) -> Tuple[List[Dict], float]:
        """
        Декодирует файл через ffmpeg и распознаёт его порциями, не держа всё аудио в памяти.

        Returns:
            Кортеж (слова с временем от начала добавленной тишины, длительность аудио в секундах).

        Raises:
            RuntimeError: ffmpeg не смог декодировать файл или библиотека отказала.
        """
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", input_path,
            "-vn", "-ac", "1", "-ar", str(_SAMPLE_RATE), "-f", "f32le", "pipe:1",
        ]  # fmt: skip
        # WHY: stderr — в безымянный временный файл: непрочитанный pipe может заблокировать ffmpeg.
        with tempfile.TemporaryFile() as stderr:
            ffmpeg = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr)
            try:
                return self._recognize_stream(ffmpeg, stderr, input_path, language)
            finally:
                if ffmpeg.poll() is None:
                    ffmpeg.kill()
                ffmpeg.stdout.close()
                ffmpeg.wait()

    def _recognize_stream(
        self, ffmpeg: subprocess.Popen, stderr: IO[bytes], input_path: str, language: Optional[str]
    ) -> Tuple[List[Dict], float]:
        """Распознаёт поток float32 из stdout ffmpeg; см. _recognize."""
        chunk = ffmpeg.stdout.read(_CHUNK_BYTES)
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
            self._lib.tinyasr_file_push(handle, _PADDING, len(_PADDING) // _BYTES_PER_SAMPLE)

            words = []
            samples_total = 0
            while chunk:
                samples = len(chunk) // _BYTES_PER_SAMPLE
                self._lib.tinyasr_file_push(handle, chunk, samples)
                samples_total += samples
                words.extend(self._drain(handle))
                chunk = ffmpeg.stdout.read(_CHUNK_BYTES)

            if ffmpeg.wait() != 0:
                stderr.seek(0)
                reason = stderr.read().decode(errors="replace").strip()
                raise RuntimeError(f"ffmpeg не смог декодировать '{input_path}' (код {ffmpeg.returncode}): {reason}")

            self._lib.tinyasr_file_finish(handle)
            words.extend(self._drain(handle))
            return words, samples_total / _SAMPLE_RATE
        finally:
            self._lib.tinyasr_file_free(handle)

    def transcribe(
        self,
        audio_path: str,
        return_timestamps: bool = None,
        language: str = None,
        temperature: float = None,
        prompt: str = None,
        **kwargs,
    ) -> Union[str, Dict]:
        """Транскрибация без длительности; параметры и результат — см. process_file."""
        result, _ = self.process_file(audio_path, return_timestamps, language, temperature, prompt)
        return result

    def process_file(
        self,
        input_path: str,
        return_timestamps: bool = None,
        language: str = None,
        temperature: float = None,
        prompt: str = None,
    ) -> Tuple[Union[str, Dict], float]:
        """
        Декодирование и транскрибация аудиофайла. AudioProcessor не используется.

        Args:
            input_path: Путь к исходному аудиофайлу.
            return_timestamps: Флаг возврата временных меток. Если None — берётся из конфига.
            language: Код языка; пустой или неподдерживаемый — язык определяется по аудио.
            temperature: Не используется (для совместимости интерфейса).
            prompt: Не используется (для совместимости интерфейса).

        Returns:
            Кортеж (строка или словарь с "segments" и "text", длительность аудио в секундах).
        """
        if return_timestamps is None:
            return_timestamps = self.return_timestamps

        start_time = time.time()
        with self._inference_lock:
            words, duration = self._recognize(input_path, language)
        text = _join_words(words)
        logger.info(
            "Транскрибация завершена: %.1f с аудио, %d символов, %.2f с", duration, len(text), time.time() - start_time
        )

        if return_timestamps:
            return {"segments": _to_segments(words), "text": text}, duration
        return text, duration
