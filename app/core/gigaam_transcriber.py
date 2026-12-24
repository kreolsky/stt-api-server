"""
Модуль gigaam_transcriber.py — транскрайбер на основе GigaAM (v4 / Multilingual-v2).
GigaAM самостоятельно обрабатывает аудио через ffmpeg, AudioProcessor не используется.
"""

import logging
import os
import re
import threading
import time
import traceback
from typing import Dict, Tuple, Union

from ..audio.utils import get_audio_duration
from .config import AppConfig
from .device import resolve_device
from .registry import register_model

logger = logging.getLogger('app.gigaam_transcriber')

# Голова dual-head моделей (v4_rnnt, multilingual_v2_rnnt) по умолчанию:
# "e2e" — текст с пунктуацией и нормализацией, "raw" — сырой.
_DEFAULT_HEAD = "e2e"

# Пауза (с), до которой соседние фрагменты речи склеиваются в один кусок
# longform. В gigaam по умолчанию 0.7 — рвёт речь на паузах раздумья.
# Переопределяется ключом модели "longform_merge_gap_s".
_DEFAULT_MERGE_GAP_S = 1.5

_SENTENCE_END = re.compile(r"[.?!…][\"')»]*$")
_FIRST_LETTER = re.compile(r"[^\W\d_]")


def _join_segments(texts) -> list:
    """Выравнивает регистр на стыках независимо распознанных кусков longform.

    Голова e2e пишет каждый кусок как отдельное предложение — первое слово с
    заглавной. Если предыдущий кусок не закончился знаком конца предложения,
    это продолжение фразы: первую букву делаем строчной. Аббревиатуры (вторая
    буква тоже заглавная) не трогаем. Имя собственное на стыке станет
    строчным — осознанный компромисс.
    """
    out = []
    for text in texts:
        text = text.strip()
        if not text:
            continue
        if out and not _SENTENCE_END.search(out[-1]):
            m = _FIRST_LETTER.search(text)
            if m and m.group().isupper():
                i = m.start()
                nxt = text[i + 1:i + 2]
                if not nxt.isupper():
                    text = text[:i] + text[i].lower() + text[i + 1:]
        out.append(text)
    return out


@register_model("gigaam")
@register_model("gigaam-multilingual")
class GigaAMTranscriber:
    """
    Класс для распознавания речи с помощью модели GigaAM.

    Attributes:
        config (AppConfig): Типизированная конфигурация приложения.
        variant (str): Идентификатор модели для gigaam.load_model().
        return_timestamps (bool): Флаг возврата временных меток по умолчанию.
    """

    def __init__(self, config: AppConfig):
        """
        Инициализация транскрайбера GigaAM.

        Args:
            config: Типизированная конфигурация приложения.
        """
        self.config = config
        model_config = config.model
        self.variant = model_config.get("variant", "v4_rnnt")
        self.head = model_config.get("head", _DEFAULT_HEAD)
        self.return_timestamps = config.return_timestamps
        self._longform_threshold_s = config.longform_threshold_s
        self._merge_gap_s = float(model_config.get("longform_merge_gap_s", _DEFAULT_MERGE_GAP_S))

        # Устройство, на котором живёт эта модель (фиксируется на загрузке).
        self.device = resolve_device(model_config)

        max_concurrent = config.max_concurrent_inference
        self._inference_lock = threading.Semaphore(max_concurrent)

        self._warned_ignored_params = False

        self.model = None
        self._model_loaded = False

        self._load_model()
        self._model_loaded = True

    @property
    def is_ready(self) -> bool:
        return self._model_loaded and self.model is not None

    def _load_model(self) -> None:
        """
        Загрузка модели GigaAM и модели сегментации для longform.

        Raises:
            Exception: Если не удалось загрузить модель.
        """
        import gigaam
        import torch

        # INVARIANT: cuDNN выключен. Why: он компилирует ядра под каждую новую длину
        # аудио и в каждом новом потоке, не освобождая их исходники (~2 ГБ RAM в день).
        torch.backends.cudnn.enabled = False

        logger.info("Загрузка модели GigaAM: %s (device=%s)", self.variant, self.device)

        try:
            from .gigaam_patches import patch_load_audio
            patch_load_audio()
        except Exception as e:
            raise RuntimeError(f"Ошибка при патчинге gigaam.load_audio (возможно, несовместимая версия gigaam): {e}") from e

        try:
            self.model = self._load_gigaam_model(gigaam)
            logger.info(
                "Модель GigaAM успешно загружена и готова к использованию: "
                "%s (device=%s)", self.variant, self.device,
            )
        except Exception as e:
            logger.error("Ошибка при загрузке модели GigaAM: %s", e)
            raise

        # Встроенный VAD gigaam (с v4 pyannote не нужен). get_vad_model
        # кэширует модель по устройству; прогреваем на загрузке, чтобы первый
        # longform-запрос не платил за скачивание/инициализацию.
        import gigaam.vad_utils as vad_utils
        vad_utils.get_vad_model(self.device)
        logger.info("VAD gigaam загружен (device=%s)", self.device)

        self._is_dual = hasattr(self.model, "heads")
        if self._is_dual and self.head not in self.model.heads:
            raise RuntimeError(
                f"У модели {self.variant} нет головы '{self.head}' "
                f"(есть: {list(self.model.heads)})"
            )
        emb = getattr(self.model, "language_embedding", None)
        self._languages = set(emb.languages) if emb is not None else set()

    def _load_gigaam_model(self, gigaam):
        """Загружает gigaam-модель, явно фиксируя её на self.device.

        gigaam.load_model принимает device не во всех версиях библиотеки —
        сначала пробуем именованный аргумент, при отказе откатываемся на
        torch.cuda.device(...) context (только для CUDA) + model.to(device)
        (открытый вопрос #3 плана).
        """
        try:
            return gigaam.load_model(self.variant, device=str(self.device))
        except TypeError as e:
            # Откат только при реальном несовпадении сигнатуры, а не при любой
            # внутренней TypeError модели.
            if "unexpected keyword argument" not in str(e) and "device" not in str(e):
                raise
            logger.debug(
                "gigaam.load_model не принимает device — фиксируем устройство "
                "через контекстный менеджер/torch.device + model.to()"
            )
            import torch
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    model = gigaam.load_model(self.variant)
            else:
                model = gigaam.load_model(self.variant)
            return model.to(self.device)

    def _pick_head(self, result):
        """Dual-head модели возвращают {head: result}; выбираем нужную голову."""
        if isinstance(result, dict):
            return result[self.head]
        return result

    def _resolve_language(self, language: str = None):
        """Код языка запроса → тег модели; неизвестный/пустой → авто (None)."""
        if not language or not self._languages:
            return None
        code = language.strip().lower()
        return code if code in self._languages else None

    def _warn_ignored_params(self, language: str = None, temperature: float = None,
                             prompt: str = None) -> None:
        """Однократное предупреждение об игнорируемых параметрах."""
        if self._warned_ignored_params:
            return
        ignored = []
        if language and not self._languages:
            ignored.append(f"language={language}")
        if temperature is not None:
            ignored.append(f"temperature={temperature}")
        if prompt:
            ignored.append("prompt")
        if ignored:
            logger.debug("GigaAM не поддерживает параметры: %s — они будут проигнорированы",
                         ", ".join(ignored))
            self._warned_ignored_params = True

    def transcribe(self, audio_path: str, return_timestamps: bool = None,
                   language: str = None, temperature: float = None,
                   prompt: str = None, _duration: float = None) -> Union[str, Dict]:
        """
        Транскрибация аудиофайла.

        Args:
            audio_path: Путь к аудиофайлу.
            return_timestamps: Флаг возврата временных меток. Если None — берётся из конфига.
            language: Не используется (для совместимости интерфейса).
            temperature: Не используется (для совместимости интерфейса).
            prompt: Не используется (для совместимости интерфейса).
            _duration: Предвычисленная длительность (внутренний параметр, чтобы не считать дважды).

        Returns:
            В зависимости от параметра return_timestamps:
            - Если return_timestamps=False: строка с распознанным текстом
            - Если return_timestamps=True: словарь с ключами "segments" и "text"
        """
        if return_timestamps is None:
            return_timestamps = self.return_timestamps

        self._warn_ignored_params(language, temperature, prompt)

        logger.info("Начало транскрибации файла: %s", audio_path)

        try:
            # Определяем длительность для выбора метода транскрибации
            duration = _duration if _duration is not None else get_audio_duration(audio_path)
            use_longform = duration > self._longform_threshold_s

            # language понимают только dual-модели; без language-эмбеддинга
            # (v4_rnnt) он игнорируется внутри, поэтому передаём только dual.
            extra = {}
            if self._is_dual:
                extra["language"] = self._resolve_language(language)

            with self._inference_lock:
                if use_longform:
                    logger.info("Аудио %.1f с — используем transcribe_longform", duration)
                    result = self.model.transcribe_longform(
                        audio_path, word_timestamps=bool(return_timestamps),
                        merge_gap=self._merge_gap_s, **extra)
                else:
                    result = self.model.transcribe(
                        audio_path, word_timestamps=bool(return_timestamps), **extra)
            result = self._pick_head(result)

            # Форматируем результат
            if use_longform:
                return self._format_longform_result(result, return_timestamps)
            elif return_timestamps:
                return self._format_timestamps_result(result)
            else:
                # transcribe() возвращает TranscriptionResult с атрибутом .text
                text = result.text if hasattr(result, 'text') else str(result)
                logger.info("Транскрибация завершена: получено %s символов текста", len(text))
                return text

        except Exception as e:
            logger.error("Ошибка в процессе транскрибации аудиофайла '%s': %s", audio_path, e)
            logger.error("Тип исключения: %s", type(e).__name__)
            logger.error("Traceback: %s", traceback.format_exc())
            raise

    def _format_longform_result(self, segments_list, return_timestamps: bool) -> Union[str, Dict]:
        """
        Форматирование результата transcribe_longform().

        Args:
            segments_list: LongformTranscriptionResult (.segments) или список сегментов.
            return_timestamps: Нужны ли временные метки в ответе.

        Returns:
            Строка или словарь с сегментами и текстом.
        """
        segments_list = [s for s in getattr(segments_list, "segments", segments_list) if s.text.strip()]
        texts = _join_segments(seg.text for seg in segments_list)
        full_text = " ".join(texts)

        if not return_timestamps:
            logger.info("Транскрибация (longform) завершена: получено %s символов текста", len(full_text))
            return full_text

        segments = []
        for seg, text in zip(segments_list, texts):
            segments.append({
                "start_time_ms": int(seg.start * 1000),
                "end_time_ms": int(seg.end * 1000),
                "text": text,
            })

        logger.info("Транскрибация (longform) с временными метками завершена: %s сегментов", len(segments))
        return {"segments": segments, "text": full_text}

    def _format_timestamps_result(self, result) -> Dict:
        """
        Форматирование результата transcribe(word_timestamps=True).

        Args:
            result: Объект с атрибутом .words (каждый word: .start, .end, .text).

        Returns:
            Словарь с ключами "segments" и "text".
        """
        segments = []
        words = result.words if hasattr(result, 'words') else []

        for word in words:
            segments.append({
                "start_time_ms": int(word.start * 1000),
                "end_time_ms": int(word.end * 1000),
                "text": word.text,
            })

        full_text = " ".join(w.text for w in words)
        logger.info("Транскрибация с временными метками завершена: %s сегментов", len(segments))
        return {"segments": segments, "text": full_text}

    def _extract_duration(self, result) -> float:
        """
        Извлечение длительности аудио из результата транскрибации.
        Используется как fallback, когда ffprobe не смог определить длительность.
        """
        try:
            # Результат longform — dict с сегментами или LongformTranscriptionResult
            if isinstance(result, dict) and result.get("segments"):
                last_seg = result["segments"][-1]
                return last_seg["end_time_ms"] / 1000.0
            # Результат longform до форматирования (итерируемый объект с .segments)
            if hasattr(result, 'segments') and result.segments:
                return result.segments[-1].end
        except Exception as e:
            logger.debug("Не удалось извлечь длительность из результата: %s", e)
        return 0.0

    def process_file(self, input_path: str, return_timestamps: bool = None,
                     language: str = None, temperature: float = None,
                     prompt: str = None) -> Tuple[Union[str, Dict], float]:
        """
        Полный процесс обработки и транскрибации аудиофайла.
        GigaAM самостоятельно обрабатывает аудио — AudioProcessor не используется.

        Args:
            input_path: Путь к исходному аудиофайлу.
            return_timestamps: Флаг возврата временных меток. Если None — берётся из конфига.
            language: Не используется (для совместимости интерфейса).
            temperature: Не используется (для совместимости интерфейса).
            prompt: Не используется (для совместимости интерфейса).

        Returns:
            Кортеж (результат транскрибации, длительность аудио в секундах).
        """
        start_time = time.time()

        # Диагностика входного файла
        try:
            file_size = os.path.getsize(input_path)
            with open(input_path, "rb") as f:
                magic = f.read(16)
            logger.info("Начало обработки файла: %s (размер: %d байт, magic: %s)",
                        input_path, file_size, magic.hex())
        except OSError as e:
            logger.warning("Не удалось прочитать метаданные файла %s: %s", input_path, e)

        # Определяем длительность аудио (нефатально — при ошибке используем longform)
        duration_known = True
        try:
            duration = get_audio_duration(input_path)
        except Exception as e:
            logger.warning("Не удалось определить длительность: %s. Используем transcribe_longform", e)
            duration = self._longform_threshold_s + 1
            duration_known = False

        # Транскрибация (GigaAM сам загружает и обрабатывает аудио)
        result = self.transcribe(input_path, return_timestamps=return_timestamps,
                                 language=language, temperature=temperature,
                                 prompt=prompt, _duration=duration)

        # Если длительность не была определена — пытаемся извлечь из результата
        if not duration_known:
            duration = self._extract_duration(result)

        elapsed_time = time.time() - start_time
        logger.info("Обработка и транскрибация завершены за %.2f секунд", elapsed_time)

        return result, duration
