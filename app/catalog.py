"""Каталог: публичное имя модели → движок и параметры запроса; псевдонимы; загрузка движков."""

import importlib
import logging
from concurrent.futures import Future
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

from .audio import PcmFile
from .backends.base import Backend
from .config import ConfigError, EmotionConfig, EngineConfig, ServiceConfig, SpeakersConfig
from .engine import Engine, Job
from .speakers.assembly import Turn, build_utterances
from .speakers.emotion import EmotionRater
from .speakers.worker import Worker, load_pyannote
from .transcript import Transcript, Utterance

SPEAKERS_ENGINE = "speakers"
EMOTION_ENGINE = "emotion"

logger = logging.getLogger("app.catalog")


class ModelNotFoundError(LookupError):
    """Запрошенного имени нет среди доступных моделей."""


@dataclass(frozen=True)
class Diarization:
    """Движок диаризации; один на все модели с говорящими."""

    engine: Engine
    worker: Worker
    max_audio_hours: float

    def submit(
        self, pcm: PcmFile, counts: dict[str, int], model: str, request_id: str, decode_seconds: float
    ) -> Future[list[Turn]]:
        work = partial(self.worker.diarize, pcm, counts)
        return self.engine.submit(Job(request_id, model, work, pcm.duration, decode_seconds))


@dataclass(frozen=True)
class EmotionRating:
    """Движок эмоций; один на все модели с говорящими."""

    engine: Engine
    rater: EmotionRater

    def submit(
        self,
        pcm: PcmFile,
        recognition: Future[Transcript],
        diarization: Future[list[Turn]],
        model: str,
        request_id: str,
        decode_seconds: float,
    ) -> Future[list[Utterance]]:
        """Ставит оценку в очередь; recognition и diarization — задания того же запроса, уже принятые движками."""
        work = partial(self._rate, pcm, recognition, diarization)
        return self.engine.submit(Job(request_id, model, work, pcm.duration, decode_seconds))

    def _rate(self, pcm: PcmFile, recognition: Future[Transcript], diarization: Future[list[Turn]]) -> list[Utterance]:
        # WHY: ждём прямо в потоке движка: так файл, отмена, очередь и остановка работают как у остальных заданий.
        # Ожидание конечно: другие движки этот не ждут, а отменённое или отклонённое задание сразу бросит исключение.
        return self.rater.rate(pcm, build_utterances(recognition.result().words, diarization.result()))


@dataclass(frozen=True)
class Model:
    """
    Публичное имя: движок, его бэкенд и то, что передаётся бэкенду с каждым запросом.

    diarization есть только у модели с говорящими: это другая модель, к словам которой добавлены отрезки речи.
    emotion — только у неё же, если эмоции включены и загрузились.
    """

    name: str
    engine: Engine
    backend: Backend
    options: dict[str, Any]
    language: str | None
    diarization: Diarization | None = None
    emotion: EmotionRating | None = None

    def submit(
        self, pcm: PcmFile, language: str | None, words: bool, request_id: str, decode_seconds: float
    ) -> Future[Transcript]:
        """Ставит запрос в очередь движка; язык запроса важнее языка из конфигурации."""
        work = partial(self.backend.transcribe, pcm, language or self.language, words, self.options)
        return self.engine.submit(Job(request_id, self.name, work, pcm.duration, decode_seconds))


class Catalog:
    """Доступные модели. failed — движки, которые не загрузились: имя → причина."""

    def __init__(self, config: ServiceConfig) -> None:
        """
        Проверяет имена и загружает включённые движки.

        Raises:
            ConfigError: Ошибка в конфигурации любого движка.
            RuntimeError: Не загрузился движок модели по умолчанию.
        """
        _check_names(config)
        classes = {name: _backend_class(name, engine.backend) for name, engine in config.engines.items()}
        self.default_model = config.default_model
        self.failed: dict[str, str] = {}
        self._aliases = config.aliases

        backends: dict[str, Backend] = {}
        for name, engine in config.engines.items():
            if not engine.enabled:
                continue
            try:
                backends[name] = _load_backend(classes[name], engine)
            except ConfigError:
                raise
            except Exception as e:
                # INVARIANT: если модель по умолчанию не загрузилась, сервис не запускается.
                # Why: поломка должна быть видна сразу, а не по ответам другой модели.
                if config.default_model in engine.models:
                    raise RuntimeError(f"Не загрузился движок '{name}' модели по умолчанию") from e
                logger.exception("Движок '%s' не загрузился и пропущен", name)
                self.failed[name] = str(e)

        worker = self._load_speakers(config.speakers)
        rater = self._load_emotion(config.emotion) if worker is not None else None

        # WHY: потоки запускаются после проверки всех движков — при ошибке останавливать нечего.
        self.engines = {name: Engine(name, config.max_queue) for name in backends}
        self.models = {
            model: Model(model, engine, backends[name], options, config.engines[name].language)
            for name, engine in self.engines.items()
            for model, options in config.engines[name].models.items()
        }
        if worker is not None:
            self._add_speaker_models(config.speakers, worker, rater, config.max_queue)
        logger.info("Доступные модели: %s", ", ".join(self.models))

    def _add_speaker_models(
        self, speakers: SpeakersConfig, worker: Worker, rater: EmotionRater | None, max_queue: int
    ) -> None:
        """Запускает движки диаризации и эмоций, добавляет модели с говорящими."""
        engine = self.engines[SPEAKERS_ENGINE] = Engine(SPEAKERS_ENGINE, max_queue)
        diarization = Diarization(engine, worker, speakers.max_audio_hours)
        emotion = None
        if rater is not None:
            engine = self.engines[EMOTION_ENGINE] = Engine(EMOTION_ENGINE, max_queue)
            emotion = EmotionRating(engine, rater)
        for name, base in speakers.models.items():
            if base in self.models:
                self.models[name] = replace(self.models[base], name=name, diarization=diarization, emotion=emotion)
            else:
                logger.warning("Модель '%s' недоступна: не загрузилась модель '%s'", name, base)

    def _load_speakers(self, speakers: SpeakersConfig | None) -> Worker | None:
        """Запускает процесс диаризации. Сбой отключает только модели с говорящими."""
        if speakers is None or not speakers.enabled:
            return None
        try:
            return Worker(partial(load_pyannote, Path(speakers.weights_path), speakers.device_id))
        except Exception as e:
            logger.exception("Диаризация не загрузилась, модели с говорящими недоступны")
            self.failed[SPEAKERS_ENGINE] = str(e)
            return None

    def _load_emotion(self, emotion: EmotionConfig | None) -> EmotionRater | None:
        """Загружает модель эмоций. Сбой отключает только эмоции."""
        if emotion is None or not emotion.enabled:
            return None
        try:
            return EmotionRater(emotion.device_id)
        except Exception as e:
            logger.exception("Модель эмоций не загрузилась, эмоции недоступны")
            self.failed[EMOTION_ENGINE] = str(e)
            return None

    def resolve(self, requested: str | None) -> Model:
        """Модель по имени из запроса; без имени — модель по умолчанию; иначе ModelNotFoundError."""
        name = requested or self.default_model
        # INVARIANT: неизвестное имя модели — ответ 404; кроме имён моделей принимаются только псевдонимы.
        # Why: клиент должен узнать, что ошибся в имени.
        model = self.models.get(self._aliases.get(name, name))
        if model is None:
            raise self.not_found(name)
        return model

    def not_found(self, name: str) -> ModelNotFoundError:
        return ModelNotFoundError(f"Model '{name}' not found. Available models: {', '.join(self.models)}")


def _check_names(config: ServiceConfig) -> None:
    """Имена моделей уникальны, псевдонимы ведут на модели, модель по умолчанию включена."""
    owners: dict[str, str] = {}
    for engine_name, engine in config.engines.items():
        for model in engine.models:
            if model in owners:
                raise ConfigError(f"Модель '{model}' объявлена в движках '{owners[model]}' и '{engine_name}'")
            owners[model] = engine_name
    targets = owners.keys() | _check_speakers(config, owners)
    _check_emotion(config)
    for alias, target in config.aliases.items():
        if alias in targets:
            raise ConfigError(f"Псевдоним '{alias}' совпадает с именем модели")
        if target not in targets:
            raise ConfigError(f"Псевдоним '{alias}' указывает на неизвестную модель '{target}'")
    if config.default_model not in owners:
        raise ConfigError(f"Модели по умолчанию '{config.default_model}' нет ни в одном движке")
    if not config.engines[owners[config.default_model]].enabled:
        raise ConfigError(f"Движок модели по умолчанию '{config.default_model}' выключен")


def _check_speakers(config: ServiceConfig, owners: dict[str, str]) -> set[str]:
    """Имена моделей с говорящими; каждое новое и ведёт на обычную модель."""
    if config.speakers is None:
        return set()
    if SPEAKERS_ENGINE in config.engines:
        raise ConfigError(f"Имя движка '{SPEAKERS_ENGINE}' занято диаризацией")
    for name, base in config.speakers.models.items():
        if name in owners:
            raise ConfigError(f"Модель с говорящими '{name}' совпадает с именем модели")
        if base not in owners:
            raise ConfigError(f"Модель с говорящими '{name}' указывает на неизвестную модель '{base}'")
        if config.speakers.enabled and not config.engines[owners[base]].enabled:
            raise ConfigError(f"Модель с говорящими '{name}': движок модели '{base}' выключен")
    return set(config.speakers.models)


def _check_emotion(config: ServiceConfig) -> None:
    """Имя движка свободно, а включённые эмоции опираются на включённых говорящих."""
    if config.emotion is None:
        return
    if EMOTION_ENGINE in config.engines:
        raise ConfigError(f"Имя движка '{EMOTION_ENGINE}' занято эмоциями")
    if config.emotion.enabled and (config.speakers is None or not config.speakers.enabled):
        raise ConfigError("emotion: нужна включённая секция speakers")


def _backend_class(engine_name: str, backend: str) -> type[Backend]:
    """Класс из app/backends/<backend>.py; ConfigError, если такого бэкенда нет."""
    path = f"{__package__}.backends.{backend}"
    try:
        return importlib.import_module(path).BACKEND
    except (ModuleNotFoundError, AttributeError) as e:
        # WHY: не найден сам бэкенд — ошибка в конфигурации; не найден его импорт — сломанная установка.
        if isinstance(e, ModuleNotFoundError) and e.name != path:
            raise
        raise ConfigError(f"engines.{engine_name}: неизвестный бэкенд '{backend}'") from e


def _load_backend(cls: type[Backend], engine: EngineConfig) -> Backend:
    backend = cls(engine.settings)
    for options in engine.models.values():
        backend.check_options(options)
    return backend
