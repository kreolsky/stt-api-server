"""Каталог: публичное имя модели → движок и параметры запроса; псевдонимы; загрузка движков."""

import importlib
import logging
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from typing import Any

from .audio import PcmFile
from .backends.base import Backend
from .config import ConfigError, EngineConfig, ServiceConfig
from .engine import Engine, Job
from .transcript import Transcript

logger = logging.getLogger("app.catalog")


class ModelNotFoundError(LookupError):
    """Запрошенного имени нет среди доступных моделей."""


@dataclass(frozen=True)
class Model:
    """Публичное имя: движок, его бэкенд и то, что передаётся бэкенду с каждым запросом."""

    name: str
    engine: Engine
    backend: Backend
    options: dict[str, Any]
    language: str | None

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

        # WHY: потоки запускаются после проверки всех движков — при ошибке останавливать нечего.
        self.engines = {name: Engine(name, config.max_queue) for name in backends}
        self.models = {
            model: Model(model, engine, backends[name], options, config.engines[name].language)
            for name, engine in self.engines.items()
            for model, options in config.engines[name].models.items()
        }
        logger.info("Доступные модели: %s", ", ".join(self.models))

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
    for alias, target in config.aliases.items():
        if alias in owners:
            raise ConfigError(f"Псевдоним '{alias}' совпадает с именем модели")
        if target not in owners:
            raise ConfigError(f"Псевдоним '{alias}' указывает на неизвестную модель '{target}'")
    if config.default_model not in owners:
        raise ConfigError(f"Модели по умолчанию '{config.default_model}' нет ни в одном движке")
    if not config.engines[owners[config.default_model]].enabled:
        raise ConfigError(f"Движок модели по умолчанию '{config.default_model}' выключен")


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
