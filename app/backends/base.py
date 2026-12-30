"""Контракт бэкенда. Класс бэкенда модуль публикует под именем BACKEND, см. app/catalog.py."""

from typing import Any, Protocol

from ..audio_decode import PcmFile
from ..transcript import Transcript


class Backend(Protocol):
    """
    Один загруженный набор весов. Все вызовы transcribe идут из одного потока, по одному.

    Модуль бэкенда импортируется и там, где его библиотек нет: тяжёлые импорты — только в конструкторе.
    """

    def __init__(self, settings: dict[str, Any]) -> None:
        """Проверяет settings (ConfigError) и только потом загружает веса."""
        ...

    def check_options(self, options: dict[str, Any]) -> None:
        """Проверяет options модели из конфигурации; ConfigError, если загруженные веса их не поддерживают."""
        ...

    def transcribe(self, pcm: PcmFile, language: str | None, words: bool, options: dict[str, Any]) -> Transcript: ...
