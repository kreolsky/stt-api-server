"""История распознавания: JSON-файл на запрос, папка на день, удаление старых дней."""

import json
import logging
import shutil
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .config import ServiceConfig

logger = logging.getLogger("app.history")

_ROOT = Path(__file__).parent.parent / "history"
_CLEANUP_INTERVAL = 100

_cleanup_lock = threading.Lock()
_saved = 0


def save_history(result: dict[str, Any], filename: str, config: ServiceConfig) -> Path | None:
    """Сохраняет ответ; None — история выключена или запись не удалась. Ошибка записи не ломает запрос."""
    if not config.enable_history:
        return None
    now = datetime.now(UTC)
    name = f"{int(now.timestamp() * 1000)}_{Path(filename).name}_{uuid.uuid4().hex[:4]}.json"
    path = _ROOT / f"{now:%Y-%m-%d}" / name
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Результат сохранён в историю: %s", path)
        if _cleanup_is_due():
            _remove_old_days(config.max_history_days)
    # WHY: ValueError — нулевой байт или суррогат в имени файла от клиента.
    except (OSError, ValueError) as e:
        logger.error("Ошибка при сохранении истории: %s", e)
        return None
    return path


def _cleanup_is_due() -> bool:
    global _saved
    with _cleanup_lock:
        _saved += 1
        return _saved % _CLEANUP_INTERVAL == 0


def _remove_old_days(max_days: int) -> None:
    """Удаляет папки дней старше max_days; 0 — хранить бессрочно."""
    if max_days <= 0:
        return
    cutoff = f"{datetime.now(UTC) - timedelta(days=max_days):%Y-%m-%d}"
    for entry in _ROOT.iterdir():
        if entry.is_dir() and len(entry.name) == len(cutoff) and entry.name < cutoff:
            shutil.rmtree(entry, ignore_errors=True)
            logger.info("Удалена старая директория истории: %s", entry.name)
