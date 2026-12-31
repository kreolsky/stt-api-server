"""Выбор устройства для модели: CUDA, MPS или CPU."""

import logging

import torch

logger = logging.getLogger("app.backends.device")


def resolve_device(device_id: int) -> torch.device:
    """
    GPU с индексом device_id; без CUDA — MPS, если есть, иначе CPU, и device_id не используется.

    RuntimeError — CUDA есть, но GPU с таким индексом нет.
    """
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        # INVARIANT: GPU, которого нет, не заменяется другим. Why: модель молча заняла бы память чужого GPU,
        # а ошибка отключает только её движок (или останавливает запуск, если это модель по умолчанию).
        if not 0 <= device_id < count:
            raise RuntimeError(f"device_id: нет GPU с индексом {device_id}, доступно GPU: {count}")
        logger.info("Используется CUDA GPU с индексом %s", device_id)
        return torch.device(f"cuda:{device_id}")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("Используется MPS (Apple Silicon)")
        return torch.device("mps")

    logger.info("Используется CPU")
    return torch.device("cpu")
