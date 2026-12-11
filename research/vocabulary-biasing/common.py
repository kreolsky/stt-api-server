"""Загрузка модели тем же кодом, что в сервисе, и общие мелочи прототипа."""

import sys
from importlib.metadata import distribution
from pathlib import Path

sys.path.insert(0, "/app")

GIGAAM_VERSION = "1.0.0"
GIGAAM_COMMIT = "e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"
HEADS = {"gigaam": "e2e", "gigaam-raw": "raw"}


def gigaam_build() -> str:
    """Версия gigaam; падает при несовпадении — прототип лезет во внутренности."""
    dist = distribution("gigaam")
    build = dist.read_text("direct_url.json") or ""
    if dist.version != GIGAAM_VERSION or GIGAAM_COMMIT not in build:
        raise RuntimeError(f"gigaam {dist.version} {build}: ожидался {GIGAAM_VERSION}@{GIGAAM_COMMIT}")
    return f"{dist.version}@{GIGAAM_COMMIT}"


def load_transcriber():
    """GigaAMTranscriber с боевым config.orange.json (модель gigaam, v4_rnnt)."""
    gigaam_build()
    from app.core.config import load_config
    from app.core.gigaam_transcriber import GigaAMTranscriber

    config = load_config("/app/config.orange.json")
    if config.model_type != "gigaam":
        raise RuntimeError(f"model_type={config.model_type}, ожидался gigaam")
    return GigaAMTranscriber(config)


def audio_files(root: str) -> dict[str, Path]:
    """Код записи → путь."""
    files = {p.stem: p for p in sorted(Path(root).rglob("*")) if p.suffix in {".m4a", ".webm"}}
    if not files:
        raise FileNotFoundError(f"нет записей в {root}")
    return files
