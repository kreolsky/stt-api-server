"""Дочерний процесс диаризации с моделью-заглушкой. Работают без torch."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.audio import PcmFile
from app.speakers.assembly import Turn
from app.speakers.worker import Worker, WorkerError

PCM = PcmFile(Path("file"), 2.0)


def _stub(pcm: PcmFile, counts: dict[str, int]) -> list[Turn]:
    """Имя файла выбирает поведение; метка — pid процесса, где выполнен вызов."""
    if pcm.path.name == "bad":
        raise OSError("сбой модели")
    if pcm.path.name == "die":
        os.kill(os.getpid(), signal.SIGKILL)
    return [Turn(0.0, pcm.duration + sum(counts.values()), str(os.getpid()))]


def build_stub():
    return _stub


def build_broken():
    raise ValueError("нет весов")


@pytest.fixture(scope="module")
def worker():
    return Worker(build_stub)


def _gone(pid: int) -> bool:
    for _ in range(250):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def test_answer_comes_from_the_child(worker):
    assert worker.pid != os.getpid()
    assert worker.diarize(PCM, {"num_speakers": 3}) == [Turn(0.0, 5.0, str(worker.pid))]


def test_error_keeps_the_child(worker):
    pid = worker.pid
    with pytest.raises(WorkerError, match="OSError: сбой модели"):
        worker.diarize(PcmFile(Path("bad"), 1.0), {})
    assert worker.diarize(PCM, {}) == [Turn(0.0, 2.0, str(pid))]


def test_load_error():
    with pytest.raises(WorkerError, match="ValueError: нет весов"):
        Worker(build_broken)


def test_child_killed_during_a_call_fails_it_and_the_next_one_works(worker):
    pid = worker.pid
    with pytest.raises(WorkerError, match="код -9"):
        worker.diarize(PcmFile(Path("die"), 1.0), {})
    [turn] = worker.diarize(PCM, {})
    assert turn.speaker == str(worker.pid) != str(pid)


def test_child_killed_between_calls_is_replaced(worker):
    pid = worker.pid
    os.kill(pid, signal.SIGKILL)
    worker._process.join(5)
    [turn] = worker.diarize(PCM, {})
    assert turn.speaker == str(worker.pid) != str(pid)


def test_child_ignores_sigint(worker):
    pid = worker.pid
    os.kill(pid, signal.SIGINT)
    assert worker.diarize(PCM, {}) == [Turn(0.0, 2.0, str(pid))]


def test_child_leaves_when_the_parent_disappears():
    tests = Path(__file__).parent
    code = (
        f"import os, sys; sys.path[:0] = [{str(tests)!r}, {str(tests.parent)!r}]\n"
        "from test_speakers_worker import Worker, build_stub\n"
        "print(Worker(build_stub).pid, flush=True); os._exit(0)"
    )
    parent = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert _gone(int(parent.stdout)), parent.stderr
