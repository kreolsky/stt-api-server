"""Очередь и рабочий поток движка. Работают без torch."""

import threading
from functools import partial
from pathlib import Path

import pytest

from app.audio import PcmFile
from app.engine import Engine, EngineStoppedError, Job, QueueFullError
from app.transcript import Transcript


class GateBackend:
    """Держит каждое задание, пока открыт gate; запоминает порядок и потоки."""

    def __init__(self):
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.order = []
        self.threads = set()

    def transcribe(self, pcm, language, words, options):
        self.order.append(pcm.path.name)
        self.threads.add(threading.get_ident())
        self.entered.set()
        assert self.gate.wait(5)
        if pcm.path.name == "bad":
            raise ValueError("сбой")
        return Transcript(pcm.path.name, None, None)


@pytest.fixture
def backend():
    return GateBackend()


@pytest.fixture
def job(backend):
    return lambda name: Job(name, "m", partial(backend.transcribe, PcmFile(Path(name), 1.0), None, False, {}), 1.0, 0.0)


@pytest.fixture
def engine(backend):
    engine = Engine("test", max_queue=2)
    yield engine
    backend.gate.set()
    engine.stop()
    assert engine.join(5)


def _occupy(engine, backend, job):
    """Занимает поток заданием first, чтобы следующие ждали в очереди."""
    first = engine.submit(job("first"))
    assert backend.entered.wait(5)
    return first


def test_order_single_thread_and_error_does_not_kill_worker(engine, backend, job):
    first = _occupy(engine, backend, job)
    bad, last = engine.submit(job("bad")), engine.submit(job("last"))
    backend.gate.set()
    assert first.result(5).text == "first"
    with pytest.raises(ValueError, match="сбой"):
        bad.result(5)
    assert last.result(5).text == "last"
    assert backend.order == ["first", "bad", "last"]
    assert len(backend.threads) == 1


def test_full_queue_and_cancel_frees_place(engine, backend, job):
    _occupy(engine, backend, job)
    waiting = engine.submit(job("a"))
    engine.submit(job("b"))
    with pytest.raises(QueueFullError):
        engine.submit(job("c"))
    assert waiting.cancel()
    assert engine.queue_length == 1
    last = engine.submit(job("d"))
    backend.gate.set()
    last.result(5)
    assert backend.order == ["first", "b", "d"]


def test_running_job_cannot_be_cancelled_and_cleanup_waits(engine, backend, job):
    first = _occupy(engine, backend, job)
    cleaned = threading.Event()
    first.add_done_callback(lambda _: cleaned.set())
    assert engine.running_seconds is not None
    assert not first.cancel()
    assert not cleaned.is_set()
    backend.gate.set()
    assert cleaned.wait(5)


def test_stop_fails_waiting_and_finishes_running(engine, backend, job):
    first = _occupy(engine, backend, job)
    waiting = engine.submit(job("waiting"))
    engine.stop()
    with pytest.raises(EngineStoppedError):
        waiting.result(5)
    with pytest.raises(EngineStoppedError):
        engine.submit(job("late"))
    assert not engine.join(0.05)
    backend.gate.set()
    assert first.result(5).text == "first"
    assert engine.join(5)
    assert backend.order == ["first"]
