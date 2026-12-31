"""Эмоции реплик через настоящий uvicorn; бэкенд, процесс диаризации и модель эмоций — заглушки. Работают без torch."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import test_api
from test_api import URL, FakeBackend, _post, _wait_task, _wait_until, start, wav  # noqa: F401
from test_speakers_api import FakeWorker, _ask, _removed
from test_speakers_api import client as speakers_client  # noqa: F401

from app import catalog
from app.speakers.emotion import rate_utterances
from app.speakers.worker import WorkerError

EMOTION = {"enabled": True, "device_id": 1}
RATED = {"angry": 0.91, "sad": 0.0, "neutral": 0.08, "positive": 0.01}
ASKED = {"include[]": "emotion", "response_format": "diarized_json"}


class FakeRater:
    """Вместо модели: настоящая нарезка реплик, готовые вероятности; держит вызов, пока закрыт gate."""

    gate = threading.Event()
    entered = threading.Event()
    devices: list[int] = []
    paths: list[Path] = []
    error: Exception | None = None

    def __init__(self, device_id):
        self.devices.append(device_id)

    def rate(self, pcm, utterances):
        self.paths.append(pcm.path)
        self.entered.set()
        assert self.gate.wait(10)
        assert pcm.path.exists()
        if self.error:
            raise self.error
        return rate_utterances(pcm, utterances, lambda parts: [RATED] * len(parts))


@pytest.fixture
def client(speakers_client, monkeypatch):  # noqa: F811
    """Функция: запускает сервис с секциями speakers и emotion."""
    monkeypatch.setattr(catalog, "EmotionRater", FakeRater)
    monkeypatch.setattr(FakeRater, "error", None)
    FakeRater.gate.set()
    FakeRater.entered.clear()
    FakeRater.devices.clear()
    FakeRater.paths.clear()
    yield lambda **changes: speakers_client(**{"emotion": EMOTION, **changes})
    FakeRater.gate.set()


def _rate(client, wav, url=URL, **data):  # noqa: F811
    return _ask(client, wav, url, **ASKED, **data)


def _engines(client) -> dict:
    return client.get("/health").json()["engines"]


def _work_dir_is_empty() -> bool:
    work_dir = FakeBackend.paths[0].parent.parent
    _wait_until(lambda: not list(work_dir.iterdir()))
    return True


def test_answer_and_history(client, wav, tmp_path):  # noqa: F811
    c = client()
    assert FakeRater.devices == [1]
    plain = _ask(c, wav, response_format="diarized_json").json()
    assert FakeRater.paths == []
    assert all("emotion" not in s for s in plain["segments"])

    first, second = plain["segments"]
    # Вторая реплика длится 0,7 с, её не оцениваем.
    expected = [{**first, "emotion": RATED}, second]
    for include in ({"include[]": "emotion"}, {"include": "emotion"}, {"include[]": ["logprobs", "emotion"]}):
        body = _ask(c, wav, response_format="diarized_json", **include).json()
        assert body["segments"] == expected
        assert {**body, "segments": 0, "processing_time": 0} == {**plain, "segments": 0, "processing_time": 0}

    records = [json.loads(p.read_text())["segments"] for p in (tmp_path / "history").rglob("*.json")]
    assert sorted(records, key=str) == sorted([plain["segments"], *[expected] * 3], key=str)


def test_async(client, wav):  # noqa: F811
    c = client()
    task_id = _rate(c, wav, URL + "/async").json()["task_id"]
    assert _wait_task(c, task_id)["result"]["segments"][0]["emotion"] == RATED


def test_refused(client, wav):  # noqa: F811
    c = client()
    for url in (URL, URL + "/async"):
        for model, response_format, reason in (
            ("m", "diarized_json", "model with speakers"),
            ("m", "json", "model with speakers"),
            ("m-speakers", "json", "diarized_json"),
            ("m-speakers", "srt", "diarized_json"),
        ):
            answer = _post(c, wav, url, model=model, response_format=response_format, include="emotion")
            error = answer.json()["error"]
            assert (answer.status_code, error["param"], error["code"]) == (400, "include", "invalid_parameter")
            assert reason in error["message"]
    assert FakeBackend.calls == FakeWorker.calls == FakeRater.paths == []


def test_other_include_values_are_ignored(client, wav):  # noqa: F811
    c = client()
    for model in ("m", "m-speakers"):
        assert _post(c, wav, model=model, **{"include[]": "logprobs"}).status_code == 200
    file = {"file": ("a.wav", wav), "include[]": ("b.wav", wav)}
    assert c.post(URL, files=file, data={"model": "m-speakers"}).status_code == 200
    assert FakeRater.paths == []


@pytest.mark.parametrize(("enabled", "failed_engines"), [(False, []), (True, ["emotion"])])
def test_unavailable(client, wav, monkeypatch, enabled, failed_engines):  # noqa: F811
    def broken(device_id):
        raise OSError("нет весов")

    monkeypatch.setattr(catalog, "EmotionRater", broken)
    c = client(emotion={**EMOTION, "enabled": enabled})
    health = c.get("/health").json()
    assert (health["failed_engines"], list(health["engines"])) == (failed_engines, ["e", "speakers"])
    refused = _rate(c, wav)
    assert (refused.status_code, refused.json()["error"]["param"]) == (400, "include")
    assert "not available" in refused.json()["error"]["message"]
    assert _ask(c, wav, response_format="diarized_json").status_code == 200


def test_not_loaded_without_diarization(client, monkeypatch):
    def broken(build):
        raise WorkerError("нет весов")

    monkeypatch.setattr(catalog, "Worker", broken)
    assert client().get("/health").json()["failed_engines"] == ["speakers"]
    assert FakeRater.devices == []


def test_any_failed_job_fails_the_request(client, wav, monkeypatch):  # noqa: F811
    c = client()
    assert _rate(c, wav, language="boom").status_code == 500
    with monkeypatch.context() as patch:
        patch.setattr(FakeWorker, "error", WorkerError("секрет"))
        assert _rate(c, wav).status_code == 500
    assert FakeRater.paths == []
    with monkeypatch.context() as patch:
        patch.setattr(FakeRater, "error", RuntimeError("секрет"))
        failed = _rate(c, wav)
        assert (failed.status_code, failed.json()["error"]["code"]) == (500, "internal_error")
        assert "секрет" not in failed.text
    assert _work_dir_is_empty()
    assert _rate(c, wav).status_code == 200


def test_full_queue(client, wav):  # noqa: F811
    c = client(max_queue=1)
    FakeRater.gate.clear()
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(_rate, c, wav)
        assert FakeRater.entered.wait(5)
        second = pool.submit(_rate, c, wav)
        _wait_until(lambda: _engines(c)["emotion"]["queue_length"] == 1 and len(FakeWorker.calls) == 2)
        refused = _rate(c, wav)
        assert (refused.status_code, refused.json()["error"]["code"]) == (503, "queue_full")
        # Запросам без эмоций эта очередь не мешает.
        assert _ask(c, wav).status_code == 200
        FakeRater.gate.set()
        assert first.result().status_code == second.result().status_code == 200
    assert _work_dir_is_empty()
    assert len(FakeRater.paths) == 2


def test_timeout_keeps_the_file_until_the_rating_ends(client, wav):  # noqa: F811
    c = client(transcription_timeout_s=1)
    FakeRater.gate.clear()
    assert _rate(c, wav).status_code == 504
    [path] = FakeRater.paths
    assert path.exists()
    FakeRater.gate.set()
    assert _removed(path)


def test_timeout_releases_the_waiting_rating(client, wav):  # noqa: F811
    c = client(transcription_timeout_s=1)
    FakeWorker.gate.clear()
    with ThreadPoolExecutor(1) as pool:
        busy = pool.submit(_ask, c, wav)
        assert FakeWorker.entered.wait(5)
        # Диаризация этого запроса так и не начнётся, а оценка уже ждёт её в своём потоке.
        assert _rate(c, wav).status_code == 504
        assert busy.result().status_code == 504
    _wait_until(lambda: _engines(c)["emotion"]["running_seconds"] is None)
    assert FakeRater.paths == []
    FakeWorker.gate.set()
    assert _work_dir_is_empty()
    assert _rate(c, wav).status_code == 200


def test_shutdown_while_the_rating_waits(client, wav, monkeypatch):  # noqa: F811
    servers = []
    create = test_api.create_server
    monkeypatch.setattr(test_api, "create_server", lambda config: servers.append(create(config)) or servers[0])
    c = client()
    FakeWorker.gate.clear()
    with ThreadPoolExecutor(2) as pool:
        running = pool.submit(_rate, c, wav)
        assert FakeWorker.entered.wait(5)
        waiting = pool.submit(_rate, c, wav)
        _wait_until(lambda: _engines(c)["emotion"]["queue_length"] == 1)
        servers[0].config.app.state.pipeline.stop()
        assert (waiting.result().status_code, waiting.result().json()["error"]["code"]) == (503, "shutting_down")
        assert not running.done()
        FakeWorker.gate.set()
        assert running.result().json()["segments"][0]["emotion"] == RATED
    assert _work_dir_is_empty()
