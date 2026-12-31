"""Модель с говорящими через настоящий uvicorn; бэкенд и процесс диаризации — заглушки. Работают без torch."""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from test_api import URL, FakeBackend, _post, _wait_task, _wait_until, start, wav  # noqa: F401

from app import catalog
from app.speakers.assembly import Turn
from app.speakers.worker import WorkerError

SPEAKERS = {
    "enabled": True,
    "weights_path": "/weights",
    "device_id": 0,
    "max_audio_hours": 3,
    "models": {"m-speakers": "m"},
}
TURNS = [Turn(0.0, 1.25, "S1"), Turn(1.25, 2.0, "S0")]
TEXT = "[00:00–00:01] Говорящий 1: Раз, <два>.\n\n[00:01–00:02] Говорящий 2: Три"
SEGMENT = {"type": "transcript.text.segment", "id": "seg_0", "speaker": "A", "start": 0.0, "end": 1.2}


class FakeWorker:
    """Вместо дочернего процесса: держит вызов, пока закрыт gate."""

    gate = threading.Event()
    entered = threading.Event()
    calls: list[dict] = []
    paths: list[Path] = []
    error: Exception | None = None
    turns: list[Turn] = TURNS

    def __init__(self, build):
        self.build = build

    def diarize(self, pcm, counts):
        self.calls.append(counts)
        self.paths.append(pcm.path)
        self.entered.set()
        assert self.gate.wait(10)
        assert pcm.path.exists()
        if self.error:
            raise self.error
        return self.turns


@pytest.fixture
def client(start, monkeypatch):  # noqa: F811
    """Функция: запускает сервис с секцией speakers."""
    monkeypatch.setattr(catalog, "Worker", FakeWorker)
    monkeypatch.setattr(FakeWorker, "error", None)
    FakeWorker.gate.set()
    FakeWorker.entered.clear()
    FakeWorker.calls.clear()
    FakeWorker.paths.clear()
    yield lambda speakers=SPEAKERS, **changes: start(speakers=speakers, **changes)
    FakeWorker.gate.set()


def _ask(client, wav, url=URL, **data):  # noqa: F811
    return _post(client, wav, url, model="m-speakers", **data)


def _removed(path: Path) -> bool:
    _wait_until(lambda: not path.parent.exists())
    return True


def test_answers(client, wav, tmp_path):  # noqa: F811
    c = client(aliases={"alias": "m-speakers"})
    info = {"duration_seconds": 2.0, "model": "m-speakers"}
    body = _post(c, wav, model="alias").json()
    assert body.pop("processing_time") > 0
    assert body == {"text": TEXT, **info}

    text = _ask(c, wav, response_format="text")
    assert (text.text, text.headers["content-type"]) == (TEXT + "\n", "text/plain; charset=utf-8")

    diarized = _ask(c, wav, response_format="diarized_json").json()
    assert diarized.pop("processing_time") > 0
    second = {**SEGMENT, "id": "seg_1", "speaker": "B", "start": 1.3, "end": 2.0, "text": "Три"}
    assert diarized == {
        "task": "transcribe",
        "duration": 2.0,
        "text": "Раз, <два>. Три",
        "segments": [{**SEGMENT, "text": "Раз, <два>."}, second],
        "usage": {"type": "duration", "seconds": 2.0},
        **info,
    }
    assert [words for _, words, _ in FakeBackend.calls] == [True] * 3
    assert "app.speakers.pyannote" not in sys.modules

    records = [json.loads(p.read_text()) for p in (tmp_path / "history").rglob("*.json")]
    assert [(r["text"], r["model"], r["segments"]) for r in records] == [
        (diarized["text"], "m-speakers", diarized["segments"])
    ] * 3


def test_subtitles(client, wav):  # noqa: F811
    c = client()
    srt = _ask(c, wav, response_format="srt")
    assert (srt.status_code, srt.headers["content-type"]) == (200, "text/plain; charset=utf-8")
    assert srt.text == (
        "1\n00:00:00,000 --> 00:00:01,200\nГоворящий 1: Раз, <два>.\n\n"
        "2\n00:00:01,300 --> 00:00:02,000\nГоворящий 2: Три\n\n"
    )
    assert _ask(c, wav, response_format="vtt").text == (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:01.200\n<v Говорящий 1>Раз, &lt;два&gt;.\n\n"
        "00:00:01.300 --> 00:00:02.000\n<v Говорящий 2>Три\n\n"
    )


def test_subtitle_ends_where_the_speaker_changes(client, wav, monkeypatch):  # noqa: F811
    # Смена говорящего посреди предложения, пауза между словами 0,1 с.
    monkeypatch.setattr(FakeWorker, "turns", [Turn(0.0, 0.65, "S1"), Turn(0.65, 2.0, "S0")])
    c = client()
    assert _ask(c, wav, response_format="srt").text == (
        "1\n00:00:00,000 --> 00:00:00,600\nГоворящий 1: Раз,\n\n"
        "2\n00:00:00,700 --> 00:00:01,200\nГоворящий 2: <два>.\n\n"
        "3\n00:00:01,300 --> 00:00:02,000\nГоворящий 2: Три\n\n"
    )
    assert _ask(c, wav, response_format="vtt").text == (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:00.600\n<v Говорящий 1>Раз,\n\n"
        "00:00:00.700 --> 00:00:01.200\n<v Говорящий 2>&lt;два&gt;.\n\n"
        "00:00:01.300 --> 00:00:02.000\n<v Говорящий 2>Три\n\n"
    )


def test_async(client, wav):  # noqa: F811
    c = client()
    FakeWorker.gate.clear()
    task_id = _ask(c, wav, URL + "/async").json()["task_id"]
    assert FakeWorker.entered.wait(5)
    assert c.get(f"/v1/tasks/{task_id}").json()["status"] == "running"
    FakeWorker.gate.set()
    assert _wait_task(c, task_id)["result"]["text"] == TEXT


def test_counts(client, wav):  # noqa: F811
    c = client()
    for fields in ({}, {"num_speakers": "3"}, {"min_speakers": "1", "max_speakers": "50"}):
        assert _ask(c, wav, **fields).status_code == 200
    assert FakeWorker.calls == [{}, {"num_speakers": 3}, {"min_speakers": 1, "max_speakers": 50}]


REFUSED = [
    ({"response_format": "verbose_json"}, "response_format"),
    ({"return_timestamps": "true"}, "return_timestamps"),
    ({"stream": "true"}, "stream"),
    ({"known_speaker_names": "Аня"}, "known_speaker_names"),
    ({"known_speaker_names[]": ["Аня", "Оля"]}, "known_speaker_names"),
    ({"known_speaker_references[]": "data:"}, "known_speaker_references"),
    ({"num_speakers": "0"}, "num_speakers"),
    ({"num_speakers": "51"}, "num_speakers"),
    ({"num_speakers": "2.0"}, "num_speakers"),
    ({"min_speakers": "1_0"}, "min_speakers"),
    ({"max_speakers": ""}, "max_speakers"),
    ({"min_speakers": "3", "max_speakers": "2"}, "min_speakers"),
]


def test_refused_parameters(client, wav):  # noqa: F811
    c = client()
    for url in (URL, URL + "/async"):
        for fields, param in REFUSED:
            answer = _ask(c, wav, url, **fields)
            error = answer.json()["error"]
            assert (answer.status_code, error["param"], error["code"]) == (400, param, "invalid_parameter"), fields
            if param in ("response_format", "return_timestamps"):
                assert "json, text, diarized_json" in error["message"]
    parts = {"file": ("a.wav", wav), "known_speaker_references[]": ("b.wav", wav), "num_speakers": ("c.wav", wav)}
    assert c.post(URL, files=parts, data={"model": "m-speakers"}).status_code == 400
    assert FakeBackend.calls == FakeWorker.calls == []
    # Обычная модель эти параметры не замечает.
    assert c.post(URL, files=parts, data={"model": "m"}).status_code == 200
    ignored = {"stream": "true", "num_speakers": "abc", "known_speaker_names[]": "Аня"}
    assert _post(c, wav, model="m", **ignored).json()["text"] == "Раз, <два>. Три"
    refused = _post(c, wav, model="m", response_format="diarized_json")
    assert (refused.status_code, refused.json()["error"]["param"]) == (400, "response_format")
    assert FakeWorker.calls == []


def test_long_audio_is_refused_for_speakers_only(client, wav):  # noqa: F811
    c = client({**SPEAKERS, "max_audio_hours": 0.0005})
    refused = _ask(c, wav)
    assert (refused.status_code, refused.json()["error"]["code"]) == (400, "invalid_audio")
    assert _post(c, wav, model="m").status_code == 200


def test_one_failed_job_fails_the_request(client, wav, monkeypatch):  # noqa: F811
    c = client()
    monkeypatch.setattr(FakeWorker, "error", WorkerError("секрет"))
    # Диаризация упала, пока распознавание ещё идёт: ответ сразу, файл живёт до конца распознавания.
    FakeBackend.gate.clear()
    failed = _ask(c, wav)
    assert (failed.status_code, failed.json()["error"]["code"]) == (500, "internal_error")
    assert "секрет" not in failed.text
    _wait_until(lambda: FakeBackend.paths)
    assert FakeBackend.paths[0].exists()
    FakeBackend.gate.set()
    assert _removed(FakeBackend.paths[0])
    # Наоборот: распознавание упало, диаризация ещё идёт.
    monkeypatch.setattr(FakeWorker, "error", None)
    FakeWorker.gate.clear()
    assert _ask(c, wav, language="boom").status_code == 500
    assert FakeWorker.paths[-1].exists()
    FakeWorker.gate.set()
    assert _removed(FakeWorker.paths[-1])
    assert _ask(c, wav).status_code == 200


def test_full_speakers_queue_withdraws_the_first_job(client, wav):  # noqa: F811
    c = client(max_queue=1)
    FakeWorker.gate.clear()
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(_ask, c, wav)
        assert FakeWorker.entered.wait(5)
        second = pool.submit(_ask, c, wav)
        _wait_until(lambda: len(FakeBackend.calls) == 2)
        # Распознавание примет третий запрос, а диаризация откажет.
        FakeBackend.gate.clear()
        refused = _ask(c, wav)
        assert (refused.status_code, refused.json()["error"]["code"]) == (503, "queue_full")
        FakeBackend.gate.set()
        FakeWorker.gate.set()
        assert first.result().status_code == second.result().status_code == 200
    work_dir = FakeBackend.paths[0].parent.parent
    _wait_until(lambda: not list(work_dir.iterdir()))
    assert len(FakeWorker.calls) == 2


def test_timeout_keeps_the_file_until_the_last_job(client, wav):  # noqa: F811
    c = client(transcription_timeout_s=1)
    FakeWorker.gate.clear()
    assert _ask(c, wav).status_code == 504
    [path] = FakeWorker.paths
    assert path.exists()
    # Обычные запросы тем временем обслуживаются.
    assert _post(c, wav, model="m").status_code == 200
    FakeWorker.gate.set()
    assert _removed(path)


def test_info(client):
    c = client()
    health = c.get("/health").json()
    assert health["models"] == ["m", "m-raw", "m-speakers"]
    assert list(health["engines"]) == ["e", "speakers"]
    assert c.get("/v1/models/m-speakers").status_code == 200


def test_failed_diarizer_disables_only_its_models(client, wav, monkeypatch):  # noqa: F811
    def broken(build):
        raise WorkerError("нет весов")

    monkeypatch.setattr(catalog, "Worker", broken)
    c = client()
    assert c.get("/health").json()["failed_engines"] == ["speakers"]
    assert _ask(c, wav).status_code == 404
    assert _post(c, wav, model="m").status_code == 200


def test_disabled_section(client, wav):  # noqa: F811
    c = client({**SPEAKERS, "enabled": False})
    health = c.get("/health").json()
    assert (health["models"], list(health["engines"]), health["failed_engines"]) == (["m", "m-raw"], ["e"], [])
    assert _ask(c, wav).status_code == 404
