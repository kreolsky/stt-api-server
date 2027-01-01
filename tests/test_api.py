"""HTTP-слой на настоящем uvicorn и ffmpeg, с бэкендом-заглушкой. Работают без torch."""

import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app import history
from app.config import load_config
from app.transcript import Transcript, Word
from server import create_server

WORDS = [Word("Раз", 0.0, 0.57), Word(",", 0.57, 0.6, join=True), Word("<два>.", 0.7, 1.2), Word("Три", 1.3, 2.0)]
URL = "/v1/audio/transcriptions"


class FakeBackend:
    """Держит задание, пока закрыт gate; считает задания."""

    gate = threading.Event()
    entered = threading.Event()
    calls: list[tuple] = []
    paths: list[Path] = []

    def __init__(self, settings):
        pass

    def check_options(self, options):
        pass

    def transcribe(self, pcm, language, words, options):
        self.calls.append((language, words, options))
        self.paths.append(pcm.path)
        self.entered.set()
        assert self.gate.wait(10)
        assert pcm.path.exists()
        if language == "boom":
            raise RuntimeError("секрет")
        return Transcript("Раз, <два>. Три", None, WORDS if words else None, language)


def _config(tmp_path, **changes):
    raw = {
        "default_model": "m",
        "engines": {"e": {"backend": "fake", "enabled": True, "models": {"m": {}, "m-raw": {"head": "raw"}}}},
        "aliases": {"whisper-1": "m"},
        "max_file_size_mb": 1,
        "max_queue": 2,
        **changes,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    return path


def _wait_until(condition, timeout=10):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "условие не выполнено вовремя"
        time.sleep(0.01)


@pytest.fixture
def start(tmp_path, monkeypatch):
    """Запускает сервер на свободном порту; возвращает клиента."""
    module = SimpleNamespace(BACKEND=FakeBackend)
    # WHY: подмена importlib.import_module задела бы весь процесс: через него uvicorn загружает свои протоколы.
    monkeypatch.setitem(sys.modules, "app.backends.fake", module)
    monkeypatch.setattr(history, "_ROOT", tmp_path / "history")
    FakeBackend.gate.set()
    FakeBackend.entered.clear()
    FakeBackend.calls.clear()
    FakeBackend.paths.clear()
    running = []

    def _start(**changes) -> httpx.Client:
        server = create_server(load_config(_config(tmp_path, **changes)))
        server.config.port = 0
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        _wait_until(lambda: server.started or not thread.is_alive())
        assert server.started
        port = server.servers[0].sockets[0].getsockname()[1]
        client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20, trust_env=False)
        running.append((server, thread, client))
        return client

    yield _start
    FakeBackend.gate.set()
    for server, thread, client in running:
        client.close()
        server.should_exit = True
        thread.join(10)
        assert not thread.is_alive()


@pytest.fixture
def wav(tmp_path) -> bytes:
    path = tmp_path / "in.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(2 * 32000))
    return path.read_bytes()


def _post(client, wav, url=URL, **data):
    return client.post(url, files={"file": ("запись.wav", wav)}, data=data)


def _wait_task(client, task_id):
    for _ in range(200):
        task = client.get(f"/v1/tasks/{task_id}").json()
        if task["status"] in ("completed", "failed"):
            return task
        time.sleep(0.02)
    raise AssertionError(task)


def test_json(start, wav, tmp_path):
    client = start()
    body = _post(client, wav, model="whisper-1", language="ru", temperature="0", prompt="x").json()
    assert body.pop("processing_time") > 0
    assert body == {"text": "Раз, <два>. Три", "duration_seconds": 2.0, "model": "m"}
    assert FakeBackend.calls == [("ru", False, {})]
    [saved] = (tmp_path / "history").rglob("*_запись.wav_*.json")
    assert json.loads(saved.read_text())["model"] == "m"
    assert not FakeBackend.paths[0].parent.exists()


def test_return_timestamps(start, wav):
    body = _post(start(), wav, return_timestamps="true").json()
    assert body["segments"][0] == {"start_time_ms": 0, "end_time_ms": 570, "text": "Раз"}
    assert [s["text"] for s in body["segments"]] == ["Раз", ",", "<два>.", "Три"]


def test_verbose_json(start, wav):
    client = start()

    def ask(**extra):
        body = _post(client, wav, response_format="verbose_json", language="ru", **extra).json()
        assert body.pop("processing_time") > 0
        return body

    segments = [
        {"id": 0, "start": 0.0, "end": 1.2, "text": "Раз, <два>."},
        {"id": 1, "start": 1.3, "end": 2.0, "text": "Три"},
    ]
    base = {"task": "transcribe", "language": "ru", "duration": 2.0, "text": "Раз, <два>. Три"}
    base |= {"duration_seconds": 2.0, "model": "m"}
    assert ask() == {**base, "segments": segments}
    words = ask(**{"timestamp_granularities[]": "word"})
    assert words["words"][0] == {"word": "Раз,", "start": 0.0, "end": 0.6}
    assert "segments" not in words
    both = ask(**{"timestamp_granularities[]": ["word", "segment"]})
    assert both == {**words, "segments": segments}


def test_text_and_subtitles(start, wav):
    client = start()
    answers = {name: _post(client, wav, response_format=name) for name in ("text", "srt", "vtt")}
    assert all(a.headers["content-type"].startswith("text/plain") for a in answers.values())
    assert answers["text"].text == "Раз, <два>. Три\n"
    assert answers["srt"].text == (
        "1\n00:00:00,000 --> 00:00:01,200\nРаз, <два>.\n\n2\n00:00:01,300 --> 00:00:02,000\nТри\n\n"
    )
    assert answers["vtt"].text.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.200\nРаз, &lt;два&gt;.\n\n")


@pytest.mark.parametrize(
    ("fields", "status", "param"),
    [
        ({"temperature": "abc"}, 400, "temperature"),
        ({"temperature": "nan"}, 400, "temperature"),
        ({"response_format": "xml"}, 400, "response_format"),
        ({"return_timestamps": "maybe"}, 400, "return_timestamps"),
        ({"timestamp_granularities[]": "letter"}, 400, None),
        ({"model": "no-such-model"}, 404, "model"),
    ],
)
def test_bad_parameters(start, wav, fields, status, param):
    client = start()
    for url in (URL, URL + "/async"):
        answer = _post(client, wav, url, **fields)
        error = answer.json()["error"]
        assert answer.status_code == status
        assert set(error) == {"message", "type", "param", "code"}
        assert error["type"] == "invalid_request_error"
        assert param in (None, error["param"])
    assert FakeBackend.calls == []


def test_bad_file(start, tmp_path):
    client = start()
    assert _post(client, b"text " * 100).json()["error"]["code"] == "invalid_audio"
    assert client.post(URL, data={"model": "m"}).json()["error"]["param"] == "file"
    assert client.post(URL, content=b"junk").status_code == 400
    too_big = _post(client, bytes(3 * 1024 * 1024))
    assert (too_big.status_code, too_big.json()["error"]["message"]) == (413, "File exceeds maximum size of 1MB")


def test_other_errors_have_the_same_shape(start, wav):
    client = start()
    for answer, status in (
        (client.get("/nope"), 404),
        (client.get(URL), 405),
        (client.get("/v1/tasks/x"), 404),
        (client.get("/v1/models/whisper-1"), 404),
        (_post(client, wav, language="boom"), 500),
    ):
        assert answer.status_code == status
        assert set(answer.json()["error"]) == {"message", "type", "param", "code"}
        assert "секрет" not in answer.text


def test_refusal_reason_is_logged_once(start, caplog):
    client = start()
    caplog.set_level(logging.INFO, "app.errors")
    junk = _post(client, b"text " * 100)
    client.post(URL, data={"model": "нет\nтакой"}, files={"file": ("a.wav", b"x")})
    # Клиент обещает больше, чем отправляет, и рвёт соединение.
    with socket.create_connection((client.base_url.host, client.base_url.port)) as broken:
        broken.sendall(
            f"POST {URL} HTTP/1.1\r\nHost: x\r\nContent-Length: 5000\r\n"
            "Content-Type: multipart/form-data; boundary=b\r\n\r\n--b\r\n".encode()
        )
    _wait_until(lambda: len(caplog.records) >= 3)
    bad_file, bad_model, aborted = (record.getMessage() for record in caplog.records)
    assert repr(junk.json()["error"]["message"]) in bad_file
    assert f"размер запроса: {junk.request.headers['content-length']}" in bad_file
    assert ": 404 " in bad_model and "\n" not in bad_model
    assert "ClientDisconnect" in aborted and "размер запроса: 5000" in aborted


def test_connection_survives_unexpected_error(start, wav):
    client = start()
    for _ in range(5):
        failed = client.post(
            URL, files={"file": ("a.wav", wav)}, data={"language": "boom"}, headers={"Origin": "http://other"}
        )
        assert failed.status_code == 500
        assert failed.headers["access-control-allow-origin"] == "*"
        assert _post(client, wav).status_code == 200


def test_info_endpoints(start):
    client = start()
    health = client.get("/health").json()
    assert health["models"] == ["m", "m-raw"]
    assert (health["status"], health["model"], health["failed_engines"]) == ("ok", "m", [])
    assert health["engines"] == {"e": {"queue_length": 0, "running_seconds": None}}
    models = client.get("/v1/models").json()["data"]
    assert [m["id"] for m in models] == ["m", "m-raw"]
    assert client.get("/v1/models/m-raw").json() == models[1]
    page = client.get("/", headers={"Origin": "http://other"})
    assert "<html" in page.text
    assert page.headers["access-control-allow-origin"] == "*"


def test_web_client_files_are_served(start):
    client = start()
    page = client.get("/")
    assert page.headers["content-type"].startswith("text/html")
    links = re.findall(r'(?:src|href)="(static/[^"]+)"', page.text)
    served = {link: client.get(f"/{link}") for link in links}
    for link, response in list(served.items()):
        for name in re.findall(r"from '\./([^']+)'", response.text):
            served[f"static/{name}"] = client.get(f"/static/{name}")
    root = Path(__file__).parent.parent / "app" / "static"
    assert set(served) == {f"static/{p.name}" for p in root.iterdir()} - {"static/index.html"}
    # Браузер не выполнит модуль, отданный с другим типом.
    types = {".js": "text/javascript", ".css": "text/css"}
    for link, response in served.items():
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(types[Path(link).suffix])
    assert client.get("/static/nope.js").json()["error"]["type"] == "invalid_request_error"
    assert client.get("/static/%2e%2e/main.py").status_code == 404


def test_async(start, wav):
    client = start()
    FakeBackend.gate.clear()
    done, failed = (
        _post(client, wav, URL + "/async", language=language, return_timestamps="true") for language in ("ru", "boom")
    )
    assert done.status_code == 202
    assert FakeBackend.entered.wait(5)
    statuses = [client.get(f"/v1/tasks/{a.json()['task_id']}").json()["status"] for a in (done, failed)]
    assert statuses == ["running", "pending"]
    FakeBackend.gate.set()
    assert len(_wait_task(client, done.json()["task_id"])["result"]["segments"]) == 4
    assert _wait_task(client, failed.json()["task_id"])["error"]["code"] == "internal_error"


def test_full_queue_and_health(start, wav):
    client = start()
    FakeBackend.gate.clear()
    with ThreadPoolExecutor(6) as pool:
        first = pool.submit(_post, client, wav)
        assert FakeBackend.entered.wait(5)
        rest = [pool.submit(_post, client, wav) for _ in range(5)]
        _wait_until(lambda: sum(f.done() for f in rest) >= 3)
        assert client.get("/health").json()["engines"]["e"]["queue_length"] == 2
        FakeBackend.gate.set()
        answers = [f.result() for f in (first, *rest)]
    refused = [a for a in answers if a.status_code == 503]
    assert (len(refused), sum(a.status_code == 200 for a in answers)) == (3, 3)
    assert refused[0].json()["error"]["code"] == "queue_full"
    assert int(refused[0].headers["retry-after"]) > 0


def test_timeout(start, wav):
    client = start(transcription_timeout_s=1)
    FakeBackend.gate.clear()
    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(lambda _: _post(client, wav), range(2)))
    assert [a.status_code for a in answers] == [504, 504]
    # Ждавшее задание отменено, начатое ещё держит свой файл.
    assert client.get("/health").json()["engines"]["e"]["queue_length"] == 0
    [path] = FakeBackend.paths
    assert path.exists()
    FakeBackend.gate.set()
    for _ in range(100):
        if not path.parent.exists():
            break
        time.sleep(0.02)
    assert not path.parent.exists()
    assert len(FakeBackend.calls) == 1


def test_history_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_ROOT", tmp_path)
    for name in ("2020-01-01", "2999-01-01", "other"):
        (tmp_path / name).mkdir()
    history._remove_old_days(0)
    assert len(list(tmp_path.iterdir())) == 3
    history._remove_old_days(30)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2999-01-01", "other"]


def test_history_errors_do_not_break_the_request(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_ROOT", tmp_path)
    config = load_config(_config(tmp_path))
    assert history.save_history({}, "a\0b", config) is None
    assert history.save_history({}, "a" * 300, config) is None
    assert history.save_history({}, "../../x.wav", config).parent.parent == tmp_path


def test_sigterm_finishes_running_and_rejects_waiting(tmp_path, wav):
    """Настоящий server.py в отдельном процессе."""
    (tmp_path / "run.py").write_text(
        textwrap.dedent("""
            import sys, time, types
            import server
            from app.transcript import Transcript
            class Backend:
                def __init__(self, settings): pass
                def check_options(self, options): pass
                def transcribe(self, pcm, language, words, options):
                    time.sleep(2)
                    return Transcript("готово", None, None)
            sys.modules["app.backends.fake"] = types.SimpleNamespace(BACKEND=Backend)
            server.main()
        """)
    )
    port = 18042
    config = _config(tmp_path, service_port=port, enable_history=False, log_file=str(tmp_path / "logs" / "log"))
    root = Path(__file__).parent.parent
    env = {**os.environ, "PYTHONPATH": str(root), "TMPDIR": str(tmp_path)}
    process = subprocess.Popen([sys.executable, str(tmp_path / "run.py"), "--config", str(config)], env=env)
    try:
        client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20, trust_env=False)
        for _ in range(200):
            try:
                client.get("/health")
                break
            except httpx.ConnectError:
                time.sleep(0.05)
        with ThreadPoolExecutor(2) as pool:
            running = pool.submit(_post, client, wav)
            _wait_until(lambda: client.get("/health").json()["engines"]["e"]["running_seconds"] is not None)
            waiting = pool.submit(_post, client, wav)
            _wait_until(lambda: client.get("/health").json()["engines"]["e"]["queue_length"] > 0)
            process.send_signal(signal.SIGTERM)
            assert waiting.result().status_code == 503
            assert not running.done()
            assert running.result().json()["text"] == "готово"
        process.wait(10)
        assert not list(tmp_path.glob("stt-*"))
        assert "503 за" in (tmp_path / "logs" / "log").read_text()
    finally:
        process.kill()
