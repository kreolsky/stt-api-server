"""Тесты HTTP-слоя: настоящий ffmpeg, вместо моделей — заглушка."""

import io
import unittest
import wave
from pathlib import Path
from unittest import mock

import audio
from turns import Recognition, Turn, Word

import server

URL = "/v1/audio/transcriptions"
SPEECH = Recognition([Word("Да.", 0.1, 0.4), Word("Нет.", 0.6, 0.9)], [Turn(0, 0.5, "X"), Turn(0.5, 1, "Y")])
TEXT = "[00:00–00:00] Говорящий 1: Да.\n\n[00:00–00:00] Говорящий 2: Нет."


def wav_bytes(seconds: float) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(audio.SAMPLE_RATE)
        wav.writeframes(bytes(2 * round(seconds * audio.SAMPLE_RATE)))
    return buffer.getvalue()


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[float, dict[str, int]]] = []
        self.directory: Path | None = None
        self.result: Recognition | Exception = SPEECH

    def transcribe(self, wav: Path, duration: float, speakers: dict[str, int]) -> Recognition:
        assert wav.is_file()
        self.directory = wav.parent
        self.calls.append((duration, speakers))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class ApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = FakeEngine()
        self.client = server.create_app(self.engine).test_client()

    def post(self, content: bytes | None = None, **form: str):
        data = {name.replace("__", "[]"): value for name, value in form.items()}
        data["file"] = (io.BytesIO(wav_bytes(1) if content is None else content), "a.wav")
        return self.client.post(URL, data=data)

    def assert_refused(self, response, status: int, param: str | None) -> None:
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(set(response.json["error"]), {"message", "type", "param", "code"})
        self.assertEqual(response.json["error"]["param"], param)
        self.assertEqual(self.engine.calls, [])

    def test_service_endpoints(self) -> None:
        self.assertEqual(self.client.get("/health").json, {"status": "ok", "model": "gigaam-speakers"})
        self.assertEqual([m["id"] for m in self.client.get("/v1/models").json["data"]], ["gigaam-speakers"])

    def test_formats(self) -> None:
        self.assertEqual(self.post().json, {"text": TEXT})
        self.assertEqual(self.post(response_format="json").json, {"text": TEXT})
        text = self.post(response_format="text", model="gigaam-speakers")
        self.assertEqual((text.text, text.content_type), (TEXT, "text/plain; charset=utf-8"))
        diarized = self.post(response_format="diarized_json").json
        self.assertEqual([s["speaker"] for s in diarized["segments"]], ["A", "B"])
        self.assertEqual((diarized["text"], diarized["duration"]), ("Да. Нет.", 1.0))

    def test_no_speech(self) -> None:
        self.engine.result = Recognition()
        self.assertEqual(self.post(response_format="text").text, "")
        diarized = self.post(response_format="diarized_json").json
        self.assertEqual((diarized["text"], diarized["segments"]), ("", []))

    def test_too_short_skips_models(self) -> None:
        response = self.post(wav_bytes(0.05), response_format="diarized_json")
        self.assertEqual((response.status_code, response.json["segments"]), (200, []))
        self.assertEqual(self.engine.calls, [])

    def test_bad_audio(self) -> None:
        playlist = b"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n"
        concat = b"ffconcat version 1.0\nfile '/etc/passwd'\n"
        for content in (b"not audio" * 100, b"", wav_bytes(0), playlist, concat):
            with self.subTest(content=content[:20]):
                self.assert_refused(self.post(content), 400, "file")

    def test_too_long(self) -> None:
        with mock.patch.object(audio, "MAX_SECONDS", 1):
            self.assertEqual(self.post(wav_bytes(1)).status_code, 200)
            self.engine.calls.clear()
            self.assert_refused(self.post(wav_bytes(1.5)), 400, "file")

    def test_missing_file(self) -> None:
        self.assert_refused(self.client.post(URL, data={"model": "gigaam-speakers"}), 400, "file")

    def test_too_large(self) -> None:
        with mock.patch.object(server, "_MAX_FILE_BYTES", 1000):
            self.assert_refused(self.post(), 413, "file")
        self.client.application.config["MAX_CONTENT_LENGTH"] = 1000
        self.assert_refused(self.post(), 413, "file")

    def test_unknown_model(self) -> None:
        self.assert_refused(self.post(model="whisper-1"), 404, "model")

    def test_refused_parameters(self) -> None:
        cases = [
            ({"response_format": "srt"}, "response_format"),
            ({"stream": "true"}, "stream"),
            ({"known_speaker_names__": "Анна"}, "known_speaker_names"),
            ({"known_speaker_references__": "data:audio/wav;base64,AA"}, "known_speaker_references"),
            ({"min_speakers": "3", "max_speakers": "2"}, "min_speakers"),
        ]
        cases += [({"num_speakers": value}, "num_speakers") for value in ("0", "51", "2.5", "-1", "два", "", "²")]
        for form, param in cases:
            with self.subTest(form=form):
                self.assert_refused(self.post(**form), 400, param)

    def test_accepted_parameters(self) -> None:
        ignored = {"language": "ru", "prompt": "x", "temperature": "0", "chunking_strategy": "auto", "stream": "false"}
        self.assertEqual(self.post(**ignored).status_code, 200)
        self.assertEqual(self.post(num_speakers="5").status_code, 200)
        self.assertEqual(self.post(min_speakers="1", max_speakers="50").status_code, 200)
        expected = [{}, {"num_speakers": 5}, {"min_speakers": 1, "max_speakers": 50}]
        self.assertEqual([speakers for _, speakers in self.engine.calls], expected)

    def test_failure_is_500_and_files_are_removed(self) -> None:
        self.engine.result = RuntimeError("секрет")
        with self.assertLogs("speakers.server", "ERROR"):
            response = self.post()
        self.assertEqual((response.status_code, response.json["error"]["type"]), (500, "server_error"))
        self.assertNotIn("секрет", response.text)
        self.assertFalse(self.engine.directory.exists())

    def test_unknown_address(self) -> None:
        response = self.client.get("/nope")
        self.assertEqual((response.status_code, response.json["error"]["type"]), (404, "invalid_request_error"))


if __name__ == "__main__":
    unittest.main()
