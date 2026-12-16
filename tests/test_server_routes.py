"""The assistant's HTTP routes: dispatch, shared error handling and the English-only check."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import server

from app.tasks import TaskCancelled, TaskStore
from tests.support import serving


class RouteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.audio = self.root / "reply-1.wav"
        self.audio.write_bytes(b"RIFF")
        self.store = TaskStore()
        for name, value in {"TASKS": self.store, "DATA_DIR": self.root, "TTS_DIR": self.root,
                            "OUTPUT_MODE": "cast"}.items():
            self.enterContext(patch.object(server, name, value))
        self.synthesize = self.enterContext(patch.object(server, "synthesize", return_value=self.audio))
        self.transcribe = self.enterContext(patch.object(server, "transcribe_audio", return_value="Hello"))
        self.http = self.enterContext(serving(server.Handler))

    def call(self, path, payload=None, *, body=None):
        """(status, decoded JSON or raw bytes) of a GET, or a POST when payload/body is given."""
        data = body if body is not None else (None if payload is None else json.dumps(payload).encode())
        request = Request(self.http.url + path, data=data)
        try:
            with urlopen(request, timeout=3) as response:
                status, raw, kind = response.status, response.read(), response.headers["content-type"]
        except HTTPError as error:
            status, raw, kind = error.code, error.read(), error.headers["content-type"]
        return status, json.loads(raw) if kind.startswith("application/json") else raw

    def test_unknown_routes(self):
        self.assertEqual(self.call("/nowhere", {}), (404, {"error": "not found"}))
        status, index = self.call("/nowhere")
        self.assertEqual(status, 200)
        self.assertIn("/answer", index["endpoints"])

    def test_tts_files_are_served_only_from_the_tts_directory(self):
        self.assertEqual(self.call("/tts/reply-1.wav"), (200, b"RIFF"))
        for path in ("/tts/missing.wav", "/tts/../reply-1.wav", "/tts/sub/reply-1.wav"):
            with self.subTest(path=path):
                self.assertEqual(self.call(path), (404, {"error": "not found"}))

    def test_bad_requests_share_one_error_shape(self):
        status, reply = self.call("/speak", body=b"{not json")
        self.assertEqual(status, 400)
        self.assertTrue(reply["error"].startswith("JSONDecodeError: "))
        self.assertIsNone(reply["task_id"])
        self.assertEqual(self.call("/task/cancel", {}),
                         (400, {"error": "ValueError: task_id is required", "task_id": None}))

    def test_cancelled_work_is_reported_as_interrupted(self):
        with patch.object(server, "respond", side_effect=TaskCancelled("stopped")):
            status, reply = self.call("/process", {"input": "hi", "task_id": "t1"})
        self.assertEqual((status, reply), (409, {"error": "interrupted", "task_id": "t1"}))
        stage = next(s for s in self.store.get("t1")["stages"] if s["name"] == "process")
        self.assertEqual(stage["status"], "interrupted")

    def test_english_may_be_named_and_is_ignored(self):
        status, reply = self.call("/speak?lang=en-US", {"text": "Hello.", "task_id": "t2"})
        self.assertEqual(status, 200)
        self.assertEqual(reply["lang"], "en")
        self.synthesize.assert_called_once_with("Hello.", "t2")
        status, reply = self.call("/transcribe?lang=auto&task_id=t3", body=b"audio")
        self.assertEqual((status, reply), (200, {"text": "Hello", "lang": "en", "task_id": "t3"}))
        self.assertEqual(self.transcribe.call_args.args[1], "t3")

    def test_other_languages_are_refused(self):
        requests = [("/speak", {"text": "Hi.", "lang": "ru"}, None),
                    ("/speak?lang=fr", {"text": "Hi."}, None),
                    ("/answer", {"text": "Hi.", "lang": "de-DE"}, None),
                    ("/announce", {"text": "Hi.", "lang": "ru"}, None),
                    ("/transcribe?lang=ru", None, b"audio"),
                    ("/turn?lang=ru", None, b"audio")]
        for path, payload, body in requests:
            with self.subTest(path=path):
                status, reply = self.call(path, payload, body=body)
                self.assertEqual(status, 400)
                self.assertEqual(reply["error"], "ValueError: Only English is supported")
        self.synthesize.assert_not_called()
        self.transcribe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
