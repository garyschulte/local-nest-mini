"""Exercise browser Test turns through the monitor HTTP API without real devices."""

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from app.monitor import start_monitor
from app.control import AssistantControl
from app.processor import respond
from app.tasks import TaskStore
from app.test_pipeline import TestPipeline


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = self.root / "reply.wav"
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 800)
        self.store = TaskStore()
        self.control = AssistantControl(self.root / "assistant-silenced")
        self.transcribe = Mock(return_value="Hello")
        self.synthesize = Mock(return_value=self.audio)
        self.player = Mock()
        self.player.play.return_value = {"played": True}
        self.tests = TestPipeline(
            self.store, transcribe=self.transcribe,
            respond=lambda text, *, task_id: "I have heard: " + text,
            synthesize=self.synthesize, urls=lambda path: {
                "audio_path": str(path), "audio_url": "http://local/tts/reply.wav"},
            player=self.player, data_dir=self.root,
        )
        self.server = start_monitor(self.store, host="127.0.0.1", port=0,
                                    log_path=self.root / "events", test_pipeline=self.tests,
                                    max_body=1000, control=self.control)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def request(self, path, body=None, method=None, headers=None):
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=headers or {})
        try:
            response = urllib.request.urlopen(req, timeout=3)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            return response.status, response.read()

    def create(self):
        status, body = self.request("/api/tests", b"")
        self.assertEqual(status, 201)
        return json.loads(body)["task_id"]

    def wait_for(self, task_id, status):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            task = self.store.get(task_id)
            if task["status"] == status:
                return task
            time.sleep(.01)
        self.fail(f"Pipeline did not reach {status}: {task}")

    def ready(self, text="Hello"):
        self.transcribe.return_value = text
        task_id = self.create()
        self.assertEqual(self.request(f"/api/tests/{task_id}/recording", b"recorded audio")[0], 202)
        self.wait_for(task_id, "waiting")
        return task_id

    def test_record_generate_choose_output(self):
        task_id = self.ready()
        task = self.store.get(task_id)
        self.assertEqual([s["name"] for s in task["stages"]],
                         ["received", "transcribe", "process", "tts", "output"])
        self.assertEqual(task["stages"][2]["detail"]["response"], "I have heard: Hello")
        self.player.play.assert_not_called()
        self.assertEqual(self.request(f"/api/tests/{task_id}/audio"), (200, self.audio.read_bytes()))
        self.assertEqual(self.request(f"/api/tests/{task_id}/browser", b"")[0], 202)
        self.assertEqual(self.store.get(task_id)["status"], "done")
        self.assertEqual(self.request(f"/api/tests/{task_id}/cast", b"")[0], 202)
        self.wait_for(task_id, "done")
        self.player.play.assert_called_once_with("http://local/tts/reply.wav", task_id)

    def test_history_survives_a_new_monitor_and_keeps_final_state(self):
        database = self.root / "history.sqlite3"
        self.store.enable_history(database)
        fresh = self.create()
        task_id = self.ready("A saved question")
        self.assertEqual(self.request(f"/api/tests/{task_id}/browser", b"")[0], 202)
        interrupted = self.ready("Stopped question")
        self.store.cancel(interrupted)

        reloaded = TaskStore()
        reloaded.enable_history(database)
        second = start_monitor(reloaded, host="127.0.0.1", port=0,
                               log_path=self.root / "events")
        self.addCleanup(second.server_close)
        self.addCleanup(second.shutdown)
        self.base = f"http://127.0.0.1:{second.server_port}"
        self.assertEqual(json.loads(self.request("/api/tasks")[1]), {"tasks": []})
        status, body = self.request("/api/history")
        self.assertEqual(status, 200)
        rows = {task["id"]: task for task in json.loads(body)["tasks"]}
        self.assertEqual(set(rows), {task_id, interrupted})
        self.assertNotIn(fresh, rows)
        self.assertEqual(rows[task_id]["stages"][2]["detail"]["response"],
                         "I have heard: A saved question")
        self.assertEqual(rows[task_id]["stages"][-1]["detail"]["transport"], "browser")
        self.assertEqual(rows[interrupted]["status"], "interrupted")
        self.assertEqual(self.request(f"/api/tasks/{task_id}/interrupt", b"")[0], 404)

    def test_history_pages_without_duplicates_at_equal_timestamps(self):
        self.store.enable_history(self.root / "history.sqlite3")
        for i in range(27):
            task_id = f"history-{i:02}"
            self.store.create(task_id, created=1234, source="nest")
            self.store.finish(task_id, "process", response="Intermediate stage")
            self.store.finish(task_id, "output")
        partial = self.store.create(source="nest")["id"]
        self.store.finish(partial, "process", response="Still generating audio")
        status, body = self.request("/api/history")
        self.assertEqual(status, 200)
        first = json.loads(body)
        self.assertEqual(len(first["tasks"]), 25)
        status, body = self.request(f"/api/history?before={first['next']}")
        self.assertEqual(status, 200)
        second = json.loads(body)
        self.assertIsNone(second["next"])
        self.assertEqual([task["id"] for task in first["tasks"] + second["tasks"]],
                         [f"history-{i:02}" for i in reversed(range(27))])

    def test_russian_input_selects_russian_tts(self):
        self.ready("Привет")
        self.assertEqual(self.synthesize.call_args.args[1], "ru")

    def test_generation_failure_produces_playable_russian_error(self):
        self.tests.respond = respond
        with patch("app.processor.urlopen", side_effect=TimeoutError), \
             patch.dict("os.environ", {"LLM_BASE_URL": "http://localhost:8000/v1", "LLM_MODEL": "test"}):
            task_id = self.ready("Hello")
        task = self.store.get(task_id)
        reply = ("Не получилось сгенерировать ответ. Диктую ошибку: "
                 "LLM API request failed or timed out")
        self.assertEqual(task["stages"][2]["detail"]["response"], reply)
        self.assertIsNone(task["error"])
        self.synthesize.assert_called_once_with(reply, "ru", task_id)
        self.assertEqual(self.request(f"/api/tests/{task_id}/audio")[0], 200)
        self.request(f"/api/tests/{task_id}/cast", b"")
        self.wait_for(task_id, "done")
        self.player.play.assert_called_once_with("http://local/tts/reply.wav", task_id)

    def test_stage_timing_excludes_waiting_and_keeps_loading_updates(self):
        task_id = self.create()
        with patch("app.tasks.now", return_value=10):
            self.store.stage(task_id, "output", "waiting")
        with patch("app.tasks.now", return_value=20):
            self.store.start(task_id, "output")
        with patch("app.tasks.now", return_value=21):
            self.store.start(task_id, "output", transport="cast")
        with patch("app.tasks.now", return_value=23):
            stage = self.store.finish(task_id, "output")
        self.assertEqual((stage["started"], stage["ended"]), (20, 23))
        with patch("app.tasks.now", return_value=30):
            self.store.start(task_id, "output")
        with patch("app.tasks.now", return_value=32):
            stage = self.store.finish(task_id, "output")
        self.assertEqual((stage["started"], stage["ended"]), (30, 32))

    def test_cast_failure_keeps_browser_playback_available(self):
        task_id = self.ready()
        self.player.play.side_effect = RuntimeError("Nest unavailable")
        self.request(f"/api/tests/{task_id}/cast", b"")
        task = self.wait_for(task_id, "waiting")
        self.assertIn("Nest unavailable", task["stages"][-1]["detail"]["last_error"])
        self.assertIsNone(task["error"])
        self.assertEqual(self.request(f"/api/tests/{task_id}/audio")[0], 200)
        self.assertEqual(self.request(f"/api/tests/{task_id}/browser", b"")[0], 202)

    def test_empty_speech_fails_without_tts(self):
        self.transcribe.return_value = ""
        task_id = self.create()
        self.request(f"/api/tests/{task_id}/recording", b"silence")
        task = self.wait_for(task_id, "error")
        self.assertIn("No speech detected", task["error"]["message"])
        self.synthesize.assert_not_called()

    def test_interrupt_and_duplicate_upload(self):
        gate = threading.Event()
        entered = threading.Event()
        def transcribe(*args):
            entered.set()
            gate.wait(2)
            return "Hello"
        self.transcribe.side_effect = transcribe
        task_id = self.create()
        self.request(f"/api/tests/{task_id}/recording", b"audio")
        self.assertTrue(entered.wait(1))
        self.assertEqual(self.request(f"/api/tests/{task_id}/recording", b"audio")[0], 400)
        self.request(f"/api/tasks/{task_id}/interrupt", b"")
        gate.set()
        self.wait_for(task_id, "interrupted")
        self.assertEqual(self.request(f"/api/tests/{task_id}/cast", b"")[0], 400)
        self.synthesize.assert_not_called()

    def test_interrupt_while_waiting_for_recording(self):
        task_id = self.create()
        self.request(f"/api/tasks/{task_id}/interrupt", b"")
        task = self.store.get(task_id)
        self.assertEqual(task["status"], "interrupted")
        self.assertEqual(task["stages"][0]["status"], "interrupted")
        self.assertEqual(self.request(f"/api/tests/{task_id}/recording", b"audio")[0], 400)

    def test_input_bounds_and_missing_audio(self):
        task_id = self.create()
        self.assertEqual(self.request(f"/api/tests/{task_id}/recording", b"")[0], 400)
        self.assertEqual(self.request(f"/api/tests/{task_id}/recording", b"x"*1001)[0], 413)
        self.assertEqual(self.request(f"/api/tests/{task_id}/audio")[0], 404)
        nest = self.store.create(source="nest")
        self.assertEqual(self.request(f"/api/tests/{nest['id']}/recording", b"audio")[0], 400)
        self.assertEqual(self.request("/api/tests/missing/audio")[0], 404)

    def test_conversation_context_view_compact_and_reset(self):
        context = Mock()
        context.snapshot.return_value = {"messages": 2, "sent": [{"role": "user", "content": "hi"}]}
        context.compact.return_value = (4, 2)
        context.reset.return_value = 6
        server = start_monitor(self.store, host="127.0.0.1", port=0, log_path=self.root / "events",
                               control=self.control, context=context)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"
        status, body = self.request("/api/context")
        self.assertEqual((status, json.loads(body)["sent"][0]["content"]), (200, "hi"))
        status, body = self.request("/api/context/compact", b"")
        self.assertEqual((status, json.loads(body)), (200, {"folded": 4, "kept": 2}))
        context.compact.side_effect = RuntimeError("model down")
        status, body = self.request("/api/context/compact", b"")
        self.assertEqual(status, 502)
        self.assertIn("nothing changed", json.loads(body)["error"])
        context.compact.side_effect, context.compact.return_value = None, (None, 2)
        self.assertEqual(self.request("/api/context/compact", b"")[0], 409)
        status, body = self.request("/api/context/reset", b"")
        self.assertEqual((status, json.loads(body)), (200, {"forgotten": 6}))
        context.reset.assert_called_once_with()

    def test_context_unavailable_without_a_conversation(self):
        self.assertEqual(self.request("/api/context")[0], 503)
        self.assertEqual(self.request("/api/context/reset", b"")[0], 503)

    def test_page_and_local_icons(self):
        self.assertEqual(self.request("/")[0], 200)
        status, sprite = self.request("/icons.svg")
        self.assertEqual(status, 200)
        self.assertIn(b'<symbol id="mic"', sprite)

    def test_stop_and_resume_are_shared_and_persisted(self):
        self.assertEqual(json.loads(self.request("/api/assistant")[1]), {"silenced": False})
        self.assertEqual(self.request("/api/assistant", b'{"silenced": true}')[0], 200)
        other_process = AssistantControl(self.control.marker)
        self.assertTrue(other_process.silenced())
        self.assertEqual(json.loads(self.request("/api/assistant")[1]), {"silenced": True})
        # Browser test pipelines remain usable while the Nest is silenced.
        self.ready()
        self.assertEqual(self.request("/api/assistant", b'{"silenced": false}')[0], 200)
        self.assertFalse(other_process.silenced())

    def test_invalid_assistant_mode_does_not_change_switch(self):
        for body in (b'{}', b'{"silenced": "false"}', b'null', b'not json', b'\xff'):
            with self.subTest(body=body):
                self.assertEqual(self.request("/api/assistant", body)[0], 400)
                self.assertFalse(self.control.silenced())
        self.assertEqual(self.request("/api/assistant", b'x' * 1025)[0], 413)


if __name__ == "__main__":
    unittest.main()
