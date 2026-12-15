"""Exercise resident-worker reuse, cancellation and recovery with a private fixture."""

from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from app.fast_tts import FastTTS
from app.tasks import TaskCancelled


WORKER = '''
import json, sys, time
from pathlib import Path
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    job = json.loads(line)
    output = Path(job["output"])
    output.write_bytes(b"partial")
    if job["text"] == "die": sys.exit(3)
    if job["text"] == "wait": time.sleep(30)
    if job["text"] == "slow": time.sleep(.5)
    output.write_bytes(b"RIFF" + bytes(64))
    print(json.dumps({"ok": True, "id": job["id"], "engine": "Piper", "voice": job.get("voice")}), flush=True)
'''


class ResidentTTSTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("piper-en_GB-alba-medium.onnx", "piper-en_GB-alba-medium.onnx.json"):
            (self.root / name).touch()
        worker = self.root / "fixture.py"
        worker.write_text(WORKER)
        self.client = FastTTS(sys.executable, self.root, worker=worker)
        self.addCleanup(self.client.close)

    def test_requests_share_one_loaded_process(self):
        self.client.warm()
        pid = self.client.proc.pid
        for n in range(3):
            result = self.client.synthesize("Speech.", self.root / f"{n}.wav")
            self.assertEqual(result["engine"], "Piper")
            self.assertEqual(self.client.proc.pid, pid)

    def test_missing_piper_voice_is_unavailable(self):
        self.assertTrue(self.client.available())
        (self.root / "piper-en_GB-alba-medium.onnx.json").unlink()
        self.assertFalse(self.client.available())
        with self.assertRaisesRegex(RuntimeError, "en_GB-alba-medium missing"):
            self.client.synthesize("Speech.", self.root / "x.wav")

    def test_voice_is_sent_only_when_asked_for(self):
        self.assertIsNone(self.client.synthesize("Speech.", self.root / "a.wav")["voice"])
        result = self.client.synthesize("Speech.", self.root / "b.wav", voice="en_US-lessac-medium")
        self.assertEqual(result["voice"], "en_US-lessac-medium")

    def test_engine_names_come_from_the_worker_once_it_is_ready(self):
        self.assertEqual(self.client.model(), "Piper / en_GB-alba-medium")
        worker = self.root / "engines.py"
        worker.write_text('import json; print(json.dumps({"ready": True, "engines": '
                          '{"en": "Piper / en_US-lessac-medium"}}), flush=True); input()')
        client = FastTTS(sys.executable, self.root, worker=worker)
        self.addCleanup(client.close)
        client.warm()
        self.assertEqual(client.model(), "Piper / en_US-lessac-medium")

    def test_a_worker_that_cannot_load_its_voice_reports_why(self):
        worker = self.root / "broken.py"
        worker.write_text('import json; print(json.dumps({"ready": False, "error": "no voice"}), flush=True)')
        client = FastTTS(sys.executable, self.root, worker=worker)
        self.addCleanup(client.close)
        with self.assertRaisesRegex(RuntimeError, "no voice"):
            client.warm()

    def test_worker_exit_removes_partial_audio_and_next_request_recovers(self):
        output = self.root / "speech.wav"
        with self.assertRaisesRegex(RuntimeError, "worker exited"):
            self.client.synthesize("die", output)
        self.assertFalse(output.exists())
        self.assertIsNone(self.client.proc)
        self.client.synthesize("Recovered.", output)
        self.assertTrue(output.is_file())

    def test_generation_timeout_terminates_worker_and_removes_partial_audio(self):
        output = self.root / "speech.wav"
        with self.assertRaises(TimeoutError):
            self.client.synthesize("wait", output, timeout=.1)
        self.assertFalse(output.exists())
        self.assertIsNone(self.client.proc)

    def test_cancel_active_generation_keeps_the_worker_and_drops_its_late_audio(self):
        self.client.warm()
        pid = self.client.proc.pid
        output = self.root / "speech.wav"
        cancelled = threading.Event()
        errors = []

        def check():
            if cancelled.is_set():
                raise TaskCancelled("interrupted")

        def run():
            try:
                self.client.synthesize("slow", output, check=check)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        try:
            deadline = time.monotonic() + 3
            while not output.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(output.exists(), "fixture did not start generation")
        finally:
            cancelled.set()
            thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], TaskCancelled)
        self.assertFalse(output.exists())
        recovered = self.root / "recovered.wav"
        result = self.client.synthesize("Recovered.", recovered)  # skips the late reply
        self.assertEqual(result["id"], 2)
        self.assertEqual(self.client.proc.pid, pid)
        self.assertTrue(recovered.is_file())
        self.assertFalse(output.exists())  # the cancelled sentence's audio was deleted
        self.assertEqual(self.client.abandoned, {})

    def test_cancelling_a_waiter_keeps_the_loaded_worker(self):
        self.client.warm()
        pid = self.client.proc.pid
        calls = []

        def check():
            calls.append(True)
            raise TaskCancelled("waiting request cancelled")

        with self.client.lock:
            with self.assertRaises(TaskCancelled):
                self.client.synthesize("Waiting.", self.root / "waiting.wav", check=check)
        self.assertTrue(calls)
        self.assertEqual(self.client.proc.pid, pid)
        self.assertIsNone(self.client.proc.poll())


if __name__ == "__main__":
    unittest.main()
