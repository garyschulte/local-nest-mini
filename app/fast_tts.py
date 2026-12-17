"""Cancellable client for a resident Piper speech worker in its own environment."""

import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from .config import env_str
from .log import event
from .piper_names import DEFAULT_PIPER_VOICE, piper_name
from .tasks import TaskCancelled


def piper_voice():
    """PIPER_VOICE, spelled as its files are (en_US-..., however it was capitalised).

    The one place in app/ that names the speaking voice."""
    return piper_name(env_str("PIPER_VOICE") or DEFAULT_PIPER_VOICE)


class FastTTS:
    def __init__(self, python, assets, *, threads=2, worker=None):
        self.python, self.assets = Path(python), Path(assets)
        self.threads = threads
        self.worker = Path(worker or Path(__file__).with_name("fast_tts_worker.py"))
        self.lock = threading.Lock()
        self.proc = None
        self.responses = None
        self.engines = {}
        self.request_id = 0
        # Requests cancelled while the worker was speaking them: id -> output path.
        # Their late replies are skipped and their audio deleted.
        self.abandoned = {}
        self.missing = set()  # voices asked for but not installed, logged once

    def model(self):
        """The engine that speaks, as the running worker reported it."""
        return self.engines.get("en") or f"Piper / {piper_voice()}"

    def available(self):
        model = self.assets / f"piper-{piper_voice()}.onnx"
        return self.python.is_file() and model.is_file() and Path(f"{model}.json").is_file()

    def _stop(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
        proc.wait()
        for pipe in (proc.stdin, proc.stdout):
            if pipe:
                pipe.close()
        for output in self.abandoned.values():
            Path(output).unlink(missing_ok=True)
        self.abandoned.clear()

    def close(self):
        with self.lock:
            self._stop()

    def _receive(self, check, timeout, request_id=None):
        """The worker's next reply, or with request_id the reply to that request."""
        deadline = time.monotonic() + timeout
        while True:
            check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Speech model timed out")
            try:
                line = self.responses.get(timeout=min(.05, remaining))
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError("Speech model worker exited")
            reply = json.loads(line)
            if request_id is None or reply.get("id") == request_id:
                return reply
            stale = self.abandoned.pop(reply.get("id"), None)
            if stale:
                Path(stale).unlink(missing_ok=True)

    def _start(self, check):
        if self.proc is not None and self.proc.poll() is None:
            return
        self._stop()
        if not self.available():
            raise RuntimeError(f"Piper voice {piper_voice()} missing; run the TTS model download")
        channel = self.responses = queue.Queue()
        self.proc = subprocess.Popen(
            [str(self.python), "-I", str(self.worker), "--assets", str(self.assets),
             "--threads", str(self.threads)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "PIPER_VOICE": piper_voice()})

        def read(pipe):
            try:
                for line in pipe:
                    channel.put(line)
            finally:
                channel.put(None)

        threading.Thread(target=read, args=(self.proc.stdout,), daemon=True).start()
        ready = self._receive(check, 60)
        if not ready.get("ready"):
            raise RuntimeError(ready.get("error") or "Speech model worker did not become ready")
        self.engines = dict(ready.get("engines") or {})

    def _acquire(self, check):
        while not self.lock.acquire(timeout=.05):
            check()

    def warm(self, check=lambda: None):
        self._acquire(check)
        try:
            check()
            self._start(check)
        except BaseException:
            self._stop()
            raise
        finally:
            self.lock.release()

    def synthesize(self, text, output, *, check=lambda: None, timeout=120, voice=None):
        self._acquire(check)
        sent = None
        try:
            check()
            self._start(check)
            self.request_id += 1
            # Always name the voice: PIPER_VOICE can change while the worker
            # runs, and the worker loads another voice on first use.
            request = {"id": self.request_id, "text": text, "output": str(output),
                       "voice": voice or piper_voice()}
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
            sent = self.request_id
            result = self._receive(check, timeout, sent)
            sent = None
            check()
            if not result.get("ok"):
                raise RuntimeError(result.get("error", "Speech generation failed"))
            spoke = str(result.get("engine") or "")
            if not voice and spoke:
                self.engines["en"] = spoke  # the voice that really spoke
            wanted = piper_name(voice or piper_voice())
            if spoke.startswith("Piper / ") and spoke[8:] != wanted and wanted not in self.missing:
                # The worker falls back to its own voice when files are missing.
                self.missing.add(wanted)
                event("piper_voice_missing", voice=wanted, used=spoke[8:],
                      fix="download it: see 'Which voice is answering' in docs/jetson.md")
            if not Path(output).is_file():
                raise RuntimeError("Speech worker returned no audio file")
            return result
        except TaskCancelled:
            # A cancelled turn keeps the loaded worker: restarting it costs seconds
            # on the next turn. Its late reply to this request is skipped.
            if sent is not None and self.proc is not None:
                self.abandoned[sent] = output
            Path(output).unlink(missing_ok=True)
            raise
        except BaseException:
            self._stop()
            Path(output).unlink(missing_ok=True)
            raise
        finally:
            self.lock.release()
