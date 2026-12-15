"""Speak a reply sentence by sentence while the model is still writing it.

The first sentence is the speaker's native reply. With Cast, later sentences
play over Cast as they are ready. Without Cast, every sentence goes into the
native reply instead, which then waits for the model to finish.
"""

import math
from pathlib import Path
import queue
import threading
import time
import wave

from .tasks import TaskCancelled

END = object()
STOP = object()


def join_wavs(paths, output):
    """One WAV of the given clips in order (Piper writes them all in one format)."""
    with wave.open(str(output), "wb") as joined:
        for index, path in enumerate(paths):
            with wave.open(str(path), "rb") as clip:
                if index == 0:
                    joined.setparams(clip.getparams())
                joined.writeframes(clip.readframes(clip.getnframes()))
    return Path(output)


class ReplyStream:
    def __init__(self, owner, task_id, text, lang, *, speaker=None, cast=True):
        self.owner, self.task_id, self.text, self.lang = owner, task_id, text, lang
        self.speaker, self.cast = speaker, cast
        self.lines = queue.Queue(maxsize=16)
        self.audio = queue.Queue(maxsize=4)
        self.ready = threading.Event()
        self.delivered = threading.Event()
        self.stopped = threading.Event()
        self.first = None
        self.error = None
        self.delivered_at = None
        self.native_bytes = 0

    def check(self):
        self.owner.store.check(self.task_id)
        if self.stopped.is_set():
            raise TaskCancelled("stream stopped")

    def put(self, target, value):
        while True:
            self.check()
            try:
                target.put(value, timeout=.1)
                return
            except queue.Full:
                pass

    def take(self, target, extra_stop=None):
        while True:
            self.check()
            if extra_stop and extra_stop():
                return STOP
            try:
                return target.get(timeout=.1)
            except queue.Empty:
                pass

    def fail(self, stage, exc):
        if self.error is not None:
            return
        self.error = exc
        if not isinstance(exc, TaskCancelled):
            self.owner.store.fail(self.task_id, stage, str(exc))
            self.owner.store.cancel(self.task_id)
        self.stopped.set()
        self.ready.set()

    def start(self):
        for target in (self.generate, self.synthesize, self.play):
            threading.Thread(target=target, daemon=True).start()

    def generate(self):
        try:
            self.owner.store.start(self.task_id, "process", text=self.text, streaming=True)
            reply = self.owner.respond(self.text, on_sentence=lambda line: self.put(self.lines, line),
                                       check=self.check, task_id=self.task_id)
            self.check()
            self.owner.store.finish(self.task_id, "process", response=reply, streaming=True)
            self.put(self.lines, END)
        except Exception as exc:
            self.fail("process", exc)

    def synthesize(self):
        try:
            count = 0
            started = time.monotonic()
            metrics = {"local": True, "audio_seconds": 0}
            input_ended = False
            self.owner.store.start(self.task_id, "tts", streaming=True)

            def next_line(extra_stop=None):
                nonlocal input_ended
                if input_ended:
                    return None
                line = self.take(self.lines, extra_stop)
                if line is END:
                    input_ended = True
                return None if line is END or line is STOP else line

            texts, paths = [], []
            for text, path in self.owner.synthesize(next_line, self.lang, self.task_id):
                self.check()
                count += 1
                part = {"response": text, "lang": self.lang, "sentence": count,
                        "audio_seconds": self.owner.duration(path, self.task_id),
                        **self.owner.urls(path)}
                if not math.isfinite(part["audio_seconds"]) or part["audio_seconds"] <= 0:
                    raise RuntimeError("Could not determine sentence audio duration")
                if not self.cast:
                    texts.append(text)
                    paths.append(path)
                elif count == 1:
                    self._first(part, path)
                    metrics["first_chunk_seconds"] = time.monotonic() - started
                else:
                    if self.owner.shift:
                        self.owner.shift(path, self.task_id)
                    self.put(self.audio, part)
                metrics["audio_seconds"] += part["audio_seconds"]
                self._update_peaks(metrics)
                self.owner.store.start(self.task_id, "tts", sentences=count, streaming=True)
            if not count:
                raise RuntimeError("No speech was generated")
            if not self.cast:
                # No Cast: the whole reply is one native clip.
                path = paths[0] if len(paths) == 1 else join_wavs(
                    paths, paths[0].with_name(paths[0].stem + "-all.wav"))
                self._first({"response": " ".join(texts), "lang": self.lang, "sentence": 1,
                             "audio_seconds": metrics["audio_seconds"], **self.owner.urls(path)}, path)
                metrics["first_chunk_seconds"] = time.monotonic() - started
            self._update_peaks(metrics)
            metrics["total_seconds"] = time.monotonic() - started
            self.owner.store.finish(self.task_id, "tts", sentences=count, streaming=True,
                                    metrics=metrics)
            self.put(self.audio, END)
        except Exception as exc:
            self.fail("tts", exc)

    def _first(self, part, path):
        part["audio_ogg_path"] = str(self.owner.transcode(path, self.task_id))
        self.first = {"input": self.text, "task_id": self.task_id, "streaming": True, **part}
        self.owner.store.start(self.task_id, "output", streaming=True,
                               transport="native+cast" if self.cast else "native")
        self.ready.set()

    def _update_peaks(self, metrics):
        details = self.owner.store.detail(self.task_id, "tts").get("metrics", {})
        for key in ("peak_rss_mib", "peak_vram_mib"):
            if key in details:
                metrics[key] = max(metrics.get(key, 0), details[key])

    def first_reply(self):
        deadline = time.monotonic() + 300
        while not self.ready.wait(.1):
            self.check()
            if time.monotonic() > deadline:
                raise RuntimeError("First sentence generation timed out")
        if self.error:
            raise self.error
        self.check()
        return self.first

    def native_delivered(self, size, **timing):
        if not self.delivered.is_set():
            self.native_bytes = size
            self.delivered_at = time.monotonic()
            self.owner.store.start(self.task_id, "output", native_sentences=1, **timing)
            self.delivered.set()

    def play(self):
        # When the speaker will be quiet again; music resumes then.
        quiet_at = time.monotonic()
        try:
            deadline = time.monotonic() + 300
            while not self.delivered.wait(.1):
                self.check()
                if time.monotonic() > deadline:
                    raise RuntimeError("Native sentence was not delivered")
            quiet_at = self.delivered_at + self.first["audio_seconds"]
            count = 0
            while True:
                part = self.take(self.audio)
                if part is END:
                    break
                if count == 0:
                    # Native playback continues on the device after delivery.
                    start_cast = self.delivered_at + self.first["audio_seconds"] + self.owner.guard
                    while (remaining := start_cast - time.monotonic()) > 0:
                        self.check()
                        self.stopped.wait(min(.1, remaining))
                player = self.owner.player_for(self.speaker) if self.owner.player_for else self.owner.player
                result = player.play(part["audio_url"], self.task_id,
                                                wait=True, duration=part["audio_seconds"])
                if not result.get("played"):
                    raise RuntimeError(result.get("reason", "Cast playback failed"))
                quiet_at = time.monotonic()  # Cast playback waits for the clip to end.
                count += 1
                self.owner.store.start(self.task_id, "output", transport="native+cast",
                                       native_sentences=1, cast_sentences=count)
            self.owner.store.finish(self.task_id, "output", bytes=self.native_bytes,
                                    transport="native+cast" if self.cast else "native",
                                    native_sentences=1, cast_sentences=count)
        except Exception as exc:
            self.fail("output", exc)
        finally:
            self.owner.finished(self, max(0.0, quiet_at - time.monotonic()))


class ReplyStreams:
    def __init__(self, store, *, respond, synthesize, transcode, duration, urls, player, guard=.3,
                 on_done=None, player_for=None, shift=None):
        self.store, self.respond, self.synthesize = store, respond, synthesize
        self.transcode, self.duration, self.urls = transcode, duration, urls
        self.player, self.guard = player, guard
        # on_done(task_id, speaker, seconds): the reply ends in seconds from now.
        self.on_done = on_done
        # player_for(speaker): the Cast player of the speaker that asked.
        self.player_for = player_for
        # shift(path, task_id): adjust a Cast sentence before it plays (skill pitch).
        self.shift = shift
        self.lock = threading.Lock()
        self.jobs = {}

    def start(self, task_id, text, lang, *, speaker=None, cast=True):
        if not text.strip():
            raise ValueError("input must not be empty")
        if lang not in {"en", "auto"}:
            raise ValueError("Only English is supported")
        with self.lock:
            if task_id in self.jobs:
                raise ValueError("A streaming reply already exists for this task")
            # A new user turn supersedes queued speech from the previous turn.
            for old in self.jobs.values():
                self.store.cancel(old.task_id)
                old.stopped.set()
            job = ReplyStream(self, task_id, text, lang, speaker=speaker, cast=cast)
            self.jobs[task_id] = job
        job.start()
        try:
            return job.first_reply()
        except Exception as exc:
            job.fail("process", exc)
            raise

    def deliver(self, task_id, size, error=None, **timing):
        with self.lock:
            job = self.jobs.get(task_id)
        if job is None:
            return False
        if error:
            job.fail("output", RuntimeError(error))
        else:
            job.native_delivered(size, **timing)
        return True

    def finished(self, job, seconds=0.0):
        with self.lock:
            if self.jobs.get(job.task_id) is job:
                del self.jobs[job.task_id]
        if self.on_done:
            self.on_done(job.task_id, job.speaker, seconds)
