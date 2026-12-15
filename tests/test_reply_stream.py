"""Streaming boundaries, native line output, and ordered native-to-Cast handoff."""

import os
import json
from http.server import ThreadingHTTPServer
import sys
import tempfile
import threading
import time
import unittest
import wave
from urllib.request import Request, urlopen
from pathlib import Path
from unittest.mock import Mock, patch

from app.reply_stream import ReplyStreams
from app.sentences import LineBuffer
from app.tasks import TaskStore, TaskCancelled


class LineTests(unittest.TestCase):
    def test_newlines_are_incremental_and_punctuation_is_fallback(self):
        lines = []
        buffer = LineBuffer(lines.append)
        for text in ("Hello.", "\n\nThe temperature is three", " degrees!\r", "\n", "Value 3.", "14 is fine. Why?!", " Last part"):
            buffer.feed(text)
        self.assertEqual(lines, ["Hello.", "The temperature is three degrees!", "Value 3.14 is fine.", "Why?!"])
        buffer.finish()
        self.assertEqual(lines, ["Hello.", "The temperature is three degrees!", "Value 3.14 is fine.", "Why?!", "Last part"])


class ReplyStreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = TaskStore()
        self.player = Mock()
        self.player.play.return_value = {"played": True}
        self.jobs = []
        self.addCleanup(self.cleanup_jobs)

    def cleanup_jobs(self):
        for manager in self.jobs:
            for job in list(manager.jobs.values()):
                self.store.cancel(job.task_id)
                job.stopped.set()
            self.wait(lambda: not manager.jobs)

    def wait(self, predicate):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.01)
        self.fail("Streaming worker did not finish")

    def manager(self, respond, synthesize=None, guard=.01, **options):
        def clips(next_line, lang, task_id):
            while True:
                line = next_line()
                if line is None:
                    return
                path = self.root / f"{len(list(self.root.iterdir()))}.wav"
                path.write_bytes(b"RIFF")
                yield line, path
        manager = ReplyStreams(self.store, respond=respond, synthesize=synthesize or clips,
                               transcode=lambda path, task_id: path.with_suffix('.ogg'),
                               duration=lambda path, task_id: .05,
                               urls=lambda path: {"audio_url": str(path), "audio_path": str(path)},
                               player=self.player, guard=guard, **options)
        self.jobs.append(manager)
        return manager

    def test_without_cast_every_sentence_goes_into_one_native_clip(self):
        import wave
        def respond(text, *, on_sentence, check, task_id):
            on_sentence("First.")
            on_sentence("Second.")
            return "First. Second."
        def clips(next_line, lang, task_id):
            while (line := next_line()) is not None:
                path = self.root / f"{len(list(self.root.iterdir()))}.wav"
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
                    audio.writeframes(b"\x01\x00" * 2205)
                yield line, path
        done = []
        manager = self.manager(respond, clips, on_done=lambda *args: done.append(args))
        task = self.store.create()["id"]
        first = manager.start(task, "hello", "en", speaker="kitchen", cast=False)
        self.assertEqual(first["response"], "First. Second.")
        with wave.open(first["audio_path"]) as audio:
            self.assertEqual(audio.getnframes(), 4410)  # both sentences
        manager.deliver(task, 100)
        self.wait(lambda: not manager.jobs)
        self.player.play.assert_not_called()
        self.assertEqual(done[0][:2], (task, "kitchen"))
        self.assertGreater(done[0][2], 0)  # music waits for the native clip to finish
        self.assertEqual(self.store.get(task)["status"], "done")

    def test_streams_use_the_asking_speakers_player_and_report_when_done(self):
        def respond(text, *, on_sentence, check, task_id):
            on_sentence("First.")
            on_sentence("Second.")
            return "First. Second."
        players, done = {}, []
        def player_for(speaker):
            players.setdefault(speaker, Mock(**{"play.return_value": {"played": True}}))
            return players[speaker]
        manager = self.manager(respond, on_done=lambda *args: done.append(args), player_for=player_for)
        task = self.store.create()["id"]
        manager.start(task, "hello", "en", speaker="kitchen")
        manager.deliver(task, 100)
        self.wait(lambda: not manager.jobs)
        self.assertEqual(players["kitchen"].play.call_count, 1)
        self.player.play.assert_not_called()
        self.assertEqual(done, [(task, "kitchen", 0.0)])

    def test_first_sentence_returns_early_then_casts_without_overlap(self):
        release_text, release_cast, casting = threading.Event(), threading.Event(), threading.Event()
        def respond(text, *, on_sentence, check, task_id):
            on_sentence("First.")
            while not release_text.wait(.01):
                check()
            on_sentence("Second!")
            on_sentence("Third?")
            return "First.\nSecond!\nThird?"
        starts = []
        def play(url, task_id, **kwargs):
            starts.append(time.monotonic())
            if len(starts) == 1:
                casting.set()
                while not release_cast.wait(.01):
                    self.store.check(task_id)
            return {"played": True}
        self.player.play.side_effect = play
        manager = self.manager(respond)
        task = self.store.create(source="nest")
        first = manager.start(task['id'], "hello", "en")
        self.assertEqual(first['response'], "First.")
        self.assertEqual(self.store.get(task['id'])['stages'][0]['status'], 'loading')
        self.player.play.assert_not_called()
        acknowledged = time.monotonic()
        manager.deliver(task['id'], 123)
        release_text.set()
        self.assertTrue(casting.wait(2))
        self.assertGreaterEqual(starts[0] - acknowledged, .05)
        self.assertEqual(self.player.play.call_count, 1)
        self.assertEqual(self.store.get(task['id'])['status'], 'loading')
        release_cast.set()
        self.wait(lambda: not manager.jobs)
        self.assertEqual(self.player.play.call_count, 2)
        for call in self.player.play.call_args_list:
            self.assertEqual(call.kwargs, {"wait": True, "duration": .05})
            self.assertNotEqual(call.args[0], first['audio_url'])
        task = self.store.get(task['id'])
        self.assertEqual(task['status'], 'done')
        stages = {s['name']: s for s in task['stages']}
        self.assertEqual(stages['process']['detail']['response'], "First.\nSecond!\nThird?")
        self.assertEqual(stages['output']['detail']['cast_sentences'], 2)

    def test_interruption_during_cast_drops_remaining_sentences(self):
        casting = threading.Event()
        def respond(text, *, on_sentence, check, task_id):
            for line in ("First.", "Second.", "Third."):
                on_sentence(line)
            return "First. Second. Third."
        def play(url, task_id, **kwargs):
            casting.set()
            while True:
                self.store.check(task_id)
                time.sleep(.01)
        self.player.play.side_effect = play
        manager = self.manager(respond)
        task = self.store.create()
        manager.start(task['id'], "hello", "en")
        manager.deliver(task['id'], 10)
        self.assertTrue(casting.wait(2))
        self.store.cancel(task['id'])
        self.wait(lambda: not manager.jobs)
        self.assertEqual(self.player.play.call_count, 1)
        self.assertEqual(self.store.get(task['id'])['status'], 'interrupted')

    def test_native_only_reply_finishes_without_waiting_for_cast_guard(self):
        def respond(text, *, on_sentence, check, task_id):
            on_sentence("One sentence.")
            return "One sentence."

        manager = self.manager(respond, guard=60)
        task_id = self.store.create()["id"]
        manager.start(task_id, "hello", "en")
        manager.deliver(task_id, 123, speech_to_native_ms=2500)
        self.wait(lambda: not manager.jobs)
        self.player.play.assert_not_called()
        output = next(s for s in self.store.get(task_id)["stages"] if s["name"] == "output")
        self.assertEqual(output["status"], "done")
        self.assertEqual(output["detail"]["speech_to_native_ms"], 2500)

    def test_native_delivery_failure_stops_cast(self):
        def respond(text, *, on_sentence, check, task_id):
            on_sentence("First.")
            on_sentence("Second.")
            return "First. Second."
        manager = self.manager(respond)
        task = self.store.create()
        manager.start(task['id'], "hello", "en")
        manager.deliver(task['id'], 0, "connection lost")
        self.wait(lambda: not manager.jobs)
        self.player.play.assert_not_called()
        self.assertEqual(self.store.get(task['id'])['error']['message'], 'connection lost')

    def test_synthesis_failure_is_reported_before_http_reply(self):
        def respond(text, *, on_sentence, check, task_id):
            on_sentence("First.")
            return "First."
        def clips(*args):
            raise RuntimeError("synthesis failed")
            yield
        manager = self.manager(respond, clips)
        task = self.store.create()
        with self.assertRaisesRegex(RuntimeError, "synthesis failed"):
            manager.start(task['id'], "hello", "en")
        self.wait(lambda: not manager.jobs)
        self.assertEqual(self.store.get(task['id'])['status'], 'error')

    def test_http_returns_first_clip_and_native_ack_starts_continuation(self):
        with patch.dict(os.environ, {"DATA_DIR": str(self.root)}):
            from app import server
        gate = threading.Event()
        def respond(text, *, on_sentence, check, task_id):
            on_sentence("First.")
            while not gate.wait(.01):
                check()
            on_sentence("Second.")
            return "First.\nSecond."
        manager = self.manager(respond)
        class QuietHandler(server.Handler):
            def log_message(self, *args):
                pass
        cast_assets = self.root / "cast"
        cast_assets.mkdir()
        for name in server.CAST_SDK_FILES:
            (cast_assets / name).touch()
        with patch.object(server, 'TASKS', self.store), \
             patch.object(server, 'STREAMS', manager), \
             patch.object(server, 'DATA_DIR', self.root), \
             patch.object(server, 'OUTPUT_MODE', 'native'), \
             patch.object(server, 'PLAYER_ENABLED', True), \
             patch.object(server.PLAYER, 'available', return_value=True):
            self.assertTrue(server._cast_ready())
            http = ThreadingHTTPServer(('127.0.0.1', 0), QuietHandler)
            worker = threading.Thread(target=http.serve_forever, daemon=True)
            worker.start()
            def post(path, data):
                request = Request(f'http://127.0.0.1:{http.server_port}{path}',
                                  data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
                with urlopen(request, timeout=2) as response:
                    return json.load(response)
            try:
                first = post('/answer', {'text': 'hello', 'lang': 'en', 'native_ack': True})
                self.assertTrue(first['streaming'])
                self.assertEqual(first['response'], 'First.')
                self.assertFalse(gate.is_set())
                self.player.play.assert_not_called()
                ack = post('/task/output', {'task_id': first['task_id'], 'bytes': 123})
                self.assertTrue(ack['streaming'])
                self.assertEqual(self.store.get(first['task_id'])['status'], 'loading')
                gate.set()
                self.wait(lambda: not manager.jobs)
                self.assertEqual(self.player.play.call_count, 1)
                self.assertEqual(self.store.get(first['task_id'])['status'], 'done')
            finally:
                gate.set()
                http.shutdown()
                http.server_close()
                worker.join()


if __name__ == '__main__':
    unittest.main()
