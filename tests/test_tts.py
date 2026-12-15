"""Speech synthesis: Piper through the resident worker, English only, sound tags removed."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

with tempfile.TemporaryDirectory() as data_dir:
    with patch.dict(os.environ, {"DATA_DIR": data_dir}):
        from app import server

from app.tasks import TaskCancelled, TaskStore


class TTSTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = TaskStore()
        for name, value in {"TTS_DIR": self.root, "TASKS": self.store}.items():
            p = patch.object(server, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_piper_reports_the_engine_the_worker_used(self):
        def generate(text, output, **kwargs):
            kwargs["check"]()
            output.write_bytes(b"RIFF")
            return {"engine": "Piper / en_US-lessac-medium", "generation_seconds": .1}
        with patch.object(server.FAST_TTS, "synthesize", side_effect=generate) as synthesize:
            for lang in ("en", "auto", "en-US", None):
                task = self.store.create()
                output = server.synthesize("Hello [laughter].", lang, task["id"])
                self.assertEqual(synthesize.call_args.args[0], "Hello.")  # tags removed
                self.assertEqual(output.stat().st_mode & 0o777, 0o644)
                detail = self.store.get(task["id"])["stages"][0]["detail"]
                self.assertEqual(detail["engine"], "Piper / en_US-lessac-medium")

    def test_languages_other_than_english_are_refused(self):
        with patch.object(server.FAST_TTS, "synthesize") as synthesize:
            for lang in ("ru", "fr", "de-DE"):
                with self.subTest(lang=lang), self.assertRaisesRegex(ValueError, "Only English"):
                    server.synthesize("Hello.", lang)
        synthesize.assert_not_called()

    def test_text_that_is_only_tags_is_refused(self):
        with patch.object(server.FAST_TTS, "synthesize") as synthesize:
            with self.assertRaises(ValueError):
                server.synthesize("[laughter] [sigh]")
        synthesize.assert_not_called()

    def test_sentence_stream_speaks_each_line_and_skips_tag_only_lines(self):
        lines = iter(["Hello.", "[sigh]", "Goodbye.", None])
        with patch.object(server, "synthesize", return_value=self.root / "speech.wav") as synthesize:
            result = list(server.synthesize_lines(lambda stop=None: next(lines), "en", None))
        self.assertEqual([line for line, path in result], ["Hello.", "Goodbye."])
        self.assertEqual([c.args[:2] for c in synthesize.call_args_list],
                         [("Hello.", "en"), ("Goodbye.", "en")])

    def test_stt_ready_wav_skips_ffmpeg_and_other_audio_is_converted(self):
        import wave
        ready, other = self.root / "ready.wav", self.root / "other.wav"
        for path, rate in ((ready, 16000), (other, 22050)):
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x00\x00" * 160)
        with patch.object(server, "_run", return_value=subprocess.CompletedProcess([], 0, b"", b"")) as run:
            server._prepare_audio(ready, self.root / "a.wav")
            run.assert_not_called()
            self.assertEqual((self.root / "a.wav").read_bytes(), ready.read_bytes())
            server._prepare_audio(other, self.root / "b.wav")
            self.assertEqual(run.call_count, 1)

    def test_opus_pass_carries_the_pitch_shift(self):
        import wave
        source = self.root / "reply.wav"
        with wave.open(str(source), "wb") as audio:
            audio.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
            audio.writeframes(b"\x00\x00" * 100)
        def run(command, **kwargs):
            Path(command[-1]).write_bytes(b"OggS")
            return subprocess.CompletedProcess(command, 0, b"", b"")
        with patch.object(server, "_run", side_effect=run) as ffmpeg:
            server.transcode_ogg(source)
            self.assertNotIn("-af", ffmpeg.call_args.args[0])
            server.transcode_ogg(source, semitones=3)
            command = ffmpeg.call_args.args[0]
            self.assertEqual(command[command.index("-af") + 1], server.pitch_filter(3, 22050))

    def test_streamed_sentences_leave_the_pitch_to_later(self):
        with patch.object(server, "synthesize", return_value=self.root / "s.wav") as synthesize:
            list(server.synthesize_lines(iter(["Hi.", None]).__next__, "en", "task"))
        self.assertFalse(synthesize.call_args.kwargs["pitch"])

    def test_sound_tags_are_removed_without_touching_speech(self):
        cases = {
            "[surprise-wa] Hello!! [question-oh] Hmm... [sigh] Well [laughter]": "Hello!! Hmm... Well",
            "Hooray [laughter]! A wild guess": "Hooray! A wild guess",
            "Total [1] and (brackets)": "Total [1] and (brackets)",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(server._strip_sound_tags(text), expected)

    def test_cancellation_terminates_a_just_started_subprocess(self):
        task = self.store.create()
        # This models cancellation racing with Popen/register_process.
        original = subprocess.Popen
        def start(*args, **kwargs):
            proc = original(*args, **kwargs)
            self.store.cancel(task["id"])
            return proc
        with patch.object(server.subprocess, "Popen", side_effect=start), \
             patch.object(server, "_stop_process", wraps=server._stop_process) as stop:
            with self.assertRaises(TaskCancelled):
                server._run(["sleep", "30"], timeout=2, task_id=task["id"])
        stop.assert_called_once()
        self.assertIsNotNone(stop.call_args.args[0].poll())
        self.assertFalse(self.store._procs.get(task["id"]))


if __name__ == "__main__":
    unittest.main()
