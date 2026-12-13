"""Skill replies are spoken in the model's voice at a lower pitch."""

import array
import math
import os
import shutil
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import server

RATE = 24000


def tone(path, hertz=440.0, seconds=1.0):
    samples = array.array("h", (int(12000 * math.sin(2 * math.pi * hertz * n / RATE))
                                for n in range(int(RATE * seconds))))
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(samples.tobytes())


def measure(path):
    with wave.open(str(path), "rb") as source:
        frames = source.getnframes()
        samples = array.array("h", source.readframes(frames))
    seconds = frames / RATE
    rising = sum(1 for a, b in zip(samples, samples[1:]) if a < 0 <= b)
    return seconds, rising / seconds


class PitchTests(unittest.TestCase):
    def test_filter_keeps_the_speed(self):
        self.assertEqual(server.pitch_filter(-3, 24000),
                         "asetrate=20182,aresample=24000,atempo=1.189207")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_shift_lowers_pitch_without_changing_length(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reply.wav"
            tone(path)
            server.shift_pitch(path, -3)
            seconds, hertz = measure(path)
            self.assertAlmostEqual(seconds, 1.0, delta=0.02)
            self.assertAlmostEqual(hertz, 440 * 2 ** (-3 / 12), delta=5)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["reply.wav"])

    def test_failure_keeps_the_original_speech(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reply.wav"
            tone(path, seconds=0.1)
            before = path.read_bytes()
            with patch.object(server, "_run", side_effect=OSError("no ffmpeg")):
                server.shift_pitch(path, -3)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
