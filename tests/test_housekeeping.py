"""The /data sweeper: old reply audio, per-turn captures, history and big logs."""

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from app import housekeeping
from app.task_history import TaskHistory


class SweepTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.tts = self.data / "tts"
        for folder in ("tts", "streams", "logs"):
            (self.data / folder).mkdir()
        self.now = time.time()
        env = patch.dict(os.environ, {"TTS_KEEP_HOURS": "", "CAPTURE_KEEP_DAYS": "",
                                      "HISTORY_KEEP_DAYS": "", "LOG_MAX_MB": ""})
        env.start()
        self.addCleanup(env.stop)

    def file(self, path, age_hours, size=1):
        path.write_bytes(b"x" * size)
        stamp = self.now - age_hours * 3600
        os.utime(path, (stamp, stamp))
        return path

    def test_old_reply_audio_goes_and_other_audio_stays(self):
        old = self.file(self.tts / "reply-a.wav", 7)
        old_ogg = self.file(self.tts / "reply-a.ogg", 7)
        fresh = self.file(self.tts / "reply-b.wav", 1)
        music = self.file(self.tts / "music-c.mp3", 100)
        housekeeping.sweep(self.data, self.tts, now=self.now)
        self.assertFalse(old.exists() or old_ogg.exists())
        self.assertTrue(fresh.exists() and music.exists())

    def test_old_turn_captures_go_but_owned_device_captures_stay(self):
        turn = self.file(self.data / "streams" / "turn-req.bin", 24 * 8)
        owned = self.file(self.data / "streams" / "owned-req.bin", 24 * 90)
        reply = self.file(self.data / "streams" / "owned-resp.bin", 24 * 90)
        recent = self.file(self.data / "streams" / "recent-req.bin", 24)
        housekeeping.sweep(self.data, self.tts, now=self.now)
        self.assertFalse(turn.exists())
        self.assertTrue(owned.exists() and reply.exists() and recent.exists())

    def test_history_is_pruned_and_big_logs_rotate(self):
        history = TaskHistory(self.data / "history.sqlite3")
        for name, age_days in (("old", 40), ("new", 1)):
            history.save({"id": name, "created": self.now - age_days * 86400, "status": "error",
                          "meta": {}, "stages": []})
        log = self.file(self.data / "logs" / "proxy-events.jsonl", 0, size=2048)
        with patch.dict(os.environ, {"LOG_MAX_MB": "0.001"}):
            done = housekeeping.sweep(self.data, self.tts, history, now=self.now)
        self.assertEqual(done["history"], 1)
        self.assertEqual([task["id"] for task in history.page()["tasks"]], ["new"])
        self.assertFalse(log.exists())
        self.assertTrue((self.data / "logs" / "proxy-events.jsonl.1").exists())

    def test_zero_turns_a_rule_off(self):
        old = self.file(self.tts / "reply-a.wav", 1000)
        with patch.dict(os.environ, {"TTS_KEEP_HOURS": "0"}):
            housekeeping.sweep(self.data, self.tts, now=self.now)
        self.assertTrue(old.exists())


if __name__ == "__main__":
    unittest.main()
