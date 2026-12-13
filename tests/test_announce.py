import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import server, skills


class AnnounceTests(unittest.TestCase):
    def setUp(self):
        self.speaker = Mock()
        self.speaker.play.return_value = {"played": True, "state": "PLAYING"}
        patches = [patch.object(server, "PLAYER_ENABLED", True),
                   patch.object(server, "synthesize", return_value=Path("/tmp/reply-1.wav")),
                   patch.object(server, "player_for", return_value=self.speaker)]
        self.player_for = patches[2]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_casts_synthesized_speech_to_the_chosen_speaker(self):
        result = server.announce("Your timer is done.", "en", "192.0.2.11")
        server.player_for.assert_called_once_with("192.0.2.11")
        url = self.speaker.play.call_args.args[0]
        self.assertTrue(url.endswith("/reply-1.wav"))
        self.assertEqual(result["speaker"], "192.0.2.11")
        self.assertTrue(result["player"]["played"])

    def test_works_regardless_of_output_mode(self):
        with patch.object(server, "OUTPUT_MODE", "native"):
            self.assertTrue(server.announce("Hello.")["player"]["played"])

    def test_refuses_when_cast_is_disabled_or_text_is_empty(self):
        with patch.object(server, "PLAYER_ENABLED", False):
            with self.assertRaisesRegex(RuntimeError, "PLAYER_ENABLED"):
                server.announce("Hello.")
        with self.assertRaises(ValueError):
            server.announce("   ")
        self.speaker.play.assert_not_called()

    def test_playback_failure_is_reported(self):
        self.speaker.play.side_effect = RuntimeError("Cast device not found")
        with self.assertRaisesRegex(RuntimeError, "not found"):
            server.announce("Hello.")


class SkillAnnouncerTests(unittest.TestCase):
    def tearDown(self):
        skills.set_announcer(None)

    def test_skills_reach_the_announcer_without_importing_the_server(self):
        calls = []
        skills.set_announcer(lambda text, lang, speaker: calls.append((text, lang, speaker)) or "ok")
        self.assertEqual(skills.announce("Done.", speaker="192.0.2.10"), "ok")
        self.assertEqual(calls, [("Done.", "en", "192.0.2.10")])

    def test_missing_announcer_is_an_error(self):
        skills.set_announcer(None)
        with self.assertRaisesRegex(RuntimeError, "announcer"):
            skills.announce("Done.")


if __name__ == "__main__":
    unittest.main()
