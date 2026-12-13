import os
import tempfile
import unittest
from unittest.mock import Mock, patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import player, processor, skills, volume


class LevelTests(unittest.TestCase):
    def test_spoken_levels(self):
        cases = {"half": .5, "max": 1.0, "maximum": 1.0, "40 percent": .4, "forty percent": .4,
                 "4": .4, "four": .4, "40": .4, "100": 1.0, "10": 1.0, "0": 0.0,
                 "75 percent": .75, "a quarter": .25, "three quarters": .75, "5 percent": .05}
        for text, level in cases.items():
            with self.subTest(text=text):
                self.assertAlmostEqual(volume.parse_level(text), level)

    def test_non_levels(self):
        for text in ("up", "down", "loud", "150", "", "the kitchen"):
            with self.subTest(text=text):
                self.assertIsNone(volume.parse_level(text))


class VolumeSkillTests(unittest.TestCase):
    def setUp(self):
        self.speaker = Mock()
        self.speaker.set_volume.side_effect = lambda level: min(1.0, max(0.0, level))
        self.speaker.volume.return_value = (0.5, False)
        for target, name, value in ((player, "ENABLED", True),
                                    (player, "player_for", Mock(return_value=self.speaker))):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text, speaker=None):
        handled = skills.handle(text, speaker)
        return handled[1] if handled else None

    def test_set_levels(self):
        self.assertEqual(self.say("volume half"), "Volume fifty percent.")
        self.assertEqual(self.say("Volume 40%."), "Volume forty percent.")
        self.assertEqual(self.say("set the volume to 4"), "Volume forty percent.")
        self.assertEqual(self.say("volume max"), "Volume one hundred percent.")

    def test_percent_sign_is_a_percentage(self):
        # Whisper writes "5%"; dropping the sign would read 5 on the 1-10 scale.
        self.assertEqual(self.say("Set volume to 5%."), "Volume five percent.")
        self.assertEqual(self.say("Okay Google, set volume to 65%."), "Volume sixty five percent.")

    def test_looser_and_clipped_wordings(self):
        self.assertEqual(self.say("I want the volume at forty percent"), "Volume forty percent.")
        self.assertEqual(self.say("Change the volume level to 30 percent."), "Volume thirty percent.")
        # The start of the command lost between the wake word and the question.
        self.assertEqual(self.say("to 65 percent"), "Volume sixty five percent.")
        self.assertEqual(self.say("65%."), "Volume sixty five percent.")
        self.assertEqual(self.say("Volume 7.5."), "Volume seventy five percent.")
        self.assertEqual(self.say("Volume ¾"), "Volume seventy five percent.")
        self.assertIsNone(self.say("why is the volume so loud"))
        self.assertEqual(self.say("turn the volume up"), "Volume sixty percent.")

    def test_acts_on_the_speaker_that_heard_it(self):
        self.say("volume half", speaker="192.0.2.11")
        player.player_for.assert_called_with("192.0.2.11")
        self.say("volume half")  # unknown: the default speaker
        player.player_for.assert_called_with(None)

    def test_steps(self):
        self.assertEqual(self.say("volume up"), "Volume sixty percent.")
        self.assertEqual(self.say("turn it down"), "Volume forty percent.")
        self.assertEqual(self.say("a lot louder"), "Volume seventy percent.")
        self.assertEqual(self.say("quieter"), "Volume forty percent.")
        self.speaker.volume.return_value = (0.95, False)
        self.assertEqual(self.say("volume up"), "Volume one hundred percent.")

    def test_mute_and_query(self):
        self.assertEqual(self.say("mute"), "Muted.")
        self.speaker.set_muted.assert_called_with(True)
        self.assertEqual(self.say("unmute the speaker"), "Unmuted.")
        self.assertEqual(self.say("what's the volume"), "The volume is fifty percent.")
        self.speaker.volume.return_value = (0.3, True)
        self.assertEqual(self.say("how loud is it"), "Muted, at thirty percent.")

    def test_unreachable_speaker_is_reported_not_invented(self):
        self.speaker.set_volume.side_effect = RuntimeError("Cast device not found")
        self.assertEqual(self.say("volume half"), "I couldn't reach the speaker to change its volume.")

    def test_disabled_cast_is_reported(self):
        with patch.object(player, "ENABLED", False):
            self.assertIn("turned off", self.say("volume half"))
        self.speaker.set_volume.assert_not_called()

    def test_other_phrases_are_not_volume(self):
        for text in ("turn it off", "volume of a sphere", "what is the capital of france"):
            with self.subTest(text=text):
                handled = skills.handle(text)
                self.assertFalse(handled and handled[0].startswith("volume"), handled)


class SpeakerContextTests(unittest.TestCase):
    def test_skills_see_the_speaker_only_during_the_command(self):
        seen = []
        skills.register("probe_speaker", r"probe", lambda m, t: seen.append(skills.current_speaker()) or "ok")
        self.addCleanup(lambda: skills._SKILLS.pop())
        skills.handle("probe", "192.0.2.10")
        self.assertEqual(seen, ["192.0.2.10"])
        self.assertIsNone(skills.current_speaker())

    def test_respond_passes_the_turns_speaker_to_skills(self):
        seen = []
        skills._SKILLS.insert(0, ("probe_speaker", __import__("re").compile("probe"),
                                  lambda m, t: seen.append(skills.current_speaker()) or "ok", False))
        self.addCleanup(lambda: skills._SKILLS.pop(0))
        processor.remember_speaker("task-1", "192.0.2.11")
        processor.respond("probe", task_id="task-1")
        processor.respond("probe", task_id="task-2")
        self.assertEqual(seen, ["192.0.2.11", None])


    def test_skill_replies_are_marked_for_the_skill_voice(self):
        skills._SKILLS.insert(0, ("probe_voice", __import__("re").compile("probe"),
                                  lambda m, t: "ok", False))
        self.addCleanup(lambda: skills._SKILLS.pop(0))
        processor.respond("probe", task_id="voice-task")
        with patch.object(skills, "VOICE", "marius"):
            self.assertEqual(skills.voice_for("voice-task"), "marius")
            self.assertIsNone(skills.voice_for("some-llm-task"))
            self.assertIsNone(skills.voice_for(None))
        with patch.object(skills, "VOICE", "alba"):
            self.assertIsNone(skills.voice_for("voice-task"))
        with patch.object(skills, "PITCH", -3.0):
            self.assertEqual(skills.pitch_for("voice-task"), -3.0)
            self.assertEqual(skills.pitch_for("some-llm-task"), 0.0)
            self.assertEqual(skills.pitch_for(None), 0.0)


if __name__ == "__main__":
    unittest.main()
