import os
import tempfile
import unittest
from unittest.mock import patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import clock, commands, help_topics, processor, skills, timers, volume  # noqa: F401


def say(text):
    handled = skills.handle(text)
    return handled[1] if handled else None


class HelpTests(unittest.TestCase):
    def test_overview(self):
        for text in ("Help.", "Hey Google, help", "What can you do?", "What commands are there?",
                     "help commands", "How do I use this speaker?"):
            with self.subTest(text=text):
                reply = say(text)
                self.assertTrue(reply.startswith("Say Hey Google, then a question or a command."))
                self.assertIn("timers and reminders, volume, the time and date, your command history,"
                              " the conversation memory, and asking questions", reply)

    def test_topics(self):
        cases = {"help with timers": "set a timer for ten minutes",
                 "help with reminders": "remind me in twenty minutes",
                 "Help me with the volume.": "volume forty percent",
                 "help volume": "volume forty percent",
                 "How do I use timers?": "set a timer for ten minutes",
                 "help with the time": "what time is it",
                 "help with the date": "what's the date",
                 "help with command history": "what was my last command",
                 "help with my commands": "what was my last command",
                 "help with memory": "Say help with forget before you use it.",
                 "help with compact": "compact the conversation",
                 "Tell me about the volume commands.": "mute or unmute",
                 "help with the assistant": "runs on this computer"}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertIn(expected, say(text))

    def test_forgetting_is_presented_as_the_last_resort(self):
        memory = say("help with memory")
        self.assertLess(memory.index("compact the conversation"), memory.index("Forgetting is different"))
        self.assertIn("can't be undone", memory)
        for text in ("help with forget", "help with reset", "help me with starting over",
                     "help with clearing", "help with forgetting everything"):
            with self.subTest(text=text):
                reply = say(text)
                self.assertIn("erase my memory completely", reply)
                self.assertIn("It can't be undone.", reply)
                self.assertIn("say compact the conversation instead", reply)
        # Not one of the topics listed in the overview, so "forget" is not advertised.
        self.assertNotIn("forget", say("help"))

    def test_other_requests_for_help_go_to_the_model(self):
        for text in ("Help me write a poem.", "help with my homework", "help me plan dinner"):
            with self.subTest(text=text):
                self.assertIsNone(say(text))

    def test_voice_wording_follows_the_settings(self):
        with patch.object(skills, "PITCH", -3.0):
            self.assertIn("Built-in commands answer in this lower voice.", say("help"))
        with patch.object(skills, "PITCH", 3.0):
            self.assertIn("Built-in commands answer in this higher voice.", say("help"))
        with patch.object(skills, "PITCH", 0.0), patch.object(skills, "VOICE", "alba"):
            self.assertNotIn("voice", say("help"))
            self.assertNotIn("voice", say("help with the assistant"))
        with patch.object(skills, "PITCH", 0.0), patch.object(skills, "VOICE", "marius"):
            self.assertIn("this different voice", say("help"))

    def test_every_example_in_the_help_works(self):
        """The phrases help tells you to say must really be commands."""
        examples = ("set a timer for ten minutes", "set a ten minute timer called pasta",
                    "remind me in twenty minutes to check the oven", "how much time is left",
                    "what timers do I have", "cancel all timers", "volume half",
                    "volume forty percent", "volume four", "volume up", "turn it down", "a lot louder",
                    "what's the volume", "what time is it", "what's the date", "what day is it",
                    "what year is it", "what month is it", "what was my last command",
                    "what were my last three commands",
                    "what commands did I run in the last five minutes",
                    "how big is the context", "what do you remember",
                    "summarize the conversation", "compact the conversation", "forget this conversation",
                    "start over", "reset the context", "new conversation")
        for text in examples:
            with self.subTest(text=text):
                # timer_duration_answer matches anything but only acts after "for how long?".
                name = next((name for name, pattern, _h, _r in skills._SKILLS
                             if name != "timer_duration_answer"
                             and pattern.fullmatch(skills.normalize(text))), None)
                self.assertIsNotNone(name, text)

    def test_not_logged_or_recorded(self):
        before = len(skills.recent_commands())
        self.assertFalse(skills.handle("help")[2])
        self.assertEqual(len(skills.recent_commands()), before)


if __name__ == "__main__":
    unittest.main()
