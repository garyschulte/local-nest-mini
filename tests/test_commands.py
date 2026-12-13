import os
import tempfile
import unittest
from unittest.mock import patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import commands, processor, skills, timers  # noqa: F401  (register skills)

NOW = 1_800_000_000.0


class CommandLogTests(unittest.TestCase):
    def setUp(self):
        for target, name, value in ((skills, "_COMMANDS", skills.deque(maxlen=100)),
                                    (commands.time, "time", lambda: NOW)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for ago, name, heard, reply in (
                (3600 * 30, "volume_set", "volume 2", "Volume twenty percent."),  # past the 24 h limit
                (1800, "volume_set", "volume half", "Volume fifty percent."),
                (400, "timer", "set a timer for 10 minutes called pasta", "pasta, ten minutes, starting now."),
                (120, "timer_stop", "stop", "Okay."),
                (10, "forget", "forget this conversation", "Okay, I have forgotten our conversation.")):
            skills.log_command(name, heard, reply, at=NOW - ago)

    def say(self, text):
        handled = skills.handle(text)
        return handled[1] if handled else None

    def test_last_command(self):
        self.assertEqual(self.say("What was my last command?"),
                         "Your last command: Just now, cleared the conversation.")

    def test_last_n_commands(self):
        self.assertEqual(self.say("What were my last three commands?"),
                         "Your last three commands, newest first: Just now, cleared the conversation. "
                         "Two minutes ago, you said stop. "
                         "Seven minutes ago, pasta, ten minutes, starting now.")
        self.assertIn("last two commands", self.say("what were my last couple of commands"))
        self.assertIn("last four commands", self.say("command history"))  # the 24 h limit

    def test_commands_in_a_time_window(self):
        self.assertEqual(self.say("What commands did I run in the last five minutes?"),
                         "Two commands in the last five minutes, newest first: "
                         "Just now, cleared the conversation. Two minutes ago, you said stop.")
        self.assertIn("Four commands in the last hour",
                      self.say("Show me the commands from the last hour."))
        self.assertEqual(self.say("what commands did I run in the last 5 seconds"),
                         "No commands in the last five seconds.")

    def test_old_entries_expire(self):
        self.assertEqual(len(skills.recent_commands(now=NOW)), 4)

    def test_not_a_time_span_goes_to_the_model(self):
        self.assertIsNone(self.say("what commands did I run in the last banana"))

    def test_asking_is_not_itself_logged(self):
        self.say("what was my last command")
        self.assertEqual(len(skills.recent_commands(now=NOW)), 4)

    def test_empty_log(self):
        skills._COMMANDS.clear()
        self.assertEqual(self.say("what were my last commands"),
                         "I haven't run any commands since I started.")


if __name__ == "__main__":
    unittest.main()
