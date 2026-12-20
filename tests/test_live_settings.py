"""The live settings file: parsing, overriding .env, reloading on change, and
modules picking the new values up without a restart."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import config, endpoint, conversation, processor, skills, weather
from app.library import Library


class ParseTests(unittest.TestCase):
    def test_env_file_syntax(self):
        text = ("# a comment\n\nexport A=1\nB=\"two words\"\nC='q # not a comment'\n"
                "D=v # a comment\nE=a=b\nF=    # only a comment\nnot a setting\nA=3\n")
        self.assertEqual(config.parse_settings(text),
                         {"A": "3", "B": "two words", "C": "q # not a comment", "D": "v",
                          "E": "a=b", "F": ""})


class ReloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "settings.env"
        self.tick = 1_000_000_000
        # Afterwards: no file, so every name reads the environment again and
        # the modules rebuild their constants from it.
        self.addCleanup(config.reload, Path(temp.name) / "gone.env")

    def write(self, text):
        self.path.write_text(text)
        self.tick += 1_000_000_000  # a new mtime even within the clock's resolution
        os.utime(self.path, ns=(self.tick, self.tick))
        return config.reload(self.path)

    def test_file_overrides_environment_for_live_names_only(self):
        with patch.dict(os.environ, {"S3_ENDPOINT_SILENCE": "1.8", "LISTEN_PORT": "8099"}):
            changed = self.write("S3_ENDPOINT_SILENCE=1.2\nLISTEN_PORT=1\n")
            self.assertEqual(changed, {"S3_ENDPOINT_SILENCE"})
            self.assertEqual(config.env_float("S3_ENDPOINT_SILENCE", 0), 1.2)
            self.assertEqual(config.env_int("LISTEN_PORT", 0), 8099)  # not live: waits for up -d
            self.assertEqual(config.overridden(), ["S3_ENDPOINT_SILENCE"])
            self.assertEqual(config.pending(), ["LISTEN_PORT"])

    def test_a_name_already_in_the_environment_is_not_pending(self):
        with patch.dict(os.environ, {"PLAYER_ENABLED": "1"}):
            self.write("PLAYER_ENABLED=1\nCAST_HOSTS=192.0.2.10\n")
            self.assertEqual(config.pending(), ["CAST_HOSTS"])

    def test_secrets_are_not_live(self):
        for name in ("LLM_API_KEY", "BRAVE_API_KEY", "PANDORA_USER", "PANDORA_PASSWORD"):
            self.assertNotIn(name, config.LIVE)

    def test_unchanged_file_is_not_reparsed(self):
        self.write("SKILL_PITCH=1\n")
        self.assertEqual(config.reload(self.path), set())

    def test_removing_a_line_or_the_file_falls_back_to_environment(self):
        with patch.dict(os.environ, {"SKILL_PITCH": "3"}):
            self.write("SKILL_PITCH=-2\nHISTORY_KEEP=4\n")
            self.assertEqual(self.write("HISTORY_KEEP=4\n"), {"SKILL_PITCH"})
            self.assertEqual(config.env_float("SKILL_PITCH", 0), 3.0)
            self.path.unlink()
            self.assertEqual(config.reload(self.path), {"HISTORY_KEEP"})
            self.assertEqual(config.overridden(), [])

    def test_modules_follow_a_change_without_restarting(self):
        self.write("S3_ENDPOINT_SILENCE=1.1\nHISTORY_LIMIT=12\nSKILL_PITCH=-4\n"
                   "WEATHER_UNITS=Celsius\n")
        self.assertEqual(endpoint.SILENCE, 1.1)
        self.assertEqual(conversation.HISTORY_LIMIT, 12)
        self.assertEqual(skills.PITCH, -4.0)
        self.assertFalse(weather.fahrenheit())
        self.write("S3_ENDPOINT_SILENCE=1.5\n")
        self.assertEqual(endpoint.SILENCE, 1.5)
        self.assertEqual(skills.PITCH, config.env_float("SKILL_PITCH", 3.0))

    def test_a_failing_listener_does_not_stop_the_others(self):
        seen = []

        def broken():
            raise RuntimeError("boom")

        config.on_change(broken)
        config.on_change(lambda: seen.append(True))
        self.addCleanup(config._listeners.remove, broken)
        self.addCleanup(lambda: config._listeners.pop())
        self.write("COMMAND_LOG_SIZE=5\n")
        self.assertEqual(seen, [True])
        self.assertEqual(skills._COMMANDS.maxlen, 5)


class SystemPromptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "system-prompt.md"
        self.tick = 1_000_000_000
        saved = dict(processor._prompt)
        self.addCleanup(lambda: (processor._prompt.clear(), processor._prompt.update(saved)))
        env = patch.dict(os.environ, {"SYSTEM_PROMPT_FILE": str(self.path)})
        env.start()
        self.addCleanup(env.stop)

    def write(self, text):
        self.path.write_text(text)
        self.tick += 1_000_000_000
        os.utime(self.path, ns=(self.tick, self.tick))

    def test_the_prompt_ships_in_config(self):
        text = processor.BUNDLED_PROMPT_FILE.read_text()
        self.assertIn("Never claim to have set a timer", text)

    def test_missing_file_uses_the_bundled_prompt(self):
        self.assertEqual(processor.prompt_file(), processor.BUNDLED_PROMPT_FILE)
        self.assertEqual(processor.system_prompt(),
                         processor.BUNDLED_PROMPT_FILE.read_text().strip() + "\n")

    def test_an_edit_applies_to_the_next_question(self):
        self.write("You are Ada.\n\n")
        self.assertEqual(processor.system_prompt(), "You are Ada.\n")
        self.write("You are Grace.")
        self.assertEqual(processor.system_prompt(), "You are Grace.\n")

    def test_an_emptied_file_keeps_the_last_good_prompt(self):
        self.write("You are Ada.")
        processor.system_prompt()
        self.write("   \n")
        self.assertEqual(processor.system_prompt(), "You are Ada.\n")

    def test_the_prompt_reaches_the_model_request(self):
        self.write("You are Ada.")
        snapshot = processor.context_snapshot()
        self.assertTrue(snapshot["sent"][0]["content"].startswith("You are Ada.\n"))


class LibraryServerTests(unittest.TestCase):
    def test_a_new_dlna_url_drops_the_old_songs(self):
        library = Library(server=None)
        library.start = lambda: None  # no background indexing here
        library.use("http://192.0.2.10:8200/rootDesc.xml")
        self.assertTrue(library.configured())
        library.songs, library.refreshed_at = ["old"], 1.0
        library.use("http://192.0.2.10:8200/rootDesc.xml")  # same server: kept
        self.assertEqual(library.songs, ["old"])
        library.use("http://192.0.2.11:8200/rootDesc.xml")
        self.assertEqual((library.songs, library.refreshed_at), ([], 0.0))
        library.use("")
        self.assertFalse(library.configured())


if __name__ == "__main__":
    unittest.main()
