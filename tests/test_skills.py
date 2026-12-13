import os
import tempfile
import unittest
from unittest.mock import patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import processor, skills


class NormalisationTest(unittest.TestCase):
    def test_strips_punctuation_case_and_politeness(self):
        self.assertEqual(skills.normalize("  Forget THIS conversation!  "),
                         "forget this conversation")
        self.assertEqual(skills.normalize("what's the weather?"), "what's the weather")

    def test_symbols_whisper_writes_in_numbers(self):
        cases = {"Set a timer for 1.5 hours.": "set a timer for 1.5 hours",
                 "Volume 7.5.": "volume 7.5",
                 "Set a timer for 1,000 seconds.": "set a timer for 1000 seconds",
                 "Set a timer for ½ hour.": "set a timer for half hour",
                 "Set a timer for 1½ hours.": "set a timer for 1 and a half hours",
                 "Volume ¾": "volume three quarters",
                 "Set volume to 5%.": "set volume to 5 percent",
                 "Okay, Google. Stop.": "okay google stop",
                 "Call it bread #2; and $3 (maybe).": "call it bread 2 and 3 maybe"}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(skills.normalize(text), expected)


class DispatchTest(unittest.TestCase):
    def setUp(self):
        saved = list(skills._SKILLS)
        skills.clear()
        self.addCleanup(lambda: (skills.clear(), skills._SKILLS.extend(saved)))

    def test_matches_whole_utterances_only(self):
        skills.register("stop", r"stop", lambda match, text: "Stopped.")
        self.assertEqual(skills.handle("stop")[1], "Stopped.")
        # A substring must not trigger it.
        self.assertIsNone(skills.handle("do not stop the music"))

    def test_politeness_and_wake_remnants_do_not_defeat_matching(self):
        skills.register("stop", r"stop", lambda match, text: "Stopped.")
        for phrase in ("Stop.", "ok stop", "please stop", "could you stop please"):
            with self.subTest(phrase=phrase):
                self.assertEqual(skills.handle(phrase)[1], "Stopped.")

    def test_handler_receives_the_match_and_original_text(self):
        seen = {}

        def handler(match, text):
            seen.update(group=match.group(1), text=text)
            return f"Timer for {match.group(1)}."

        skills.register("timer", r"set a timer for (\d+) minutes", handler)
        self.assertEqual(skills.handle("Set a timer for 5 minutes.")[1], "Timer for 5.")
        self.assertEqual(seen, {"group": "5", "text": "Set a timer for 5 minutes."})

    def test_declining_or_failing_falls_through(self):
        skills.register("declines", r"anything", lambda match, text: None)
        self.assertIsNone(skills.handle("anything"))
        skills.clear()
        skills.register("raises", r"anything", lambda match, text: 1 / 0)
        self.assertIsNone(skills.handle("anything"))

    def test_first_registration_wins(self):
        skills.register("first", r"hello", lambda match, text: "one")
        skills.register("second", r"hello", lambda match, text: "two")
        self.assertEqual(skills.handle("hello")[:2], ("first", "one"))

    def test_unknown_module_is_reported_not_raised(self):
        skills.load_modules("app.does_not_exist")
        self.assertEqual(skills.names(), [])


class ForgetSkillTest(unittest.TestCase):
    def setUp(self):
        history = patch.object(processor, "_history", processor.deque())
        history.start()
        self.addCleanup(history.stop)
        summary = patch.object(processor, "_summary", "old notes")
        summary.start()
        self.addCleanup(summary.stop)

    def test_forget_clears_history_without_calling_the_model(self):
        processor._history.extend([{"role": "user", "content": "hi"},
                                   {"role": "assistant", "content": "hello"}])
        with patch.object(processor, "_request_response",
                          side_effect=AssertionError("model was called")):
            for phrase in ("forget this conversation", "start over",
                           "clear your memory", "new conversation"):
                processor._history.append({"role": "user", "content": "x"})
                reply = processor.respond(phrase)
                self.assertIn("forgotten", reply.lower())
                self.assertEqual(list(processor._history), [])
                self.assertEqual(processor._summary, "")

    def test_ordinary_questions_still_reach_the_model(self):
        with patch.object(processor, "_request_response", return_value="Paris.") as model:
            self.assertEqual(processor.respond("What is the capital of France?"), "Paris.")
        model.assert_called_once()


if __name__ == "__main__":
    unittest.main()
