import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import processor, skills


class NormalisationTest(unittest.TestCase):
    def test_strips_punctuation_case_and_politeness(self):
        self.assertEqual(skills.normalize("  Forget THIS conversation!  "),
                         "forget this conversation")
        self.assertEqual(skills.normalize("what's the weather?"), "what's the weather")

    def test_typographic_apostrophes_and_missing_ones(self):
        self.assertEqual(skills.normalize("What\u2019s the time?"), "what's the time")
        self.assertEqual(skills.normalize("Whats the time"), "what's the time")
        self.assertEqual(skills.normalize("whatsoever"), "whatsoever")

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
        idle = patch.object(processor, "HISTORY_IDLE_SECONDS", 0)  # no idle reset mid-test
        idle.start()
        self.addCleanup(idle.stop)
        log = patch.object(skills, "_COMMANDS", skills.deque(maxlen=10))  # a fresh command log
        log.start()
        self.addCleanup(log.stop)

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

    def test_compact_summarises_instead_of_forgetting(self):
        processor._history.extend([{"role": "user", "content": f"q{n}"} if n % 2 == 0
                                   else {"role": "assistant", "content": f"a{n}"} for n in range(12)])
        with patch.object(processor, "HISTORY_KEEP", 8), \
                patch.object(processor, "_summarize", return_value="new notes") as write, \
                patch.object(processor, "_request_response",
                             side_effect=AssertionError("model was called")):
            self.assertEqual(processor.respond("Compact the conversation."),
                             "Done. I condensed two exchanges into my summary and kept the last four"
                             " as they were.")
            write.assert_called_once_with(
                [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a1"},
                 {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a3"}],
                "old notes")
            self.assertEqual(processor._summary, "new notes")
            self.assertEqual(len(processor._history), 8)
            # With no more than HISTORY_KEEP left, everything is folded in.
            self.assertEqual(processor.respond("compact"),
                             "Done. I condensed four exchanges into my summary.")
            self.assertEqual(list(processor._history), [])
            self.assertEqual(processor.respond("compact"), "There's nothing to compact yet.")

    def test_a_failed_compaction_loses_nothing(self):
        processor._history.extend([{"role": "user", "content": "hi"},
                                   {"role": "assistant", "content": "hello"}])
        with patch.object(processor, "_summarize", side_effect=RuntimeError("down")):
            self.assertEqual(processor.respond("compact the context"),
                             "I couldn't compact the conversation just now. Nothing was lost.")
        self.assertEqual((len(processor._history), processor._summary), (2, "old notes"))

    def test_context_size_is_answered_locally(self):
        processor._history.extend([{"role": "user", "content": "x" * 400},
                                   {"role": "assistant", "content": "y" * 800}] * 3)
        with patch.object(processor, "_request_response",
                          side_effect=AssertionError("model was called")), \
                patch.object(processor, "_context_window", return_value=8192), \
                patch.object(processor, "_chars_per_token", 4.0):
            for phrase in ("How big is the context?", "What's the context length?",
                           "What\u2019s the context length?", "What is the context length?",
                           "How much context is left?", "context size",
                           "How many messages are in the context?"):
                with self.subTest(phrase=phrase):
                    reply = processor.respond(phrase)
                    self.assertIn("tokens: my instructions, a summary of earlier conversation"
                                  " and three exchanges.", reply)
                    self.assertIn("percent of the eight thousand token window", reply)
                    self.assertIn("compacts after twenty two more exchanges", reply)
            self.assertEqual(len(processor._history), 6)  # asking does not add to it

    def test_context_size_without_a_known_window(self):
        with patch.object(processor, "_context_window", return_value=None), \
                patch.object(processor, "_summary", ""):
            empty = processor.respond("how big is the context")
            self.assertTrue(empty.startswith("The context is empty apart from my instructions, roughly "))
            self.assertTrue(empty.endswith(" tokens."))
            processor._history.extend([{"role": "user", "content": "hi"},
                                       {"role": "assistant", "content": "hello"}])
            reply = processor.respond("how big is the context")
        self.assertIn("tokens: my instructions and one exchange.", reply)
        self.assertNotIn("window", reply)

    def test_commands_are_logged_but_kept_out_of_the_conversation(self):
        skills.register("probe_command", "volume probe", lambda m, t: "Volume fifty percent.")
        self.addCleanup(lambda: skills._SKILLS.pop())
        processor._history.clear()
        with patch.object(processor, "_request_response",
                          side_effect=AssertionError("model was called")), \
                patch.object(processor, "_context_window", return_value=None):
            processor.respond("Volume probe.", speaker="192.0.2.10")
            self.assertEqual(list(processor._history), [])
            (entry,) = skills.recent_commands()
            self.assertEqual((entry["skill"], entry["heard"], entry["reply"], entry["speaker"]),
                             ("probe_command", "Volume probe.", "Volume fifty percent.", "192.0.2.10"))
            # Questions about the conversation are not commands.
            processor.respond("how big is the context")
            reply = processor.respond("what do you remember")
            self.assertEqual(len(skills.recent_commands()), 1)
        self.assertIn("you've run one command in the last hour", reply)

    def test_recorded_commands_count_toward_the_history_limit(self):
        skills._SKILLS.insert(0, ("probe_command", __import__("re").compile("volume probe"),
                                  lambda m, t: "Done.", True))
        self.addCleanup(lambda: skills._SKILLS.pop(0))
        processor._history.clear()
        with patch.object(processor, "HISTORY_LIMIT", 4), patch.object(processor, "HISTORY_KEEP", 2), \
                patch.object(processor, "_spawn", lambda target, args: target(*args)), \
                patch.object(processor, "_summarize", return_value="earlier commands"):
            for _ in range(3):
                processor.respond("volume probe")
        self.assertEqual(len(processor._history), 2)
        self.assertEqual(processor._summary, "earlier commands")

    def test_the_model_is_told_it_cannot_act(self):
        self.assertIn("Never claim to have set a timer", processor.SYSTEM_PROMPT)

    def test_reading_the_stored_summary(self):
        processor._history.extend([{"role": "user", "content": "hi"},
                                   {"role": "assistant", "content": "hello"}])
        with patch.object(processor, "_request_response",
                          side_effect=AssertionError("model was called")):
            for phrase in ("What do you remember?", "Read me the summary.",
                           "What\u2019s in your memory?", "Whats your summary"):
                with self.subTest(phrase=phrase):
                    self.assertEqual(processor.respond(phrase),
                                     "Here is my summary of our earlier conversation. old notes "
                                     "Since then we've had one exchange.")
            processor._summary = ""
            self.assertIn("no summary yet", processor.respond("what do you remember"))
            processor._history.clear()
            self.assertEqual(processor.respond("what do you remember"),
                             "I don't remember anything yet. The context is empty.")

    def test_summarize_now_does_not_change_what_is_remembered(self):
        processor._history.extend([{"role": "user", "content": "hi"},
                                   {"role": "assistant", "content": "hello"}])
        with patch.object(processor, "_summarize", return_value="We said hello.") as write, \
                patch.object(processor, "_request_response",
                             side_effect=AssertionError("model was called")):
            self.assertEqual(processor.respond("Summarize our conversation so far."), "We said hello.")
            write.assert_called_once_with(list(processor._history), "old notes")
            write.side_effect = RuntimeError("down")
            self.assertEqual(processor.respond("summarize the context"),
                             "I couldn't write a summary just now.")
        self.assertEqual((len(processor._history), processor._summary), (2, "old notes"))

    def test_reported_usage_calibrates_the_token_estimate(self):
        with patch.object(processor, "_chars_per_token", None):
            processor._measure({"usage": {"prompt_tokens": 500}}, 1500)
            self.assertEqual(processor._chars_per_token, 3.0)
            processor._measure({}, 1500)  # no usage: keep the last calibration
            self.assertEqual(processor._chars_per_token, 3.0)

    def test_context_window_from_ollama(self):
        reply = Mock()
        reply.__enter__ = Mock(return_value=reply)
        reply.__exit__ = Mock(return_value=False)
        reply.read.return_value = json.dumps({"models": [
            {"name": "other:1b", "context_length": 2048},
            {"name": "gemma4:e4b", "context_length": 8192}]}).encode()
        env = {"LLM_BASE_URL": "http://127.0.0.1:11434/v1", "LLM_MODEL": "gemma4:e4b"}
        with patch.dict(os.environ, env), patch.object(processor, "urlopen", return_value=reply) as get:
            os.environ.pop("LLM_CONTEXT_WINDOW", None)
            self.assertEqual(processor._context_window(), 8192)
        get.assert_called_once_with("http://127.0.0.1:11434/api/ps", timeout=1)
        with patch.dict(os.environ, {**env, "LLM_CONTEXT_WINDOW": "32768"}):
            self.assertEqual(processor._context_window(), 32768)

    def test_ordinary_questions_still_reach_the_model(self):
        with patch.object(processor, "_request_response", return_value="Paris.") as model:
            self.assertEqual(processor.respond("What is the capital of France?"), "Paris.")
        model.assert_called_once()


if __name__ == "__main__":
    unittest.main()
