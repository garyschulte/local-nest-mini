import unittest

from app.s3_audio import strip_wake_word


class WakeWordTests(unittest.TestCase):
    def test_whisper_spellings_of_the_wake_word_are_removed(self):
        for heard in ("Hey Google, set a timer for 1 minute.",
                      "Hey, Google. Set a timer for 1 minute.",
                      "Okay, Google, set a timer for 1 minute.",
                      "OK Google set a timer for 1 minute",
                      "Hey Google. Set a timer for 1 minute.",
                      "Hi Google, set a timer for 1 minute.",
                      "Google, set a timer for 1 minute."):
            with self.subTest(heard=heard):
                self.assertRegex(strip_wake_word(heard), r"^[Ss]et a timer for 1 minute")

    def test_wake_word_alone_leaves_nothing(self):
        for heard in ("Hey Google", "Hey, Google.", "OK Google!"):
            with self.subTest(heard=heard):
                self.assertEqual(strip_wake_word(heard), "")

    def test_a_question_about_google_is_left_alone(self):
        self.assertEqual(strip_wake_word("Google stock price"), "Google stock price")
        self.assertEqual(strip_wake_word("Set a timer for 1 minute."), "Set a timer for 1 minute.")
