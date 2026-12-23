import os
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import clock, skills, timers  # noqa: F401  (timers: its skills come first)


class SpokenTimeTests(unittest.TestCase):
    def test_times(self):
        cases = {(0, 0): "midnight", (12, 0): "twelve noon", (9, 5): "nine oh five in the morning",
                 (13, 0): "one o'clock in the afternoon", (16, 30): "four thirty in the afternoon",
                 (19, 15): "seven fifteen in the evening", (22, 45): "ten forty five at night",
                 (0, 20): "twelve twenty in the morning"}
        for (hour, minute), spoken in cases.items():
            with self.subTest(hour=hour, minute=minute):
                self.assertEqual(clock.say_time(datetime(2026, 12, 13, hour, minute)), spoken)

    def test_dates_and_years(self):
        self.assertEqual(clock.say_date(datetime(2026, 12, 13)), "Sunday, December thirteenth")
        self.assertEqual(clock.say_date(datetime(2027, 1, 1)), "Friday, January first")
        self.assertEqual(clock.say_date(datetime(2026, 3, 22)), "Sunday, March twenty second")
        self.assertEqual(clock.say_date(datetime(2026, 1, 31)), "Saturday, January thirty first")
        for year, spoken in ((2026, "twenty twenty six"), (2000, "two thousand"),
                             (2005, "two thousand five"), (2010, "twenty ten"),
                             (1905, "nineteen oh five"), (1900, "nineteen hundred")):
            with self.subTest(year=year):
                self.assertEqual(clock.say_year(year), spoken)


class ClockSkillTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(clock, "now", return_value=datetime(2026, 12, 13, 16, 5))
        patcher.start()
        self.addCleanup(patcher.stop)

    def say(self, text):
        handled = skills.handle(text)
        return handled[:2] if handled else None

    def test_time(self):
        for text in ("What time is it?", "Hey Google, what's the time?", "Do you have the time?",
                     "Tell me the time, please.", "Time.", "What's time is it?",
                     "What time it is?", "What's the time is it?", "What times is it?", "What time is it right now?"):
            with self.subTest(text=text):
                self.assertEqual(self.say(text), ("time", "It's four oh five in the afternoon."))

    def test_date(self):
        for text in ("What's the date?", "What day is it today?", "What is today's date?",
                     "What's today?", "What day of the week is it?", "What's day is it?", "What date is it?",
                     "What day is today?"):
            with self.subTest(text=text):
                self.assertEqual(self.say(text), ("date", "Today is Sunday, December thirteenth."))

    def test_year_and_month(self):
        self.assertEqual(self.say("What year is it?"), ("year", "It's twenty twenty six."))
        self.assertEqual(self.say("What month is it?"), ("month", "It's December."))

    def test_note_for_the_model(self):
        self.assertEqual(clock.context_note(),
                         "[Local date and time: Sunday, December 13, 2026, 04:05 PM]")

    def test_neither_kept_in_the_conversation_nor_logged_as_a_command(self):
        before = len(skills.recent_commands())
        self.assertFalse(skills.handle("what time is it")[2])
        self.assertEqual(len(skills.recent_commands()), before)

    def test_other_time_questions_are_left_alone(self):
        self.assertIsNone(self.say("What time is it in Tokyo?"))
        self.assertIsNone(self.say("What time does the store close?"))
        self.assertIsNone(self.say("What is time?"))
        self.assertEqual(self.say("How much time is left?")[0], "timer_query")


if __name__ == "__main__":
    unittest.main()
