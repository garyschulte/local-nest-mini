"""The order skills are tried in, and which one wins when several match.

Skills are tried lowest priority first (see the bands in app/skills.py). The
full list is pinned here so that any reordering shows up as a reviewed change.
"""

import os
import tempfile
import unittest
from unittest.mock import Mock, patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import music, server, skills, timers, volume  # noqa: F401  (server registers every skill)

from tests.support import isolated_skills


EXPECTED_ORDER = [
    # CONVERSATION
    "forget", "compact", "context_size", "memory_read", "conversation_summarize",
    # ALARMS: setting timers, then a plain "stop" for music, then stopping alarms
    "timer", "timer_without_duration", "reminder",
    "music_stop_plain",
    "timer_stop", "timer_cancel", "timer_query",
    # FOLLOW_UP
    "timer_duration_answer",
    # INFO
    "time", "date", "year", "month",
    "command_history",
    "help",
    # MEDIA
    "music_stop", "music_pause",
    "news",
    "music_resume", "music_next", "music_like", "music_dislike", "music_query", "music_stations",
    "library_shuffle", "library_refresh", "library_count", "music_shuffle", "music_play",
    "music_create", "music_add_seed", "music_delete_station", "music_station",
    # VOLUME
    "volume_set_clipped", "volume_set", "volume_step", "volume_mute", "volume_query",
    # WEATHER
    "weather", "weather_rain", "weather_raining", "weather_temperature", "weather_until",
    "weather_start", "weather_hourly",
]

# Skills whose real handler runs in the conflict tests: their declining is what
# lets a later skill have the utterance. They act only through the patches below.
REAL = {"timer", "music_stop_plain", "timer_stop", "timer_duration_answer",
        "volume_set", "volume_set_clipped"}


class OrderTest(unittest.TestCase):
    def test_full_order(self):
        self.assertEqual(skills.names(), EXPECTED_ORDER)

    def test_priorities_never_decrease(self):
        priorities = [skills.priority_of(name) for name in skills.names()]
        self.assertEqual(priorities, sorted(priorities))

    def test_priority_not_registration_order_decides(self):
        self.enterContext(isolated_skills(empty=True))
        skills.register("late_catch_all", r".+", lambda m, t: "catch-all", priority=skills.CUSTOM)
        skills.register("early_exact", r"hello", lambda m, t: "exact", priority=skills.CONVERSATION)
        skills.register("same_band_second", r"hello", lambda m, t: "second", priority=skills.CONVERSATION)
        self.assertEqual(skills.names(), ["early_exact", "same_band_second", "late_catch_all"])
        self.assertEqual(skills.handle("hello")[:2], ("early_exact", "exact"))
        self.assertEqual(skills.handle("goodbye")[:2], ("late_catch_all", "catch-all"))


class ConflictTest(unittest.TestCase):
    """Utterances several patterns match. Handlers with side effects are
    replaced by stubs that answer with their own name."""

    def setUp(self):
        stubbed = [(name, pattern, handler if name in REAL else (lambda m, t, name=name: name), record)
                   for name, pattern, handler, record in skills._SKILLS]
        self.session = None
        patches = [patch.object(skills, "_SKILLS", stubbed),
                   patch.object(timers, "TIMERS", timers.Timers(clock=lambda: 1_000_000.0)),
                   patch.object(timers, "_set", lambda seconds, name, kind="timer": "timer set"),
                   patch.object(music.MUSIC, "session", lambda speaker=None: self.session),
                   patch.object(volume, "_apply", lambda change: "volume changed")]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def winner(self, text):
        handled = skills.handle(text)
        return handled and handled[0]

    def test_winners(self):
        cases = {
            "stop": "timer_stop",  # no music playing: music_stop_plain declines
            "stop the music": "music_stop",
            "stop the timer": "timer_stop",
            "play the news": "news",
            "for five minutes": None,  # nobody asked "for how long?"
            "volume up": "volume_step",  # volume_set declines a level it can't parse
            "set the volume to 5": "volume_set",
            "to 50 percent": "volume_set_clipped",
            "what time is it": "time",
            "forget this conversation": "forget",
            "start over": "forget",
            "help": "help",
            "help with timers": "help",
            "what's the weather": "weather",
            "set a timer": "timer_without_duration",  # timer declines: "a" is no duration
            "set a timer for five minutes": "timer",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.winner(text), expected)

    def test_plain_stop_is_the_musics_while_it_plays(self):
        self.session = Mock()
        self.assertEqual(self.winner("stop"), "music_stop_plain")
        self.session.stop.assert_called_once()

    def test_plain_stop_is_the_alarms_while_one_rings(self):
        self.session = Mock()
        with patch.object(timers.TIMERS, "ringing", return_value=[Mock()]), \
                patch.object(timers.TIMERS, "silence", return_value=1):
            self.assertEqual(self.winner("stop"), "timer_stop")
        self.session.stop.assert_not_called()

    def test_duration_answers_the_pending_question(self):
        timers.TIMERS.set_pending("")
        self.assertEqual(skills.handle("for five minutes")[:2], ("timer_duration_answer", "timer set"))
        # Answered once; the next bare duration is not a timer.
        self.assertIsNone(self.winner("five minutes"))


if __name__ == "__main__":
    unittest.main()
