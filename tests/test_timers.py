import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import player, skills, timers
        from app.tasks import TASKS


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class DurationTests(unittest.TestCase):
    def test_spoken_durations(self):
        cases = {
            "30 minutes": 1800, "thirty minutes": 1800, "30 minute": 1800,
            "an hour": 3600, "half an hour": 1800, "a half hour": 1800,
            "an hour and a half": 5400, "one and a half hours": 5400,
            "1 hour 15 minutes": 4500, "1 hour and 15 minutes": 4500,
            "twenty five minutes": 1500, "90 seconds": 90, "a minute": 60,
            "2 hours, 5 minutes and 10 seconds": 7510, "1.5 hours": 5400,
        }
        for text, seconds in cases.items():
            with self.subTest(text=text):
                self.assertEqual(timers.parse_duration(text), seconds)

    def test_non_durations_are_rejected(self):
        for text in ("30", "the pasta", "minutes", "a while", "", "48 hours", "0 minutes"):
            with self.subTest(text=text):
                self.assertIsNone(timers.parse_duration(text))

    def test_durations_are_spoken_in_words(self):
        self.assertEqual(timers.say_duration(1800), "thirty minutes")
        self.assertEqual(timers.say_duration(4500), "one hour and fifteen minutes")
        self.assertEqual(timers.say_duration(7510), "two hours, five minutes and ten seconds")
        self.assertEqual(timers.say_remaining(1741), "twenty nine minutes")


class SkillTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.store = timers.Timers(clock=self.clock)
        for target, name, value in ((timers, "TIMERS", self.store), (player, "ENABLED", True)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text):
        handled = skills.handle(text)
        return handled[1] if handled else None

    def test_the_named_timer_from_the_request(self):
        reply = self.say("Set a timer for 30 minutes and call it 'stretches and folds number 2'.")
        self.assertEqual(reply, "stretches and folds number 2, thirty minutes, starting now.")
        (timer,) = self.store.active()
        self.assertEqual((timer.name, timer.seconds), ("stretches and folds number 2", 1800))
        self.assertEqual(timer.alert_text(), "Your stretches and folds number 2 timer is done.")

    def test_other_ways_of_setting_one(self):
        for text, name, seconds in (
                ("set a 10 minute timer called pasta", "pasta", 600),
                ("set a timer for 10 minutes for my pasta", "pasta", 600),
                ("can you set a timer for an hour and a half please", "", 5400),
                ("timer for 90 seconds", "", 90),
                ("Set a timer for 1.5 hours.", "", 5400),
                ("Set a timer for ½ hour.", "", 1800),
                ("Set a timer for 1,000 seconds.", "", 1000),
                ("start a timer for twenty five minutes named bread", "bread", 1500)):
            with self.subTest(text=text):
                self.store.cancel(self.store.active())
                self.assertIn("starting now", self.say(text))
                (timer,) = self.store.active()
                self.assertEqual((timer.name, timer.seconds), (name, seconds))

    def test_reminders_in_both_word_orders(self):
        self.assertEqual(self.say("remind me to take my pills in 20 minutes"),
                         "Okay, I'll remind you to take your pills in twenty minutes.")
        self.assertEqual(self.say("remind me in an hour to check in on mom"),
                         "Okay, I'll remind you to check in on mom in one hour.")
        self.assertEqual(self.say("remind me to check in on mom in 5 minutes"),
                         "Okay, I'll remind you to check in on mom in five minutes.")
        alerts = [timer.alert_text() for timer in self.store.active()]
        self.assertIn("Reminder: take your pills.", alerts)

    def test_asking_for_a_duration_when_none_was_given(self):
        self.assertEqual(self.say("set a timer called laundry"), "For how long?")
        self.assertIn("starting now", self.say("45 minutes"))
        (timer,) = self.store.active()
        self.assertEqual((timer.name, timer.seconds), ("laundry", 2700))
        # Without an outstanding question a bare duration is not a command.
        self.assertIsNone(self.say("10 minutes"))

    def test_query(self):
        self.say("set a timer for 30 minutes called stretches")
        self.say("set a timer for 5 minutes called pasta")
        self.clock.now += 61
        self.assertEqual(self.say("how much time is left on the pasta timer"),
                         "Four minutes left on pasta.")
        reply = self.say("what timers do i have")
        self.assertTrue(reply.startswith("You have two timers."), reply)
        self.assertIn("pasta", reply)
        self.assertIn("stretches", reply)

    def test_many_ways_to_ask_for_the_time_left(self):
        self.say("set a timer for 30 minutes called test")
        for phrase in ("tell me how much time is left on the timer",
                       "can you tell me how much time is left",
                       "how much longer on the timer", "how long until the timer goes off",
                       "when will the timer go off", "check the timer",
                       "let me know how much time is left", "how much time do i have left"):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.say(phrase), "Thirty minutes left on test.")
        for unrelated in ("how long is a marathon", "when will the store be open", "check in on mom"):
            with self.subTest(unrelated=unrelated):
                self.assertIsNone(self.say(unrelated))

    def test_cancel_by_name_by_duration_and_all(self):
        self.say("set a timer for 30 minutes called stretches")
        self.say("set a timer for 5 minutes called pasta")
        self.assertIn("You have two timers", self.say("cancel the timer"))
        self.assertEqual(self.say("cancel the pasta timer"), "Okay, I've cancelled pasta.")
        self.say("set a timer for 10 minutes")
        self.assertEqual(self.say("cancel the 10 minute timer"),
                         "Okay, I've cancelled the ten minutes timer.")
        self.assertEqual(self.say("cancel all timers"), "Okay, I've cancelled one timer.")
        self.assertEqual(self.store.active(), [])
        self.assertEqual(self.say("cancel the timer"), "You don't have any timers.")

    def test_stop_without_an_alarm(self):
        self.assertEqual(self.say("stop"), "Okay.")
        self.assertEqual(self.say("silence the alarm"), "There's no alarm ringing.")
        self.say("set a timer for 5 minutes")
        self.assertEqual(self.say("stop the timer"), "Okay, I've cancelled the five minutes timer.")

    def test_stop_and_cancel_silence_a_ringing_alarm(self):
        for phrase in ("stop", "silence the alarm", "stop timer", "cancel the alarm", "turn it off"):
            with self.subTest(phrase=phrase):
                timer = timers.Timer("x", "timer", "bread", 60, 0)
                task_id = TASKS.create()["id"]
                self.store._ringing[task_id] = timer
                self.assertEqual(self.say(phrase), "Okay.")
                self.assertTrue(TASKS.cancelled(task_id))
                self.store._ringing.clear()

    def test_voice_turns_with_a_wake_word_remnant_still_set_timers(self):
        self.assertIn("starting now", self.say("hey google set a timer for 1 minute"))
        self.assertIn("starting now", self.say("google set a timer for 1 minute"))

    def test_streaming_replies_speak_the_skill_answer(self):
        from app import processor
        spoken = []
        with patch.object(processor, "_request_response", side_effect=AssertionError("model called")):
            reply = processor.respond("set a timer for 1 minute", on_sentence=spoken.append)
        self.assertEqual(spoken, [reply])
        self.assertIn("starting now", reply)

    def test_stop_after_the_wake_word_silenced_the_alarm_cancels_nothing_else(self):
        self.say("set a timer for 10 minutes called pasta")
        task_id = TASKS.create()["id"]
        self.store._ringing[task_id] = timers.Timer("x", "timer", "bread", 60, 0)
        self.assertEqual(self.store.silence(), 1)  # what the wake word does
        self.store._ringing.clear()
        for phrase in ("stop the timer", "stop", "silence the alarm", "cancel the timer"):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.say(phrase), "Okay.")
                self.assertEqual([t.name for t in self.store.active()], ["pasta"])
        # Naming a timer is explicit, so it still cancels.
        self.assertEqual(self.say("cancel the pasta timer"), "Okay, I've cancelled pasta.")
        # Once the moment has passed, normal behaviour returns.
        self.say("set a timer for 10 minutes called rice")
        self.clock.now += timers.JUST_SILENCED_SECONDS + 1
        self.assertEqual(self.say("stop the timer"), "Okay, I've cancelled rice.")

    def test_timers_remember_and_ring_the_speaker_that_set_them(self):
        handled = skills.handle("set a timer for 5 minutes", "192.0.2.11")
        self.assertIn("starting now", handled[1])
        (timer,) = self.store.active()
        self.assertEqual(timer.speaker, "192.0.2.11")
        with patch.object(timers, "TIMER_SPEAKERS", "origin"), \
                patch.object(player, "CAST_HOSTS", ["192.0.2.10", "192.0.2.11"]):
            self.assertEqual(self.store.speakers(timer), ["192.0.2.11"])
            unknown = timers.Timer("u", "timer", "", 60, 0)
            self.assertEqual(self.store.speakers(unknown), ["192.0.2.10", "192.0.2.11"])

    def test_refuses_when_cast_is_off(self):
        with patch.object(player, "ENABLED", False):
            self.assertIn("Cast playback is turned off", self.say("set a timer for 5 minutes"))
        self.assertEqual(self.store.active(), [])

    def test_unrelated_speech_is_left_to_the_model(self):
        for text in ("how long is a marathon", "what is the capital of france",
                     "set the table for 4 people", "tell me about time"):
            with self.subTest(text=text):
                self.assertIsNone(self.say(text))


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: [p.unlink() for p in self.dir.glob("*")] and self.dir.rmdir())
        self.clock = Clock()

    def test_due_timers_are_taken_once(self):
        store = timers.Timers(clock=self.clock)
        early, late = store.add(60, "a"), store.add(120, "b")
        self.assertEqual(store.take_due(), [])
        self.clock.now += 90
        self.assertEqual(store.take_due(), [early])
        self.assertEqual(store.active(), [late])

    def test_timers_survive_a_restart_within_the_grace_period(self):
        path = self.dir / "timers.json"
        store = timers.Timers(path, clock=self.clock)
        store.add(60, "soon")
        store.add(3600, "later")
        self.clock.now += 60 + timers.TIMER_GRACE_SECONDS + 1
        overdue = timers.Timers(path, clock=self.clock)
        overdue.load()
        self.assertEqual([timer.name for timer in overdue.active()], ["later"])
        self.assertEqual([item["name"] for item in json.loads(path.read_text())], ["later"])


class RingingTests(unittest.TestCase):
    def setUp(self):
        self.store = timers.Timers()
        self.store.synthesize = lambda text, task_id: Path("/tmp/speech.wav")
        self.store.url_for = lambda path: f"https://www.gstatic.com/tts/{path.name}"
        self.started = threading.Event()
        for target, name, value in (
                (timers, "render_alarm", lambda speech, seconds: Path("/tmp/alarm-test.wav")),
                (timers, "TIMER_SPEAKERS", "192.0.2.10,192.0.2.11")):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def blocking_player(self, calls):
        def play(url, task_id, **kwargs):
            calls.append((url, kwargs))
            self.started.set()
            while not TASKS.cancelled(task_id):  # rings until silenced
                time.sleep(0.01)
            raise timers.TaskCancelled("silenced")
        speaker = Mock()
        speaker.play.side_effect = play
        return speaker

    def test_rings_every_speaker_until_silenced(self):
        calls = []
        speaker = self.blocking_player(calls)
        with patch.object(player, "player_for", return_value=speaker) as player_for:
            ring = threading.Thread(target=self.store.ring,
                                    args=(timers.Timer("t", "timer", "bread", 60, 0),))
            ring.start()
            self.assertTrue(self.started.wait(2))
            time.sleep(0.05)
            self.assertEqual([t.name for t in self.store.ringing()], ["bread"])
            self.assertEqual(self.store.silence(), 1)
            ring.join(2)
        self.assertFalse(ring.is_alive())
        self.assertEqual(sorted(c.args[0] for c in player_for.call_args_list),
                         ["192.0.2.10", "192.0.2.11"])
        url, kwargs = calls[0]
        self.assertTrue(url.endswith("/alarm-test.wav"))
        self.assertEqual(kwargs["duration"], timers.TIMER_ALARM_SECONDS)
        self.assertTrue(kwargs["stop_on_pause"])
        self.assertEqual(self.store.ringing(), [])

    def test_a_failing_speaker_does_not_stop_the_others(self):
        good = Mock()
        good.play.return_value = {"played": True}
        bad = Mock()
        bad.play.side_effect = RuntimeError("unreachable")
        with patch.object(player, "player_for", side_effect=[bad, good]):
            self.store.ring(timers.Timer("t", "reminder", "call mom", 60, 0))
        good.play.assert_called_once()
        self.assertEqual(good.play.call_args.kwargs["duration"], timers.REMINDER_ALARM_SECONDS)


if __name__ == "__main__":
    unittest.main()
