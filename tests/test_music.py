"""Pandora music: station matching, the playback worker, sharing the speaker
with voice turns, and the voice commands. No network: Pandora and the Cast
speaker are fakes, and the worker is driven one step at a time."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import music, player, skills, timers


def station(name, token=None, quickmix=False):
    return SimpleNamespace(name=name, token=token or name.lower().replace(" ", "-"),
                           is_quickmix=quickmix)


STATIONS = [station("Jazz Radio"), station("Miles Davis Radio"), station("Today's Hits"),
            station("Kiss Me Radio"), station("QuickMix", quickmix=True)]


class FakeCast:
    """A speaker's media player: what pychromecast would report and do."""

    def __init__(self):
        self.status = {"content_id": None, "state": "UNKNOWN", "idle_reason": None, "position": 0.0}
        self.calls = []

    def media_status(self):
        return dict(self.status)

    def media_load(self, url, content_type, *, position=0.0, title=None, artist=None):
        self.calls.append(("load", url, position))
        self.status.update(content_id=url, state="PLAYING", idle_reason=None, position=position)

    def media_pause(self):
        self.calls.append(("pause",))
        self.status["state"] = "PAUSED"

    def media_play(self):
        self.calls.append(("play",))
        self.status["state"] = "PLAYING"

    def media_stop(self):
        self.calls.append(("stop",))
        self.status.update(state="IDLE", idle_reason="CANCELLED")

    def finish(self):
        self.status.update(state="IDLE", idle_reason="FINISHED")


def artist(name, score=100):
    return SimpleNamespace(artist=name, token=f"R-{name}", score=score, likely_match=False)


def song(title, by, score=100):
    return SimpleNamespace(song_name=title, artist=by, token=f"S-{title}", score=score)


def genre(name, score=100):
    return SimpleNamespace(station_name=name, token=f"G-{name}", score=score)


CATALOG = {
    "archspire": dict(artists=[artist("Archspire"), artist("Arch Enemy", 80)]),
    "arch spire": dict(artists=[artist("Archspire", 90)]),
    "megadeth": dict(artists=[artist("Megadeth")]),
    "bohemian rhapsody queen": dict(songs=[song("Bohemian Rhapsody", "Queen")],
                                    artists=[artist("Queen", 60)]),
    "queen": dict(artists=[artist("Queen")], songs=[song("Queen Bitch", "David Bowie", 50)]),
    "smooth jazz": dict(genre_stations=[genre("Smooth Jazz Radio")]),
    "i will survive cake": dict(songs=[song("I Will Survive", "Gloria Gaynor"),
                                       song("I Will Survive", "Cake", 90)]),
    "i will survive the cure": dict(songs=[song("I Will Survive", "Gloria Gaynor")]),
    "a game": dict(artists=[artist("The Game")]),
    "xyzzy": dict(artists=[artist("Xavier Rudd", 40)]),
}


class FakePandora:
    def __init__(self, stations=STATIONS):
        self._stations = list(stations)
        self.served = 0
        self.feedback_given = []
        self.searches = []
        self.seeds = []

    def search(self, text):
        self.searches.append(text)
        found = CATALOG.get(text.strip(), {})
        return SimpleNamespace(songs=found.get("songs", []), artists=found.get("artists", []),
                               genre_stations=found.get("genre_stations", []))

    def create_station(self, item):
        name = (getattr(item, "song_name", None) or getattr(item, "artist", None)
                or item.station_name.replace(" Radio", "")) + " Radio"
        created = station(name)
        self._stations.append(created)
        return created

    def add_seed(self, item, chosen):
        self.seeds.append((item.token, chosen.name))

    def delete_station(self, chosen):
        self._stations.remove(chosen)

    def stations(self, *, fresh=False):
        return self._stations

    def playlist(self, chosen):
        items = []
        for _ in range(3):
            self.served += 1
            items.append(SimpleNamespace(song_name=f"Song {self.served}", artist_name="Band",
                                         audio_url=f"https://audio/{self.served}", is_ad=False,
                                         prepare_playback=lambda: None))
        return items

    def feedback(self, track, positive):
        self.feedback_given.append((track.title, positive))


class Harness(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.cast = FakeCast()
        self.pandora = FakePandora()
        self.music = music.Music(self.pandora, cast_for=lambda speaker: self.cast, autostart=False)
        self.music.start(self.dir, self.dir, url_for=lambda path: f"https://local/{path.name}")
        self.fetched = []

        def fetch(track, *, mp3=False):
            path = self.dir / f"music-{len(self.fetched)}{'.mp3' if mp3 else '.m4a'}"
            path.write_bytes(b"audio")
            self.fetched.append((track.title, mp3))
            return path, f"https://local/{path.name}", "audio/mp4"
        self.music.fetch = fetch
        self.now = 1000.0
        self.music.clock = lambda: self.now

    def step(self, session, seconds=0.25):
        self.now += seconds
        return session.step(self.now)

    def playing(self):
        session = self.music.play(None, STATIONS[0])
        self.step(session)   # fetches the first track
        self.step(session)   # loads it on the speaker
        return session


class StationMatchTests(unittest.TestCase):
    def test_names_match_loosely_but_not_on_short_words(self):
        cases = {"jazz radio": "Jazz Radio", "jazz": "Jazz Radio", "the jazz station": "Jazz Radio",
                 "miles davis": "Miles Davis Radio", "todays hits": "Today's Hits",
                 "today's hits": "Today's Hits", "some jazz": "Jazz Radio"}
        for spoken, name in cases.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(music.match_station(spoken, STATIONS).name, name)
        for spoken in ("me", "a game", "quickmix", "twenty questions", ""):
            with self.subTest(spoken=spoken):
                self.assertIsNone(music.match_station(spoken, STATIONS))


class PlaybackTests(Harness):
    def test_plays_tracks_in_order_and_prefetches_more(self):
        session = self.playing()
        first = session.current
        first_file = self.dir / Path(first.url).name
        self.assertEqual(self.cast.calls[0][0], "load")
        self.assertEqual(self.cast.status["content_id"], first.url)
        self.cast.finish()
        self.step(session)   # next track
        self.step(session)   # loads it
        self.assertIsNot(session.current, first)
        self.assertEqual(self.cast.status["content_id"], session.current.url)
        self.assertFalse(first_file.exists(), "finished track not deleted")

    def test_a_voice_turn_pauses_and_resumes_after_the_reply(self):
        session = self.playing()
        self.music.on_wake(None)
        self.step(session)
        self.assertEqual(self.cast.status["state"], "PAUSED")
        self.music.on_reply("turn-1", None, 2.0)
        self.music.on_delivered("turn-1")
        self.step(session, 1.0)
        self.assertEqual(self.cast.status["state"], "PAUSED", "resumed during the reply")
        self.step(session, 2.0)
        self.assertEqual(self.cast.status["state"], "PLAYING")

    def test_a_wake_word_with_no_reply_resumes_quickly(self):
        session = self.playing()
        self.music.on_wake(None)
        self.step(session)
        self.music.on_delivered("unknown-turn")
        self.step(session, 1.0)
        self.assertEqual(self.cast.status["state"], "PLAYING")

    def test_a_lost_turn_releases_the_music_eventually(self):
        session = self.playing()
        self.music.on_wake(None)
        self.step(session)
        self.step(session, music.HOLD_SECONDS + 1)
        self.assertEqual(self.cast.status["state"], "PLAYING")

    def test_an_alarm_takes_over_and_the_song_resumes_where_it_was(self):
        session = self.playing()
        self.cast.status["position"] = 42.0
        self.step(session)
        song = session.current.url
        self.cast.status.update(content_id="https://local/alarm.wav", state="PLAYING", position=0.0)
        self.step(session, 1.0)
        self.assertEqual(self.cast.calls[-1][0], "load")  # no reload while the alarm plays
        loads = len(self.cast.calls)
        self.step(session, 10.0)
        self.assertEqual(len(self.cast.calls), loads)
        self.cast.status.update(state="IDLE", idle_reason="FINISHED")
        self.step(session, 10.0)
        self.assertEqual(self.cast.calls[-1], ("load", song, 42.0))

    def test_pausing_on_the_speaker_itself_is_respected(self):
        session = self.playing()
        self.step(session, 5.0)
        self.cast.status["state"] = "PAUSED"   # touch control
        self.step(session)
        self.assertEqual(session.desired, "paused")
        self.step(session, 5.0)
        self.assertEqual(self.cast.status["state"], "PAUSED")

    def test_the_speakers_own_wake_word_pause_is_not_taken_as_the_users(self):
        session = self.playing()
        self.step(session, 5.0)
        self.cast.status["state"] = "PAUSED"   # the speaker paused before our hold arrived
        self.step(session)
        self.music.on_wake(None)
        self.music.on_delivered("unknown")
        self.step(session, 2.0)
        self.assertEqual(self.cast.status["state"], "PLAYING")

    def test_pause_resume_next_and_stop(self):
        session = self.playing()
        session.pause()
        self.step(session)
        self.assertEqual(self.cast.status["state"], "PAUSED")
        session.resume()
        self.step(session)
        self.assertEqual(self.cast.status["state"], "PLAYING")
        before = session.current.title
        session.next()
        self.step(session)
        self.step(session)
        self.assertNotEqual(session.current.title, before)
        self.assertEqual(self.cast.status["content_id"], session.current.url)
        session.stop()
        self.assertFalse(self.step(session))

    def test_skipping_during_a_voice_turn_waits_for_the_reply(self):
        session = self.playing()
        self.music.on_wake(None)
        self.step(session)
        session.next()
        self.step(session)
        loads = [call for call in self.cast.calls if call[0] == "load"]
        self.step(session)
        self.assertEqual(len([c for c in self.cast.calls if c[0] == "load"]), len(loads))
        self.music.on_reply("t", None, 1.0)
        self.music.on_delivered("t")
        self.step(session, 2.0)
        self.assertEqual(self.cast.status["content_id"], session.current.url)

    def test_a_track_the_speaker_cannot_play_is_retried_as_mp3_then_skipped(self):
        session = self.playing()
        self.cast.status.update(state="IDLE", idle_reason="ERROR")
        self.step(session)
        self.assertTrue(session.current.transcoded)
        self.step(session, 10.0)
        title = session.current.title
        self.cast.status.update(state="IDLE", idle_reason="ERROR")
        self.step(session)
        self.assertNotEqual(session.current.title, title)

    def test_switching_station_drops_the_queue(self):
        session = self.playing()
        session.play_station(STATIONS[1])
        self.step(session)
        self.assertEqual(session.station.name, "Miles Davis Radio")
        self.assertEqual(len(session.queue), 2)

    def test_an_unknown_speaker_means_the_only_one_playing(self):
        other = FakeCast()
        casts = {None: self.cast, "192.0.2.11": other}
        self.music.cast_for = lambda speaker: casts.get(speaker, self.cast)
        self.music.play("192.0.2.11", STATIONS[0])
        self.assertIsNotNone(self.music.session(None))
        self.music.play(None, STATIONS[1])
        self.assertEqual(self.music.session(None).station.name, "Miles Davis Radio")

    def test_the_last_station_is_remembered(self):
        self.music.play("192.0.2.10", STATIONS[2])
        again = music.Music(self.pandora, cast_for=lambda speaker: self.cast, autostart=False)
        again.start(self.dir, self.dir, url_for=str)
        self.assertEqual(again.last_station("192.0.2.10").name, "Today's Hits")
        self.assertTrue(again.last_station("192.0.2.11").is_quickmix)


class DownloadTests(unittest.TestCase):
    """The real conversion, with ffmpeg: AAC is copied into .m4a, MP3 is kept,
    and asking for MP3 converts anything."""

    def setUp(self):
        import shutil
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def source(self, name, codec):
        import subprocess
        path = self.dir / name
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-t", "1",
                        "-i", "sine=frequency=440:sample_rate=44100", "-c:a", codec, str(path)],
                       check=True)
        return path.as_uri()

    def codec(self, path):
        return music._codec(path)

    def test_aac_is_copied_into_m4a(self):
        output = music.download(self.source("in.aac", "aac"), self.dir)
        self.assertEqual((output.suffix, self.codec(output)), (".m4a", "aac"))

    def test_mp3_is_kept(self):
        output = music.download(self.source("in.mp3", "libmp3lame"), self.dir)
        self.assertEqual((output.suffix, self.codec(output)), (".mp3", "mp3"))

    def test_asking_for_mp3_converts(self):
        output = music.download(self.source("in2.aac", "aac"), self.dir, mp3=True)
        self.assertEqual((output.suffix, self.codec(output)), (".mp3", "mp3"))
        self.assertEqual(list(self.dir.glob("*.download")), [])


class CommandTests(Harness):
    def setUp(self):
        super().setUp()
        for target, name, value in ((music, "MUSIC", self.music), (music, "USER", "me"),
                                    (music, "PASSWORD", "secret"), (player, "ENABLED", True)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text):
        handled = skills.handle(text)
        return handled and handled[1]

    def test_play_a_station_by_name(self):
        self.assertEqual(self.say("play jazz radio"), "Playing Jazz Radio.")
        self.assertEqual(self.say("Hey Google, switch to Miles Davis"), "Playing Miles Davis Radio.")
        self.assertTrue(self.music.active())

    def test_play_with_no_station_named_goes_to_the_assistant(self):
        self.assertIsNone(skills.handle("play a game with me"))
        self.assertIsNone(skills.handle("play twenty questions"))

    def test_play_pandora_starts_shuffle_the_first_time(self):
        self.assertEqual(self.say("play pandora"), "Shuffling your stations.")
        self.assertEqual(self.say("play some music"), "Playing a shuffle of your stations.")

    def test_stop_means_the_music_unless_an_alarm_is_involved(self):
        self.say("play jazz radio")
        with patch.object(timers.TIMERS, "ringing", return_value=["alarm"]), \
                patch.object(timers.TIMERS, "silence", return_value=1):
            self.assertEqual(self.say("stop"), "Okay.")
        self.assertTrue(self.music.active(), "an alarm's stop also stopped the music")
        self.assertEqual(self.say("stop"), "Okay.")
        self.assertFalse(self.music.active())

    def test_commands_without_music(self):
        self.assertEqual(self.say("next song"), music.NOTHING)
        self.assertEqual(self.say("pause the music"), music.NOTHING)
        self.assertIsNone(skills.handle("what is this"))
        self.assertEqual(self.say("what song is this"), music.NOTHING)
        self.assertEqual(self.say("what's playing"), music.NOTHING)
        self.assertIsNone(skills.handle("continue"))
        self.assertIsNone(skills.handle("I like it"))

    def test_commands_while_playing(self):
        self.say("play jazz radio")
        session = self.music.session()
        self.step(session)
        self.assertEqual(self.say("what's playing"), "This is Song 1 by Band, on Jazz Radio.")
        for question in ("what is playing currently", "what's currently playing", "what's playing now",
                         "what song is this", "what song is playing right now", "who sings this",
                         "what are you playing", "what am I listening to", "what station is this",
                         "what is the current song"):
            with self.subTest(question=question):
                self.assertEqual(self.say(question), "This is Song 1 by Band, on Jazz Radio.")
        self.assertEqual(self.say("thumbs up"), "Okay, I'll play more like this.")
        self.assertEqual(self.say("I don't like this song"), "Okay, I won't play that again.")
        self.assertEqual(self.pandora.feedback_given, [("Song 1", True), ("Song 1", False)])
        self.assertEqual(self.say("pause"), "Paused.")
        self.assertEqual(self.say("resume the music"), "Resuming.")
        self.assertEqual(self.say("skip"), "Skipping.")

    def test_play_an_artist_creates_a_station_once(self):
        self.assertEqual(self.say("play archspire"), "Starting a new station: Archspire Radio.")
        self.assertEqual(self.music.session().station.name, "Archspire Radio")
        self.assertEqual(self.say("play arch spire"), "Playing Archspire Radio.")
        self.assertEqual(self.say("play the band archspire on pandora"), "Playing Archspire Radio.")
        self.assertEqual(self.say("play the song bohemian rhapsody by queen"),
                         "Starting a new station: Bohemian Rhapsody Radio.")
        self.assertEqual(len([s for s in self.pandora._stations if s.name == "Archspire Radio"]), 1)

    def test_play_a_song_or_genre_or_music_by_an_artist(self):
        self.assertEqual(self.say("play bohemian rhapsody by queen"),
                         "Starting a new station: Bohemian Rhapsody Radio.")
        self.assertEqual(self.say("play bohemian rhapsody by queen"), "Playing Bohemian Rhapsody Radio.")
        self.assertEqual(self.say("play music by queen"), "Starting a new station: Queen Radio.")
        self.assertEqual(self.say("put on smooth jazz"), "Starting a new station: Smooth Jazz Radio.")

    def test_the_artist_picks_the_version_of_a_song(self):
        item = music.find_music("i will survive by the band cake", self.pandora.search)
        self.assertEqual((item.song_name, item.artist), ("I Will Survive", "Cake"))
        self.assertEqual(self.pandora.searches[-1], "i will survive cake")
        # Only another artist's version found: nothing, rather than the wrong one.
        self.assertIsNone(music.find_music("i will survive by the cure", self.pandora.search))

    def test_unknown_music_and_non_music(self):
        self.assertEqual(self.say("play xyzzy"), "I couldn't find xyzzy on Pandora.")
        self.assertIsNone(skills.handle("play a game"))
        self.assertIsNone(skills.handle("start archspire"))  # only "play" searches
        self.assertNotIn("a timer for ten minutes", self.pandora.searches)
        self.assertEqual(self.pandora.searches, ["xyzzy"])

    def test_create_add_and_delete_stations(self):
        self.assertEqual(self.say("create a station for megadeth"),
                         "Created Megadeth Radio. Playing it now.")
        self.assertEqual(self.say("make an archspire station"),
                         "Created Archspire Radio. Say play Archspire Radio to switch to it.")
        self.assertEqual(self.say("add archspire to this station"), "Added Archspire to Megadeth Radio.")
        self.assertEqual(self.say("add megadeth to jazz radio"), "Added Megadeth to Jazz Radio.")
        self.assertEqual(self.pandora.seeds, [("R-Archspire", "Megadeth Radio"),
                                              ("R-Megadeth", "Jazz Radio")])
        self.assertIsNone(skills.handle("add milk to the shopping list"))
        self.assertEqual(self.say("delete the archspire station"), "Deleted Archspire Radio.")
        self.assertTrue(self.music.active())
        self.assertEqual(self.say("delete this station"), "Deleted Megadeth Radio.")
        self.assertFalse(self.music.active())
        self.assertEqual(self.say("delete the polka station"), "You don't have a station called polka.")

    def test_a_new_account_is_told_how_to_start(self):
        self.pandora._stations = []
        self.assertEqual(self.say("play pandora"), music.NO_STATIONS)
        self.assertEqual(self.say("what stations do I have"), music.NO_STATIONS)

    def test_listing_stations(self):
        self.assertEqual(self.say("what stations do I have"),
                         "You have four stations: Jazz Radio, Miles Davis Radio, Today's Hits "
                         "and Kiss Me Radio.")

    def test_not_set_up(self):
        with patch.object(music, "USER", ""):
            self.assertEqual(self.say("play pandora"), music.NOT_SET_UP)
            self.assertIsNone(skills.handle("play jazz radio"))

    def test_cast_off_is_named(self):
        with patch.object(music, "USER", "u"), patch.object(music, "PASSWORD", "p"), \
                patch.object(music.player, "ENABLED", False):
            self.assertEqual(self.say("play pandora"), music.NO_CAST)


if __name__ == "__main__":
    unittest.main()
