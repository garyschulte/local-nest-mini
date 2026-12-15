"""News bulletins: reading podcast feeds and playing the newest episode through
the music player. Feeds and the speaker are fakes; nothing leaves the machine."""

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import os
import tempfile
import unittest
from unittest.mock import patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import music, news, player, skills
        from tests.test_music import Harness

NPR = "https://feeds.example/npr.xml"
BBC = "https://feeds.example/bbc.rss"


def feed(show, episodes):
    """RSS with (title, minutes ago, audio url, type) items."""
    now = datetime.now(timezone.utc)
    items = "".join(
        f"<item><title>{title}</title><pubDate>{format_datetime(now - timedelta(minutes=ago))}</pubDate>"
        f"<enclosure url=\"{url}\" type=\"{kind}\" length=\"1\"/></item>"
        for title, ago, url, kind in episodes)
    return f"<?xml version='1.0'?><rss><channel><title>{show}</title>{items}</channel></rss>".encode()


FEEDS = {
    NPR: feed("NPR News Now", [("2am ET | The latest headlines from NPR", 100, "https://audio.example/npr-2.mp3", "audio/mpeg"),
                               ("3am ET | The latest headlines from NPR", 40, "https://audio.example/npr-3.mp3", "audio/mpeg")]),
    BBC: feed("Global News Podcast", [("Video only", 5, "https://audio.example/v.mp4", "video/mp4"),
                                      ("Summit news", 180, "https://audio.example/bbc.mp3", "audio/mpeg")]),
}


class NewsTests(Harness):
    def setUp(self):
        super().setUp()
        news._cache.clear()
        self.requests = []

        def fetch(url):
            self.requests.append(url)
            if url not in FEEDS:
                raise OSError("unreachable")
            return FEEDS[url]
        for patcher in (patch.object(music, "MUSIC", self.music), patch.object(player, "ENABLED", True),
                        patch.object(news, "_fetch", fetch),
                        patch.dict(os.environ, {"NEWS_FEEDS": f"npr={NPR},bbc={BBC}"}),
                        patch("builtins.print")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text):
        handled = skills.handle(text)
        return handled and (handled[0], handled[1])

    def session(self):
        return self.music.session(None)

    def test_play_the_news_plays_the_newest_npr_episode(self):
        self.assertEqual(self.say("play the news"),
                         ("news", "Here's NPR News Now, from forty minutes ago."))
        session = self.session()
        self.step(session)
        self.step(session)
        self.assertEqual(self.cast.calls[-1], ("load", "https://local/music-0.m4a", 0.0))
        self.assertEqual(self.fetched, [("NPR News Now: 3am ET", False)])
        self.assertEqual(self.say("what's playing")[1],
                         "This is NPR News Now: 3am ET, published forty minutes ago.")

    def test_choosing_a_feed(self):
        for text in ("play the BBC news", "play bbc", "bbc news", "what's the latest bbc news",
                     "play the world service news"):
            with self.subTest(text=text):
                self.assertEqual(self.say(text), ("news", "Here's the BBC Global News Podcast, from three hours ago."))
        for text in ("what's the news", "news", "play npr", "give me the headlines", "npr news now",
                     "play the latest news"):
            with self.subTest(text=text):
                self.assertEqual(self.say(text)[1], "Here's NPR News Now, from forty minutes ago.")

    def test_all_the_news_plays_each_feed_then_stops(self):
        self.assertEqual(self.say("play all the news")[1],
                         "Here's NPR News Now, from forty minutes ago, then the BBC Global News Podcast.")
        session = self.session()
        self.step(session)
        self.step(session)
        self.cast.finish()
        self.step(session)
        self.step(session)
        self.assertEqual([title for title, _mp3 in self.fetched],
                         ["NPR News Now: 3am ET", "the BBC Global News Podcast: Summit news"])
        self.cast.finish()
        self.step(session)
        self.assertEqual(session.desired, "stopped")
        self.assertEqual(self.say("give me a news roundup")[1],
                         "Here's NPR News Now, from forty minutes ago, then the BBC Global News Podcast.")

    def test_music_and_questions_are_not_news(self):
        self.assertNotEqual((self.say("play jazz radio") or ("",))[0], "news")
        for text in ("what's the sports news", "what's the news about the seahawks", "play some music"):
            with self.subTest(text=text):
                self.assertNotEqual((self.say(text) or ("",))[0], "news")

    def test_pandora_only_commands(self):
        self.say("play the news")
        self.assertEqual(self.say("thumbs up")[1], "Thumbs up and down only work on Pandora.")

    def test_feeds_that_fail(self):
        with patch.dict(os.environ, {"NEWS_FEEDS": f"npr=https://feeds.example/gone.xml,bbc={BBC}"}):
            self.assertEqual(self.say("play npr news")[1], "I couldn't get the news just now.")
            self.assertEqual(self.say("play all the news")[1],
                             "Here's the BBC Global News Podcast, from three hours ago. I couldn't get NPR.")

    def test_off_or_without_cast(self):
        with patch.object(player, "ENABLED", False):
            self.assertIn("needs Cast playback", self.say("play the news")[1])
        with patch.dict(os.environ, {"NEWS_FEEDS": ""}):
            self.assertNotEqual((self.say("play the news") or ("",))[0], "news")

    def test_feed_is_cached(self):
        self.say("play the news")
        self.say("play the news")
        self.assertEqual(self.requests, [NPR])

    def test_ages(self):
        now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
        for minutes, spoken in ((1, "just now"), (25, "twenty five minutes ago"), (60, "an hour ago"),
                                (150, "two hours ago"), (1500, "yesterday"), (4400, "three days ago")):
            with self.subTest(minutes=minutes):
                self.assertEqual(news.say_age(now - timedelta(minutes=minutes), now), spoken)


if __name__ == "__main__":
    unittest.main()
