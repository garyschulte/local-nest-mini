"""Your own music from a DLNA server: parsing the server's answers, finding
songs, albums and artists, and the voice commands that play them. The server
is faked; parse_didl is fed what MiniDLNA returns."""

import html
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with tempfile.TemporaryDirectory() as import_dir:
    with patch.dict(os.environ, {"DATA_DIR": import_dir}):
        from app import library, music, player, skills
        from tests.test_music import FakePandora, Harness

ITEM = ('<item id="1$4$0" parentID="1$4" restricted="1"><dc:title>{title}</dc:title>'
        '<upnp:class>object.item.audioItem.musicTrack</upnp:class>'
        '<dc:creator>{artist}</dc:creator><upnp:artist>{artist}</upnp:artist>'
        '<upnp:album>{album}</upnp:album><upnp:originalTrackNumber>{number}</upnp:originalTrackNumber>'
        '<res size="5000000" duration="0:03:{seconds:02d}.000" protocolInfo="http-get:*:audio/mpeg:*">'
        'http://media.invalid:8200/MediaItems/{id}.mp3</res></item>')
DIDL = ('<DIDL-Lite xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:upnp="urn:schemas-upnp-org:metadata-1-0/upnp/" '
        'xmlns="urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/">{items}</DIDL-Lite>')

TRACKS = [
    ("Frank Sinatra", "Cake", "Fashion Nugget", 1),
    ("The Distance", "Cake", "Fashion Nugget", 2),
    ("I Will Survive", "Cake", "Fashion Nugget", 6),
    ("Never There", "Cake", "Prolonging the Magic", 3),
    ("I Will Survive", "Gloria Gaynor", "Love Tracks", 1),
    ("Rock & Roll", "Led Zeppelin", "Led Zeppelin IV", 2),
]


def didl(tracks):
    items = "".join(ITEM.format(title=html.escape(t), artist=html.escape(a), album=html.escape(b),
                                number=n, seconds=i, id=i) for i, (t, a, b, n) in enumerate(tracks))
    return DIDL.format(items=items)


class FakeServer:
    def __init__(self, tracks=TRACKS):
        self.tracks = tracks

    def songs(self):
        return library.parse_didl(didl(self.tracks))


class ParseTests(unittest.TestCase):
    def test_minidlna_music_items(self):
        songs = library.parse_didl(didl(TRACKS))
        self.assertEqual(len(songs), 6)
        rock = songs[5]
        self.assertEqual((rock.title, rock.artist, rock.album, rock.number),
                         ("Rock & Roll", "Led Zeppelin", "Led Zeppelin IV", 2))
        self.assertEqual(rock.url, "http://media.invalid:8200/MediaItems/5.mp3")
        self.assertEqual(rock.seconds, 185.0)

    def test_videos_and_items_without_files_are_skipped(self):
        video = ('<item id="64$C$0"><dc:title>Hook</dc:title><upnp:class>object.item.videoItem</upnp:class>'
                 '<res protocolInfo="http-get:*:video/mp4:*">http://media.invalid/MediaItems/1.mp4</res></item>'
                 '<item id="9"><dc:title>No file</dc:title>'
                 '<upnp:class>object.item.audioItem.musicTrack</upnp:class></item>')
        self.assertEqual(library.parse_didl(DIDL.format(items=video)), [])

    def test_server_pages_through_search_results(self):
        server = library.Server("http://media.invalid/rootDesc.xml")
        pages = [(didl(TRACKS[:4]), 6, 4), (didl(TRACKS[4:]), 6, 2)]
        with patch.object(server, "_soap", side_effect=pages) as soap:
            self.assertEqual(len(server.songs()), 6)
        self.assertEqual(soap.call_args_list[1].args[1]["StartingIndex"], 4)


class LookupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.library = library.Library(FakeServer(), cache=Path(temp.name) / "library.json")
        self.library.refresh()

    def test_song_by_artist_picks_that_version_then_more_by_them(self):
        songs = self.library.song("i will survive", "the band cake")
        self.assertEqual((songs[0].title, songs[0].artist), ("I Will Survive", "Cake"))
        self.assertEqual({song.artist for song in songs}, {"Cake"})
        self.assertEqual(len(songs), 4)
        self.assertEqual(self.library.song("i will survive", "gloria gaynor")[0].artist, "Gloria Gaynor")
        self.assertEqual(self.library.song("i will survive", "the cure"), [])

    def test_album_in_track_order_and_artist(self):
        album = self.library.album("fashion nugget")
        self.assertEqual([song.number for song in album], [1, 2, 6])
        songs, artist = self.library.artist("led zepplin")
        self.assertEqual((artist, len(songs)), ("Led Zeppelin", 1))
        self.assertEqual(self.library.artist("metallica"), ([], None))

    def test_the_index_survives_a_restart(self):
        again = library.Library(FakeServer([]), cache=self.library.cache)
        again.load()
        self.assertEqual(len(again.songs), 6)


class LibraryCommandTests(Harness):
    def setUp(self):
        super().setUp()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.library = library.Library(FakeServer(), cache=Path(temp.name) / "library.json")
        self.library.refresh()
        for target, name, value in ((music, "MUSIC", self.music), (music, "LIBRARY", self.library),
                                    (music, "USER", "me"), (music, "PASSWORD", "secret"),
                                    (player, "ENABLED", True)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text):
        handled = skills.handle(text)
        return handled and handled[1]

    def test_the_library_comes_first_then_pandora(self):
        self.assertEqual(self.say("play I will survive by the band Cake"),
                         "Playing I Will Survive by Cake, from your library.")
        self.assertEqual(self.say("play the album fashion nugget"),
                         "Playing the album Fashion Nugget, from your library.")
        self.assertEqual(self.say("play some cake"), "Playing songs by Cake, from your library.")
        self.assertEqual(self.say("play music by led zeppelin"),
                         "Playing songs by Led Zeppelin, from your library.")
        self.assertEqual(self.say("play jazz radio"), "Playing Jazz Radio.")  # not in the library

    def test_suffixes_choose_one_source(self):
        self.assertEqual(self.say("play cake on pandora"), "I couldn't find cake on Pandora.")
        self.assertEqual(self.say("play jazz radio from my library"),
                         "I couldn't find jazz radio in your library.")
        self.assertEqual(self.say("play fashion nugget from library"),
                         "Playing the album Fashion Nugget, from your library.")
        self.assertEqual(self.say("play archspire from my music library"),
                         "I couldn't find archspire in your library.")
        self.assertEqual(self.pandora.searches, ["cake"])

    def test_an_album_plays_in_order_and_ends(self):
        self.say("play the album fashion nugget")
        session = self.music.session()
        titles = []
        for _ in range(3):
            self.step(session)          # fetch the next track
            titles.append(session.current.title)
            self.step(session)          # load it
            self.cast.finish()
        self.assertEqual(titles, ["Frank Sinatra", "The Distance", "I Will Survive"])
        self.step(session)
        self.assertFalse(self.step(session), "the album should end the session")
        self.assertEqual(self.music.last.get("default"), None, "a library album is not a station")

    def test_shuffle_query_count_and_refresh(self):
        self.assertEqual(self.say("shuffle my music"), "Shuffling your music library.")
        session = self.music.session()
        self.step(session)
        self.assertTrue(self.say("what's playing").endswith(", from your library."))
        self.assertEqual(self.say("thumbs up"), "Thumbs up and down only work on Pandora.")
        self.assertEqual(self.say("delete this station"),
                         "This is your own music, not a Pandora station. Nothing was deleted.")
        self.assertEqual(self.say("how many songs do I have"),
                         "Your library has six songs by three artists, on four albums.")
        self.assertEqual(self.say("refresh my music library"), "Done. Your library has six songs.")

    def test_without_pandora_play_music_uses_the_library(self):
        with patch.object(music, "USER", ""):
            self.assertEqual(self.say("play some music"), "Shuffling your music library.")
            self.assertIsNone(skills.handle("play a game"))
            self.assertIsNone(skills.handle("play twenty questions"))

    def test_shuffle_my_music_means_pandora_without_a_library(self):
        with patch.object(music, "LIBRARY", library.Library(None)):
            self.assertEqual(self.say("shuffle my music"), "Shuffling your stations.")
            self.assertEqual(self.say("play cake from my library"), music.NO_LIBRARY)


if __name__ == "__main__":
    unittest.main()
