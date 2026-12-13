"""Wait for each Cast sentence to finish and stop promptly on cancellation."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app import player
from app.tasks import TaskStore, TaskCancelled


class PlayerTests(unittest.TestCase):
    def setUp(self):
        self.store = TaskStore()
        self.task = self.store.create()
        self.media = Mock()
        self.media.status = SimpleNamespace(player_state="PLAYING", content_id="http://local/line.wav",
                                            idle_reason=None)
        self.cast = SimpleNamespace(media_controller=self.media)
        self.player = player._Player()
        self.player._cast = self.cast
        for p in (patch.object(player, 'TASKS', self.store), patch.object(player, 'ENABLED', True),
                  patch.object(player.time, 'sleep')):
            p.start()
            self.addCleanup(p.stop)

    def test_waiting_play_does_not_return_until_finished(self):
        states = iter(['PLAYING', 'BUFFERING', 'IDLE'])
        def update():
            self.media.status.player_state = next(states)
            self.media.status.idle_reason = 'FINISHED'
        self.media.update_status.side_effect = update
        result = self.player.play('http://local/line.wav', self.task['id'], wait=True, duration=2)
        self.assertTrue(result['played'])
        self.assertEqual(self.media.update_status.call_count, 3)
        self.media.play_media.assert_called_once()

    def test_cancel_stops_current_sentence_without_restarting_it(self):
        self.media.update_status.side_effect = lambda: self.store.cancel(self.task['id'])
        with self.assertRaises(TaskCancelled):
            self.player.play('http://local/line.wav', self.task['id'], wait=True, duration=2)
        self.media.stop.assert_called_once()
        self.media.play_media.assert_called_once()

    def test_another_content_item_is_not_mistaken_for_completion(self):
        self.media.update_status.side_effect = lambda: setattr(self.media.status, 'content_id', 'another-url')
        with self.assertRaisesRegex(RuntimeError, 'was replaced'):
            self.player.play('http://local/line.wav', self.task['id'], wait=True, duration=2)
        self.media.play_media.assert_called_once()



class SpeakerSelectionTests(unittest.TestCase):
    def setUp(self):
        saved = dict(player._PLAYERS)
        self.addCleanup(lambda: (player._PLAYERS.clear(), player._PLAYERS.update(saved)))

    def test_default_speaker_is_the_module_player(self):
        self.assertIs(player.player_for(None), player.PLAYER)
        self.assertIs(player.player_for("  "), player.PLAYER)

    def test_addresses_connect_directly_and_names_use_discovery(self):
        by_address = player.player_for("192.0.2.11")
        self.assertEqual((by_address.host, by_address.name), ("192.0.2.11", None))
        by_name = player.player_for("Room speaker")
        self.assertEqual((by_name.host, by_name.name), (None, "Room speaker"))
        # One connection per speaker, reused.
        self.assertIs(player.player_for("192.0.2.11"), by_address)

    def test_direct_connection_uses_the_speakers_own_identity(self):
        cast = Mock()
        speaker = player._Player(host="192.0.2.11")
        identity = (player.uuid.UUID("fb42f337-8f67-843d-bfac-4a8b0ca8bc5d"), None, "Room speaker")
        with patch.object(player, "_describe", return_value=identity), \
                patch("pychromecast.get_chromecast_from_host", return_value=cast) as connect, \
                patch("pychromecast.get_chromecasts") as discover:
            self.assertIs(speaker._connect(), cast)
        connect.assert_called_once()
        self.assertEqual(connect.call_args.args[0], ("192.0.2.11", 8009, *identity))
        discover.assert_not_called()
        cast.wait.assert_called_once()

    def test_describe_falls_back_when_the_speaker_cannot_be_asked(self):
        with patch.object(player.urllib.request, "urlopen", side_effect=OSError("down")):
            identity, model, name = player._describe("192.0.2.11")
        self.assertEqual(identity, player.uuid.uuid5(player.uuid.NAMESPACE_DNS, "192.0.2.11"))
        self.assertEqual((model, name), (None, "192.0.2.11"))


if __name__ == '__main__':
    unittest.main()
