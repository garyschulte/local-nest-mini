import unittest
import unittest.mock
from pathlib import Path

from app import endpoint
from app.s3_audio import _audio_segments, has_wake_audio, is_noise_transcript

FLOOR, SPEECH = -41.0, -18.0


def levels(*parts):
    out = []
    for level, seconds in parts:
        out += [level] * round(seconds * 10)
    return out


class EndpointDecisionTest(unittest.TestCase):
    def test_waits_while_speaking_and_through_short_pauses(self):
        self.assertIsNone(endpoint.decide(levels((FLOOR, 1.5), (SPEECH, 2)))[0])
        # 1.6 s mid-phrase pause, as in the live Russian query.
        self.assertIsNone(endpoint.decide(levels((FLOOR, 1.5), (SPEECH, 2), (FLOOR, 1.6)))[0])

    def test_ends_after_trailing_silence(self):
        decision, at = endpoint.decide(levels((FLOOR, 1.5), (SPEECH, 2), (FLOOR, 1.8)))
        self.assertEqual(decision, endpoint.SPEECH_END)
        self.assertAlmostEqual(at, 3.5)

    def test_gives_up_without_speech(self):
        self.assertIsNone(endpoint.decide(levels((FLOOR, 4.9)))[0])
        self.assertEqual(endpoint.decide(levels((FLOOR, 5)))[0], endpoint.NO_SPEECH_DETECTED)

    def test_caps_continuous_sound(self):
        decision, _ = endpoint.decide(levels((FLOOR, 1.5), (SPEECH, 11)))
        self.assertEqual(decision, endpoint.MAX_LENGTH)

    def test_floor_adapts_to_quiet_follow_on_gain(self):
        decision, at = endpoint.decide(levels((-59, 1.5), (-33, 0.5), (-59, 1.8)))
        self.assertEqual((decision, at), (endpoint.SPEECH_END, 2.0))


class LevelMeterTest(unittest.TestCase):
    def test_growing_audio_is_measured_once_and_matches_a_full_pass(self):
        import array, math
        samples = array.array("h", (int(8000 * math.sin(i / 7)) if 4000 < i < 20000 else 0
                                    for i in range(32000)))
        pcm = samples.tobytes()
        meter = endpoint.LevelMeter()
        with unittest.mock.patch.object(endpoint, "frame_levels", wraps=endpoint.frame_levels) as levels:
            for end in (6500, 19000, 32000):  # partial frames are finished on a later pass
                meter.update(pcm[:end * 2])
        self.assertEqual(meter.levels, endpoint.frame_levels(pcm))
        self.assertLess(sum(len(call.args[0]) for call in levels.call_args_list), len(pcm) + 2 * endpoint.FRAME * 2)

    def test_a_shorter_recording_starts_over(self):
        meter = endpoint.LevelMeter()
        meter.update(b"\x00\x10" * 8000)
        self.assertEqual(len(meter.update(b"\x00\x10" * 3200)), 2)


class TranscriptFilterTest(unittest.TestCase):
    def test_brief_background_sounds_do_not_hold_the_turn_open(self):
        # A Nest Audio turn: "set volume to 50 percent", then room noise at
        # -30..-40 dBFS that used to keep the turn open to the 12 s cap.
        heard = [float(x) for x in (
            "-14 -29 -16 -14 -22 -32 -28 -22 -27 -24 -23 -26 -23 -29 -35 -32 -36 -38 -29 -36 "
            "-39 -37 -42 -42 -42 -44 -44 -45 -44 -45 -47 -51 -52 -50 -38 -45 -40 -35 -32 -30 "
            "-33 -36 -37 -32 -40 -47 -48 -50 -51 -47 -34 -35 -40 -29 -35 -44 -48 -47 -48 -37 "
            "-36 -35 -36 -40 -45 -48 -49 -34 -40 -39 -42 -34 -40 -35 -30 -38 -39 -35 -35 -33 "
            "-38 -37 -37 -39 -38 -42 -41 -37 -35 -34 -31 -38 -37 -40 -39 -42 -36 -37 -38 -37 "
            "-33 -36 -41 -39 -34 -35 -40 -41 -39 -39 -39 -29 -37 -41 -40 -41 -43 -40 -41 -41").split()]
        for count in range(2, len(heard) + 1, 2):
            decision, at = endpoint.decide(heard[:count])
            if decision:
                break
        self.assertEqual(decision, endpoint.SPEECH_END)
        self.assertLessEqual(count / 10, 3.4)

    def test_steady_noise_well_below_the_voice_is_not_speech(self):
        # A TV 20 dB under the speaker, but 15 dB over the room's quietest moments.
        decision, at = endpoint.decide(levels((-60, 0.5), (-20, 1.5), (-40, 1.8)))
        self.assertEqual(decision, endpoint.SPEECH_END)
        self.assertAlmostEqual(at, 2.0)
        # The same noise without a louder voice to compare against still counts.
        self.assertIsNone(endpoint.decide(levels((-60, 0.5), (-40, 1.5), (-40, 1.8)),
                                          below_peak_db=0)[0])

    def test_a_single_loud_frame_is_not_speech(self):
        quiet = levels((FLOOR, 1.5), (SPEECH, 2), (FLOOR, 1.0))
        decision, _ = endpoint.decide([*quiet, SPEECH, *levels((FLOOR, 0.8))])
        self.assertEqual(decision, endpoint.SPEECH_END)

    def test_noise_transcripts(self):
        for text in ("", "おい", "...", "Thank you.", "you", "Продолжение следует..."):
            self.assertTrue(is_noise_transcript(text), text)
        for text in ("Hello?", "What's the weather tomorrow?", "Play some jazz."):
            self.assertFalse(is_noise_transcript(text), text)


STREAMS = Path("data/streams")
# Owned-device captures: (request id, expected decision, max decision time s).
LIVE = [
    ("775d9d88", endpoint.SPEECH_END, 4.0),   # "Hello" after the hotword
    ("f8fd5be7", endpoint.SPEECH_END, 8.5),   # long query with a 1.6 s pause
    ("a8e3be76", endpoint.SPEECH_END, 4.0),   # follow-on with only the chime
]


@unittest.skipUnless(STREAMS.is_dir(), "owned-device captures not present")
class CapturedStreamTest(unittest.TestCase):
    def test_live_captures_end_promptly(self):
        for prefix, expected, deadline in LIVE:
            matches = list(STREAMS.glob(prefix + "*-req.bin"))
            if not matches:
                continue
            body = matches[0].read_bytes()
            query = [audio for kind, audio in _audio_segments(body) if kind == 293101][-1]
            all_levels = endpoint.frame_levels(endpoint.decode_pcm(query))
            for count in range(1, len(all_levels) + 1):
                decision, _ = endpoint.decide(all_levels[:count])
                if decision:
                    break
            with self.subTest(prefix):
                self.assertEqual(decision, expected)
                self.assertLessEqual(count / 10, deadline)
                self.assertEqual(has_wake_audio(body), prefix != "a8e3be76")


if __name__ == "__main__":
    unittest.main()
