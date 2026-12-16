"""Server-side end-of-utterance detection for live Nest S3 voice turns.

The Nest does not end a query by itself: in every owned-device Google capture
the server sends the end-of-utterance event (1253625.2.1 = 3) shortly after
speech stops, and only then does the client stop recording and send its
end-of-audio frame. Google closed a follow-on turn with no speech after 5 s.
Without that event the Nest keeps listening until a long device fallback.

This is a deliberately simple energy endpointer over the decoded query audio.
The noise floor is estimated per turn, because the microphone gain differs a
lot between wake-word turns (~-40 dBFS) and follow-on turns (~-58 dBFS).
"""

from __future__ import annotations

import array
import math
import subprocess

from . import config
from .config import env_float

RATE = 16000
FRAME = RATE // 10  # 100 ms



@config.on_change
def _settings():
    """The S3_* listening settings; rerun when the live settings file changes."""
    global SILENCE, NO_SPEECH, MAX_UTTERANCE, MARGIN_DB, BELOW_PEAK_DB
    SILENCE = env_float("S3_ENDPOINT_SILENCE", 1.8)
    NO_SPEECH = env_float("S3_NO_SPEECH", 5.0)
    MAX_UTTERANCE = env_float("S3_MAX_UTTERANCE", 12.0)
    MARGIN_DB = env_float("S3_SPEECH_MARGIN_DB", 12.0)
    # Sound this far below the speaker's loudest is background, not speech; 0 disables.
    BELOW_PEAK_DB = env_float("S3_SPEECH_BELOW_PEAK_DB", 18.0)


_settings()
MIN_SPEECH = 0.2
MIN_AUDIO = 0.5

SPEECH_END = "speech_end"
NO_SPEECH_DETECTED = "no_speech"
MAX_LENGTH = "max_length"


def decode_pcm(flac: bytes) -> bytes:
    """Decode a (possibly still growing) FLAC stream to mono 16 kHz s16le."""
    if not flac:
        return b""
    result = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-threads", "1", "-filter_threads", "1", "-i", "pipe:0", "-ac", "1", "-ar", str(RATE),
         "-f", "s16le", "pipe:1"],
        input=flac, capture_output=True, timeout=10)
    return result.stdout[:len(result.stdout) // 2 * 2]


def frame_levels(pcm: bytes) -> list[float]:
    samples = array.array("h")
    samples.frombytes(pcm)
    levels = []
    for start in range(0, len(samples) - FRAME + 1, FRAME):
        chunk = samples[start:start + FRAME]
        rms = math.sqrt(sum(x * x for x in chunk) / FRAME) / 32768
        levels.append(20 * math.log10(max(rms, 1e-6)))
    return levels


class LevelMeter:
    """frame_levels of a growing recording, measuring only the frames not seen yet.

    Decoding a FLAC prefix always yields the same leading samples, so levels
    already computed stay valid; a shorter recording means a new one began.
    """

    def __init__(self):
        self.levels = []

    def update(self, pcm: bytes) -> list[float]:
        done = len(self.levels) * FRAME * 2
        if len(pcm) < done:
            self.levels, done = [], 0
        self.levels.extend(frame_levels(pcm[done:]))
        return self.levels


def _sustained(active, need):
    """Keep only runs of at least `need` consecutive active frames."""
    kept = [False] * len(active)
    start = None
    for index, value in enumerate([*active, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= need:
                kept[start:index] = [True] * (index - start)
            start = None
    return kept


def threshold(levels, margin_db=None, below_peak_db=None):
    """Level a frame must exceed to count as speech.

    Above the turn's noise floor by margin_db, and within below_peak_db of the
    loudest sustained (200 ms) sound, so background noise well below the
    speaker's own voice -- a TV, a fan -- does not keep the turn open.
    """
    margin_db = MARGIN_DB if margin_db is None else margin_db
    below_peak_db = BELOW_PEAK_DB if below_peak_db is None else below_peak_db
    floor = sorted(levels)[len(levels) // 10]
    level = floor + margin_db
    if len(levels) >= 2 and below_peak_db > 0:
        peak = max(min(a, b) for a, b in zip(levels, levels[1:]))
        level = max(level, peak - below_peak_db)
    return level


def speech_frames(levels, margin_db=None, below_peak_db=None):
    """Frames in sustained (MIN_SPEECH) sound above threshold()."""
    if not levels:
        return []
    level = threshold(levels, margin_db, below_peak_db)
    need = max(1, round(MIN_SPEECH / (FRAME / RATE)))
    return _sustained([value > level for value in levels], need)


def decide(levels: list[float], silence=None, no_speech=None, max_utterance=None,
           margin_db=None, below_peak_db=None):
    """Return (decision or None, end time in seconds of audio)."""
    silence = SILENCE if silence is None else silence
    no_speech = NO_SPEECH if no_speech is None else no_speech
    max_utterance = MAX_UTTERANCE if max_utterance is None else max_utterance
    step = FRAME / RATE
    duration = len(levels) * step
    if duration < MIN_AUDIO:
        return None, duration
    speech = speech_frames(levels, margin_db, below_peak_db)
    if not any(speech):
        if duration >= no_speech:
            return NO_SPEECH_DETECTED, duration
        return None, duration
    last = max(index for index, active in enumerate(speech) if active)
    speech_end = (last + 1) * step
    if duration - speech_end >= silence:
        return SPEECH_END, speech_end
    if duration >= max_utterance:
        return MAX_LENGTH, duration
    return None, duration
