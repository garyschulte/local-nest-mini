"""Show what the endpointer heard in saved voice turns.

    python -m app.endpoint_report [data/streams/<flow>-req.bin ...]

With no arguments it reports the newest five saved requests. For each turn it
prints the noise floor and threshold it used, when it would have ended the
turn, and one character per 100 ms frame: '#' counts as speech, '+' is above
the threshold but too brief to count, '.' is quiet.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from app import endpoint
from app.s3_audio import extract_query_audio

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))


def replay(levels):
    """Re-run the live decision every 200 ms, as nest-s3 does."""
    step = 2
    for count in range(step, len(levels) + step, step):
        decision, at = endpoint.decide(levels[:count])
        if decision:
            return decision, at, count / 10
    return None, None, len(levels) / 10


def report(path: Path):
    audio = extract_query_audio(path.read_bytes())
    if not audio:
        print(f"{path.name}: no query audio")
        return
    levels = endpoint.frame_levels(endpoint.decode_pcm(audio))
    if not levels:
        print(f"{path.name}: audio did not decode")
        return
    ordered = sorted(levels)
    floor = ordered[len(levels) // 10]
    threshold = endpoint.threshold(levels)
    speech = endpoint.speech_frames(levels)
    decision, at, decided = replay(levels)
    print(f"{path.name}: {len(levels) / 10:.1f}s of audio")
    print(f"  levels dBFS: min {ordered[0]:.1f}  p10 {floor:.1f}  median {ordered[len(levels) // 2]:.1f}"
          f"  p90 {ordered[len(levels) * 9 // 10]:.1f}  max {ordered[-1]:.1f}")
    print(f"  speech threshold {threshold:.1f} (floor + {endpoint.MARGIN_DB:g} dB,"
          f" or {endpoint.BELOW_PEAK_DB:g} dB under the loudest sound)")
    if decision:
        print(f"  decision: {decision} at {decided:.1f}s (speech ended {at:.1f}s)")
    else:
        print("  decision: none (the Nest closed the turn first)")
    for start in range(0, len(levels), 50):
        marks = "".join("#" if speech[index] else "+" if levels[index] > threshold else "."
                        for index in range(start, min(start + 50, len(levels))))
        print(f"  {start / 10:5.1f}s {marks}")
    print("  per-frame dBFS:", " ".join(f"{level:.0f}" for level in levels))
    print()


def main(argv):
    paths = [Path(arg) for arg in argv]
    if not paths:
        paths = sorted((DATA_DIR / "streams").glob("*-req.bin"),
                       key=lambda item: item.stat().st_mtime)[-5:]
    if not paths:
        print(f"no saved requests in {DATA_DIR / 'streams'}")
        return 1
    for path in paths:
        report(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
