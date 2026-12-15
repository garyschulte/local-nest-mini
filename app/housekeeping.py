"""Delete what the assistant needs only for a while, so /data doesn't grow forever.

- reply audio (tts/reply-*) after TTS_KEEP_HOURS (6): long after Cast and the
  monitor's replay are done with it;
- per-turn request captures (streams/*-req.bin) after CAPTURE_KEEP_DAYS (7),
  except owned-device captures with a matching -resp.bin, which the S3 server
  replays and the capture tools read;
- pipeline history older than HISTORY_KEEP_DAYS (30);
- logs (logs/*.jsonl) over LOG_MAX_MB (20) are moved to <name>.1, replacing the
  previous one. Writers open the log for each line, so they carry on in a new file.

0 turns a rule off.
"""

import json
import os
from pathlib import Path
import threading
import time

INTERVAL = 600


def _number(name, default):
    try:
        return max(0.0, float(os.environ.get(name, default)))
    except ValueError:
        return float(default)


def _remove_older(paths, cutoff, keep=lambda path: False):
    removed = 0
    for path in paths:
        try:
            if path.stat().st_mtime < cutoff and not keep(path):
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def sweep(data_dir: Path, tts_dir: Path, history=None, now=None) -> dict:
    """One pass; returns what it did, by kind."""
    now = time.time() if now is None else now
    done = {}
    hours = _number("TTS_KEEP_HOURS", "6")
    if hours:
        done["tts"] = _remove_older(tts_dir.glob("reply-*"), now - hours * 3600)
    days = _number("CAPTURE_KEEP_DAYS", "7")
    if days:
        done["captures"] = _remove_older(
            (data_dir / "streams").glob("*-req.bin"), now - days * 86400,
            keep=lambda path: path.with_name(path.name.replace("-req.bin", "-resp.bin")).exists())
    days = _number("HISTORY_KEEP_DAYS", "30")
    if days and history is not None:
        try:
            done["history"] = history.prune(now - days * 86400)
        except Exception as exc:  # A locked or damaged database must not stop the sweeper.
            done["history_error"] = str(exc)[-300:]
    limit = _number("LOG_MAX_MB", "20") * 1024 * 1024
    if limit:
        rotated = 0
        for log in (data_dir / "logs").glob("*.jsonl"):
            try:
                if log.stat().st_size > limit:
                    os.replace(log, log.with_name(log.name + ".1"))
                    rotated += 1
            except OSError:
                continue
        done["logs"] = rotated
    return done


def start(data_dir: Path, tts_dir: Path, history=None, interval=INTERVAL):
    def run():
        while True:
            done = sweep(Path(data_dir), Path(tts_dir), history)
            if any(done.values()):
                print(json.dumps({"kind": "housekeeping", **done}), flush=True)
            time.sleep(interval)

    thread = threading.Thread(target=run, name="housekeeping", daemon=True)
    thread.start()
    return thread
