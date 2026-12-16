"""Structured logging: one JSON object per line on stdout.

Imports no other app module, so anything (including the mitmproxy addon) may use it.
"""
import json
from datetime import datetime, timezone


def event(kind, /, **fields):
    """Print {"kind": kind, **fields} as one JSON line."""
    print(json.dumps({"kind": kind, **fields}), flush=True)


def failure(kind, exc, /, *, limit=500, **fields):
    """An event for a caught exception: its message, trimmed to the last `limit` characters, goes last as `error`."""
    event(kind, **fields, error=str(exc)[-limit:])


def journal(path, kind, /, *, ensure_ascii=True, tolerant=False, **fields):
    """A timestamped event, appended to the JSONL file at `path` and printed.

    tolerant=True creates the file's directory and ignores errors writing it."""
    line = json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), kind=kind, **fields),
                      ensure_ascii=ensure_ascii)
    if tolerant:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as out:
                out.write(line + "\n")
        except OSError:
            pass
    else:
        with path.open("a") as out:
            out.write(line + "\n")
    print(line, flush=True)
