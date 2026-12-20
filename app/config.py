"""Typed readers for settings in the environment: the one way app code reads them.

Each reader looks the variable up when it is called. A module that wants a
fixed value builds a module-level constant with it at import; code that must
follow later changes (tests patch os.environ) calls it at the point of use.

    env_str(name, default="")    The value with surrounding whitespace removed;
                                 default only when the variable is unset. Set
                                 but empty stays "" (e.g. NEWS_FEEDS= turns the
                                 news off).
    env_bool(name, default)      True for 1/true/yes/on, False for
                                 0/false/no/off (any case). Unset, empty or
                                 anything else gives default.
    env_int(name, default, low=None, high=None)
    env_float(name, default, low=None, high=None)
                                 The number, or default when unset, empty or
                                 not a number; the result is then clamped to
                                 low/high where given.
    env_path(name, default)      A Path; default when unset or empty.

Shared settings:

    data_dir()                   DATA_DIR, default "data" (relative to the
                                 working directory). Containers and the host
                                 scripts always set it; the default serves
                                 local runs and tests without needing root.

Settings:

    Secrets live in .env; every other setting in config/settings.env. Compose
    loads both into each container's environment when it creates it, so any
    name there applies after "docker compose up -d" (no rebuild).

    The names in LIVE also apply while the services run: the file
    (SETTINGS_FILE, default /app/config/settings.env; compose mounts ./config
    at /app/config) overrides the environment for them. watch() rereads it
    when it changes; on_change(fn) registers a function that rebuilds a
    module's constants from the readers above, and runs it after each change.
    A changed name not in LIVE is logged as pending until "up -d".

Only the standard library is imported here, so any module can use it.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time

TRUTHY = frozenset({"1", "true", "yes", "on"})
FALSY = frozenset({"0", "false", "no", "off"})
DEFAULT_DATA_DIR = "data"
DEFAULT_SETTINGS_FILE = "/app/config/settings.env"

# Settings the running services pick up from the settings file without "up -d". Each is read at
# the point of use, or by a module's on_change function.
LIVE = frozenset({
    # Language model (the key stays in .env)
    "LLM_BASE_URL", "LLM_MODEL", "LLM_API", "LLM_CONTEXT_WINDOW", "LLM_REASONING_EFFORT",
    # Web search (the key stays in .env)
    "WEB_SEARCH", "WEB_TOOL_CALLS", "WEB_TOOL_ANNOUNCE",
    "BRAVE_CONTEXT", "BRAVE_CONTEXT_TOKENS", "BRAVE_NEWS", "BRAVE_LOCAL", "BRAVE_RESULTS",
    "BRAVE_LOCAL_RESULTS", "BRAVE_LOCAL_RADIUS", "BRAVE_COUNTRY", "BRAVE_LANGUAGE", "BRAVE_TIMEOUT",
    # Conversation memory
    "HISTORY_LIMIT", "HISTORY_KEEP", "HISTORY_IDLE_SECONDS", "HISTORY_IDLE_ACTION",
    "HISTORY_SUMMARY",
    # Listening (nest-s3)
    "S3_ENDPOINT_SILENCE", "S3_NO_SPEECH", "S3_MAX_UTTERANCE", "S3_SPEECH_MARGIN_DB",
    "S3_SPEECH_BELOW_PEAK_DB", "S3_SILENCE",
    # Speech in and out
    "PIPER_VOICE", "SKILL_VOICE", "SKILL_PITCH", "NATIVE_BITRATE",
    "STT_BEAM_SIZE", "STT_BEST_OF", "WHISPER_SERVER_TIMEOUT",
    # Music and news
    "PANDORA_AUDIO", "PANDORA_TIMEOUT", "MUSIC_RESUME_GUARD", "MUSIC_HOLD_SECONDS",
    "DLNA_URL", "DLNA_TIMEOUT", "LIBRARY_REFRESH_HOURS", "NEWS_FEEDS", "NEWS_TIMEOUT",
    # Weather
    "WEATHER_LOCATION", "WEATHER_LATITUDE", "WEATHER_LONGITUDE", "WEATHER_UNITS",
    "WEATHER_TIMEOUT", "WEATHER_CACHE_MINUTES",
    # Timers and alarms
    "TIMER_ALARM_SECONDS", "REMINDER_ALARM_SECONDS", "TIMER_GRACE_SECONDS", "TIMER_SPEAKERS",
    # Housekeeping and the command log
    "TTS_KEEP_HOURS", "CAPTURE_KEEP_DAYS", "HISTORY_KEEP_DAYS", "LOG_MAX_MB",
    "COMMAND_LOG_SIZE", "COMMAND_LOG_HOURS",
})

_overlay = {}  # LIVE name -> value from the settings file
_pending = []  # other names the file changed since start-up
_stamp = None  # the file's (inode, mtime, size) when last read
_listeners = []
_reload_lock = threading.Lock()
_watcher = None


def _raw(name):
    value = _overlay.get(name)
    return os.environ.get(name) if value is None else value


def env_str(name: str, default: str = "") -> str:
    value = _raw(name)
    return default if value is None else value.strip()


def env_bool(name: str, default: bool) -> bool:
    value = (_raw(name) or "").strip().lower()
    if value in TRUTHY:
        return True
    if value in FALSY:
        return False
    return default


def _clamp(value, low, high):
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


def env_int(name: str, default: int, low: int | None = None, high: int | None = None) -> int:
    try:
        value = int((_raw(name) or "").strip())
    except ValueError:
        value = default
    return _clamp(value, low, high)


def env_float(name: str, default: float, low: float | None = None,
              high: float | None = None) -> float:
    try:
        value = float((_raw(name) or "").strip())
    except ValueError:
        value = default
    return _clamp(value, low, high)


def env_path(name: str, default) -> Path:
    return Path(env_str(name) or default)


def data_dir() -> Path:
    """Where runtime state lives (DATA_DIR)."""
    return env_path("DATA_DIR", DEFAULT_DATA_DIR)


# --- The live settings file -------------------------------------------------

def settings_file() -> Path:
    return Path(os.environ.get("SETTINGS_FILE", "").strip() or DEFAULT_SETTINGS_FILE)


def parse_settings(text: str) -> dict:
    """KEY=VALUE lines as in .env: blank lines and # comments skipped, an
    optional "export ", quotes around a value removed, and " #" starting a
    comment after an unquoted (or empty) value. The last line for a name wins."""
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, sep, raw = line.partition("=")
        name, value = name.strip(), raw.strip()
        if not sep or not name.replace("_", "").isalnum():
            continue
        if value.startswith("#") and raw[:1].isspace():
            value = ""  # NAME=   # only a comment
        elif len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[name] = value
    return values


def reload(path=None) -> set:
    """Reread the settings file if it changed; the names whose value changed.

    A missing or unreadable file counts as empty, so every name falls back to
    the environment. Listeners run after any change."""
    global _overlay, _stamp, _pending
    path = Path(path) if path else settings_file()
    with _reload_lock:
        try:
            info = path.stat()
            stamp = (info.st_ino, info.st_mtime_ns, info.st_size)
        except OSError:
            stamp = None
        if stamp == _stamp:
            return set()
        values = {}
        unreadable = None
        if stamp is not None:
            try:
                values = parse_settings(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError) as exc:
                values, unreadable = {}, exc
        _stamp = stamp
        overlay = {name: value for name, value in values.items() if name in LIVE}
        # Read once at start-up: differs from the environment until "up -d".
        pending = sorted(name for name, value in values.items()
                         if name not in LIVE and os.environ.get(name) != value)
        changed = {name for name in set(overlay) | set(_overlay)
                   if overlay.get(name) != _overlay.get(name)}
        _overlay = overlay
        _pending = pending
        listeners = list(_listeners) if changed else []
    from .log import event, failure  # log imports this module
    if unreadable is not None:
        failure("settings_unreadable", unreadable)
    if changed or pending:
        # Names only: values can say where the house is.
        event("settings_reloaded", file=str(path), changed=sorted(changed), pending=pending)
    for listener in listeners:
        try:
            listener()
        except Exception as exc:
            failure("settings_listener_failed", exc)
    return changed


def on_change(listener):
    """Call listener() after the settings file changes. Returns it (a decorator)."""
    _listeners.append(listener)
    return listener


def overridden() -> list:
    """The names the settings file currently sets."""
    return sorted(_overlay)


def pending() -> list:
    """Names the file sets that wait for "docker compose up -d"."""
    return list(_pending)


def watch(interval: float = 2.0) -> None:
    """Check the settings file every interval seconds, in a daemon thread."""
    global _watcher
    if _watcher is not None:
        return

    def run():
        while True:
            time.sleep(interval)
            try:
                reload()
            except Exception:
                pass

    _watcher = threading.Thread(target=run, name="settings-watch", daemon=True)
    _watcher.start()


# Constants that modules build at import already see the file's values.
reload()
