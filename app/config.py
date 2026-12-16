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

Only the standard library is imported here, so any module can use it.
"""

from __future__ import annotations

import os
from pathlib import Path

TRUTHY = frozenset({"1", "true", "yes", "on"})
FALSY = frozenset({"0", "false", "no", "off"})
DEFAULT_DATA_DIR = "data"


def env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None else value.strip()


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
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
        value = int(os.environ.get(name, "").strip())
    except ValueError:
        value = default
    return _clamp(value, low, high)


def env_float(name: str, default: float, low: float | None = None,
              high: float | None = None) -> float:
    try:
        value = float(os.environ.get(name, "").strip())
    except ValueError:
        value = default
    return _clamp(value, low, high)


def env_path(name: str, default) -> Path:
    return Path(env_str(name) or default)


def data_dir() -> Path:
    """Where runtime state lives (DATA_DIR)."""
    return env_path("DATA_DIR", DEFAULT_DATA_DIR)
