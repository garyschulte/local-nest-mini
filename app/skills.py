"""Voice commands answered locally, without asking the language model.

A skill claims whole utterances. Matching is deliberately strict: the
normalised transcript must match a pattern in full, so "forget this
conversation" is a command while "how do I forget a wifi network" is not.
Speech recognition drops punctuation and varies in casing, so normalisation
lowercases, strips punctuation and collapses whitespace before matching.

Register from any module:

    from app import skills

    @skills.skill("weather", r"(what's|what is) the weather( like)?( today)?")
    def weather(match, text):
        return "It is sixteen degrees and cloudy."

The handler returns the words to speak, or None to decline and let the model
answer after all. Set record=False for commands whose exchange should not
join the conversation history.

Modules named in SKILL_MODULES (comma separated) are imported at start-up, so
skills can live outside this package.

A skill can also speak later, unprompted, with skills.announce(text) — for
timers and alarms. That goes out over Cast, so it needs PLAYER_ENABLED=1.
"""

import contextvars
import importlib
import json
import os
import re
import unicodedata

_SKILLS = []
_ANNOUNCER = None
_SPEAKER = contextvars.ContextVar("speaker", default=None)


def log_failure(name, exc) -> None:
    print(json.dumps({"kind": "skill_failed", "skill": name, "error": str(exc)[-500:]}), flush=True)


def current_speaker():
    """Address of the speaker the current command came from, if known.

    Known for voice turns (nest-s3 recovers it from the proxy); None for HTTP
    requests that did not say, in which case act on the default speaker.
    """
    return _SPEAKER.get()


def set_announcer(function) -> None:
    """Installed by the server; skills must not import app.server themselves."""
    global _ANNOUNCER
    _ANNOUNCER = function


def announce(text, *, speaker=None, lang="en"):
    """Speak on a speaker without being asked. Raises if Cast is unavailable."""
    if _ANNOUNCER is None:
        raise RuntimeError("no announcer installed; Cast playback is not set up")
    return _ANNOUNCER(text, lang, speaker)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", (text or "").strip().lower())
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def register(name, pattern, handler, *, record=True) -> None:
    """Claim utterances fully matching pattern. Earlier registrations win."""
    _SKILLS.append((name, re.compile(pattern), handler, record))


def skill(name, pattern, *, record=True):
    def decorate(handler):
        register(name, pattern, handler, record=record)
        return handler
    return decorate


def clear() -> None:
    _SKILLS.clear()


def names() -> list:
    return [name for name, _pattern, _handler, _record in _SKILLS]


def handle(text: str, speaker=None):
    """Return (name, reply, record) for the first skill that answers."""
    token = _SPEAKER.set(speaker)
    try:
        return _dispatch(text)
    finally:
        _SPEAKER.reset(token)


def _dispatch(text: str):
    spoken = normalize(text)
    if not spoken:
        return None
    # Politeness and wake-word remnants should not defeat an exact match.
    spoken = re.sub(r"^(ok |okay |hey |hi |google |please |could you |can you |would you )+", "", spoken)
    spoken = re.sub(r"\s+please$", "", spoken)
    for name, pattern, handler, record in _SKILLS:
        match = pattern.fullmatch(spoken)
        if not match:
            continue
        try:
            reply = handler(match, text)
        except Exception as exc:
            log_failure(name, exc)
            continue
        if reply is None:
            continue  # The skill declined; let the model answer.
        print(json.dumps({"kind": "skill_handled", "skill": name}), flush=True)
        return name, str(reply), record
    return None


def load_modules(names_text=None) -> None:
    for module in (names_text if names_text is not None
                   else os.environ.get("SKILL_MODULES", "")).split(","):
        module = module.strip()
        if not module:
            continue
        try:
            importlib.import_module(module)
        except Exception as exc:
            print(json.dumps({"kind": "skill_module_failed", "module": module,
                              "error": str(exc)[-500:]}), flush=True)
