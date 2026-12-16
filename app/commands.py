"""Ask what voice commands were run, from the in-memory command log.

    what was my last command / what were my last three commands
    what commands did I run in the last five minutes / command history

The log (skills.recent_commands) holds commands that did something: timers,
volume, forget, compact. Questions such as "what time is it" are not logged.
It is kept in memory only, apart from the model's conversation history, so it
never reaches the model or its summaries, and a restart clears it.
"""

import re
import time

from . import skills, speech
from .speech import say_duration
from .timers import parse_duration

DEFAULT_COUNT = 5
MAX_SPOKEN = 10
_FEW = {"few": 3, "couple of": 2, "couple": 2}


def _ago(seconds: float) -> str:
    if seconds < 60:
        return "just now"
    return f"{say_duration(round(seconds / 60) * 60)} ago"


def _say_span(seconds: float) -> str:
    """ "hour" rather than "one hour", as in "the last hour"."""
    return {60: "minute", 3600: "hour", 86400: "day"}.get(int(seconds), None) or say_duration(seconds)


def describe(entry) -> str:
    """What a command did, in words: its spoken reply, or what was said when the
    reply alone says nothing ("Okay.")."""
    if entry["skill"] == "forget":
        return "cleared the conversation"
    reply = re.sub(r"^(okay|ok|done)[,.!]?\s*", "", entry["reply"].strip(), flags=re.IGNORECASE)
    reply = reply.rstrip(" .!")
    if reply:
        return reply[0].lower() + reply[1:] if not reply[:2].isupper() else reply
    heard = re.sub(r"^((ok|okay|hey|hi) )?google ", "", skills.normalize(entry["heard"]))
    return f"you said {heard}"


def _count(text):
    if not text:
        return None
    text = text.strip()
    if text in _FEW:
        return _FEW[text]
    digits = speech.digits(f" {text} ").strip()
    return int(digits) if digits.isdigit() else None


def _span(text):
    """Seconds for "5 minutes", "hour", "half an hour"."""
    if not text:
        return None
    text = re.sub(r"^(the )?(last|past) ", "", text.strip())
    seconds = parse_duration(text)
    if seconds is None and re.fullmatch(r"(second|minute|hour|day)", text):
        seconds = parse_duration(f"1 {text}") if text != "day" else 86400
    return seconds


_N = r"(?P<{}>\w+|few|couple of)"
_SINCE = r"(?: (?:in|from|over|during|within) the (?:last|past) (?P<{}>.+))"
_VERBS = r"(?:did i (?:run|use|give|say|do)|have i (?:run|used|given|said)|were (?:run|used|executed)|ran)"

PATTERN = (
    r"what (?:was|is) (?:my|the) (?:last|latest|most recent|previous) command"
    r"|what (?:were|are) (?:my|the) (?:last|latest|most recent|recent|previous)"
    + f"(?: {_N.format('n')})? commands" + _SINCE.format("span") + "?"
    + r"|(?:what|which) commands " + _VERBS + "?" + _SINCE.format("span2")
    + r"|(?:list|show|tell|read)(?: me)? (?:my |the )?(?:last |latest |recent )?"
    + f"(?:{_N.format('n2')} )?commands" + _SINCE.format("span3") + "?"
    + r"|(?:(?:what's|what is) )?(?:my |the )?command history" + _SINCE.format("span4") + "?"
    + r"|(?:what|which) commands " + _VERBS + r"(?: recently)?"
)


@skills.skill("command_history", PATTERN, log=False, priority=skills.INFO + 10)
def _history(match, text):
    groups = {key: value for key, value in match.groupdict().items() if value}
    spoken = skills.normalize(text)
    span_text = next((groups[key] for key in ("span", "span2", "span3", "span4") if key in groups), None)
    seconds = _span(span_text)
    if span_text and seconds is None:
        return None  # Not a time span after all; let the model have it.
    count = _count(groups.get("n") or groups.get("n2"))
    if (groups.get("n") or groups.get("n2")) and count is None:
        return None
    if count is None and seconds is None:
        count = 1 if re.search(r"(last|latest|most recent|previous) command$", spoken) else DEFAULT_COUNT
    entries = skills.recent_commands(count=count, seconds=seconds)
    if not entries:
        if seconds is not None:
            return f"No commands in the last {_say_span(seconds)}."
        return "I haven't run any commands since I started."
    return _speak(entries, count, seconds)


def _speak(entries, count, seconds):
    now = time.time()
    spoken = entries[-MAX_SPOKEN:]
    lines = [f"{_ago(now - entry['at']).capitalize()}, {describe(entry)}." for entry in reversed(spoken)]
    if len(entries) == 1 and count == 1:
        head = "Your last command:"
    elif seconds is not None:
        head = (f"{speech.words(len(entries)).capitalize()} command{'' if len(entries) == 1 else 's'}"
                f" in the last {_say_span(seconds)}, newest first:")
    else:
        head = f"Your last {speech.words(len(entries))} command{'' if len(entries) == 1 else 's'}, newest first:"
    more = len(entries) - len(spoken)
    tail = [f"And {speech.words(more)} more before that."] if more else []
    return " ".join([head, *lines, *tail])
