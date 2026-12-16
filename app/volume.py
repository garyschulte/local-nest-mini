"""Speaker volume by voice, handled locally without the language model.

    volume half / volume 40 percent / set the volume to 4 / volume max
    volume up / turn it down / a bit louder / quieter
    mute / unmute
    what's the volume

Levels: named ("half", "max", "minimum"), percentages, or Google's own 1-10
scale, so "volume 4" means 40 percent and "volume 40" means 40 percent. A
number up to 10 without "percent" is read on the 1-10 scale.

The change goes to the speaker that heard the command (see
skills.current_speaker), or the default speaker when that is not known. It is
the speaker's own volume, so its spoken replies follow it too.
"""

import re

from . import player, skills, speech

STEP = 0.1
BIG_STEP = 0.2
NAMED = {
    "half": 0.5, "halfway": 0.5, "half way": 0.5, "medium": 0.5,
    "max": 1.0, "maximum": 1.0, "full": 1.0, "full blast": 1.0, "all the way up": 1.0,
    "min": 0.1, "minimum": 0.1, "lowest": 0.1, "low": 0.3, "high": 0.8,
    "quarter": 0.25, "a quarter": 0.25, "three quarters": 0.75,
}


def parse_level(text):
    """0..1 for a spoken level, or None if it is not one."""
    plain = re.sub(r"\s+", " ", (text or "").lower().replace("-", " ")).strip()
    if plain in NAMED:  # before digits, or "three quarters" becomes "3 quarters"
        return NAMED[plain]
    words = re.sub(r"\s+", " ", speech.digits(f" {plain} ")).strip()
    words = re.sub(r"\s*(?:per cent|percent)$", " percent", words)
    match = re.fullmatch(r"(\d+(?:\.\d+)?)( percent)?", words)
    if not match:
        return None
    number = float(match.group(1))
    if match.group(2):
        level = number / 100
    elif number <= 10:
        level = number / 10      # Google's 1-10 scale
    else:
        level = number / 100
    return level if 0 <= level <= 1 else None


def say_level(level):
    return f"{speech.words(int(round(level * 100)))} percent"


def _speaker():
    return player.player_for(skills.current_speaker())


def _unavailable():
    if not player.ENABLED:
        return "I can't change the volume, because Cast control is turned off."
    return None


def _apply(change):
    problem = _unavailable()
    if problem:
        return problem
    try:
        return change(_speaker())
    except Exception as exc:  # A reachable answer beats the model inventing one.
        skills.log_failure("volume", exc)
        return "I couldn't reach the speaker to change its volume."


# Anything before "volume" is allowed ("I want the volume at 40 percent"); a
# level that does not parse declines, so "turn the volume up" falls through.
@skills.skill("volume_set",
              r"(?:.*? )?(?:the )?volume(?: level)?(?: to| at)? (?P<level>.+)",
              priority=skills.VOLUME)
# A bare percentage is a volume command whose start was clipped ("to 65 percent").
@skills.skill("volume_set_clipped", r"(?:to |at )?(?P<level>\S+(?: \S+)? percent)",
              priority=skills.VOLUME)
def _set(match, text):
    level = parse_level(match.group("level"))
    if level is None:
        return None  # "volume up" and friends are handled below.
    return _apply(lambda speaker: f"Volume {say_level(speaker.set_volume(level))}.")


_AMOUNT = r"(?: (?P<amount>a (?:bit|little|lot)|a little bit|much))?"


@skills.skill("volume_step",
              r"(?:turn |crank )?(?:the )?volume (?P<dir>up|down)" + _AMOUNT
              + r"|(?:turn|crank) (?:it |that |the sound |the music )?(?P<dir2>up|down)"
              + _AMOUNT.replace("amount>", "amount2>")
              + r"|(?:make it |be |speak |talk )?(?P<amount3>a (?:bit|little|lot) |a little bit |much )?"
                r"(?P<cmp>louder|quieter|softer)",
                priority=skills.VOLUME)
def _step(match, text):
    groups = match.groupdict()
    up = (groups["dir"] or groups["dir2"]) == "up" or groups["cmp"] == "louder"
    amount = (groups["amount"] or groups["amount2"] or groups["amount3"] or "").strip()
    step = BIG_STEP if amount in ("a lot", "much") else STEP

    def change(speaker):
        level, _muted = speaker.volume()
        return f"Volume {say_level(speaker.set_volume((level or 0) + (step if up else -step)))}."
    return _apply(change)


@skills.skill("volume_mute",
              r"(?P<action>mute|unmute)(?: (?:the )?(?:speaker|volume|sound|audio))?",
              priority=skills.VOLUME)
def _mute(match, text):
    muted = match.group("action") == "mute"
    return _apply(lambda speaker: (speaker.set_muted(muted), "Muted." if muted else "Unmuted.")[1])


@skills.skill("volume_query",
              r"what(?:'s| is)(?: the)?(?: current)? volume(?: level| set to| at)?"
              r"|how loud is it|what volume is it(?: at| set to)?", log=False,
              priority=skills.VOLUME)
def _query(match, text):
    def report(speaker):
        level, muted = speaker.volume()
        return f"Muted, at {say_level(level or 0)}." if muted else f"The volume is {say_level(level or 0)}."
    return _apply(report)
