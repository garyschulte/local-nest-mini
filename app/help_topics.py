"""Spoken help: "help" for an overview, "help with timers" for one topic.

Topics are written by hand for listening, not generated from the skill
patterns, so keep them in step when a skill's wording changes. A skill module
outside this package can add its own with help_topics.add(...).

"help with <something>" that is not a topic is left to the model, so "help me
write a poem" still reaches it.
"""

import re

from . import music, news, player, skills, speech, weather, web_tools
from .library import LIBRARY

_TOPICS = {}     # key -> (title, detail: text, or a function returning it)
_HIDDEN = set()  # topics reachable by name but not listed in the overview
_LISTED = {}     # key -> function: whether the overview lists the topic now
_ALIASES = {}    # spoken name -> key


def skill_voice():
    """How built-in command replies sound, following SKILL_PITCH and SKILL_VOICE."""
    if skills.PITCH < 0:
        return "a lower voice"
    if skills.PITCH > 0:
        return "a higher voice"
    if skills.own_voice():
        return "a different voice"
    return None


def add(key, title, detail, aliases=(), *, listed=True):
    """Register a help topic. title is how the overview names it; listed=False
    keeps it out of the overview, for a topic another one points to. listed may
    be a function, asked each time the overview is given."""
    _TOPICS[key] = (title, detail)
    if callable(listed):
        _LISTED[key] = listed
    elif not listed:
        _HIDDEN.add(key)
    for name in (key, title, *aliases):
        _ALIASES[name.lower()] = key


add("timers", "timers and reminders",
    "To start a timer, say set a timer for ten minutes, or set a ten minute timer called pasta. "
    "For a reminder, say remind me in twenty minutes to check the oven. "
    "When one goes off, say Hey Google, stop. "
    "To check on them, ask how much time is left, or what timers do I have. "
    "To cancel, say cancel the pasta timer, or cancel all timers. "
    "A timer rings on the speaker that set it.",
    aliases=("timer", "reminder", "reminders", "alarm", "alarms", "timers and alarms"))
add("volume", "volume",
    "Say volume half, volume forty percent, or volume four, which means forty percent. "
    "Say volume up, turn it down, or a lot louder to change it a step. "
    "Say mute or unmute. Ask what's the volume to hear the level. "
    "It changes the speaker you are talking to.",
    aliases=("sound", "loudness", "mute"))
add("time", "the time and date",
    "Ask what time is it, what's the date, what day is it, what year is it, or what month is it.",
    aliases=("date", "the time", "the date", "time and date", "clock", "day", "dates"))
add("commands", "your command history",
    "Ask what was my last command, what were my last three commands, "
    "or what commands did I run in the last five minutes. "
    "Only commands that did something are kept, for a day, and a restart clears them.",
    aliases=("command history", "recent commands", "last commands", "my commands"))
add("memory", "the conversation memory",
    "I remember our conversation, so follow-up questions work, "
    "and it carries over from one day to the next as a short summary. "
    "To make room without losing what matters, say compact the conversation: "
    "older parts become part of the summary. "
    "That also happens on its own after fifteen minutes of quiet. "
    "Ask how big is the context for its size, what do you remember to hear the summary, "
    "or summarize the conversation for a new one. "
    "Forgetting is different: it erases everything I remember, and can't be undone. "
    "Say help with forget before you use it.",
    aliases=("conversation", "context", "history", "compact", "compaction",
             "summary", "conversation memory", "memory and context"))
add("forget", "forgetting everything",
    "Forget this conversation, start over, reset the context, and new conversation "
    "all erase my memory completely: the conversation, the summary of earlier ones, "
    "and the saved copy. It can't be undone. "
    "Use it only when you really want a clean slate. "
    "To make room without losing anything important, say compact the conversation instead.",
    aliases=("forgetting", "forget everything", "forgetting everything", "reset", "resetting",
             "clear", "clearing", "wipe", "start over", "starting over", "new conversation"),
    listed=False)


# Whether music, weather and news are set up is the owning module's call.
def _music_listed():
    return music.has_account() or LIBRARY.configured()


def _weather_listed():
    return weather.configured()


def _news_listed():
    return news.enabled() and player.ENABLED


add("music", "music",
    "Say play and a song, an album, or an artist, like play the album Abbey Road. "
    "Your own music library comes first, then Pandora. "
    "Add from my library, or on Pandora, to choose. "
    "Say shuffle my music for your library. "
    "Say play Pandora for your last station, or play and a station's name, like play jazz radio. "
    "Say play and an artist, a song, or a style, like play Miles Davis, "
    "and I'll start a station for it. "
    "Say create a station for, add Miles Davis to this station, or delete this station "
    "to manage them. "
    "Say shuffle my stations to mix them all. "
    "While it plays, say next, pause, resume, or stop the music. "
    "Ask what's playing to hear the song. "
    "Say thumbs up or thumbs down: thumbs down also skips the song. "
    "Ask what stations do I have to hear them. "
    "The music pauses while you talk to me and comes back after my answer.",
    aliases=("pandora", "radio", "songs", "song", "stations", "playing music", "music commands",
             "music from pandora", "library", "music library", "my music"),
    listed=_music_listed)


add("weather", "the weather",
    "Ask what's the weather, or what's the weather tomorrow, on Saturday, or this weekend. "
    "Ask will it rain tomorrow, is it raining, or how cold is it outside. "
    "Ask when will it stop raining, or when will it start raining. "
    "Ask what's the hourly forecast, for today, tomorrow, or this afternoon. "
    "Add in and a place for somewhere else, like what's the weather in Paris.",
    aliases=("forecast", "weather forecast", "rain", "temperature", "hourly forecast"),
    listed=_weather_listed)


add("news", "the news",
    "Say play the news for the latest NPR News Now, about five minutes. "
    "Say play the BBC news for the BBC's Global News Podcast, or play all the news for both, one after the other. "
    "While it plays, say next, pause, resume, or stop. Ask what's playing to hear how recent it is.",
    aliases=("news", "headlines", "npr", "bbc", "news bulletin", "news podcast"),
    listed=_news_listed)


def _questions():
    voice = skill_voice()
    return ("Anything that is not a built-in command goes to the assistant, which runs on this "
            + ("computer, and can search the web for news and recent facts. " if web_tools.available()
               else "computer, offline. ")
            + (f"It answers in my normal voice, and built-in commands answer in {voice}. " if voice else "")
            + "If the assistant says it can't do something like set a timer, "
              "say the command again plainly.")


add("questions", "asking questions", _questions,
    aliases=("question", "assistant", "the assistant", "asking", "voices", "voice"))


def overview():
    titles = [title for key, (title, _detail) in _TOPICS.items()
              if key not in _HIDDEN and _LISTED.get(key, lambda: True)()]
    listed = speech.join_list(titles, serial=True)
    voice = skill_voice()
    return ("Say Hey Google, then a question or a command. "
            + (f"Questions go to the assistant, in my normal voice. "
               f"Built-in commands answer in {voice.replace('a ', 'this ', 1)}. " if voice
               else "Questions go to the assistant; built-in commands are answered right away. ")
            + f"Help is available on {listed}. "
            "Say help with a topic for details, like help with timers.")


def lookup(text):
    """The topic key for a spoken name, or None."""
    name = re.sub(r"^(the|my|a|an|using|setting|changing) ", "", (text or "").strip())
    name = re.sub(r" (commands?|intents?|skills?|feature|features|please)$", "", name).strip()
    return _ALIASES.get(name) or _ALIASES.get(name.rstrip("s"))


_GENERAL = (r"help|help me|what can you do|what can i (say|ask|do)"
            r"|what commands (are there|do you (know|have|understand)|can i (use|say|give))"
            r"|how do i (use|talk to) (you|this|this speaker|the speaker)"
            r"|(list )?(the )?help topics")
_TOPIC = (r"help (?:me )?(?:with|on|about|for) (?P<t1>.+)"
          r"|help (?P<t2>.+)"
          r"|how do i use (?P<t3>.+)"
          r"|(?:tell me about|explain) (?:the )?(?P<t4>.+?) commands?"
          r"|what can i say (?:about|for|to) (?P<t5>.+)")


@skills.skill("help", f"(?:{_GENERAL})|(?:{_TOPIC})", log=False, priority=skills.INFO + 20)
def _help(match, text):
    named = next((value for key, value in match.groupdict().items() if key.startswith("t") and value),
                 None)
    if named is None or named.strip() in ("commands", "command", "everything", "all", "topics"):
        return overview()
    key = lookup(named)
    if key is None:
        return None  # "help me write a poem" is for the model.
    detail = _TOPICS[key][1]
    return detail() if callable(detail) else detail
