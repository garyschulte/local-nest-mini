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
answer after all. Commands stay out of the model's conversation history (pass
record=True to add an exchange to it). Instead, each one is kept for a while
in a separate in-memory command log, which "what were my last commands"
reads. Pass log=False for questions that do nothing, such as "what time is
it", so the log holds only what was actually done.

Modules named in SKILL_MODULES (comma separated) are imported at start-up, so
skills can live outside this package.

A skill can also speak later, unprompted, with skills.announce(text) — for
timers and alarms. That goes out over Cast, so it needs PLAYER_ENABLED=1.
"""

from collections import OrderedDict, deque
import contextvars
import importlib
import json
import os
import re
import time
import unicodedata

_SKILLS = []
_UNLOGGED = set()  # skill names left out of the command log
# Recently executed commands, newest last. In memory only: lost on restart.
COMMAND_LOG_SIZE = int(os.environ.get("COMMAND_LOG_SIZE", "100"))
COMMAND_LOG_SECONDS = float(os.environ.get("COMMAND_LOG_HOURS", "24")) * 3600
_COMMANDS = deque(maxlen=max(1, COMMAND_LOG_SIZE))
_ANNOUNCER = None
_SPEAKER = contextvars.ContextVar("speaker", default=None)
_SKILL_TASKS = OrderedDict()  # task ids whose reply came from a skill, newest last
_SKILL_TASKS_KEPT = 256

# Skill replies and alarms sound different from the language model, so you can
# tell by ear which one answered: the same voice (SKILL_VOICE, default Alba,
# the model's) shifted by SKILL_PITCH semitones. Positive is higher, negative lower; 0 is off.
# Case is kept: Piper voice files are named like en_US-lessac-medium.
VOICE = os.environ.get("SKILL_VOICE", "alba").strip()
try:
    PITCH = float(os.environ.get("SKILL_PITCH", "3"))
except ValueError:
    PITCH = 3.0


def mark_skill_turn(task_id) -> None:
    """Remember that this task's reply is a skill's, to be spoken in VOICE."""
    if task_id:
        _SKILL_TASKS[task_id] = True
        _SKILL_TASKS.move_to_end(task_id)
        while len(_SKILL_TASKS) > _SKILL_TASKS_KEPT:
            _SKILL_TASKS.popitem(last=False)


def is_skill_turn(task_id) -> bool:
    return bool(task_id) and task_id in _SKILL_TASKS


def pitch_for(task_id) -> float:
    """Semitones to shift a task's speech by: PITCH for skill replies, else 0."""
    return PITCH if is_skill_turn(task_id) else 0.0


def voice_for(task_id):
    """The TTS voice for a task: VOICE for skill replies, else None (the default)."""
    if VOICE and VOICE.lower() != "alba" and task_id and task_id in _SKILL_TASKS:
        return VOICE
    return None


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
    """Lowercase words for matching. Symbols that carry meaning become words or
    stay inside numbers; all other punctuation becomes a space."""
    text = (text or "").strip().lower()
    # Before NFKC, which turns "½" into "1⁄2".
    for symbol, words in (("½", "half"), ("¼", "quarter"), ("¾", "three quarters")):
        text = re.sub(rf"(\d)\s*{symbol}", rf"\1 and a {words}", text)
        text = text.replace(symbol, f" {words} ")
    text = unicodedata.normalize("NFKC", text)
    # Whisper often writes typographic apostrophes: "What’s the time?"
    text = re.sub(r"[\u2018\u2019\u02bc\u00b4`]", "'", text)
    text = text.replace("%", " percent ")  # "5%" is not "5" (which would mean 50 on a 1-10 scale)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,000
    # Keep decimal points ("1.5 hours"); drop every other symbol.
    text = re.sub(r"(?!(?<=\d)\.(?=\d))[^\w\s']", " ", text)
    text = re.sub(r"\bwhat ?s\b", "what's", text)  # "Whats the time"
    return re.sub(r"\s+", " ", text).strip()


def register(name, pattern, handler, *, record=False, log=True, before=()) -> None:
    """Claim utterances fully matching pattern. Earlier registrations win;
    before names skills this one must be tried ahead of, whatever the import
    order (a skill not registered yet will come later anyway)."""
    entry = (name, re.compile(pattern), handler, record)
    ahead = [index for index, (other, *_rest) in enumerate(_SKILLS) if other in set(before)]
    if ahead:
        _SKILLS.insert(min(ahead), entry)
    else:
        _SKILLS.append(entry)
    if not log:
        _UNLOGGED.add(name)


def skill(name, pattern, *, record=False, log=True, before=()):
    def decorate(handler):
        register(name, pattern, handler, record=record, log=log, before=before)
        return handler
    return decorate


def log_command(name, heard, reply, speaker=None, at=None) -> None:
    _COMMANDS.append({"at": time.time() if at is None else at, "skill": name,
                      "heard": heard, "reply": reply, "speaker": speaker})


def recent_commands(count=None, seconds=None, now=None) -> list:
    """Logged commands, oldest first: the last `count`, and/or those within
    `seconds`. Entries older than COMMAND_LOG_HOURS are dropped."""
    now = time.time() if now is None else now
    while _COMMANDS and now - _COMMANDS[0]["at"] > COMMAND_LOG_SECONDS:
        _COMMANDS.popleft()
    entries = list(_COMMANDS)
    if seconds is not None:
        entries = [entry for entry in entries if now - entry["at"] <= seconds]
    if count is not None:
        entries = entries[-count:] if count > 0 else []
    return entries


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
        if name not in _UNLOGGED:
            log_command(name, text.strip(), str(reply), current_speaker())
        return name, str(reply), record
    # What the model was asked instead, as the skills saw it: for tuning patterns.
    print(json.dumps({"kind": "skill_none", "text": spoken[:200]}), flush=True)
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
