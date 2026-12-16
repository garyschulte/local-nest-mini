"""Voice commands answered locally, without asking the language model.

A skill claims whole utterances. Matching is deliberately strict: the
normalised transcript must match a pattern in full, so "forget this
conversation" is a command while "how do I forget a wifi network" is not.
Speech recognition drops punctuation and varies in casing, so normalisation
lowercases, strips punctuation and collapses whitespace before matching.

Register from any module:

    from app import skills

    @skills.skill("weather", r"(what's|what is) the weather( like)?( today)?",
                  priority=skills.WEATHER)
    def weather(match, text):
        return "It is sixteen degrees and cloudy."

The handler returns the words to speak, or None to decline and let the model
answer after all. Commands stay out of the model's conversation history (pass
record=True to add an exchange to it). Instead, each one is kept for a while
in a separate in-memory command log, which "what were my last commands"
reads. Pass log=False for questions that do nothing, such as "what time is
it", so the log holds only what was actually done.

Skills are tried in order of priority, lowest first; skills with the same
priority keep the order they were registered in. Import order does not
matter. Use one of the bands below, or a band plus a small offset when a skill
must sit between two others of the same band.

Modules named in SKILL_MODULES (comma separated) are imported at start-up, so
skills can live outside this package.

A skill can also speak later, unprompted, with skills.announce(text) — for
timers and alarms. That goes out over Cast, so it needs PLAYER_ENABLED=1.
"""

from collections import OrderedDict, deque
import contextvars
import importlib
import re
import time
import unicodedata

from . import config
from .config import env_float, env_int, env_str
from .log import event, failure

# Priority bands, lowest tried first. Every utterance goes down this list and
# the first skill whose pattern matches in full and that does not decline
# (return None) answers it, so a broad pattern must come after the narrow ones
# it would otherwise swallow.
CONVERSATION = 100  # the conversation itself: forget, compact, context size, memory, summarise
ALARMS = 200        # timers and reminders; stopping a ringing alarm (before media "stop")
FOLLOW_UP = 300     # bare answers to a question a skill just asked ("for five minutes");
                    # these match anything and decline unless that question is pending
INFO = 400          # instant local answers: time and date, command history, help
MEDIA = 500         # music and news
VOLUME = 600        # speaker volume; "volume_set" accepts any words before "volume"
WEATHER = 700       # weather, which needs a network lookup
CUSTOM = 800        # the default: skills from SKILL_MODULES that do not choose a band

_SKILLS = []  # (name, pattern, handler, record), in the order they are tried
_PRIORITY = {}  # skill name -> priority
_UNLOGGED = set()  # skill names left out of the command log
# Recently executed commands, newest last. In memory only: lost on restart.
_COMMANDS = deque(maxlen=100)
_ANNOUNCER = None
_SPEAKER = contextvars.ContextVar("speaker", default=None)
_SKILL_TASKS = OrderedDict()  # task ids whose reply came from a skill, newest last
_SKILL_TASKS_KEPT = 256

# Skill replies and alarms sound different from the language model, so you can
# tell by ear which one answered: the same voice (SKILL_VOICE, default Alba,
# the model's) shifted by SKILL_PITCH semitones. Positive is higher, negative lower; 0 is off.
# Case is kept: Piper voice files are named like en_US-lessac-medium.


@config.on_change
def _settings():
    """SKILL_VOICE, SKILL_PITCH and COMMAND_LOG_*; rerun when the live settings
    file changes."""
    global VOICE, PITCH, COMMAND_LOG_SIZE, COMMAND_LOG_SECONDS, _COMMANDS
    VOICE = env_str("SKILL_VOICE", "alba")
    PITCH = env_float("SKILL_PITCH", 3.0)
    COMMAND_LOG_SIZE = env_int("COMMAND_LOG_SIZE", 100)
    COMMAND_LOG_SECONDS = env_float("COMMAND_LOG_HOURS", 24.0) * 3600
    if _COMMANDS.maxlen != max(1, COMMAND_LOG_SIZE):
        _COMMANDS = deque(_COMMANDS, maxlen=max(1, COMMAND_LOG_SIZE))


_settings()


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


def own_voice() -> bool:
    """Whether skill replies use a voice of their own: SKILL_VOICE set and not "alba"."""
    return bool(VOICE) and VOICE.lower() != "alba"


def voice_for(task_id):
    """The TTS voice for a task: VOICE for skill replies, else None (the default)."""
    if own_voice() and task_id and task_id in _SKILL_TASKS:
        return VOICE
    return None


def log_failure(name, exc) -> None:
    failure("skill_failed", exc, skill=name)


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


def announce(text, *, speaker=None):
    """Speak on a speaker without being asked. Raises if Cast is unavailable."""
    if _ANNOUNCER is None:
        raise RuntimeError("no announcer installed; Cast playback is not set up")
    return _ANNOUNCER(text, speaker)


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


def register(name, pattern, handler, *, priority=CUSTOM, record=False, log=True) -> None:
    """Claim utterances fully matching pattern. Lower priorities are tried
    first; among equal priorities, earlier registrations win."""
    entry = (name, re.compile(pattern), handler, record)
    _PRIORITY[name] = priority
    # After every skill of the same or a lower priority: stable, whatever the import order.
    index = next((index for index, (other, *_rest) in enumerate(_SKILLS)
                  if _PRIORITY.get(other, CUSTOM) > priority), len(_SKILLS))
    _SKILLS.insert(index, entry)
    if not log:
        _UNLOGGED.add(name)


def skill(name, pattern, *, priority=CUSTOM, record=False, log=True):
    def decorate(handler):
        register(name, pattern, handler, priority=priority, record=record, log=log)
        return handler
    return decorate


def priority_of(name):
    """The priority a skill was registered with."""
    return _PRIORITY.get(name, CUSTOM)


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
        event("skill_handled", skill=name)
        if name not in _UNLOGGED:
            log_command(name, text.strip(), str(reply), current_speaker())
        return name, str(reply), record
    # What the model was asked instead, as the skills saw it: for tuning patterns.
    event("skill_none", text=spoken[:200])
    return None


def load_modules(names_text=None) -> None:
    for module in (names_text if names_text is not None
                   else env_str("SKILL_MODULES")).split(","):
        module = module.strip()
        if not module:
            continue
        try:
            importlib.import_module(module)
        except Exception as exc:
            failure("skill_module_failed", exc, module=module)
