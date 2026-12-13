"""Named timers and reminders, rung over Cast when they expire.

Voice commands, all handled locally without the language model:

    set a timer for 30 minutes [and call it stretches and folds number 2]
    set a 10 minute timer [called pasta]
    set a timer                      (asks "For how long?", then takes a duration)
    remind me to take the bread out in 20 minutes
    remind me in 20 minutes to take the bread out
    how much time is left / what timers do I have
    cancel the timer / cancel the pasta timer / cancel all timers
    stop / stop the timer / silence the alarm      (while one is ringing)

An expiring timer rings: three beeps and a spoken line, looped, cast to
TIMER_SPEAKERS for up to TIMER_ALARM_SECONDS (reminders: REMINDER_ALARM_SECONDS)
or until silenced. Silencing cancels the playback task, which the Cast player
checks four times a second, so it stops promptly.

Timers are saved to DATA_DIR/timers.json and survive a restart. One that
expired while the service was down still rings if it is no more than
TIMER_GRACE_SECONDS overdue, and is dropped otherwise.

Which speaker set a timer is not known (the speaker's address is lost at the
proxy), so by default every speaker in CAST_HOSTS rings.
"""

import json
import os
import re
import subprocess
import threading
import time
import uuid
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

from . import player, skills
from .tasks import TASKS, TaskCancelled

TIMER_ALARM_SECONDS = float(os.environ.get("TIMER_ALARM_SECONDS", "120"))
REMINDER_ALARM_SECONDS = float(os.environ.get("REMINDER_ALARM_SECONDS", "30"))
TIMER_GRACE_SECONDS = float(os.environ.get("TIMER_GRACE_SECONDS", "300"))
# "origin" rings the speaker that set the timer, or every CAST_HOSTS speaker
# when that is unknown; "all" always rings every one; "default" only the first;
# or a comma separated list of addresses or Cast names.
TIMER_SPEAKERS = os.environ.get("TIMER_SPEAKERS", "origin").strip()
MAX_SECONDS = 24 * 3600
PENDING_SECONDS = 60  # how long "For how long?" waits for an answer
# The wake word silences a ringing alarm before the user finishes saying
# "stop". For this long afterwards, stop-style phrases only acknowledge it and
# never cancel some other running timer.
JUST_SILENCED_SECONDS = 30
SAMPLE_RATE = 24000


def log(kind, **fields):
    print(json.dumps({"kind": kind, **fields}), flush=True)


# --- Spoken numbers and durations -----------------------------------------

_SMALL = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {word: (index + 2) * 10 for index, word in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}
_UNITS = {"second": 1, "seconds": 1, "sec": 1, "secs": 1,
          "minute": 60, "minutes": 60, "min": 60, "mins": 60,
          "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600}
_UNIT = "|".join(sorted(_UNITS, key=len, reverse=True))
_NUMBER = r"\d+(?:\.\d+)?"


def _digits(text: str) -> str:
    """Rewrite number words as digits: "twenty five" -> "25"."""
    tens = "|".join(_TENS)
    small = "|".join(sorted(_SMALL, key=len, reverse=True))
    text = re.sub(rf"\b({tens}) ({'|'.join(list(_SMALL)[1:10])})\b",
                  lambda m: str(_TENS[m.group(1)] + _SMALL[m.group(2)]), text)
    text = re.sub(rf"\b({tens})\b", lambda m: str(_TENS[m.group(1)]), text)
    return re.sub(rf"\b({small})\b", lambda m: str(_SMALL[m.group(1)]), text)


def parse_duration(text: str):
    """Seconds for phrases like "30 minutes", "an hour and a half", "1 hour 15 minutes"."""
    text = f" {(text or '').lower().replace('-', ' ')} "
    text = re.sub(r"\s+", " ", _digits(text))
    text = re.sub(r" (?:half an|half a|a half|half) hour ", " 30 minutes ", text)
    text = re.sub(r" (?:half a|a half) minute ", " 30 seconds ", text)
    # "2 and a half hours" / "an hour and a half"
    text = re.sub(rf" ({_NUMBER}) and a half ({_UNIT}) ",
                  lambda m: f" {float(m.group(1)) + 0.5} {m.group(2)} ", text)
    text = re.sub(rf" ({_NUMBER}|an|a) ({_UNIT}) and a half ",
                  lambda m: f" {(1 if m.group(1) in ('a', 'an') else float(m.group(1))) + 0.5} {m.group(2)} ",
                  text)
    text = re.sub(rf" (?:an|a) ({_UNIT}) ", r" 1 \1 ", text)
    text = text.strip()
    pairs = rf"{_NUMBER} (?:{_UNIT})"
    if not re.fullmatch(rf"{pairs}(?:,? (?:and )?{pairs})*", text):
        return None
    total = sum(float(number) * _UNITS[unit]
                for number, unit in re.findall(rf"({_NUMBER}) ({_UNIT})", text))
    return total if 0 < total <= MAX_SECONDS else None


def _words(number: int) -> str:
    if number < 20:
        return list(_SMALL)[number]
    if number < 100:
        tens, ones = divmod(number, 10)
        word = list(_TENS)[tens - 2]
        return word if not ones else f"{word} {list(_SMALL)[ones]}"
    hundreds, rest = divmod(number, 100)
    word = f"{_words(hundreds)} hundred"
    return word if not rest else f"{word} {_words(rest)}"


def say_duration(seconds: float) -> str:
    """Durations in words, which the speech models read reliably."""
    seconds = max(1, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    parts = [f"{_words(value)} {unit}{'' if value == 1 else 's'}"
             for value, unit in ((hours, "hour"), (minutes, "minute"), (secs, "second")) if value]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def say_remaining(seconds: float) -> str:
    """Rounded the way a person would say it."""
    if seconds < 60:
        return say_duration(seconds)
    if seconds < 600:
        return say_duration(round(seconds / 15) * 15 or 60)
    return say_duration(round(seconds / 60) * 60)


def clean_name(name: str) -> str:
    """A spoken label: quotes and leading articles off ("for my pasta" -> "pasta")."""
    name = (name or "").strip().strip("'\"").strip()
    return re.sub(r"^(?:my|the|a|an|our) ", "", name)


def _second_person(text: str) -> str:
    swaps = {"my": "your", "me": "you", "myself": "yourself", "i": "you", "i'm": "you're"}
    return " ".join(swaps.get(word, word) for word in text.split())


# --- Store and scheduler ----------------------------------------------------

@dataclass
class Timer:
    id: str
    kind: str          # "timer" or "reminder"
    name: str          # spoken label, may be empty for an unnamed timer
    seconds: float     # requested duration
    deadline: float    # wall-clock epoch seconds
    speaker: str = ""  # address of the speaker that set it, if known

    def alert_text(self) -> str:
        if self.kind == "reminder":
            return f"Reminder: {self.name}."
        if self.name:
            return f"Your {self.name} timer is done."
        return f"Your timer for {say_duration(self.seconds)} is done."

    def label(self) -> str:
        if self.kind == "reminder":
            return f"the reminder to {self.name}"
        return self.name or f"the {say_duration(self.seconds)} timer"


class Timers:
    def __init__(self, path=None, *, clock=time.time):
        self.path = Path(path) if path else None
        self.clock = clock
        self._timers = []
        self._ringing = {}           # task id -> Timer
        self._pending = None         # (name, expires) after "set a timer"
        self._silenced_at = None     # clock() of the last silenced alarm
        self._cond = threading.Condition()
        self._thread = None
        self._stopping = False
        self.synthesize = None       # text -> Path of a WAV in the served TTS dir
        self.url_for = None          # Path -> URL the speaker can fetch

    # Persistence
    def load(self):
        if not self.path or not self.path.is_file():
            return
        try:
            stored = [Timer(**item) for item in json.loads(self.path.read_text())]
        except (OSError, ValueError, TypeError) as exc:
            log("timers_load_failed", error=str(exc))
            return
        now = self.clock()
        with self._cond:
            for timer in stored:
                if timer.deadline < now - TIMER_GRACE_SECONDS:
                    log("timer_dropped", name=timer.name, overdue=round(now - timer.deadline))
                else:
                    self._timers.append(timer)
            self._save()

    def _save(self):
        if not self.path:
            return
        temporary = self.path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps([asdict(timer) for timer in self._timers], indent=1))
            temporary.replace(self.path)
        except OSError as exc:
            log("timers_save_failed", error=str(exc))

    # Changes
    def add(self, seconds, name="", kind="timer", speaker="") -> Timer:
        timer = Timer(uuid.uuid4().hex[:8], kind, (name or "").strip(), float(seconds),
                      self.clock() + float(seconds), speaker or "")
        with self._cond:
            self._timers.append(timer)
            self._pending = None
            self._save()
            self._cond.notify_all()
        log("timer_set", type=kind, name=timer.name, seconds=timer.seconds)
        return timer

    def active(self) -> list:
        with self._cond:
            return sorted(self._timers, key=lambda timer: timer.deadline)

    def find(self, fragment):
        fragment = (fragment or "").strip()
        timers = self.active()
        if not fragment:
            return timers
        return [timer for timer in timers
                if fragment in timer.name or (timer.name and timer.name in fragment)]

    def cancel(self, timers) -> list:
        with self._cond:
            removed = [timer for timer in timers if timer in self._timers]
            for timer in removed:
                self._timers.remove(timer)
            self._save()
            self._cond.notify_all()
        return removed

    def set_pending(self, name=""):
        with self._cond:
            self._pending = (name, self.clock() + PENDING_SECONDS)

    def take_pending(self):
        with self._cond:
            pending, self._pending = self._pending, None
        if pending and pending[1] >= self.clock():
            return pending
        return None

    def ringing(self) -> list:
        with self._cond:
            return list(self._ringing.values())

    def silence(self) -> int:
        with self._cond:
            tasks = list(self._ringing)
            if tasks:
                self._silenced_at = self.clock()
        for task_id in tasks:
            TASKS.cancel(task_id)
        if tasks:
            log("alarm_silenced", count=len(tasks))
        return len(tasks)

    def just_silenced(self) -> bool:
        with self._cond:
            stamp = self._silenced_at
        return stamp is not None and self.clock() - stamp <= JUST_SILENCED_SECONDS

    # Scheduling
    def take_due(self, now=None) -> list:
        now = self.clock() if now is None else now
        with self._cond:
            due = [timer for timer in self._timers if timer.deadline <= now]
            for timer in due:
                self._timers.remove(timer)
            if due:
                self._save()
            return due

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="timers", daemon=True)
            self._thread.start()

    def _run(self):
        while not self._stopping:
            for timer in self.take_due():
                threading.Thread(target=self.ring, args=(timer,),
                                 name=f"alarm-{timer.id}", daemon=True).start()
            with self._cond:
                deadlines = [timer.deadline for timer in self._timers]
                wait = min(deadlines) - self.clock() if deadlines else 30
                # Re-check at least every 30 s, so clock corrections are honoured.
                self._cond.wait(timeout=max(0.05, min(wait, 30)))

    # Ringing
    def speakers(self, timer=None) -> list:
        if TIMER_SPEAKERS == "origin" and timer is not None and timer.speaker:
            return [timer.speaker]
        if TIMER_SPEAKERS == "default":
            return [None]
        if TIMER_SPEAKERS in ("all", "origin"):
            return list(player.CAST_HOSTS) or [None]
        return [item.strip() for item in TIMER_SPEAKERS.split(",") if item.strip()] or [None]

    def ring(self, timer: Timer):
        seconds = REMINDER_ALARM_SECONDS if timer.kind == "reminder" else TIMER_ALARM_SECONDS
        task_id = TASKS.create(source="alarm", label=timer.label())["id"]
        skills.mark_skill_turn(task_id)
        TASKS.finish(task_id, "received", source="alarm", label=timer.label())
        with self._cond:
            self._ringing[task_id] = timer
        files = []
        log("alarm_ringing", name=timer.name, type=timer.kind)
        try:
            TASKS.start(task_id, "tts", text=timer.alert_text())
            speech = self.synthesize(timer.alert_text(), task_id)
            files.append(speech)
            clip = render_alarm(speech, seconds)
            files.append(clip)
            TASKS.finish(task_id, "tts")
            TASKS.check(task_id)
            targets = self.speakers(timer)
            TASKS.start(task_id, "output", transport="cast", speakers=len(targets))
            url = self.url_for(clip)
            threads = [threading.Thread(target=self._play_on, args=(speaker, url, task_id, seconds),
                                        daemon=True) for speaker in targets]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if TASKS.cancelled(task_id):
                TASKS.stage(task_id, "output", "interrupted", error="silenced")
            else:
                TASKS.finish(task_id, "output")
        except TaskCancelled:
            pass
        except Exception as exc:
            log("alarm_failed", name=timer.name, error=str(exc)[-500:])
            TASKS.fail(task_id, "output", str(exc))
        finally:
            with self._cond:
                self._ringing.pop(task_id, None)
            for path in files:
                Path(path).unlink(missing_ok=True)

    @staticmethod
    def _play_on(speaker, url, task_id, seconds):
        try:
            player.player_for(speaker).play(url, task_id, wait=True, duration=seconds,
                                            stop_on_pause=True)
        except TaskCancelled:
            pass
        except Exception as exc:
            log("alarm_speaker_failed", speaker=speaker or "default", error=str(exc)[-300:])


def render_alarm(speech: Path, seconds: float) -> Path:
    """Beeps, the spoken line and a pause, looped to fill `seconds`.

    The 2.5 s pause is deliberate: it is the quiet window in which the speaker
    can hear "Hey Google" over its own alarm.

    ffmpeg 4.2 (Ubuntu 20.04) lacks the `d` option on anullsrc, so input
    durations are set with -t instead.
    """
    speech = Path(speech)
    pattern = speech.with_name(f"alarm-{uuid.uuid4().hex[:8]}-pattern.wav")
    clip = pattern.with_name(pattern.name.replace("-pattern", ""))
    fmt = f"aformat=sample_fmts=s16:sample_rates={SAMPLE_RATE}:channel_layouts=mono"
    beeps = (f"aevalsrc=0.35*sin(2*PI*880*t)*lt(mod(t\\,0.32)\\,0.2):s={SAMPLE_RATE}")
    _ffmpeg(["-f", "lavfi", "-t", "0.96", "-i", beeps,
             "-i", str(speech),
             "-f", "lavfi", "-t", "2.5", "-i", f"anullsrc=r={SAMPLE_RATE}:cl=mono",
             "-filter_complex",
             f"[0:a]{fmt}[b];[1:a]aresample={SAMPLE_RATE},{fmt}[s];[2:a]{fmt}[z];"
             "[b][s][z]concat=n=3:v=0:a=1[out]",
             "-map", "[out]", str(pattern)])
    try:
        _ffmpeg(["-stream_loop", "-1", "-i", str(pattern), "-t", f"{seconds:g}",
                 "-c:a", "pcm_s16le", str(clip)])
    finally:
        pattern.unlink(missing_ok=True)
    return clip


def _ffmpeg(arguments):
    result = subprocess.run(["ffmpeg", "-v", "error", "-y", *arguments],
                            capture_output=True, timeout=60, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip()[-500:] or "ffmpeg failed")


def clip_seconds(path) -> float:
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


TIMERS = Timers()


def start(path, *, synthesize, url_for):
    """Called once by the server: restore saved timers and start the clock."""
    TIMERS.path = Path(path)
    TIMERS.synthesize = synthesize
    TIMERS.url_for = url_for
    TIMERS.load()
    TIMERS.start()


# --- Voice commands ---------------------------------------------------------

def _cannot_ring():
    if not player.ENABLED:
        return "I can't ring alarms, because Cast playback is turned off."
    return None


def _set(seconds, name, kind="timer"):
    problem = _cannot_ring()
    if problem:
        return problem
    timer = TIMERS.add(seconds, name if kind == "reminder" else clean_name(name), kind,
                       skills.current_speaker())
    if kind == "reminder":
        return f"Okay, I'll remind you to {timer.name} in {say_duration(seconds)}."
    if timer.name:
        return f"{timer.name}, {say_duration(seconds)}, starting now."
    return f"Timer for {say_duration(seconds)}, starting now."


_NAMED = r"(?:(?: and)? (?:call it|called|name it|named|label it|labeled|labelled|for) (?P<name>.+))?"


@skills.skill("timer",
              r"(?:set|start|create|make)(?: me)?(?: a| an| the)? timer(?: for| of)? (?P<dur>.+?)" + _NAMED
              + r"|(?:set|start|create|make)(?: me)? (?:a |an )?(?P<dur2>.+?) timer" + _NAMED.replace("name>", "name2>")
              + r"|timer for (?P<dur3>.+?)" + _NAMED.replace("name>", "name3>"),
              record=False)
def _timer_skill(match, text):
    duration = match.group("dur") or match.group("dur2") or match.group("dur3")
    name = match.group("name") or match.group("name2") or match.group("name3") or ""
    seconds = parse_duration(duration)
    if seconds is None:
        return None  # Not a duration after all; let the model have it.
    return _set(seconds, name)


@skills.skill("timer_without_duration",
              r"(?:set|start|create|make)(?: me)?(?: a| an| the)? timer"
              r"(?: (?:called|named|for) (?P<name>.+))?",
              record=False)
def _ask_duration(match, text):
    problem = _cannot_ring()
    if problem:
        return problem
    TIMERS.set_pending(match.group("name") or "")
    return "For how long?"


@skills.skill("reminder",
              r"remind me in (?P<dur2>.+?) (?:to|about|that) (?P<what2>.+)"
              r"|remind me (?:to |about |that )?(?P<what>.+) in (?P<dur>.+)"
              r"|(?:set|create) a reminder (?:for|in) (?P<dur3>.+?) (?:to|for|about) (?P<what3>.+)"
              r"|(?:set|create) a reminder (?:to|for|about) (?P<what4>.+) in (?P<dur4>.+)",
              record=False)
def _reminder_skill(match, text):
    groups = match.groupdict()
    duration = next(groups[key] for key in ("dur", "dur2", "dur3", "dur4") if groups[key])
    what = next(groups[key] for key in ("what", "what2", "what3", "what4") if groups[key])
    seconds = parse_duration(duration)
    if seconds is None:
        return None
    return _set(seconds, _second_person(what.strip().strip("'\"").strip()), "reminder")


@skills.skill("timer_stop",
              r"(?:stop|silence|dismiss|turn off|shut off)"
              r"(?: the| that| my| this)?(?: (?:timer|alarm|reminder|alert|beeping|noise|it|sound))?"
              r"|(?:turn|shut|switch) (?:it|that|the (?:timer|alarm|reminder)) off"
              r"|shut up|enough|that's enough",
              record=False)
def _stop_skill(match, text):
    if TIMERS.silence() or TIMERS.just_silenced():
        return "Okay."
    spoken = skills.normalize(text)
    # Nothing ringing: "stop the timer" with one running means cancel it.
    if re.search(r"\b(timer|reminder)\b", spoken):
        timers = TIMERS.active()
        if len(timers) == 1:
            TIMERS.cancel(timers)
            return f"Okay, I've cancelled {timers[0].label()}."
        if not timers:
            return "There's no timer running."
        return None  # Several running and none named; let the cancel skill or model ask.
    if re.search(r"\b(alarm|alert|beeping)\b", spoken):
        return "There's no alarm ringing."
    return "Okay."


@skills.skill("timer_cancel",
              r"(?:cancel|delete|remove|clear|stop)(?: all)?(?: of)?(?: my| the)? (?:timers|reminders|alarms)"
              r"|(?:cancel|delete|remove|clear|stop)(?: my| the| that)?(?: (?P<name>.+?))? (?:timer|reminder|alarm|alert)"
              r"|(?:cancel|delete|remove)(?: my| the)? (?:timer|reminder) (?:for|called|named|to) (?P<name2>.+)",
              record=False)
def _cancel_skill(match, text):
    spoken = skills.normalize(text)
    name = clean_name(match.group("name") or match.group("name2") or "")
    ringing = TIMERS.ringing()
    if ringing and (not name or any(name in timer.name or (timer.name and timer.name in name)
                                    for timer in ringing)):
        TIMERS.silence()
        return "Okay."
    # The wake word already silenced an alarm; an unnamed "cancel the timer"
    # means that one, not whichever other timer happens to be running.
    if not name and TIMERS.just_silenced():
        return "Okay."
    timers = TIMERS.active()
    if not timers:
        return "You don't have any timers."
    if re.search(r"\b(timers|reminders|alarms)\b", spoken):
        removed = TIMERS.cancel(timers)
        return f"Okay, I've cancelled {_count(len(removed), 'timer')}."
    seconds = parse_duration(name) if name else None
    if seconds is not None:  # "cancel the 30 minute timer"
        found = [timer for timer in timers if abs(timer.seconds - seconds) < 1]
    elif name:
        found = TIMERS.find(name) or TIMERS.find(_second_person(name))
    else:
        found = timers
    if not found:
        return f"I couldn't find a timer called {name}."
    if len(found) > 1:
        return (f"You have {_count(len(found), 'timer')}: {_list([timer.label() for timer in found])}. "
                "Say cancel, and then its name, or cancel all timers.")
    TIMERS.cancel(found)
    return f"Okay, I've cancelled {found[0].label()}."


_LEAD = r"(?:(?:tell me|let me know|do you know|i want to know|i'd like to know) )?"


@skills.skill("timer_query",
              _LEAD + r"(?:"
              r"how (?:much time|long|much longer)(?: is| do i have| have i got)?(?: (?:left|remaining|to go))?"
              r"(?: (?:on|in|for)(?: the| my)?(?: (?P<name>.+?))? (?:timer|reminder))?"
              r"|how (?:long|much time) (?:until|till|before)(?: the| my)?(?: (?P<name2>.+?))?"
              r" (?:timer|reminder|alarm) (?:goes off|is done|finishes|ends|rings|is up)"
              r"|when (?:will|does|is)(?: the| my)?(?: (?P<name3>.+?))? (?:timer|reminder|alarm)"
              r" (?:go off|going off|done|finish|finishing|end|ring|be done|up)"
              r"|(?:what|which) (?:timers|reminders)(?: do i have| are (?:running|set|there|left))?"
              r"|(?:list|show)(?: me)?(?: my| the| all)? (?:timers|reminders)"
              r"|(?:do i have|are there)(?: any)? (?:timers|reminders)(?: running| set)?"
              r"|what's left on(?: the| my)?(?: (?P<name4>.+?))? (?:timer|reminder)"
              r"|time (?:left|remaining)(?: on(?: the| my)?(?: (?P<name5>.+?))? (?:timer|reminder))?"
              r"|(?:check|status of)(?: on)?(?: the| my)?(?: (?P<name6>.+?))? (?:timer|timers|reminder|reminders)"
              r")",
              record=False)
def _query_skill(match, text):
    name = next((value for key, value in match.groupdict().items()
                 if key.startswith("name") and value), "")
    timers = TIMERS.find(name) if name else TIMERS.active()
    if not timers:
        return f"There's no timer called {name}." if name else "You don't have any timers."
    now = TIMERS.clock()
    parts = [f"{say_remaining(timer.deadline - now)} left on {timer.label()}" for timer in timers]
    if len(parts) == 1:
        return parts[0][0].upper() + parts[0][1:] + "."
    return f"You have {_count(len(parts), 'timer')}. " + _list(parts).capitalize() + "."


@skills.skill("timer_duration_answer", r"(?:for )?(?P<dur>.+)", record=False)
def _duration_answer(match, text):
    """Answers "For how long?". Declines unless that question is outstanding."""
    seconds = parse_duration(match.group("dur"))
    if seconds is None:
        return None
    pending = TIMERS.take_pending()
    if pending is None:
        return None
    return _set(seconds, pending[0])


def _count(number, noun):
    return f"{_words(number)} {noun}{'' if number == 1 else 's'}"


def _list(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
