"""The assistant's conversation memory: history, summary, persistence and compaction.

One Conversation instance, `current`, is shared by every turn. Its lock keeps
turns in order; summaries are written by the model *outside* the lock, on a
background thread or the idle watcher, so a slow summary never holds up a turn.
"""

import json
import os
import threading
import time
from collections import deque
from pathlib import Path

from . import llm
from . import config
from .config import env_bool, env_float, env_int, env_str
from .log import event, failure


@config.on_change
def _settings():
    """The HISTORY_* settings; rerun when the live settings file changes."""
    global HISTORY_LIMIT, HISTORY_KEEP, HISTORY_IDLE_SECONDS, HISTORY_IDLE_ACTION, HISTORY_SUMMARY
    HISTORY_LIMIT = env_int("HISTORY_LIMIT", 50)
    # Trim in chunks, not one message at a time. A rolling window changes the
    # start of every request, which invalidates the model's prompt cache and
    # makes it reprocess the whole conversation on each turn; dropping back to
    # HISTORY_KEEP leaves the prefix stable for many turns and pays the cost
    # only occasionally.
    HISTORY_KEEP = env_int("HISTORY_KEEP", 8)
    # Questions far apart in time are not one conversation. 0 disables the reset.
    HISTORY_IDLE_SECONDS = env_float("HISTORY_IDLE_SECONDS", 900.0)
    # What idleness does: "compact" folds the whole conversation into the
    # summary, so it carries over to the next session; "forget" deletes it and
    # the summary.
    HISTORY_IDLE_ACTION = env_str("HISTORY_IDLE_ACTION", "compact").lower()
    # Summarise what is trimmed instead of discarding it. The summary replaces
    # the dropped messages, so old context survives in a few sentences rather
    # than being lost. 0 falls back to plain truncation.
    HISTORY_SUMMARY = env_bool("HISTORY_SUMMARY", True)


_settings()
IDLE_CHECK_SECONDS = 30
IDLE_RETRY_SECONDS = 300
SUMMARY_PROMPT = """Condense this conversation into notes for a voice assistant's memory.
Keep durable facts, names, numbers, stated preferences, and anything the user asked for that is still unresolved.
Drop greetings, filler, and questions that were answered and closed.
Write at most five short plain-text sentences. No markdown, no preamble."""


def _summarize(dropped, previous) -> str:
    """Notes covering `previous` notes plus the `dropped` messages, from the model."""
    transcript = "\n".join(f"{message['role']}: {message['content']}" for message in dropped
                           if isinstance(message.get("content"), str) and message["content"].strip())
    if not transcript:
        return ""
    if previous:
        transcript = f"Notes so far:\n{previous}\n\nNewer exchanges:\n{transcript}"
    return llm.complete(SUMMARY_PROMPT, transcript)


def _spawn(target, args) -> None:
    threading.Thread(target=target, args=args, name="history-compact", daemon=True).start()


class Conversation:
    """History and summary of the conversation, with the lock that orders turns.

    Methods documented "caller holds the lock" must be called inside
    `with conversation.lock`; the others take it themselves."""

    def __init__(self):
        self.lock = threading.RLock()
        self.history = deque()
        # An idle conversation taken out of `history`, being folded into the
        # summary in the background. Saved with the history so nothing is lost.
        self.pending = []
        self.summary = ""
        self.seen = 0.0
        # Bumped whenever the conversation is abandoned or rewritten, so a
        # summary already in flight is discarded instead of being applied to it.
        self.generation = 0
        self.compacting = 0  # background summaries in flight
        # The conversation is saved here after every change, so it survives restarts.
        self.store_path = None
        self.idle_failed_at = 0.0

    # Persistence

    def load(self, path) -> None:
        """Restore the saved conversation and keep saving to path from now on."""
        path = Path(path)
        with self.lock:
            self.store_path = path
            try:
                data = json.loads(path.read_text())
            except FileNotFoundError:
                return
            except (OSError, ValueError) as exc:
                failure("history_load_failed", exc, limit=300)
                return
            messages = [{"role": message["role"], "content": message["content"]}
                        for message in data.get("history") or []
                        if isinstance(message, dict) and message.get("role") in ("user", "assistant")
                        and isinstance(message.get("content"), str)]
            self.history.clear()
            self.history.extend(messages)
            self.pending = []
            self.summary = data.get("summary") if isinstance(data.get("summary"), str) else ""
            seen = data.get("seen")
            self.seen = float(seen) if isinstance(seen, (int, float)) else time.time()
            event("history_loaded", messages=len(self.history), summary_chars=len(self.summary))

    def save(self) -> None:
        """Write the conversation to disk. Caller holds the lock."""
        if self.store_path is None:
            return
        data = {"version": 1, "seen": self.seen, "summary": self.summary,
                "history": [*self.pending, *self.history]}
        temporary = self.store_path.with_name(self.store_path.name + ".tmp")
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "w") as handle:
                json.dump(data, handle, ensure_ascii=False)
            os.replace(temporary, self.store_path)
        except OSError as exc:
            failure("history_save_failed", exc, limit=300)

    # Reading

    def snapshot(self):
        """(messages, summary, last turn time), consistent with each other."""
        with self.lock:
            return list(self.history), self.summary, self.seen

    def request_messages(self, user_message) -> list:
        """What the model is sent for a new question. Caller holds the lock."""
        messages = [*self.history, user_message]
        if self.summary:
            messages.insert(0, {"role": "system",
                                "content": f"Summary of earlier conversation:\n{self.summary}"})
        return messages

    def is_idle(self, now: float) -> bool:
        return HISTORY_IDLE_SECONDS > 0 and now - self.seen > HISTORY_IDLE_SECONDS

    # Changing

    def record(self, *messages) -> None:
        """Append finished messages. Caller holds the lock."""
        self.history.extend(messages)

    def forget(self) -> int:
        """Drop the conversation. Caller holds the lock."""
        dropped = len(self.history) + len(self.pending)
        self.history.clear()
        self.pending = []
        self.summary = ""
        self.generation += 1
        self.save()
        return dropped

    def reset(self) -> int:
        """Forget the conversation. Returns how many messages were dropped."""
        with self.lock:
            return self.forget()

    def compact_now(self, keep=0):
        """Fold all but the newest `keep` messages into the summary, now.

        Returns how many messages were folded in (0 when there was nothing to do),
        or None when the conversation changed underneath and nothing was applied.
        Raises if the summary could not be written; then nothing is lost. The model
        call happens outside the lock unless the caller already holds it.
        """
        with self.lock:
            snapshot = list(self.history)
            pending = list(self.pending)
            previous = self.summary
            generation = self.generation
        keep = max(0, keep)
        count = len(snapshot) - keep if len(snapshot) > keep else len(snapshot)
        if not count and not pending:
            return 0
        text = _summarize(pending + snapshot[:count], previous)
        with self.lock:
            current = list(self.history)
            if generation != self.generation or len(current) < count or any(
                    old is not new for old, new in zip(snapshot[:count], current)):
                return None
            for _ in range(count):
                self.history.popleft()
            self.pending = []  # Folded in here; an idle summary in flight is superseded.
            if text:
                self.summary = text
            self.generation += 1  # A background summary in flight would now pop the wrong messages.
            self.save()
        event("history_compacted", dropped=len(pending) + count, kept=len(current) - count,
              summarised=bool(text), summary_chars=len(text), reason="now")
        return len(pending) + count

    def compact_conversation(self):
        """What "compact the conversation" does: fold everything but the newest
        HISTORY_KEEP messages into the summary (everything, if that's all there is).
        Returns (messages folded, messages kept); folded is 0 if there was nothing to
        do and None if the conversation changed meanwhile. Raises if summarising failed."""
        with self.lock:
            held = len(self.history)
        if not held:
            return 0, 0
        keep = HISTORY_KEEP if held > HISTORY_KEEP else 0
        return self.compact_now(keep), keep

    # Trimming and idleness. These return (target, args) jobs for _spawn, which the
    # caller starts after releasing the lock.

    def plan_trim(self):
        """Decide what to drop when the history is over the limit. Caller holds the lock."""
        if len(self.history) <= HISTORY_LIMIT:
            return None
        excess = len(self.history) - max(0, HISTORY_KEEP)
        # Truncate immediately when summarising is off, or when one is already in
        # flight: queueing work behind a slow summary would let history grow.
        if not HISTORY_SUMMARY or self.compacting:
            for _ in range(excess):
                self.history.popleft()
            return None
        self.compacting += 1
        return self._compact, (list(self.history)[:excess], self.summary, excess, self.generation)

    def _compact(self, dropped, previous, count, generation) -> None:
        """Replace the oldest messages with a summary. Runs off the voice path."""
        try:
            text = _summarize(dropped, previous)
        except Exception as exc:
            text = ""
            failure("history_compact_failed", exc)
        with self.lock:
            try:
                if generation != self.generation:
                    return  # The conversation was reset while we were summarising.
                for _ in range(min(count, len(self.history))):
                    self.history.popleft()
                if text:
                    self.summary = text
                self.save()
                event("history_compacted", dropped=count, kept=len(self.history), summarised=bool(text),
                      summary_chars=len(text))
            finally:
                self.compacting -= 1

    def expire(self, now: float):
        """At the start of a turn, act on a conversation that has gone idle. The
        idle watcher normally got here first; this covers a conversation restored
        from disk before it ran, or a turn that raced the watcher. Caller holds the lock.

        Never calls the model: an idle conversation to compact is moved out of the
        history at once and the returned job summarises it in the background, so
        the new turn starts straight away with the previous summary."""
        job = None
        if self.is_idle(now):
            if HISTORY_IDLE_ACTION == "forget":
                if self.history or self.summary or self.pending:
                    self.forget()
            elif self.history:
                self.pending.extend(self.history)
                self.history.clear()
                self.generation += 1  # Discard any trim summary in flight; it is folded in here.
                self.compacting += 1
                job = self._fold, (list(self.pending), self.summary, self.generation)
        self.seen = now
        return job

    def _fold(self, messages, previous, generation) -> None:
        """Summarise an idle conversation taken out by expire(). Runs off the voice path.
        If summarising fails, the messages go back to the front of the history."""
        try:
            text = _summarize(messages, previous)
        except Exception as exc:
            text = None
            failure("history_compact_failed", exc, reason="idle")
        with self.lock:
            try:
                if generation != self.generation:
                    return  # Forgotten, compacted or taken out again meanwhile.
                if text is None:
                    self.history.extendleft(reversed(self.pending))  # Keep it rather than lose it.
                elif text:
                    self.summary = text
                self.pending = []
                self.save()
                if text is not None:
                    event("history_compacted", dropped=len(messages), kept=len(self.history),
                          summarised=bool(text), summary_chars=len(text), reason="idle")
            finally:
                self.compacting -= 1

    def idle_check(self, now=None) -> None:
        """Act on an idle conversation in the background, before the next question."""
        now = time.time() if now is None else now
        with self.lock:
            if not self.is_idle(now) or not (self.history or self.summary):
                return
            if HISTORY_IDLE_ACTION == "forget":
                self.forget()
                event("history_idle", action="forget")
                return
            if not self.history or now - self.idle_failed_at < IDLE_RETRY_SECONDS:
                return
        try:
            if self.compact_now(0):
                event("history_idle", action="compact")
        except Exception as exc:
            self.idle_failed_at = now
            event("history_compact_failed", error=str(exc)[-500:], reason="idle")


current = Conversation()


def start_idle_watch() -> None:
    def watch():
        while True:
            time.sleep(IDLE_CHECK_SECONDS)
            try:
                current.idle_check()
            except Exception as exc:
                failure("history_idle_failed", exc)
    threading.Thread(target=watch, name="history-idle", daemon=True).start()
