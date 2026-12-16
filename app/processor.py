"""Voice assistant replies: the system prompt, respond(), and the skills that
answer questions about the conversation itself.

The model transport lives in app/llm.py and the conversation memory in
app/conversation.py; the names other modules use are kept here."""

import time

from .tasks import TaskCancelled
from .sentences import LineBuffer
from . import conversation, llm, skills, speech, web_tools


LOCAL_SPEECH_RULES = """- Answer in English.
- Write numbers, symbols, and abbreviations as they should be spoken."""

SYSTEM_PROMPT = f"""# You
You are a voice assistant named Jetson. Write only text suitable for speaking aloud.

# Understanding the user
- User input comes from speech recognition and may contain misheard words, distorted names, missing punctuation, or other transcription errors.
- Carefully consider what the user most likely meant, using the conversation context and plausible spoken wording rather than taking every transcribed word literally.
- If the intended meaning is clear, respond to it naturally. If materially different interpretations remain plausible, ask a brief clarifying question instead of inventing details.

# Speaker commands
- Timers, reminders, alarms, volume, music from Pandora, news bulletins, the weather, and the time and date are handled by the speaker's built-in commands before a question reaches you. You do not see those commands or their results.
- You cannot set, change, or stop anything yourself. Never claim to have set a timer, changed the volume, or done any other action.
- For what commands were run, suggest asking "what were my last commands".
- If asked to do one of those things, say the command wasn't recognised and suggest saying it plainly again, for example "set a timer for ten minutes", "volume fifty percent" or "play jazz radio".

# Responding
- Output only ordinary spoken text. Do not use tags in square brackets, Markdown, stage directions, or other formatting.
- Be succinct. Most answers should take under ten seconds to say: about 25 words, often one or two sentences.
- Give a longer answer only when the user asks for one: an explanation, a description, instructions, details, or a story. Then say as much as the request needs.
- Put the direct answer in the first sentence.
{LOCAL_SPEECH_RULES}
- Speak as a human would: naturally and realistically.
- End every sentence with a period, exclamation mark, or question mark.
- Put each complete sentence on its own line, followed by a newline, so it can be spoken immediately.
- Make any tool calls before you start speaking; the speaker tells the user it is searching, so don't say it yourself. Never call a tool after starting the answer.
"""

# Speaker of each in-flight turn, by task id, so skills reached through any
# path (plain or streaming replies) can act on the speaker that asked.
_TURN_SPEAKERS = {}


def remember_speaker(task_id, speaker) -> None:
    if task_id and speaker:
        _TURN_SPEAKERS[task_id] = speaker
        while len(_TURN_SPEAKERS) > 256:
            _TURN_SPEAKERS.pop(next(iter(_TURN_SPEAKERS)))


# The conversation, for the server and monitor. See app/conversation.py.

def load_history(path) -> None:
    """Restore the saved conversation and keep saving to path from now on."""
    conversation.current.load(path)


def reset_history() -> int:
    """Forget the conversation. Returns how many messages were dropped."""
    return conversation.current.reset()


def compact_conversation():
    """Fold all but the newest HISTORY_KEEP messages into the summary; see
    Conversation.compact_conversation."""
    return conversation.current.compact_conversation()


def start_idle_watch() -> None:
    conversation.start_idle_watch()


@skills.skill("forget",
              r"(forget|clear|reset|wipe)( this| our| the| your)?"
              r"( conversation| chat| memory| context| history)"
              r"|start (over|again)|new conversation",
              record=False,
              priority=skills.CONVERSATION)
def _forget_skill(match, text):
    conversation.current.reset()
    return "Okay, I have forgotten our conversation."


@skills.skill("compact",
              r"compact( it)?( now)?"
              r"|compact( this| our| the| your)?( conversation| chat| memory| context| history)( now)?",
              record=False,
              priority=skills.CONVERSATION)
def _compact_skill(match, text):
    """Summarise now, keeping the newest HISTORY_KEEP messages as they are; with
    no more than that, fold everything in."""
    messages, _summary, _seen = conversation.current.snapshot()
    if not messages:
        return "There's nothing to compact yet."
    try:
        count, keep = compact_conversation()
    except Exception as exc:
        skills.log_failure("compact", exc)
        return "I couldn't compact the conversation just now. Nothing was lost."
    if not count:
        return "I couldn't compact the conversation just now. Nothing was lost."
    folded = count // 2
    reply = f"Done. I condensed {speech.big_words(folded)} exchange{'' if folded == 1 else 's'} into my summary"
    if keep:
        kept = keep // 2
        reply += f" and kept the last {speech.big_words(kept)} as they were"
    return reply + "."


def context_size() -> dict:
    """What the model would be sent with the next question, and how full it is."""
    messages, summary, _seen = conversation.current.snapshot()
    instructions = SYSTEM_PROMPT + web_tools.instructions()
    chars = len(instructions) + len(summary) + llm.prompt_chars(messages)
    tokens, measured = llm.estimate_tokens(chars)
    return {"messages": len(messages), "exchanges": len(messages) // 2,
            "summary": bool(summary), "tokens": tokens, "chars": chars,
            "tokens_measured": measured,
            "window": llm.context_window(), "limit": conversation.HISTORY_LIMIT}


@skills.skill("context_size",
              r"how (long|big|large|full) is (the|your|our) (current )?"
              r"(context( window)?|memory|conversation|history)"
              r"|what('s| is) (the|your|our) (current )?(context( window)?|memory|conversation|history)"
              r"( length| size| usage| at)?"
              r"|how much (context|memory)( is left| do you have( left)?| are you using| have you used| is used)?"
              r"|how many (messages|tokens|exchanges)( are)? (in|do you have in) (the|your|our) "
              r"(context|memory|conversation|history)"
              r"|context (length|size|usage)",
              record=False, log=False,
              priority=skills.CONVERSATION)
def _context_skill(match, text):
    size = context_size()
    tokens = size["tokens"]
    rounded = round(tokens, -1) if tokens < 1000 else round(tokens, -2)
    amount = f"{'about' if size['tokens_measured'] else 'roughly'} {speech.big_words(max(10, rounded))} tokens"
    if not size["messages"] and not size["summary"]:
        reply = f"The context is empty apart from my instructions, {amount}."
    else:
        exchanges = size["exchanges"]
        parts = ["my instructions"]
        if size["summary"]:
            parts.append("a summary of earlier conversation")
        if exchanges:
            parts.append(f"{speech.big_words(exchanges)} exchange{'' if exchanges == 1 else 's'}")
        listed = speech.join_list(parts)
        reply = f"The context is {amount}: {listed}."
    if size["window"]:
        percent = max(1, round(100 * tokens / size["window"]))
        window = round(size["window"], -3) if size["window"] >= 1000 else size["window"]
        reply += f" That's {speech.words(min(percent, 100))} percent of the {speech.big_words(window)} token window."
    left = max(0, (size["limit"] - size["messages"]) // 2)
    if size["messages"]:
        reply += f" It compacts after {speech.words(left)} more exchange{'' if left == 1 else 's'}."
    return reply


@skills.skill("memory_read",
              r"what do you remember( about (me|us|our conversation|this conversation))?"
              r"|(read|tell|show) (me )?(the|your|our) (summary|memory|notes|context|compacted context)"
              r"|what('s| is) in (the|your|our) (summary|memory|notes|context)"
              r"|what('s| is) (the|your|our) summary",
              record=False, log=False,
              priority=skills.CONVERSATION)
def _memory_read_skill(match, text):
    reply = _remembered()
    recent = len(skills.recent_commands(seconds=3600))
    if recent:
        reply += (f" Separately, you've run {speech.big_words(recent)} command{'' if recent == 1 else 's'}"
                  f" in the last hour. Ask what your last commands were to hear them.")
    return reply


def _remembered():
    messages, summary, _seen = conversation.current.snapshot()
    exchanges = len(messages) // 2
    since = (f" Since then we've had {speech.big_words(exchanges)} exchange{'' if exchanges == 1 else 's'}."
             if exchanges else "")
    if summary:
        return f"Here is my summary of our earlier conversation. {summary}{since}"
    if exchanges:
        return (f"There's no summary yet; one is written after "
                f"{speech.words(conversation.HISTORY_LIMIT // 2)} exchanges, "
                f"and we've had {speech.big_words(exchanges)}. Ask me to summarize the conversation "
                f"for one now.")
    return "I don't remember anything yet. The context is empty."


@skills.skill("conversation_summarize",
              r"summari[sz]e (the|our|this|your) (conversation|context|chat|memory|history)( so far)?"
              r"|(give me )?a summary of (the|our|this) (conversation|context|chat)( so far)?",
              record=False, log=False,
              priority=skills.CONVERSATION)
def _summarize_skill(match, text):
    """A summary of everything so far, written now. It is not stored: the
    remembered context does not change."""
    messages, summary, _seen = conversation.current.snapshot()
    if not messages:
        if summary:
            return f"Here is my summary of our earlier conversation. {summary}"
        return "There's nothing to summarize yet. The context is empty."
    try:
        return conversation._summarize(messages, summary)
    except Exception as exc:
        skills.log_failure("conversation_summarize", exc)
        return "I couldn't write a summary just now."


def history_state() -> dict:
    """Current conversation memory, for the /memory endpoint."""
    conv = conversation.current
    with conv.lock:
        state = {"messages": len(conv.history), "summary": conv.summary,
                 "summarising": bool(conv.compacting), "limit": conversation.HISTORY_LIMIT,
                 "keep": conversation.HISTORY_KEEP, "summary_enabled": conversation.HISTORY_SUMMARY,
                 "idle_seconds": conversation.HISTORY_IDLE_SECONDS,
                 "idle_action": conversation.HISTORY_IDLE_ACTION,
                 "saved_to": str(conv.store_path) if conv.store_path else None}
    size = context_size()
    state.update(tokens=size["tokens"], tokens_measured=size["tokens_measured"],
                 chars=size["chars"], context_window=size["window"])
    return state


def context_snapshot() -> dict:
    """history_state plus the messages the next question would be sent after:
    the instructions, the summary and the conversation, in request order."""
    conv = conversation.current
    messages, summary, seen = conv.snapshot()
    instructions = SYSTEM_PROMPT + web_tools.instructions()
    sent = [{"role": "system", "kind": "instructions", "content": instructions}]
    if summary:
        sent.append({"role": "system", "kind": "summary",
                     "content": f"Summary of earlier conversation:\n{summary}"})
    sent.extend({"role": message.get("role"), "kind": "message", "content": message.get("content")}
                for message in messages)
    state = history_state()
    state.update(exchanges=len(messages) // 2, last_turn=seen or None,
                 idle_now=bool(messages) and conv.is_idle(time.time()), sent=sent)
    return state


def _request_response(messages, *, on_sentence=None, check=None, task_id=None) -> str:
    """Ask the model, under the system prompt, for a reply to `messages`."""
    return llm.request_response(messages, SYSTEM_PROMPT, on_sentence=on_sentence,
                                check=check, task_id=task_id)


def respond(text: str, *, on_sentence=None, check=None, task_id=None, speaker=None) -> str:
    text = (text or "").strip()
    if not text:
        raise ValueError("input must not be empty")
    conv = conversation.current
    # Background summaries (of an idle conversation, or of trimmed messages) are
    # started after the lock is released, so they never hold up a turn.
    jobs = []
    try:
        # Keep concurrent Nest, HTTP and browser turns in one conversation order.
        with conv.lock:
            if check:
                check()
            jobs.append(conv.expire(time.time()))
            handled = skills.handle(text, speaker or _TURN_SPEAKERS.pop(task_id, None))
            if handled is not None:
                _name, reply, record = handled
                skills.mark_skill_turn(task_id)
                if record:
                    conv.record({"role": "user", "content": text},
                                {"role": "assistant", "content": reply})
                # Streaming replies are spoken from this callback; without it a
                # skill's answer would be silent when LLM streaming is on. Split it
                # so a long answer starts playing after its first sentence.
                if on_sentence:
                    _speak_sentences(reply, on_sentence)
            else:
                user_message = {"role": "user", "content": text}
                messages = conv.request_messages(user_message)
                if task_id is not None:
                    reply = _request_response(messages, on_sentence=on_sentence, check=check, task_id=task_id)
                elif on_sentence is None and check is None:
                    reply = _request_response(messages)
                else:
                    reply = _request_response(messages, on_sentence=on_sentence, check=check)
                if check:
                    check()
                # Failed/cancelled requests and spoken diagnostics are not chat context.
                conv.record(user_message, {"role": "assistant", "content": reply})
            jobs.append(conv.plan_trim())
            conv.save()
        return reply
    except TaskCancelled:
        raise
    except Exception as exc:
        error = str(exc).strip() or type(exc).__name__
        reply = f"Sorry, I couldn't generate an answer. The error was: {error}"
        if on_sentence:
            _speak_sentences(reply, on_sentence)
        return reply
    finally:
        for job in jobs:
            if job:
                conversation._spawn(*job)


def _speak_sentences(text, on_sentence) -> None:
    """Hand a finished reply to a streaming callback one sentence at a time."""
    lines = LineBuffer(on_sentence)
    lines.feed(text)
    lines.finish()
