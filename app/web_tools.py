"""Web search for the model, as function tools, backed by Brave Search.

With BRAVE_API_KEY set the model gets web_search, news_search and, with
BRAVE_LOCAL=1, local_search; see app/brave.py. WEB_SEARCH=off turns them off.

Ollama only sees the tool descriptions. When the model asks for a search, this
module makes the request with the key from the environment and returns the
results as the tool's output; the key never reaches the model.
"""

import json
import os

from . import brave

MAX_OUTPUT_BYTES = 16000
# Spoken by the speaker, not the model, while the first search runs, so the
# wait isn't silent. WEB_TOOL_ANNOUNCE=0 turns them off.
ANNOUNCEMENTS = {
    "web_search": "Let me look that up.",
    "news_search": "Let me check the news.",
    "local_search": "Let me look for places nearby.",
}
_NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def provider():
    """"brave", or None when web search is off or has no key."""
    choice = os.environ.get("WEB_SEARCH", "auto").strip().lower()
    if choice in ("off", "none", "0", "false", "no"):
        return None
    return "brave" if os.environ.get("BRAVE_API_KEY", "").strip() else None


def available() -> bool:
    return provider() is not None


def definitions() -> list:
    """The tools to offer the model: none when web search is off."""
    return brave.definitions() if available() else []


def max_calls() -> int:
    """Tool calls allowed per answer: WEB_TOOL_CALLS, else 2."""
    try:
        return max(1, int(os.environ["WEB_TOOL_CALLS"]))
    except (KeyError, ValueError):
        return 2


def announcement(name) -> str:
    """What the speaker says when the model starts a search; "" when off."""
    if os.environ.get("WEB_TOOL_ANNOUNCE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return ""
    return ANNOUNCEMENTS.get(name, ANNOUNCEMENTS["web_search"])


def instructions() -> str:
    """What the system prompt says about the tools; empty when there are none."""
    if not available():
        return ""
    return brave.instructions(_NUMBERS.get(max_calls(), str(max_calls())))


def execute(name: str, arguments: str) -> str:
    try:
        output = brave.execute(name, json.loads(arguments))
    except (ValueError, TypeError, RuntimeError) as exc:
        output = json.dumps({"error": str(exc)}, ensure_ascii=False)
    print(json.dumps({"kind": "web_tool", "provider": provider(), "tool": name,
                      "chars": len(output), "error": output.startswith('{"error"')}), flush=True)
    encoded = output.encode("utf-8")
    if len(encoded) > MAX_OUTPUT_BYTES:
        return encoded[:MAX_OUTPUT_BYTES].decode("utf-8", errors="ignore") + "\n[Tool result truncated.]"
    return output
