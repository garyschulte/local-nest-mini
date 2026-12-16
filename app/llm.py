"""The LLM transport: one streamed request to an OpenAI-compatible API.

Builds the payload, runs the web-tool loop, speaks the reply sentence by
sentence, and parses Chat Completions or Responses API streams. Knows nothing
about the conversation: callers pass the messages and the system prompt.
"""

import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .tasks import TASKS
from .telemetry import combine_usage, text_usage
from .sentences import LineBuffer
from . import speech, web_tools, responses_api
from .config import env_str


LLM_TIMEOUT = 300
CHARS_PER_TOKEN_GUESS = 4.0
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
# Characters per token, measured from the last request the model reported
# usage for; turns a character count into a token estimate for any history.
_chars_per_token = None


def _configured():
    base_url = env_str("LLM_BASE_URL").rstrip("/")
    model = env_str("LLM_MODEL")
    if not base_url or not model:
        raise RuntimeError("LLM_BASE_URL and LLM_MODEL must be configured")
    return base_url, model


def _headers():
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    api_key = env_str("LLM_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def api_style(base_url):
    style = env_str("LLM_API", "auto").lower()
    if style == "auto":
        return "responses" if urlsplit(base_url).hostname == "api.openai.com" else "chat_completions"
    if style not in {"responses", "chat_completions"}:
        raise RuntimeError("LLM_API must be auto, responses, or chat_completions")
    return style


def prompt_chars(messages) -> int:
    return sum(len(message["content"]) for message in messages
               if isinstance(message.get("content"), str))


def measure(message, chars) -> None:
    """Calibrate characters per token from the usage the model reported."""
    global _chars_per_token
    usage = message.get("usage") or {}
    tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
    if isinstance(tokens, (int, float)) and tokens > 0 and chars > 0:
        _chars_per_token = chars / tokens


def estimate_tokens(chars) -> tuple[int, bool]:
    """(estimated tokens, whether the estimate is calibrated from real usage)."""
    return round(chars / (_chars_per_token or CHARS_PER_TOKEN_GUESS)), _chars_per_token is not None


def context_window():
    """Tokens the loaded model accepts: LLM_CONTEXT_WINDOW, else Ollama's /api/ps."""
    configured = env_str("LLM_CONTEXT_WINDOW")
    if configured.isdigit():
        return int(configured)
    base_url = env_str("LLM_BASE_URL").rstrip("/")
    model = env_str("LLM_MODEL")
    if not base_url or not model:
        return None
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    try:
        with urlopen(f"{root}/api/ps", timeout=1) as response:
            loaded = json.load(response).get("models") or []
    except (OSError, ValueError):
        return None
    for entry in loaded:
        if model in (entry.get("name"), entry.get("model")) and entry.get("context_length"):
            return int(entry["context_length"])
    return None


def complete(instructions: str, text: str) -> str:
    """One plain answer to `text` under `instructions`, with no tools (e.g. a summary)."""
    base_url, model = _configured()
    payload = {"model": model}
    if api_style(base_url) == "responses":
        payload.update(instructions=instructions, store=False,
                       input=[{"role": "user", "content": text}])
        message = responses_completion(base_url, payload, _headers())
    else:
        payload["messages"] = [{"role": "system", "content": instructions},
                               {"role": "user", "content": text}]
        message = chat_completion(base_url, payload, _headers())
    reply = (message or {}).get("content")
    if not isinstance(reply, str) or not reply.strip():
        raise RuntimeError("LLM API returned an empty message")
    return reply.strip()


def request_response(messages: list[dict[str, str]], system: str, *,
                     on_sentence=None, check=None, task_id=None) -> str:
    """Ask the model for a spoken reply to `messages`, running web tools as it asks.

    `system` is the persona prompt; web-tool instructions are appended when tools
    are on. Sentences go to on_sentence as they stream in; check() is called
    between chunks to cancel; with a task_id, timing and usage go to the task."""
    base_url, model = _configured()
    url = urlsplit(base_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment:
        raise RuntimeError("LLM_BASE_URL must be an HTTP(S) API base URL, e.g. http://localhost:8000/v1")
    tools = web_tools.definitions()
    limit = web_tools.max_calls()
    responses = api_style(base_url) == "responses"
    instructions = system + (web_tools.instructions() if tools else "")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": instructions},
            *messages,
        ],
    }
    if responses:
        payload.pop("messages")
        payload.update(instructions=instructions, input=list(messages), store=False,
                       include=["reasoning.encrypted_content"])
        tools = [{"type": "function", **tool["function"]} for tool in tools]
    reasoning = env_str("LLM_REASONING_EFFORT")
    if reasoning:
        if responses:
            payload["reasoning"] = {"effort": reasoning}
        else:
            payload["reasoning_effort"] = reasoning
    # Always stream: sentences are spoken as they arrive.
    payload["stream"] = True
    # Local servers (Ollama, llama.cpp, vLLM) report prompt tokens with this,
    # which calibrates the context-size estimate.
    if not responses and (url.hostname.endswith(".openai.azure.com")
                          or url.hostname in {"api.openai.com", "openrouter.ai", *LOCAL_HOSTS}):
        payload["stream_options"] = {"include_usage": True}
    headers = _headers()
    used = 0
    announced = False
    started = time.monotonic()
    first = None
    usage = []
    while True:
        if check:
            check()
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "none" if used >= limit else "auto"
        sentences = LineBuffer(on_sentence) if on_sentence else None

        def delta(text):
            nonlocal first
            if text and first is None:
                first = time.monotonic()
            if sentences:
                sentences.feed(text)

        completion = responses_completion if responses else chat_completion
        message = completion(base_url, payload, headers,
                             on_delta=delta if sentences or task_id else None, check=check)
        if task_id:
            usage.append(text_usage(message, model, url.hostname))
        if used == 0:
            measure(message, len(instructions) + prompt_chars(messages))
        calls = message.get("tool_calls")
        if not calls:
            reply = message.get("content")
            if not isinstance(reply, str) or not reply.strip():
                raise RuntimeError("LLM API returned an empty assistant message")
            done = time.monotonic()
            if sentences:
                sentences.finish()
            if task_id:
                local = url.hostname in LOCAL_HOSTS
                TASKS.start(task_id, "process", metrics={
                    "local": local, "cloud": not local, "total_seconds": done - started,
                    "first_chunk_seconds": (first or done) - started, **combine_usage(usage),
                })
            return reply.strip()
        if sentences and sentences.emitted:
            raise RuntimeError("LLM API requested tools after starting the spoken answer")
        if not tools or used >= limit:
            raise RuntimeError("LLM API requested tools after tool use was disabled")
        if not isinstance(calls, list) or any(
            not isinstance(call, dict) or not isinstance(call.get("id"), str)
            or call.get("type") != "function" or not isinstance(call.get("function"), dict)
            for call in calls
        ):
            raise RuntimeError("LLM API returned invalid tool calls")
        assistant = {"role": "assistant", "content": message.get("content"), "tool_calls": calls}
        if isinstance(message.get("reasoning_content"), str):
            assistant["reasoning_content"] = message["reasoning_content"]
        if responses:
            # Preserve reasoning and function-call items in order for stateless
            # tool continuations; a call_id alone is insufficient for reasoning models.
            payload["input"].extend(message["response_output"])
        else:
            payload["messages"].append(assistant)
        for call in calls:
            if used >= limit:
                output = "Tool limit reached. Finish this answer using the available evidence."
            else:
                used += 1
                function = call["function"]
                if on_sentence and not announced:
                    # Heard while the search runs; not part of the model's reply or history.
                    announced = True
                    phrase = web_tools.announcement(function.get("name", ""))
                    if phrase:
                        on_sentence(phrase)
                output = web_tools.execute(function.get("name", ""), function.get("arguments", ""))
            if responses:
                payload["input"].append({"type": "function_call_output", "call_id": call["id"], "output": output})
            else:
                payload["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": output})
        if used >= limit:
            count = speech.words(limit) if limit < 100 else str(limit)
            notice = f"The {count}-tool limit for this response is reached. Make no more tool calls; " \
                "give your final spoken answer using available evidence. "
            notice += f"The next user message has a fresh {count}-tool allowance."
            if responses:
                payload["instructions"] = instructions + "\n\n" + notice
            else:
                payload["messages"].append({"role": "system", "content": notice})


def chat_completion(base_url, payload, headers, *, on_delta=None, check=None):
    return _http_completion(base_url, "/chat/completions", payload, headers,
                            normalize=_chat_message, read_stream=_stream_message,
                            on_delta=on_delta, check=check)


def responses_completion(base_url, payload, headers, *, on_delta=None, check=None):
    return _http_completion(base_url, "/responses", payload, headers,
                            normalize=responses_api.message, read_stream=responses_api.stream_message,
                            on_delta=on_delta, check=check)


def _http_completion(base_url, path, payload, headers, *, normalize, read_stream, on_delta, check):
    if payload.get("stream"):
        headers = {**headers, "Accept": "text/event-stream"}
    request = Request(base_url + path,
                      data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers)
    try:
        with urlopen(request, timeout=LLM_TIMEOUT) as response:
            if response.headers.get_content_type() == "text/event-stream":
                return read_stream(response, on_delta, check)
            result = json.load(response)
    except HTTPError as exc:
        # Do not echo provider bodies, which may include credentials or request text.
        exc.close()
        raise RuntimeError(f"LLM API returned HTTP {exc.code}") from None
    except (URLError, TimeoutError, OSError):
        raise RuntimeError("LLM API request failed or timed out") from None
    except (ValueError, UnicodeError):
        raise RuntimeError("LLM API returned invalid JSON") from None
    message = normalize(result)
    if on_delta and not message.get("tool_calls") and isinstance(message.get("content"), str):
        on_delta(message["content"])
    return message


def _chat_message(result):
    try:
        message = result["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("LLM API returned no assistant message") from None
    if not isinstance(message, dict):
        raise RuntimeError("LLM API returned no assistant message")
    return {**message, **{key: result[key] for key in ("usage", "cost_usd") if key in result}}


def _stream_message(response, on_delta=None, check=None):
    content, reasoning, calls = [], [], {}
    data = []
    finished = False
    usage = {}
    for raw in response:
        if check:
            check()
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
            continue
        if line or not data:
            continue
        event = "\n".join(data)
        data = []
        if event == "[DONE]":
            finished = True
            break
        chunk = json.loads(event)
        if "error" in chunk:
            raise RuntimeError("LLM API reported a streaming error")
        for key in ("usage", "cost_usd"):
            if chunk.get(key) is not None:
                usage[key] = chunk[key]
        for choice in chunk.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            for call in delta.get("tool_calls") or []:
                target = calls.setdefault(call["index"], {"id": "", "type": "function",
                                                           "function": {"name": "", "arguments": ""}})
                if call.get("id"):
                    target["id"] += call["id"]
                for key in ("name", "arguments"):
                    target["function"][key] += (call.get("function") or {}).get(key) or ""
            text = delta.get("content")
            if isinstance(text, str):
                content.append(text)
                if on_delta and not calls:
                    on_delta(text)
            if isinstance(delta.get("reasoning_content"), str):
                reasoning.append(delta["reasoning_content"])
            reason = choice.get("finish_reason")
            if reason in {"length", "content_filter"}:
                raise RuntimeError("LLM API ended the response before it was complete")
            if reason:
                finished = True
    if not finished:
        raise RuntimeError("LLM API stream ended before completion")
    message = {"role": "assistant", "content": "".join(content), **usage}
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    return message
