"""Exercise the LLM wire protocol and reply-to-playback path without providers."""

from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from app import conversation, llm, processor
from app.tasks import TaskCancelled, TaskStore
from tests.support import post_json, serving

WITH_TIME = processor._with_time  # ProcessorTests replaces it


class FakeAPI(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.requests.append({
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "body": json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
        })
        self.send_response(self.server.status)
        self.send_header("Content-Type", self.server.content_type)
        self.end_headers()
        if self.server.prefix:
            self.wfile.write(self.server.prefix)
            self.wfile.flush()
            self.server.prefix_sent.set()
            self.server.release.wait(3)
        self.wfile.write(self.server.bodies.pop(0) if self.server.bodies else self.server.body)


class ProcessorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = cls.enterClassContext(serving(FakeAPI))

    def setUp(self):
        fresh = patch.object(conversation, "current", conversation.Conversation())
        fresh.start()
        self.addCleanup(fresh.stop)
        self.conv = conversation.current
        # Run the background compaction inline; the lock is released by then.
        inline = patch.object(conversation, "_spawn", lambda target, args: target(*args))
        inline.start()
        self.addCleanup(inline.stop)
        # The time note changes by the minute; test_the_model_is_told_the_time covers it.
        plain = patch.object(processor, "_with_time", dict)
        plain.start()
        self.addCleanup(plain.stop)
        self.api.requests = []
        self.api.bodies = []
        self.api.content_type = "application/json"
        self.api.prefix = b""
        self.api.prefix_sent = threading.Event()
        self.api.release = threading.Event()
        self.api.status = 200
        self.reply = "Hello! How are you?"
        self.api.body = json.dumps({"choices": [{"message": {"content": self.reply}}]}).encode()
        env = patch.dict(os.environ, {
            "LLM_BASE_URL": f"{self.api.url}/v1/",
            "LLM_MODEL": "local-model",
        }, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_the_model_is_told_the_time_but_the_history_is_not(self):
        note = "[Local date and time: Sunday, December 13, 2026, 04:05 PM PST]"
        with patch.object(processor, "_with_time", WITH_TIME), \
                patch.object(processor.clock, "context_note", return_value=note):
            processor.respond("What time is it in Tokyo?")
        self.assertEqual(self.api.requests[-1]["body"]["messages"][-1],
                         {"role": "user", "content": f"What time is it in Tokyo?\n{note}"})
        self.assertEqual(self.conv.history[0],
                         {"role": "user", "content": "What time is it in Tokyo?"})

    def test_prompt_unicode_markup_and_optional_fields(self):
        self.assertEqual(processor.respond("  Hello  "), self.reply)
        request = self.api.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertIsNone(request["authorization"])
        self.assertEqual(request["body"], {
            "model": "local-model",
            "messages": [
                {"role": "system", "content": processor.system_prompt()},
                {"role": "user", "content": "Hello"},
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
        })

    def test_authentication_and_reasoning_when_configured(self):
        with patch.dict(os.environ, {"LLM_API_KEY": "test-key", "LLM_REASONING_EFFORT": "low"}):
            processor.respond("Hello")
        self.assertEqual(self.api.requests[0]["authorization"], "Bearer test-key")
        self.assertEqual(self.api.requests[0]["body"]["reasoning_effort"], "low")

    def test_follow_up_includes_previous_user_and_assistant(self):
        processor.respond("My name is Alex")
        processor.respond("What is my name?")
        self.assertEqual(self.api.requests[-1]["body"]["messages"], [
            {"role": "system", "content": processor.system_prompt()},
            {"role": "user", "content": "My name is Alex"},
            {"role": "assistant", "content": self.reply},
            {"role": "user", "content": "What is my name?"},
        ])

    def test_history_trims_in_chunks_to_keep_the_prompt_prefix_stable(self):
        # A rolling window would change the first message every turn and void
        # the model's prompt cache; trimming in chunks keeps it stable.
        with patch.object(conversation, "HISTORY_LIMIT", 6), \
                patch.object(conversation, "HISTORY_KEEP", 2), \
                patch.object(conversation, "HISTORY_SUMMARY", False):
            starts = []
            for turn in range(8):
                self.api.body = json.dumps(
                    {"choices": [{"message": {"content": f"answer {turn}"}}]}).encode()
                processor.respond(f"question {turn}")
                starts.append(self.api.requests[-1]["body"]["messages"][1:2])
                self.assertLessEqual(len(self.conv.history), 6)
            # Eight turns, but the prefix moved only when a trim happened.
            changes = sum(1 for a, b in zip(starts, starts[1:]) if a != b)
            self.assertLessEqual(changes, 3)
            self.assertEqual(list(self.conv.history)[-2:], [
                {"role": "user", "content": "question 7"},
                {"role": "assistant", "content": "answer 7"},
            ])

    def test_trimming_summarises_instead_of_discarding(self):
        with patch.object(conversation, "HISTORY_LIMIT", 4), \
                patch.object(conversation, "HISTORY_KEEP", 2):
            for turn in range(2):
                self.api.body = json.dumps(
                    {"choices": [{"message": {"content": f"answer {turn}"}}]}).encode()
                processor.respond(f"question {turn}")
            # The third turn pushes past the limit and triggers a summary.
            self.api.body = json.dumps(
                {"choices": [{"message": {"content": "notes about earlier"}}]}).encode()
            processor.respond("question 2")
        # The summariser saw the dropped exchanges, not the persona prompt.
        summary_request = self.api.requests[-1]["body"]["messages"]
        self.assertEqual(summary_request[0]["content"], conversation.SUMMARY_PROMPT)
        self.assertIn("question 0", summary_request[1]["content"])
        self.assertEqual(self.conv.summary, "notes about earlier")
        self.assertEqual(len(self.conv.history), 2)
        # ... and the next turn carries the summary instead of the raw history.
        self.api.body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        processor.respond("question 3")
        messages = self.api.requests[-1]["body"]["messages"]
        self.assertEqual(messages[0]["content"], processor.system_prompt())
        self.assertIn("notes about earlier", messages[1]["content"])
        self.assertNotIn("question 0", json.dumps(messages))

    def test_memory_state_reports_the_conversation(self):
        self.assertEqual(processor.history_state()["messages"], 0)
        processor.respond("Remember this")
        state = processor.history_state()
        self.assertEqual(state["messages"], 2)
        self.assertEqual(state["summary"], "")
        self.assertFalse(state["summarising"])
        self.assertEqual(state["limit"], conversation.HISTORY_LIMIT)

    def test_context_snapshot_lists_what_the_model_is_sent(self):
        processor.respond("Remember this")
        self.conv.summary = "notes about earlier"
        snapshot = processor.context_snapshot()
        self.assertEqual([m["kind"] for m in snapshot["sent"]],
                         ["instructions", "summary", "message", "message"])
        self.assertEqual(snapshot["sent"][0]["content"], processor.system_prompt())
        self.assertEqual(snapshot["sent"][2], {"role": "user", "kind": "message", "content": "Remember this"})
        self.assertEqual((snapshot["messages"], snapshot["exchanges"]), (2, 1))
        self.assertFalse(snapshot["idle_now"])

    def test_compact_conversation_keeps_the_newest(self):
        self.assertEqual(processor.compact_conversation(), (0, 0))
        with patch.object(conversation, "HISTORY_KEEP", 2), \
                patch.object(conversation, "_summarize", return_value="short notes"):
            for turn in range(3):
                processor.respond(f"question {turn}")
            self.assertEqual(processor.compact_conversation(), (4, 2))
        self.assertEqual(self.conv.summary, "short notes")
        self.assertEqual(len(self.conv.history), 2)

    def test_failed_summary_falls_back_to_truncation(self):
        with patch.object(conversation, "HISTORY_LIMIT", 4), \
                patch.object(conversation, "HISTORY_KEEP", 2):
            for turn in range(2):
                processor.respond(f"question {turn}")
            with patch.object(conversation, "_summarize", side_effect=RuntimeError("no")):
                processor.respond("question 2")
        self.assertEqual(self.conv.summary, "")
        self.assertEqual(len(self.conv.history), 2)
        self.assertFalse(self.conv.compacting)

    def test_summary_is_discarded_if_the_conversation_was_reset(self):
        captured = []
        with patch.object(conversation, "HISTORY_LIMIT", 4), \
                patch.object(conversation, "HISTORY_KEEP", 2), \
                patch.object(conversation, "_spawn", lambda target, args: captured.append((target, args))):
            for turn in range(3):
                processor.respond(f"question {turn}")
        self.assertTrue(captured)
        processor.reset_history()
        target, args = captured[0]
        with patch.object(conversation, "_summarize", return_value="stale notes"):
            target(*args)
        self.assertEqual(self.conv.summary, "")
        self.assertEqual(list(self.conv.history), [])

    def test_summarising_can_be_disabled(self):
        with patch.object(conversation, "HISTORY_LIMIT", 4), \
                patch.object(conversation, "HISTORY_KEEP", 2), \
                patch.object(conversation, "HISTORY_SUMMARY", False), \
                patch.object(conversation, "_summarize", side_effect=AssertionError("called")):
            for turn in range(3):
                processor.respond(f"question {turn}")
        self.assertEqual(self.conv.summary, "")
        self.assertEqual(len(self.conv.history), 2)

    def test_idle_conversations_are_forgotten(self):
        processor.respond("Remember this")
        self.assertTrue(self.conv.history)
        with patch.object(conversation, "HISTORY_IDLE_SECONDS", 60), \
                patch.object(conversation, "HISTORY_IDLE_ACTION", "forget"), \
                patch.object(processor.time, "time",
                             return_value=self.conv.seen + 61):
            processor.respond("Unrelated question")
        # Only the new exchange survives the idle reset.
        self.assertEqual(self.api.requests[-1]["body"]["messages"], [
            {"role": "system", "content": processor.system_prompt()},
            {"role": "user", "content": "Unrelated question"},
        ])

    def test_idle_conversations_are_compacted_before_the_next_question(self):
        processor.respond("Remember this")
        later = self.conv.seen + 61
        with patch.object(conversation, "HISTORY_IDLE_SECONDS", 60), \
                patch.object(conversation, "_summarize", return_value="They asked me to remember this.") as write:
            self.conv.idle_check(later - 2)  # not idle yet
            write.assert_not_called()
            self.conv.idle_check(later)
        write.assert_called_once()
        self.assertEqual(list(self.conv.history), [])
        self.assertEqual(self.conv.summary, "They asked me to remember this.")
        with patch.object(conversation, "HISTORY_IDLE_SECONDS", 60), \
                patch.object(processor.time, "time", return_value=later + 1):
            processor.respond("Next question")
        self.assertEqual(self.api.requests[-1]["body"]["messages"], [
            {"role": "system", "content": processor.system_prompt()},
            {"role": "system", "content": "Summary of earlier conversation:\nThey asked me to remember this."},
            {"role": "user", "content": "Next question"},
        ])

    def test_idle_compaction_at_the_next_turn_when_the_watcher_did_not_run(self):
        processor.respond("Remember this")
        with patch.object(conversation, "HISTORY_IDLE_SECONDS", 60), \
                patch.object(conversation, "_summarize", return_value="notes"), \
                patch.object(processor.time, "time", return_value=self.conv.seen + 61):
            processor.respond("Next question")
        self.assertEqual(self.conv.summary, "notes")
        self.assertEqual(len(self.conv.history), 2)  # only the new exchange
        self.assertEqual(self.conv.history[0]["content"], "Next question")

    def test_a_slow_idle_summary_does_not_hold_up_the_next_turn(self):
        processor.respond("Remember this")
        started, release = threading.Event(), threading.Event()
        threads = []

        def slow_summary(messages, previous):
            started.set()
            release.wait(10)
            return "They asked me to remember this."

        def spawn(target, args):
            threads.append(threading.Thread(target=target, args=args, daemon=True))
            threads[-1].start()

        replies = []
        try:
            with patch.object(conversation, "HISTORY_IDLE_SECONDS", 60), \
                    patch.object(conversation, "_spawn", spawn), \
                    patch.object(conversation, "_summarize", side_effect=slow_summary), \
                    patch.object(processor.time, "time", return_value=self.conv.seen + 61):
                turn = threading.Thread(target=lambda: replies.append(processor.respond("Next question")))
                turn.start()
                turn.join(5)
                self.assertFalse(turn.is_alive(), "respond() waited for the idle summary")
                self.assertTrue(started.wait(5))
                self.assertFalse(release.is_set())
                self.assertEqual(replies, [self.reply])
                # The new turn starts fresh, with the previous (empty) summary.
                self.assertEqual(self.api.requests[-1]["body"]["messages"], [
                    {"role": "system", "content": processor.system_prompt()},
                    {"role": "user", "content": "Next question"},
                ])
                self.assertTrue(processor.history_state()["summarising"])
                # Nothing holds the conversation while the summary is written.
                self.assertTrue(self.conv.lock.acquire(timeout=1))
                self.conv.lock.release()
        finally:
            release.set()
            for thread in threads:
                thread.join(5)
        self.assertEqual(self.conv.summary, "They asked me to remember this.")
        self.assertEqual([m["content"] for m in self.conv.history], ["Next question", self.reply])
        self.assertFalse(processor.history_state()["summarising"])

    def test_a_failed_idle_summary_puts_the_conversation_back(self):
        processor.respond("Remember this")
        with patch.object(conversation, "HISTORY_IDLE_SECONDS", 60), \
                patch.object(conversation, "_summarize", side_effect=RuntimeError("down")), \
                patch.object(processor.time, "time", return_value=self.conv.seen + 61):
            processor.respond("Next question")
        self.assertEqual([m["content"] for m in self.conv.history][::2], ["Remember this", "Next question"])
        self.assertEqual((self.conv.summary, self.conv.pending, self.conv.compacting), ("", [], 0))

    def test_an_idle_summary_is_discarded_if_the_conversation_is_forgotten(self):
        processor.respond("Remember this")
        captured = []
        with patch.object(conversation, "HISTORY_IDLE_SECONDS", 60), \
                patch.object(conversation, "_spawn", lambda target, args: captured.append((target, args))), \
                patch.object(processor.time, "time", return_value=self.conv.seen + 61):
            processor.respond("Next question")
        processor.reset_history()
        target, args = captured[0]
        with patch.object(conversation, "_summarize", return_value="stale notes"):
            target(*args)
        self.assertEqual((self.conv.summary, list(self.conv.history)), ("", []))
        self.assertFalse(self.conv.compacting)

    def test_failed_idle_compaction_keeps_the_history(self):
        processor.respond("Remember this")
        with patch.object(conversation, "HISTORY_IDLE_SECONDS", 60), \
                patch.object(self.conv, "idle_failed_at", 0.0), \
                patch.object(conversation, "_summarize", side_effect=RuntimeError("down")) as write:
            self.conv.idle_check(self.conv.seen + 61)
            self.conv.idle_check(self.conv.seen + 62)  # waits before retrying
        self.assertEqual(write.call_count, 1)
        self.assertEqual(len(self.conv.history), 2)

    def test_compact_now_keeps_the_newest_messages(self):
        for turn in range(3):
            processor.respond(f"question {turn}")
        with patch.object(conversation, "_summarize", return_value="earlier notes") as write:
            self.assertEqual(self.conv.compact_now(2), 4)
        self.assertEqual(write.call_args[0][0][0]["content"], "question 0")
        self.assertEqual(self.conv.summary, "earlier notes")
        self.assertEqual(self.conv.history[0]["content"], "question 2")

    def test_compact_now_discards_a_background_summary_in_flight(self):
        captured = []
        with patch.object(conversation, "HISTORY_LIMIT", 4), \
                patch.object(conversation, "HISTORY_KEEP", 2), \
                patch.object(conversation, "_spawn", lambda target, args: captured.append((target, args))):
            for turn in range(3):
                processor.respond(f"question {turn}")
        with patch.object(conversation, "_summarize", return_value="now"):
            self.conv.compact_now(0)
        target, args = captured[0]
        with patch.object(conversation, "_summarize", return_value="stale"):
            target(*args)
        self.assertEqual(self.conv.summary, "now")
        self.assertEqual(list(self.conv.history), [])

    def test_the_conversation_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "conversation.json"
            with patch.object(self.conv, "store_path", None):
                processor.load_history(path)  # nothing saved yet
                processor.respond("Remember this")
                self.conv.summary = "older notes"
                processor.respond("And this")
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                saved = json.loads(path.read_text())
                self.assertEqual(len(saved["history"]), 4)
                self.conv.history.clear()
                self.conv.summary = ""
                processor.load_history(path)
                self.assertEqual([m["content"] for m in self.conv.history][::2],
                                 ["Remember this", "And this"])
                self.assertEqual(self.conv.summary, "older notes")
                processor.reset_history()
                self.assertEqual(json.loads(path.read_text())["history"], [])
                self.assertEqual(json.loads(path.read_text())["summary"], "")

    def test_a_damaged_save_file_starts_fresh(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "conversation.json"
            path.write_text("{not json")
            with patch.object(self.conv, "store_path", None):
                processor.load_history(path)
            self.assertEqual(list(self.conv.history), [])

    def test_reset_history_clears_the_conversation(self):
        processor.respond("Remember this")
        with patch.object(self.conv, "summary", "old notes"):
            pass
        self.assertEqual(processor.reset_history(), 2)
        self.assertEqual(self.conv.summary, "")
        self.assertEqual(list(self.conv.history), [])
        processor.respond("Fresh start")
        self.assertEqual(self.api.requests[-1]["body"]["messages"], [
            {"role": "system", "content": processor.system_prompt()},
            {"role": "user", "content": "Fresh start"},
        ])

    def test_failed_and_cancelled_turns_leave_context_unchanged(self):
        processor.respond("Remember this")
        saved = list(self.conv.history)
        for failure in (TimeoutError(), TaskCancelled("interrupted")):
            with patch.object(llm, "urlopen", side_effect=failure):
                if isinstance(failure, TaskCancelled):
                    with self.assertRaises(TaskCancelled):
                        processor.respond("discard this")
                else:
                    processor.respond("discard this")
            self.assertEqual(list(self.conv.history), saved)
        processor.respond("Follow up")
        self.assertEqual(self.api.requests[-1]["body"]["messages"][1:-1], saved)

    def test_overlapping_requests_share_completed_context(self):
        entered, release, second_started = threading.Event(), threading.Event(), threading.Event()
        requests = []

        def request(messages):
            requests.append(messages)
            if len(requests) == 1:
                entered.set()
                if not release.wait(3):
                    raise RuntimeError("test request was not released")
            return "reply " + messages[-1]["content"]

        def second_turn():
            second_started.set()
            return processor.respond("second")

        with patch.object(processor, "_request_response", side_effect=request):
            first = threading.Thread(target=processor.respond, args=("first",))
            second = threading.Thread(target=second_turn)
            first.start()
            try:
                self.assertTrue(entered.wait(3))
                second.start()
                self.assertTrue(second_started.wait(3))
            finally:
                release.set()
                first.join(3)
                if second.ident is not None:
                    second.join(3)
            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
        self.assertEqual(requests, [
            [{"role": "user", "content": "first"}],
            [{"role": "user", "content": "first"},
             {"role": "assistant", "content": "reply first"},
             {"role": "user", "content": "second"}],
        ])

    @staticmethod
    def tool_call(index, name="web_search", arguments='{"query":"current facts"}'):
        return {"id": f"call-{index}", "type": "function", "function": {
            "name": name, "arguments": arguments,
        }}

    def queue_messages(self, *messages):
        self.api.bodies = [json.dumps({"choices": [{"message": message}]}).encode()
                           for message in messages]

    def test_two_searches_feed_final_reply_without_polluting_history(self):
        search = self.tool_call(1)
        read = self.tool_call(2, "news_search", '{"query":"today"}')
        self.queue_messages({"content": None, "tool_calls": [search]},
                            {"content": None, "tool_calls": [read]},
                            {"content": "Here is the verified answer."})
        with patch.dict(os.environ, {"BRAVE_API_KEY": "test", "BRAVE_LOCAL": "0"}), \
             patch.object(processor.web_tools, "execute", side_effect=["search results", "page content"]) as execute:
            self.assertEqual(processor.respond("What happened today?"), "Here is the verified answer.")
        self.assertEqual(execute.call_args_list[0].args, ("web_search", search["function"]["arguments"]))
        self.assertEqual(execute.call_args_list[1].args, ("news_search", read["function"]["arguments"]))
        messages = self.api.requests[-1]["body"]["messages"]
        self.assertEqual([m["content"] for m in messages if m["role"] == "tool"],
                         ["search results", "page content"])
        self.assertEqual([t["function"]["name"] for t in self.api.requests[0]["body"]["tools"]],
                         ["web_search", "news_search"])
        self.assertEqual(list(self.conv.history), [
            {"role": "user", "content": "What happened today?"},
            {"role": "assistant", "content": "Here is the verified answer."},
        ])

    def test_tool_budget_caps_repeated_rounds_and_resets_for_next_response(self):
        rounds = [{"content": None, "tool_calls": [self.tool_call(i)]} for i in range(5)]
        self.queue_messages(*rounds, {"content": "Final answer"},
                            {"content": None, "tool_calls": [self.tool_call(6)]},
                            {"content": "Follow-up answer"})
        with patch.dict(os.environ, {"BRAVE_API_KEY": "test", "WEB_TOOL_CALLS": "5"}), \
             patch.object(processor.web_tools, "execute", return_value="evidence") as execute:
            self.assertEqual(processor.respond("Research this"), "Final answer")
            self.assertEqual(execute.call_count, 5)
            final = self.api.requests[-1]["body"]
            self.assertEqual(final["tool_choice"], "none")
            self.assertIn("five-tool limit", final["messages"][-1]["content"])
            self.assertEqual(processor.respond("More details"), "Follow-up answer")
            self.assertEqual(execute.call_count, 6)
            self.assertEqual(self.api.requests[6]["body"]["tool_choice"], "auto")
            self.assertEqual(len(self.conv.history), 4)

    def test_brave_offers_search_only_and_allows_two_calls(self):
        rounds = [{"content": None, "tool_calls": [self.tool_call(i)]} for i in range(2)]
        self.queue_messages(*rounds, {"content": "From the snippets."})
        with patch.dict(os.environ, {"BRAVE_API_KEY": "test", "BRAVE_LOCAL": "0"}), \
             patch.object(processor.web_tools, "execute", return_value="snippets") as execute:
            self.assertEqual(processor.respond("Who won last night?"), "From the snippets.")
        self.assertEqual(execute.call_count, 2)
        first, final = self.api.requests[0]["body"], self.api.requests[-1]["body"]
        self.assertEqual([t["function"]["name"] for t in first["tools"]], ["web_search", "news_search"])
        self.assertIn("at most two times", first["messages"][0]["content"])
        self.assertEqual(final["tool_choice"], "none")
        self.assertIn("two-tool limit", final["messages"][-1]["content"])

    def test_tool_budget_counts_each_call_in_an_oversized_batch(self):
        self.queue_messages({"content": None, "tool_calls": [self.tool_call(i) for i in range(8)]},
                            {"content": "Answer from five searches"})
        with patch.dict(os.environ, {"BRAVE_API_KEY": "test", "WEB_TOOL_CALLS": "5"}), \
             patch.object(processor.web_tools, "execute", return_value="evidence") as execute:
            self.assertEqual(processor.respond("Research"), "Answer from five searches")
            self.assertEqual(execute.call_count, 5)
        final = self.api.requests[-1]["body"]
        outputs = [m for m in final["messages"] if m["role"] == "tool"]
        self.assertEqual(len(outputs), 8)
        self.assertEqual(sum("Tool limit reached" in m["content"] for m in outputs), 3)
        self.assertEqual(final["tool_choice"], "none")

    def test_invalid_tool_arguments_use_budget_without_external_requests(self):
        self.queue_messages({"tool_calls": [self.tool_call(i, arguments='{"query":""}')
                                            for i in range(5)]}, {"content": "Could not verify"})
        with patch.dict(os.environ, {"BRAVE_API_KEY": "test", "WEB_TOOL_CALLS": "5"}), \
             patch.object(processor.web_tools.brave, "_get") as request:
            self.assertEqual(processor.respond("Research"), "Could not verify")
            request.assert_not_called()
        self.assertEqual(self.api.requests[-1]["body"]["tool_choice"], "none")

    def test_provider_ignoring_disabled_tools_cannot_run_more_tools(self):
        self.queue_messages(*[{"tool_calls": [self.tool_call(i)]} for i in range(6)])
        with patch.dict(os.environ, {"BRAVE_API_KEY": "test", "WEB_TOOL_CALLS": "5"}), \
             patch.object(processor.web_tools, "execute", return_value="evidence") as execute:
            self.assertIn("tool use was disabled", processor.respond("Research"))
            self.assertEqual(execute.call_count, 5)
        self.assertEqual(len(self.api.requests), 6)
        self.assertEqual(list(self.conv.history), [])

    @staticmethod
    def sse(*deltas, finish="stop"):
        chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                  for delta in deltas]
        if finish:
            chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        return b"".join(b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n"
                        for chunk in chunks) + (b"data: [DONE]\n\n" if finish else b"")

    def test_stream_emits_first_sentence_without_waiting_for_newline_or_opt_in(self):
        self.api.content_type = "text/event-stream"
        self.api.prefix = self.sse({"content": "Hello."}, {"content": " "}, finish=None)
        self.api.body = self.sse({"content": "How are you?\n"})
        heard = threading.Event()
        lines, result = [], []
        def sentence(text):
            lines.append(text)
            heard.set()
        with patch.dict(os.environ, {}):
            worker = threading.Thread(target=lambda: result.append(
                processor.respond("Hello", on_sentence=sentence)))
            worker.start()
            try:
                self.assertTrue(heard.wait(2), "first sentence waited for the full response")
                self.assertEqual(lines, ["Hello."])
                self.assertTrue(worker.is_alive())
                self.assertEqual(list(self.conv.history), [])
            finally:
                self.api.release.set()
                worker.join(3)
        self.assertEqual(result, ["Hello. How are you?"])
        self.assertEqual(lines, ["Hello.", "How are you?"])
        self.assertTrue(self.api.requests[0]["body"]["stream"])
        self.assertEqual(self.conv.history[-1]["content"], result[0])

    def test_stream_reassembles_fragmented_tools_and_keeps_five_call_cap(self):
        self.api.content_type = "text/event-stream"
        calls = []
        for i in range(6):
            calls.extend([
                {"tool_calls": [{"index": i, "id": f"call-{i}", "type": "function",
                                  "function": {"name": "web_", "arguments": '{"query":'}}]},
                {"tool_calls": [{"index": i, "function": {"name": "search", "arguments": '"facts"}'}}]},
            ])
        self.api.bodies = [self.sse(*calls, finish="tool_calls"), self.sse({"content": "Verified.\n"})]
        lines = []
        with patch.dict(os.environ, {"BRAVE_API_KEY": "test", "WEB_TOOL_CALLS": "5"}), \
             patch.object(processor.web_tools, "execute", return_value="evidence") as execute:
            self.assertEqual(processor.respond("Research", on_sentence=lines.append), "Verified.")
        self.assertEqual(execute.call_count, 5)
        self.assertEqual(execute.call_args.args, ("web_search", '{"query":"facts"}'))
        self.assertEqual(lines, ["Let me look that up.", "Verified."])
        self.assertEqual(self.api.requests[-1]["body"]["tool_choice"], "none")

    def test_first_search_is_announced_once_and_kept_out_of_the_reply(self):
        news = self.tool_call(1, "news_search")
        self.queue_messages({"content": None, "tool_calls": [news]},
                            {"content": None, "tool_calls": [self.tool_call(2)]},
                            {"content": "According to NPR, it passed.\n"})
        heard = []
        def execute(name, arguments):
            heard.append(f"<{name}>")
            return "results"
        with patch.dict(os.environ, {"BRAVE_API_KEY": "test"}), \
             patch.object(processor.web_tools, "execute", side_effect=execute):
            reply = processor.respond("What happened with the bill?", on_sentence=heard.append)
        self.assertEqual(reply, "According to NPR, it passed.")
        self.assertEqual(heard, ["Let me check the news.", "<news_search>", "<web_search>",
                                 "According to NPR, it passed."])
        self.assertEqual(self.conv.history[-1]["content"], reply)
        self.assertIn("According to NPR", self.api.requests[0]["body"]["messages"][0]["content"])

    def test_announcements_can_be_turned_off(self):
        for env, question, expected in (({}, "Who won?", ["Let me look that up.", "Done."]),
                                        ({"WEB_TOOL_ANNOUNCE": "0"}, "Who won?", ["Done."])):
            with self.subTest(env=env):
                self.conv.history.clear()
                self.queue_messages({"content": None, "tool_calls": [self.tool_call(1)]},
                                    {"content": "Done.\n"})
                heard = []
                with patch.dict(os.environ, {"BRAVE_API_KEY": "test", **env}), \
                     patch.object(processor.web_tools, "execute", return_value="results"):
                    processor.respond(question, on_sentence=heard.append)
                self.assertEqual(heard, expected)

    def test_a_skill_reply_streams_sentence_by_sentence(self):
        reply = "We talked about tea. You prefer green. Then the weather."
        lines = []
        with patch.object(processor.skills, "handle", return_value=("demo", reply, False)):
            self.assertEqual(processor.respond("Summarize", on_sentence=lines.append), reply)
        self.assertEqual(lines, ["We talked about tea.", "You prefer green.", "Then the weather."])

    def test_broken_stream_does_not_commit_partial_history(self):
        self.api.content_type = "text/event-stream"
        self.api.body = self.sse({"content": "Unfinished text"}, finish=None)
        lines = []
        with patch.dict(os.environ, {}):
            result = processor.respond("Hello", on_sentence=lines.append)
        self.assertIn("stream ended before completion", result)
        self.assertEqual(" ".join(lines), result)
        self.assertEqual(list(self.conv.history), [])

    def test_stream_cancellation_does_not_commit_or_speak_error(self):
        self.api.content_type = "text/event-stream"
        self.api.body = self.sse({"content": "Hello.\n"})
        lines = []
        with patch.dict(os.environ, {}):
            with self.assertRaises(TaskCancelled):
                processor.respond("Hello", on_sentence=lines.append,
                                  check=Mock(side_effect=[None, None, TaskCancelled("interrupted")]))
        self.assertEqual(lines, [])
        self.assertEqual(list(self.conv.history), [])

    @staticmethod
    def response_result(text=None, output=None):
        return {"status": "completed", "output": output if output is not None else [
            {"type": "message", "role": "assistant", "id": "msg-test", "status": "completed",
             "content": [{"type": "output_text", "text": text, "annotations": []}]},
        ]}

    def test_openai_selects_responses_and_other_providers_keep_chat(self):
        self.assertEqual(llm.api_style('https://api.openai.com/v1'), 'responses')
        self.assertEqual(llm.api_style('http://localhost:8000/v1'), 'chat_completions')
        with patch.dict(os.environ, {'LLM_API': 'chat_completions'}):
            self.assertEqual(llm.api_style('https://api.openai.com/v1'), 'chat_completions')

    def test_responses_wire_format_with_tools_and_reasoning(self):
        self.api.body = json.dumps(self.response_result('Verified answer.')).encode()
        with patch.dict(os.environ, {'LLM_API': 'responses', 'BRAVE_API_KEY': 'test', 'WEB_TOOL_CALLS': '5',
                                    'LLM_REASONING_EFFORT': 'low'}):
            self.assertEqual(processor.respond('Hello'), 'Verified answer.')
        request = self.api.requests[0]
        self.assertEqual(request['path'], '/v1/responses')
        body = request['body']
        self.assertEqual(body['reasoning'], {'effort': 'low'})
        self.assertFalse(body['store'])
        self.assertEqual(body['include'], ['reasoning.encrypted_content'])
        self.assertEqual(body['input'], [{'role': 'user', 'content': 'Hello'}])
        self.assertIn(processor.system_prompt(), body['instructions'])
        self.assertNotIn('messages', body)
        self.assertNotIn('reasoning_effort', body)
        self.assertEqual(body['tools'][0]['type'], 'function')
        self.assertEqual(body['tools'][0]['name'], 'web_search')

    def test_responses_preserves_reasoning_and_calls_and_caps_batch_at_five(self):
        reasoning = {'type': 'reasoning', 'id': 'rs-test', 'summary': [], 'encrypted_content': 'opaque-state'}
        calls = [{'type': 'function_call', 'id': f'fc-{i}', 'call_id': f'call-{i}',
                  'name': 'web_search', 'arguments': '{"query":"facts"}'} for i in range(7)]
        self.api.bodies = [json.dumps(self.response_result(output=[reasoning, *calls])).encode(),
                           json.dumps(self.response_result('Verified.')).encode()]
        with patch.dict(os.environ, {'LLM_API': 'responses', 'BRAVE_API_KEY': 'test', 'WEB_TOOL_CALLS': '5'}), \
             patch.object(processor.web_tools, 'execute', return_value='evidence') as execute:
            self.assertEqual(processor.respond('Research'), 'Verified.')
        self.assertEqual(execute.call_count, 5)
        continuation = self.api.requests[-1]['body']
        self.assertEqual(continuation['input'][1:9], [reasoning, *calls])
        outputs = continuation['input'][9:]
        self.assertEqual([item['call_id'] for item in outputs], [f'call-{i}' for i in range(7)])
        self.assertTrue(all(item['type'] == 'function_call_output' for item in outputs))
        self.assertIn('Tool limit reached', outputs[-1]['output'])
        self.assertEqual(continuation['tool_choice'], 'none')
        self.assertEqual(len(self.conv.history), 2)

    @staticmethod
    def response_events(*events):
        return b''.join(b'event: ' + event['type'].encode() + b'\ndata: '
                        + json.dumps(event, ensure_ascii=False).encode() + b'\n\n' for event in events)

    def test_responses_stream_emits_line_before_completed_event(self):
        self.api.content_type = 'text/event-stream'
        self.api.prefix = self.response_events({'type': 'response.output_text.delta', 'delta': 'First.\n'})
        self.api.body = self.response_events(
            {'type': 'response.output_text.delta', 'delta': 'Second!\n'},
            {'type': 'response.completed', 'response': self.response_result('First.\nSecond!\n')})
        heard = threading.Event()
        lines, replies = [], []
        def sentence(text):
            lines.append(text)
            heard.set()
        with patch.dict(os.environ, {'LLM_API': 'responses'}):
            worker = threading.Thread(target=lambda: replies.append(processor.respond('Hello', on_sentence=sentence)))
            worker.start()
            try:
                self.assertTrue(heard.wait(2))
                self.assertEqual(lines, ['First.'])
                self.assertTrue(worker.is_alive())
            finally:
                self.api.release.set()
                worker.join(3)
        self.assertEqual(lines, ['First.', 'Second!'])
        self.assertEqual(replies, ['First.\nSecond!'])

    def test_responses_stream_tools_round_trip(self):
        self.api.content_type = 'text/event-stream'
        reasoning = {'type': 'reasoning', 'id': 'rs-test', 'summary': [], 'encrypted_content': 'opaque-state'}
        call = {'type': 'function_call', 'id': 'fc-test', 'call_id': 'call-test',
                'name': 'web_search', 'arguments': '{"query":"facts"}'}
        self.api.bodies = [self.response_events(
            {'type': 'response.output_item.added', 'item': call},
            {'type': 'response.function_call_arguments.delta', 'delta': '{"query":'},
            {'type': 'response.completed', 'response': self.response_result(output=[reasoning, call])}),
            self.response_events({'type': 'response.output_text.delta', 'delta': 'Verified.\n'},
                                 {'type': 'response.completed', 'response': self.response_result('Verified.\n')})]
        lines = []
        with patch.dict(os.environ, {'LLM_API': 'responses', 'BRAVE_API_KEY': 'test', 'WEB_TOOL_CALLS': '5'}), \
             patch.object(processor.web_tools, 'execute', return_value='evidence') as execute:
            self.assertEqual(processor.respond('Research', on_sentence=lines.append), 'Verified.')
        execute.assert_called_once_with('web_search', '{"query":"facts"}')
        self.assertEqual(lines, ['Let me look that up.', 'Verified.'])
        self.assertEqual(self.api.requests[-1]['body']['input'][1:3], [reasoning, call])

    def test_responses_incomplete_output_is_not_committed(self):
        result = self.response_result('Unfinished')
        result['status'] = 'incomplete'
        self.api.body = json.dumps(result).encode()
        with patch.dict(os.environ, {'LLM_API': 'responses'}):
            self.assertIn('before it was complete', processor.respond('Hello'))
        self.assertEqual(list(self.conv.history), [])

    def test_prompt_asks_for_plain_speech_without_sound_tags(self):
        processor.respond("Hello")
        prompt = self.api.requests[-1]["body"]["messages"][0]["content"]
        self.assertEqual(prompt, processor.system_prompt())
        self.assertNotRegex(prompt, r"\[[A-Za-z-]+\]")  # no sound tags offered
        for legacy in ("<sound>", "(((", "# Voice", "# Sounds"):
            self.assertNotIn(legacy, prompt)

    def test_empty_input_and_missing_configuration_do_not_call_api(self):
        with self.assertRaises(ValueError):
            processor.respond("  ")
        for name in ("LLM_BASE_URL", "LLM_MODEL"):
            with self.subTest(name=name), patch.dict(os.environ, {name: ""}):
                self.assertEqual(processor.respond("Hello"),
                                 "Sorry, I couldn't generate an answer. The error was: "
                                 "LLM_BASE_URL and LLM_MODEL must be configured")
        self.assertEqual(self.api.requests, [])

    def test_invalid_base_url(self):
        with patch.dict(os.environ, {"LLM_BASE_URL": "file:///tmp/llm"}):
            self.assertIn("The error was: LLM_BASE_URL must be an HTTP(S) API base URL",
                          processor.respond("Hello"))

    def test_api_failure_does_not_expose_provider_body(self):
        self.api.status = 401
        self.api.body = b"private provider error"
        self.assertEqual(processor.respond("Hello"),
                         "Sorry, I couldn't generate an answer. The error was: LLM API returned HTTP 401")

    def test_invalid_and_empty_responses_become_spoken_errors(self):
        for body in (b"not json", b"{}", b"null", b'{"choices": []}',
                     b'{"choices": [{"message": {"content": null}}]}',
                     b'{"choices": [{"message": {"content": "  "}}]}'):
            with self.subTest(body=body):
                self.api.body = body
                self.assertTrue(processor.respond("Hello").startswith(
                    "Sorry, I couldn't generate an answer. The error was: LLM API returned"))

    def test_timeout_becomes_a_spoken_error(self):
        with patch.object(llm, "urlopen", side_effect=TimeoutError):
            self.assertEqual(processor.respond("Hello"),
                             "Sorry, I couldn't generate an answer. The error was: "
                             "LLM API request failed or timed out")

    def test_cancellation_is_not_spoken(self):
        with patch.object(llm, "urlopen", side_effect=TaskCancelled("task interrupted")):
            with self.assertRaises(TaskCancelled):
                processor.respond("Hello")

    def test_api_reply_reaches_tts_and_playback(self):
        self.assert_reply_reaches_playback(self.reply)

    def test_api_failure_reaches_tts_and_playback(self):
        self.api.status = 503
        self.api.body = b"private provider error"
        reply = "Sorry, I couldn't generate an answer. The error was: LLM API returned HTTP 503"
        for path in ("/answer", "/turn"):
            with self.subTest(path=path):
                self.assert_reply_reaches_playback(reply, path)

    def assert_reply_reaches_playback(self, reply, path="/answer"):
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {"DATA_DIR": temp}):
                from app import server

            audio = Path(temp) / "reply.wav"
            audio.write_bytes(b"RIFF")
            player = Mock()
            player.play.return_value = {"played": True}
            store = TaskStore()
            with patch.object(server, "TASKS", store), \
                 patch.object(server, "DATA_DIR", Path(temp)), \
                 patch.object(server, "OUTPUT_MODE", "cast"), \
                 patch.object(server, "transcribe_audio", return_value="Hello"), \
                 patch.object(server, "synthesize", return_value=audio) as synthesize, \
                 patch.object(server, "PLAYER", player), \
                 serving(server.Handler) as http:
                result = post_json(f"{http.url}{path}?play=1", {"text": "Hello", "play": True},
                                   body=b"recorded audio" if path == "/turn" else None)
            self.assertEqual(result["response"], reply)
            synthesize.assert_called_once_with(reply, result["task_id"])
            player.play.assert_called_once_with(result["audio_url"], result["task_id"])
            self.assertEqual(store.get(result["task_id"])["status"], "done")


if __name__ == "__main__":
    unittest.main()
