"""Task monitor UI served separately from the assistant API."""

from __future__ import annotations

import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .config import data_dir
from .control import CONTROL

PAGE = (Path(__file__).with_name("monitor.html")).read_bytes()


# Events worth showing; routine noise (rejected log uploads, heartbeats,
# per-frame traces) stays in the log file only.
WANTED = {
    "local_bootstrap", "upstream_blocked",
    "s3_local_route", "s3_control_reply", "s3_endpoint", "s3_segments",
    "s3_response", "s3_quiet_close", "local_wake_only", "local_follow_on_noise",
    "s3_query_error", "s3_send_error", "s3_reset", "s3_tls_error", "s3_connection_error",
    "local_assistant_error",
    "local_cast_asset", "local_cast_error", "task_cancel_error",
}


def _recent_requests(log_path: Path, limit: int = 80, tail: int = 1024 * 1024) -> list[dict]:
    """Newest first, read from the end of the (large, append-only) event log."""
    try:
        with log_path.open("rb") as source:
            source.seek(0, 2)
            source.seek(max(0, source.tell() - tail))
            lines = source.read().decode(errors="replace").splitlines()
    except OSError:
        return []
    out = []
    for line in reversed(lines):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("kind") in WANTED:
            out.append(item)
            if len(out) >= limit:
                break
    return out


class MonitorHandler(BaseHTTPRequestHandler):
    store = None
    control = CONTROL
    test_pipeline = None
    # The model's conversation: .snapshot() (processor.context_snapshot), .compact()
    # (processor.compact_conversation) and .reset() (processor.reset_history).
    context = None
    max_body = 32 * 1024 * 1024
    log_path = data_dir() / "logs" / "proxy-events.jsonl"  # start_monitor() passes the real one

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code: int, payload) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        uri = urlparse(self.path)
        path = uri.path
        if path == "/api/assistant":
            self._json(200, {"silenced": self.control.silenced()})
            return
        if path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
            return
        if path == "/icons.svg":
            self._send(200, Path(__file__).with_name("icons.svg").read_bytes(), "image/svg+xml")
            return
        if path.startswith("/api/tests/") and path.endswith("/audio"):
            try:
                task_id = unquote(path[len("/api/tests/"):-len("/audio")])
                if self.test_pipeline is None:
                    self._json(503, {"error": "Test pipelines unavailable"})
                    return
                audio = self.test_pipeline.audio(task_id)
                self._send(200, audio.read_bytes(), "audio/wav")
            except (ValueError, RuntimeError, OSError) as exc:
                self._json(404, {"error": str(exc)})
            return
        if path == "/api/tasks":
            self._json(200, {"tasks": self.store.snapshot()})
            return
        if path == "/api/history":
            before = parse_qs(uri.query).get("before", [None])[0]
            history = self.store.history
            if history is None:
                self._json(503, {"error": "Pipeline history unavailable"})
                return
            try:
                self._json(200, history.page(before=before))
            except (sqlite3.Error, OSError, ValueError):
                self._json(503, {"error": "Could not read pipeline history"})
            return
        if path == "/api/context":
            if self.context is None:
                self._json(503, {"error": "Conversation context unavailable"})
                return
            self._json(200, self.context.snapshot())
            return
        if path == "/api/requests":
            self._json(200, {"requests": _recent_requests(self.log_path)})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/assistant":
            try:
                length = int(self.headers.get("content-length", "0"))
                if length < 0 or length > 1024:
                    self._json(413, {"error": "Request too large"})
                    self.close_connection = True
                    return
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict) or type(data.get("silenced")) is not bool:
                    raise ValueError("silenced must be a boolean")
                self.control.set_silenced(data["silenced"])
                self._json(200, {"silenced": self.control.silenced()})
            except (ValueError, UnicodeError) as exc:
                self._json(400, {"error": str(exc)})
            except OSError:
                self._json(500, {"error": "Could not change assistant mode"})
            return
        if path == "/api/tests" or path.startswith("/api/tests/"):
            try:
                if self.test_pipeline is None:
                    self._json(503, {"error": "Test pipelines unavailable"})
                    return
                length = int(self.headers.get("content-length", "0"))
                if length < 0 or length > self.max_body:
                    self._json(413, {"error": "Recording too large (max 32 MB)"})
                    self.close_connection = True
                    return
                raw = self.rfile.read(length)
                if path == "/api/tests":
                    self._json(201, {"task_id": self.test_pipeline.create()})
                    return
                parts = path.split("/")
                if len(parts) != 5:
                    self._json(404, {"error": "not found"})
                    return
                task_id, action = unquote(parts[3]), parts[4]
                if action == "recording":
                    self.test_pipeline.receive(task_id, raw)
                elif action in {"cast", "browser"}:
                    self.test_pipeline.output(task_id, action)
                else:
                    self._json(404, {"error": "not found"})
                    return
                self._json(202, {"task_id": task_id})
            except (ValueError, RuntimeError) as exc:
                self._json(400, {"error": str(exc)})
            return
        if path in {"/api/context/compact", "/api/context/reset"}:
            if self.context is None:
                self._json(503, {"error": "Conversation context unavailable"})
                return
            if path.endswith("/reset"):
                self._json(200, {"forgotten": self.context.reset()})
                return
            try:
                folded, kept = self.context.compact()
            except Exception as exc:
                self._json(502, {"error": f"Could not write the summary, so nothing changed: {str(exc)[-300:]}"})
                return
            if folded is None:
                self._json(409, {"error": "The conversation changed while summarising; nothing was compacted."})
                return
            self._json(200, {"folded": folded, "kept": kept})
            return
        prefix = "/api/tasks/"
        suffix = "/interrupt"
        if path.startswith(prefix) and path.endswith(suffix):
            task_id = unquote(path[len(prefix):-len(suffix)])
            ok = self.store.cancel(task_id)
            self._json(200 if ok else 404, {"interrupted": ok, "id": task_id})
            return
        self._json(404, {"error": "not found"})

    def log_message(self, fmt, *args) -> None:
        return


def start_monitor(store, *, host: str, port: int, log_path: Path,
                  test_pipeline=None, max_body=32 * 1024 * 1024,
                  control=CONTROL, context=None) -> ThreadingHTTPServer:
    handler = type("BoundMonitorHandler", (MonitorHandler,), {
        "store": store, "log_path": log_path,
        "test_pipeline": test_pipeline, "max_body": max_body,
        "control": control, "context": context,
    })
    server = ThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, name="task-monitor", daemon=True)
    thread.start()
    return server
