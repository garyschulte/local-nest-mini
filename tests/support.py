"""Shared test fixtures: throwaway local HTTP servers and an isolated skill registry."""

from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
import threading
from urllib.request import Request, urlopen


@contextmanager
def serving(handler_class, *, quiet=True):
    """Serve handler_class on 127.0.0.1 on a free port for the with block.

    Yields the server; server.url is its base URL (no trailing slash). The
    server is shut down and its socket closed afterwards. quiet=True silences
    the handler's request log.
    """
    if quiet:
        handler_class = type(handler_class.__name__, (handler_class,),
                             {"log_message": lambda self, *args: None})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class)
    server.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def post_json(url, payload=None, *, body=None, timeout=3):
    """POST payload as JSON (or raw body bytes) and return the decoded JSON reply."""
    data = body if body is not None else json.dumps(payload or {}).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def isolated_skills(*, empty=False):
    """Restore the skill registry (order, priorities, unlogged names) afterwards,
    so skills registered by a test do not leak into other tests. empty=True
    starts the block with no skills registered."""
    from app import skills
    saved = (list(skills._SKILLS), dict(skills._PRIORITY), set(skills._UNLOGGED))
    if empty:
        skills.clear()
    try:
        yield skills
    finally:
        # In place: the registry objects are shared with the rest of the app.
        skills._SKILLS[:] = saved[0]
        skills._PRIORITY.clear()
        skills._PRIORITY.update(saved[1])
        skills._UNLOGGED.clear()
        skills._UNLOGGED.update(saved[2])
