"""Brave's web, news and place search tools, against a local fixture, never the live API."""

from datetime import datetime
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from app import brave, weather, web_tools


class FakeBrave(BaseHTTPRequestHandler):
    def do_GET(self):
        parts = urlsplit(self.path)
        endpoint = parts.path.removeprefix("/res/v1")
        self.server.requests.append({"endpoint": endpoint, "query": parse_qs(parts.query),
                                     "key": self.headers.get("X-Subscription-Token")})
        status, body = self.server.replies.get(endpoint, (404, {}))
        if callable(body):
            body = body(parse_qs(parts.query))
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass


def search(name, query="anything"):
    return web_tools.execute(name, json.dumps({"query": query}))


class BraveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = ThreadingHTTPServer(("127.0.0.1", 0), FakeBrave)
        cls.thread = threading.Thread(target=cls.api.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.api.shutdown()
        cls.api.server_close()
        cls.thread.join()

    def setUp(self):
        self.api.requests = []
        self.api.replies = {}
        brave._context_unavailable = False
        for p in (patch.dict(os.environ, {"BRAVE_API_KEY": "brave-key",
                                          "WEB_SEARCH": "auto", "BRAVE_LOCAL": "0", "BRAVE_NEWS": "1",
                                          "BRAVE_CONTEXT": "1"}),
                  patch.object(brave, "BASE_URL", f"http://127.0.0.1:{self.api.server_port}/res/v1"),
                  patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)

    def names(self):
        return [tool["function"]["name"] for tool in web_tools.definitions()]

    # --- web_search: LLM Context ---

    def test_web_search_uses_llm_context(self):
        self.api.replies["/llm/context"] = (200, {"grounding": {"generic": [
            {"url": "https://www.example.com/tides", "title": "Tide <b>times</b>",
             "snippets": ["High tide at 9:14 &amp; 21:40.", "", "Low tide at 3:02."]},
            {"url": "https://example.org", "title": "Empty", "snippets": []},
        ], "map": []}, "sources": {}})
        results = json.loads(search("web_search", "newport oregon tides"))
        self.assertEqual(results, [{"title": "Tide times", "url": "https://www.example.com/tides",
                                    "source": "example.com", "snippets": ["High tide at 9:14 & 21:40.", "Low tide at 3:02."]}])
        request = self.api.requests[0]
        self.assertEqual((request["endpoint"], request["key"]), ("/llm/context", "brave-key"))
        self.assertEqual(request["query"]["q"], ["newport oregon tides"])
        self.assertEqual(request["query"]["maximum_number_of_tokens"], ["1536"])

    def test_web_search_falls_back_when_the_plan_lacks_llm_context(self):
        self.api.replies["/llm/context"] = (400, {"error": {"code": "OPTION_NOT_IN_PLAN"}})
        self.api.replies["/web/search"] = (200, {"web": {"results": [
            {"title": "Plain", "url": "https://example.com", "description": "A snippet",
             "extra_snippets": ["Another"], "age": "1 day ago"}]}})
        result = json.loads(search("web_search"))[0]
        self.assertEqual(result["snippets"], ["A snippet", "Another"])
        self.assertEqual(result["source"], "example.com")
        search("web_search")
        # The fallback is remembered: the second search goes straight to plain web search.
        self.assertEqual([r["endpoint"] for r in self.api.requests],
                         ["/llm/context", "/web/search", "/web/search"])
        with patch.dict(os.environ, {"BRAVE_CONTEXT": "0"}):
            brave._context_unavailable = False
            search("web_search")
        self.assertEqual(self.api.requests[-1]["endpoint"], "/web/search")

    def test_plain_results_fit_the_budget_whole(self):
        long = "x" * 600
        self.api.replies["/web/search"] = (200, {"web": {"results": [
            {"title": f"Result {n}", "url": f"https://example.com/{n}", "description": long,
             "extra_snippets": [long, long, long]} for n in range(8)]}})
        with patch.dict(os.environ, {"BRAVE_CONTEXT": "0"}):
            output = search("web_search")
        self.assertLessEqual(len(output.encode()), brave.OUTPUT_BYTES)
        self.assertGreaterEqual(len(json.loads(output)), 2)

    def test_errors_are_reported_to_the_model(self):
        for status, body, words in ((401, {}, "rejected the API key"), (429, {}, "rate limit"),
                                    (403, {"error": {"code": "API_KEY_NOT_GRANTED"}}, "isn't included")):
            with self.subTest(status=status):
                self.api.replies["/news/search"] = (status, body)
                self.assertIn(words, json.loads(search("news_search"))["error"])
        self.api.replies["/llm/context"] = (200, {"grounding": {"generic": []}})
        self.assertIn("No results", search("web_search"))
        self.assertIn("error", json.loads(web_tools.execute("read_web_page", '{"url":"http://192.0.2.1/"}')))
        self.assertIn("error", json.loads(web_tools.execute("web_search", '{"q":"wrong"}')))

    # --- news_search ---

    def test_news_search_returns_age_and_source_and_widens_if_empty(self):
        def news(query):
            if query["freshness"] == ["pw"]:
                return {"results": []}
            return {"results": [{"title": "Big game", "url": "https://news.example/game",
                                 "description": "The home team won.", "age": "3 days ago",
                                 "meta_url": {"hostname": "news.example"},
                                 "profile": {"name": "News Example"}}]}
        self.api.replies["/news/search"] = (200, news)
        self.assertEqual(json.loads(search("news_search", "seahawks")), [
            {"title": "Big game", "url": "https://news.example/game", "age": "3 days ago",
             "source": "News Example", "snippets": ["The home team won."]}])
        self.assertEqual([r["query"]["freshness"] for r in self.api.requests], [["pw"], ["pm"]])

    # --- local_search ---

    def place(self, **extra):
        return {"title": "Harbor Hardware", "timezone": "America/Los_Angeles",
                "postal_address": {"displayAddress": "1 Bay Blvd, Newport, OR 97365"},
                "contact": {"telephone": "+1 541-555-0100"},
                "rating": {"ratingValue": 4.6, "bestRating": 5, "reviewCount": 120},
                "distance": {"value": 1.2, "units": "miles"}, "categories": ["Hardware store"],
                "opening_hours": {"current_day": [{"abbr_name": "Mon", "full_name": "Monday",
                                                   "opens": "08:00", "closes": "18:30"}]}, **extra}

    def test_local_search_is_opt_in_and_centred_on_home(self):
        self.assertNotIn("local_search", self.names())
        self.assertIn("error", json.loads(search("local_search")))  # not offered, not run
        self.assertEqual(self.api.requests, [])
        self.api.replies["/local/place_search"] = (200, {"results": [self.place()]})
        home = weather.Place(44.6, -124.05, "Newport", "Oregon", "United States", "US")
        noon = datetime(2026, 12, 14, 12, 0)
        with patch.dict(os.environ, {"BRAVE_LOCAL": "1"}), patch.object(weather, "home", return_value=home), \
                patch.object(brave, "_local_now", return_value=noon):
            self.assertEqual(self.names(), ["web_search", "news_search", "local_search"])
            self.assertIn("local_search", web_tools.instructions())
            result = json.loads(search("local_search", "hardware store"))
        self.assertEqual(result["near"], "Newport, Oregon")
        self.assertEqual(result["places"], [{"name": "Harbor Hardware", "address": "1 Bay Blvd, Newport, OR 97365",
                                   "phone": "+1 541-555-0100", "rating": "4.6 of 5 from 120 reviews",
                                   "hours_today": "8 am to 6:30 pm", "open_now": True,
                                   "distance": "1.2 miles", "categories": ["Hardware store"]}])
        query = self.api.requests[0]["query"]
        self.assertEqual((query["latitude"], query["longitude"], query["units"]),
                         (["44.6000"], ["-124.0500"], ["imperial"]))

    def test_a_named_town_is_searched_instead_of_home(self):
        self.api.replies["/local/place_search"] = (200, {"results": [self.place(title="Clam Shack")]})
        home = weather.Place(45.5, -122.7, "Portland", "Oregon", "United States", "US")
        newport = weather.Place(44.64, -124.05, "Newport", "Oregon", "United States", "US")
        with patch.dict(os.environ, {"BRAVE_LOCAL": "1"}), patch.object(weather, "home", return_value=home), \
                patch.object(weather, "geocode", return_value=newport) as geocode:
            result = json.loads(search("local_search", "restaurants that are open now in Newport, Oregon"))
        geocode.assert_called_once_with("Newport, Oregon")
        query = self.api.requests[0]["query"]
        self.assertEqual((query["q"], query["latitude"], query["longitude"]),
                         (["restaurants"], ["44.6400"], ["-124.0500"]))
        self.assertEqual(result["near"], "Newport, Oregon")
        self.assertEqual(result["places"][0]["name"], "Clam Shack")

    def test_a_town_the_geocoder_cant_find_goes_to_brave_by_name(self):
        self.api.replies["/local/place_search"] = (200, {"results": [self.place()]})
        with patch.dict(os.environ, {"BRAVE_LOCAL": "1"}), patch.object(weather, "home", return_value=None), \
                patch.object(weather, "geocode", return_value=None):
            search("local_search", "pizza near Smallville")
        query = self.api.requests[0]["query"]
        self.assertEqual((query["q"], query["location"]), (["pizza"], ["Smallville"]))
        self.assertNotIn("latitude", query)

    def test_opening_hours(self):
        cases = [
            ([("08:00", "18:30")], datetime(2026, 12, 14, 19, 0), ("8 am to 6:30 pm", False)),
            ([("08:00", "18:30")], datetime(2026, 12, 14, 7, 59), ("8 am to 6:30 pm", False)),
            ([("17:00", "02:00")], datetime(2026, 12, 14, 23, 0), ("5 pm to 2 am", True)),
            ([("17:00", "02:00")], datetime(2026, 12, 14, 1, 0), ("5 pm to 2 am", True)),
            ([("11:00", "14:00"), ("17:00", "21:00")], datetime(2026, 12, 14, 15, 0),
             ("11 am to 2 pm, 5 pm to 9 pm", False)),
            ([("00:00", "23:59")], datetime(2026, 12, 14, 3, 0), ("open all day", True)),
            ([("12:00", "00:00")], datetime(2026, 12, 14, 13, 0), ("noon to midnight", True)),
            ([], datetime(2026, 12, 14, 13, 0), (None, None)),
        ]
        for spans, now, expected in cases:
            with self.subTest(spans=spans, now=now):
                place = {"opening_hours": {"current_day": [{"opens": a, "closes": b} for a, b in spans]}}
                self.assertEqual(brave._hours_today(place, now), expected)

    def test_local_search_without_a_home_location(self):
        with patch.dict(os.environ, {"BRAVE_LOCAL": "1"}), patch.object(weather, "home", return_value=None):
            self.assertIn("ask the user which town", search("local_search", "pizza"))
            self.assertEqual(self.api.requests, [])
            self.api.replies["/local/place_search"] = (200, {"results": []})
            with patch.object(weather, "geocode", return_value=None):
                self.assertIn("No results", search("local_search", "pizza in newport oregon"))
        self.assertNotIn("latitude", self.api.requests[0]["query"])
        self.assertEqual(self.api.requests[0]["query"]["location"], ["newport oregon"])

    # --- choosing and describing tools ---

    def test_tools_limits_and_instructions(self):
        self.assertEqual(web_tools.provider(), "brave")
        self.assertEqual(self.names(), ["web_search", "news_search"])
        self.assertEqual(web_tools.max_calls(), 2)
        text = web_tools.instructions()
        self.assertIn("at most two times", text)
        self.assertIn("news_search", text)
        self.assertNotIn("local_search", text)
        with patch.dict(os.environ, {"BRAVE_NEWS": "0"}):
            self.assertEqual(self.names(), ["web_search"])
            self.assertNotIn("news_search", web_tools.instructions())

    def test_choosing_a_backend(self):
        self.assertEqual(web_tools.provider(), "brave")
        self.assertEqual(web_tools.max_calls(), 2)
        with patch.dict(os.environ, {"WEB_SEARCH": "off"}):
            self.assertFalse(web_tools.available())
            self.assertEqual(web_tools.definitions(), [])
            self.assertEqual(web_tools.instructions(), "")
        with patch.dict(os.environ, {"WEB_TOOL_CALLS": "3"}):
            self.assertIn("at most three times", web_tools.instructions())


class KeepAlive(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.server.peers.append(self.client_address[1])
        body = gzip.compress(json.dumps({"ok": True}).encode())
        self.send_response(200)
        self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if self.server.drop_after_reply:
            self.close_connection = True  # an idle keep-alive the server drops

    def log_message(self, *args):
        pass


class ConnectionReuseTests(unittest.TestCase):
    def setUp(self):
        self.api = ThreadingHTTPServer(("127.0.0.1", 0), KeepAlive)
        self.api.peers, self.api.drop_after_reply = [], False
        thread = threading.Thread(target=self.api.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.api.server_close)
        self.addCleanup(self.api.shutdown)
        for p in (patch.dict(os.environ, {"BRAVE_API_KEY": "brave-key"}),
                  patch.object(brave, "BASE_URL", f"http://127.0.0.1:{self.api.server_port}/res/v1"),
                  patch.object(brave, "_connection", None)):
            p.start()
            self.addCleanup(p.stop)

    def test_searches_share_one_connection_and_accept_gzip(self):
        for _ in range(3):
            self.assertEqual(brave._get("/web/search", {"q": "x"}), {"ok": True})
        self.assertEqual(len(set(self.api.peers)), 1)

    def test_a_connection_the_server_dropped_is_reopened_once(self):
        self.api.drop_after_reply = True
        brave._get("/web/search", {"q": "x"})
        self.assertEqual(brave._get("/web/search", {"q": "y"}), {"ok": True})
        self.assertEqual(len(set(self.api.peers)), 2)


if __name__ == "__main__":
    unittest.main()
