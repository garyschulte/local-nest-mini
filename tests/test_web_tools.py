"""The web tools layer: when tools are offered, argument errors, output bounds, announcements."""

import json
import os
import unittest
from unittest.mock import patch

from app import brave, web_tools


class WebToolsTests(unittest.TestCase):
    def setUp(self):
        p = patch.dict(os.environ, {"BRAVE_API_KEY": "brave-key", "WEB_SEARCH": "", "WEB_TOOL_CALLS": "",
                                    "WEB_TOOL_ANNOUNCE": ""})
        p.start()
        self.addCleanup(p.stop)
        self.print = patch("builtins.print")
        self.print.start()
        self.addCleanup(self.print.stop)

    def test_no_key_or_off_means_no_tools(self):
        for env in ({"BRAVE_API_KEY": ""}, {"WEB_SEARCH": "off"}):
            with self.subTest(env=env), patch.dict(os.environ, env):
                self.assertIsNone(web_tools.provider())
                self.assertEqual(web_tools.definitions(), [])
                self.assertEqual(web_tools.instructions(), "")
        self.assertEqual(web_tools.provider(), "brave")
        self.assertEqual(web_tools.max_calls(), 2)

    def test_invalid_arguments_become_errors_without_a_request(self):
        with patch.object(brave, "_get") as get:
            for arguments in ("not json", '{"q":"wrong"}', '{"query":""}'):
                with self.subTest(arguments=arguments):
                    self.assertIn("error", json.loads(web_tools.execute("web_search", arguments)))
            self.assertIn("error", json.loads(web_tools.execute("read_web_page", '{"url":"https://example.com"}')))
        get.assert_not_called()

    def test_tool_output_is_bounded_with_valid_unicode(self):
        with patch.object(brave, "execute", return_value="é" * 20000):
            output = web_tools.execute("web_search", '{"query":"x"}')
        self.assertTrue(output.endswith("[Tool result truncated.]"))
        self.assertLessEqual(len(output.encode()), web_tools.MAX_OUTPUT_BYTES + 40)
        output.encode("utf-8")

    def test_announcements_by_tool_and_off_switch(self):
        self.assertEqual(web_tools.announcement("news_search"), "Let me check the news.")
        self.assertEqual(web_tools.announcement("something_new"), "Let me look that up.")
        with patch.dict(os.environ, {"WEB_TOOL_ANNOUNCE": "0"}):
            self.assertEqual(web_tools.announcement("web_search"), "")


if __name__ == "__main__":
    unittest.main()
