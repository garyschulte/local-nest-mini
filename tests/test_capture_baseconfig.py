import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mitmproxy.io import FlowWriter
from mitmproxy.test import tflow, tutils

from app import capture_baseconfig


class CaptureBaseconfigTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.flows = self.dir / "nest-traffic.mitm"
        self.output = self.dir / "cast-baseconfig.bin"
        for name, value in (("FLOW_FILE", self.flows), ("OUTPUT", self.output)):
            patcher = patch.object(capture_baseconfig, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_flows(self, *entries):
        with self.flows.open("wb") as handle:
            writer = FlowWriter(handle)
            for path, status, content in entries:
                flow = tflow.tflow(resp=tutils.tresp(status_code=status, content=content))
                flow.request.path = path
                writer.add(flow)

    def test_stores_the_newest_successful_reply(self):
        self.write_flows(
            ("/cast/chromecast/device/baseconfig?m=A", 200, b"older config"),
            ("/generate_204", 204, b""),
            ("/cast/chromecast/device/baseconfig?m=B", 200, b"newer config"),
        )
        self.assertEqual(capture_baseconfig.main([]), 0)
        self.assertEqual(self.output.read_bytes(), b"newer config")
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)

    def test_ignores_failures_and_other_paths(self):
        self.write_flows(
            ("/cast/chromecast/device/baseconfig", 503, b"blocked"),
            ("/cast/chromecast/device/app", 200, b"not base config"),
        )
        self.assertEqual(capture_baseconfig.main([]), 1)
        self.assertFalse(self.output.exists())

    def test_list_stores_nothing_and_existing_copy_needs_force(self):
        self.write_flows(("/cast/chromecast/device/baseconfig", 200, b"config"))
        self.assertEqual(capture_baseconfig.main(["--list"]), 0)
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b"old")
        self.assertEqual(capture_baseconfig.main([]), 1)
        self.assertEqual(self.output.read_bytes(), b"old")
        self.assertEqual(capture_baseconfig.main(["--force"]), 0)
        self.assertEqual(self.output.read_bytes(), b"config")

    def test_missing_capture_file_fails(self):
        self.assertEqual(capture_baseconfig.main([]), 1)


if __name__ == "__main__":
    unittest.main()
