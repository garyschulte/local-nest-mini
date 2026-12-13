import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import capture_template
from app.native import AUDIO_FIELD, _field, _frame


def speech_reply() -> bytes:
    control = _frame(_field(29737259, _field(1, 0)))
    audio = _frame(_field(AUDIO_FIELD, _field(1, b"OggS_google_audio")) + _field(5, 7))
    return control + audio + _frame(_field(1, 1))


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg with libopus")
class CaptureTemplateTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        (self.dir / "streams").mkdir()
        self.template = self.dir / "native-template.bin"
        for name, value in (("DATA_DIR", self.dir), ("TEMPLATE", self.template)):
            patcher = patch.object(capture_template, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, flow, body, age):
        path = self.dir / "streams" / f"{flow}-resp.bin"
        path.write_bytes(body)
        os.utime(path, (1_000_000 - age, 1_000_000 - age))
        return path

    def test_installs_newest_reply_with_speech_and_skips_control_streams(self):
        self.write("older", speech_reply(), age=100)
        self.write("control", _frame(_field(1, b"settings")), age=1)
        self.assertEqual(capture_template.main([]), 0)
        self.assertEqual(self.template.read_bytes(), speech_reply())
        self.assertEqual(self.template.stat().st_mode & 0o777, 0o600)

    def test_list_changes_nothing_and_existing_template_needs_force(self):
        self.write("reply", speech_reply(), age=1)
        self.assertEqual(capture_template.main(["--list"]), 0)
        self.assertFalse(self.template.exists())
        self.template.write_bytes(b"old")
        self.assertEqual(capture_template.main([]), 1)
        self.assertEqual(self.template.read_bytes(), b"old")
        self.assertEqual(capture_template.main(["--force"]), 0)
        self.assertEqual(self.template.read_bytes(), speech_reply())

    def test_no_usable_reply_fails(self):
        self.assertEqual(capture_template.main([]), 1)
        self.write("control", _frame(_field(1, b"settings")), age=1)
        self.assertEqual(capture_template.main([]), 1)
        self.assertFalse(self.template.exists())


if __name__ == "__main__":
    unittest.main()
