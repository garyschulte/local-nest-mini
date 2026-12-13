import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import capture_account_ids
from app.native import _field, _frame


def client_context(ids) -> bytes:
    context = b"".join(_field(3, _field(1, value.encode())) for value in ids)
    for number in reversed((116159442, 3, 4, 1, 2, 2)):
        context = _field(number, context)
    return _frame(context)


class CaptureAccountIdsTest(unittest.TestCase):
    ids = ["123456789012345678901", "223456789012345678901"]

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        (self.dir / "streams").mkdir()
        self.output = self.dir / "offline-account-ids.json"
        for name, value in (("DATA_DIR", self.dir), ("OUTPUT", self.output)):
            patcher = patch.object(capture_account_ids, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, flow, body, age):
        path = self.dir / "streams" / f"{flow}-req.bin"
        path.write_bytes(body)
        os.utime(path, (1_000_000 - age, 1_000_000 - age))
        return path

    def test_writes_ids_from_the_newest_capture_that_has_them(self):
        self.write("older", client_context(self.ids), age=100)
        self.write("empty", _frame(_field(1, b"no context here")), age=1)
        self.assertEqual(capture_account_ids.main([]), 0)
        self.assertEqual(json.loads(self.output.read_text()), self.ids)
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)

    def test_list_writes_nothing_and_existing_file_needs_force(self):
        self.write("req", client_context(self.ids), age=1)
        self.assertEqual(capture_account_ids.main(["--list"]), 0)
        self.assertFalse(self.output.exists())
        self.output.write_text('["old"]')
        self.assertEqual(capture_account_ids.main([]), 1)
        self.assertEqual(self.output.read_text(), '["old"]')
        self.assertEqual(capture_account_ids.main(["--force"]), 0)
        self.assertEqual(json.loads(self.output.read_text()), self.ids)

    def test_no_usable_capture_fails_without_writing(self):
        self.assertEqual(capture_account_ids.main([]), 1)
        self.write("empty", _frame(_field(1, b"no context here")), age=1)
        self.assertEqual(capture_account_ids.main([]), 1)
        self.assertFalse(self.output.exists())

    def test_ids_are_masked_in_output(self):
        self.assertEqual(capture_account_ids.mask(self.ids[0]), "1234...8901")
        self.assertEqual(capture_account_ids.mask("1234"), "1234")


if __name__ == "__main__":
    unittest.main()
