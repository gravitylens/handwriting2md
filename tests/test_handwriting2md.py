import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import handwriting2md as h2m  # noqa: E402
import service  # noqa: E402


class Helpers(unittest.TestCase):
    def test_filename_tags(self):
        self.assertEqual(h2m.parse_filename_tags("Note [AI] [Work]"), ("Note", ["AI", "Work"]))

    def test_dates(self):
        for text in ("2026-02-28", "2/28/26", "February 28, 2026"):
            self.assertEqual(h2m.extract_date(text), "2026-02-28")
        self.assertIsNone(h2m.extract_date("no date"))

    def test_frontmatter(self):
        self.assertEqual(h2m.build_frontmatter(None, []), "")
        self.assertIn('tags: ["a"]', h2m.build_frontmatter(None, ["a"]))


class Service(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.inp, self.out = root / "in", root / "out"
        self.inp.mkdir()
        self.out.mkdir()
        for name, value in (("INPUT_DIR", self.inp), ("OUTPUT_DIR", self.out),
                            ("HEARTBEAT", root / "beat")):
            patcher = mock.patch.object(service, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_scan(self, text="new"):
        with mock.patch.object(h2m, "transcribe_image", return_value=text):
            service.scan_and_process()

    def test_writes_output_and_removes_input(self):
        (self.inp / "a.png").write_bytes(b"x")
        self.run_scan()
        self.assertEqual((self.out / "a.md").read_text(), "new")
        self.assertEqual(list(self.inp.iterdir()), [])
        self.assertEqual([p.name for p in self.out.iterdir()], ["a.md"])

    def test_never_overwrites(self):
        (self.out / "a.md").write_text("old")
        (self.inp / "a.png").write_bytes(b"x")
        self.run_scan()
        self.assertEqual((self.out / "a.md").read_text(), "old")
        self.assertEqual((self.out / "a (2).md").read_text(), "new")

    def test_failure_keeps_input(self):
        (self.inp / "a.png").write_bytes(b"x")
        with mock.patch.object(h2m, "transcribe_image", side_effect=RuntimeError), \
             self.assertLogs("handwriting2md", "ERROR"):
            service.scan_and_process()
        self.assertTrue((self.inp / "a.png").exists())
        self.assertEqual(list(self.out.iterdir()), [])

    def test_pdf_pages_stay_out_of_input(self):
        seen = []

        def fake_pages(pdf, tmp, dpi):
            seen.append(tmp)
            return [tmp / "page_0001.png"]

        (self.inp / "a.pdf").write_bytes(b"x")
        with mock.patch.object(h2m, "pdf_to_images", fake_pages):
            self.run_scan()
        self.assertNotIn(self.inp, seen[0].parents)
        self.assertFalse(seen[0].exists())
        self.assertEqual((self.out / "a.md").read_text(), "new")

    def test_health(self):
        self.assertFalse(service.healthy())
        service.beat()
        self.assertTrue(service.healthy())
        old = time.time() - service.POLL_INTERVAL - service.MAX_BUSY_SECONDS - 1
        os.utime(service.HEARTBEAT, (old, old))
        self.assertFalse(service.healthy())


if __name__ == "__main__":
    unittest.main()
