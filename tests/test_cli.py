import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from veccache import main


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = str(Path(self.tmp.name) / "cache.db")

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_put_then_get(self):
        code, out, _ = self.run_cli(
            "--db", self.db, "put", "dns a record", "--vector", "[0.5, 0.25]"
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(out.strip()), 64)
        code, out, _ = self.run_cli("--db", self.db, "get", "DNS A Record")
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "0.5,0.25")

    def test_get_json(self):
        self.run_cli("--db", self.db, "put", "dns", "--vector", "1,2")
        code, out, _ = self.run_cli("--db", self.db, "get", "dns", "--json")
        payload = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(payload["vector"], [1.0, 2.0])
        self.assertEqual(payload["hits"], 1)

    def test_miss_exits_one(self):
        code, out, err = self.run_cli("--db", self.db, "get", "absent")
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("miss", err)

    def test_bad_vector_exits_two(self):
        code, _, err = self.run_cli("--db", self.db, "put", "dns", "--vector", "abc")
        self.assertEqual(code, 2)
        self.assertIn("error", err)

    def test_stats_reports_totals(self):
        self.run_cli("--db", self.db, "put", "dns", "--vector", "[1]")
        code, out, _ = self.run_cli("--db", self.db, "stats")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["total"], 1)

    def test_purge_keeps_fresh_rows(self):
        self.run_cli("--db", self.db, "put", "dns", "--vector", "[1]")
        code, out, _ = self.run_cli("--db", self.db, "purge", "--older-than", "365")
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "0")
