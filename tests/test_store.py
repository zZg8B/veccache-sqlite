import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from veccache import (
    CacheError,
    CacheMiss,
    Entry,
    Store,
    build_entry,
    cache_key,
    normalize,
    parse_vector,
)


class KeyTest(unittest.TestCase):
    def test_normalize_collapses_space(self):
        self.assertEqual(normalize("  DNS   A\tRecord "), "dns a record")

    def test_keys_ignore_case_and_padding(self):
        self.assertEqual(cache_key(" DNS A "), cache_key("dns a"))

    def test_model_changes_key(self):
        self.assertNotEqual(cache_key("dns", "a"), cache_key("dns", "b"))


class VectorTest(unittest.TestCase):
    def test_parse_json(self):
        self.assertEqual(parse_vector("[1, 2.5]"), (1.0, 2.5))

    def test_parse_csv(self):
        self.assertEqual(parse_vector("1, 2.5"), (1.0, 2.5))

    def test_rejects_garbage(self):
        with self.assertRaises(CacheError):
            parse_vector("nope")
        with self.assertRaises(CacheError):
            parse_vector("")


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "cache.db")
        self.addCleanup(self.store.close)

    def test_roundtrip(self):
        entry = build_entry("dns a record", [0.1, 0.2, 0.3])
        self.store.put(entry)
        got = self.store.get("DNS A Record")
        self.assertEqual(got.key, entry.key)
        self.assertEqual(got.dim, 3)
        self.assertEqual(got.hits, 1)

    def test_miss_raises(self):
        with self.assertRaises(CacheMiss):
            self.store.get("missing")

    def test_put_overwrites_vector(self):
        self.store.put(build_entry("dns", [1.0]))
        self.store.put(build_entry("dns", [2.0, 3.0]))
        self.assertEqual(self.store.get("dns", touch=False).vector, (2.0, 3.0))

    def test_delete(self):
        self.store.put(build_entry("dns", [1.0]))
        self.assertTrue(self.store.delete("dns"))
        self.assertFalse(self.store.delete("dns"))

    def test_stats(self):
        self.store.put(build_entry("a", [1.0, 2.0]))
        self.store.put(build_entry("b", [3.0, 4.0]))
        self.store.get("a")
        stats = self.store.stats()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["avg_dim"], 2.0)

    def test_purge_removes_old_rows(self):
        self.store.put(build_entry("old", [1.0], created_at=time.time() - 10 * 86400))
        self.store.put(build_entry("new", [1.0]))
        self.assertEqual(self.store.purge(5), 1)
        self.assertEqual(self.store.stats()["total"], 1)

    def test_from_row_rejects_dim_mismatch(self):
        with self.assertRaises(CacheError):
            Entry.from_row(("k", "t", "m", 3, "[1.0]", 0.0, 0))
