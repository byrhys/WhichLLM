import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import metrics


class StatsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(metrics, "DB", Path(tmp.name) / "test.sqlite3"))
        metrics.initialize()

    def test_totals_and_persistence(self):
        self.assertEqual(metrics.summary()["completed"], 0)
        metrics.record("gpt", "gpt-4o")
        metrics.record("gpt", "gpt-4o")
        metrics.record("claude", "claude-opus-5")
        metrics.record()
        metrics.initialize()
        data = metrics.summary()
        self.assertEqual(data["completed"], 4)
        self.assertEqual(data["identified"], 3)
        self.assertEqual(data["inconclusive"], 1)
        self.assertEqual(data["families"], {"gpt": 2, "claude": 1})
        self.assertEqual(list(data["models"])[0], "gpt-4o")
        self.assertEqual(sum(data["daily"].values()), 3)

    def test_window(self):
        earlier = (datetime.now(metrics.ZONE).date() - timedelta(days=7)).isoformat()
        with closing(sqlite3.connect(metrics.DB)) as db, db:
            db.execute("INSERT INTO counts VALUES(?,?,?,?)", (earlier, "gpt", "gpt-4o", 5))
        self.assertEqual(metrics.summary(7)["identified"], 0)
        self.assertEqual(metrics.summary(30)["identified"], 5)
