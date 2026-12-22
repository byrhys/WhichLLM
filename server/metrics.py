"""Daily counters for final results. No per-request records."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta
import logging
import os
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

ZONE = ZoneInfo("Asia/Singapore")
DB = Path(os.getenv("STATE_DIRECTORY", ".")) / "counts.sqlite3"


def initialize():
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS counts (
            day TEXT, family TEXT, model TEXT, n INTEGER NOT NULL,
            PRIMARY KEY (day,family,model)) WITHOUT ROWID""")
        db.execute("CREATE TABLE IF NOT EXISTS tracking (id INTEGER PRIMARY KEY, started TEXT)")
        db.execute("INSERT OR IGNORE INTO tracking VALUES(1,?)",
                   (datetime.now(ZONE).isoformat(timespec="seconds"),))


def record(family="", model=""):
    try:
        with closing(sqlite3.connect(DB, timeout=1)) as db, db:
            db.execute("""INSERT INTO counts VALUES(?,?,?,1)
                ON CONFLICT(day,family,model) DO UPDATE SET n=n+1""",
                (datetime.now(ZONE).date().isoformat(), family, model))
    except sqlite3.Error:
        logging.exception("Could not update WhichLLM counters")


def summary(days=0):
    now = datetime.now(ZONE)
    today = now.date()
    with closing(sqlite3.connect(f"{DB.resolve().as_uri()}?mode=ro", uri=True)) as db:
        started = db.execute("SELECT started FROM tracking WHERE id=1").fetchone()[0]
        first = today - timedelta(days=days-1) if days else datetime.fromisoformat(started).date()
        rows = db.execute("SELECT day,family,model,n FROM counts WHERE day BETWEEN ? AND ?",
                          (first.isoformat(), today.isoformat())).fetchall()
    models, families, daily = Counter(), Counter(), Counter()
    inconclusive = 0
    for day, family, model, n in rows:
        if not model:
            inconclusive += n
            continue
        models[model] += n
        families[family] += n
        daily[day] += n
    identified = models.total()
    dates = [(first + timedelta(days=i)).isoformat() for i in range((today-first).days+1)]
    return dict(started=started, updated=now.isoformat(timespec="seconds"), timezone=ZONE.key,
                identified=identified, inconclusive=inconclusive, completed=identified+inconclusive,
                models=dict(models.most_common()), families=dict(families.most_common()),
                daily={day: daily[day] for day in dates})
