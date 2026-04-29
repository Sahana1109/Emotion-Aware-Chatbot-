import os
import sqlite3
import time
from datetime import datetime, date
from typing import Optional, Dict, Any


class EmotionTracker:
    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            db_path = os.path.join(base, "models", "emotions.db")
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS emotions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp INTEGER NOT NULL,
                    date TEXT NOT NULL,
                    label TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    score REAL,
                    text TEXT,
                    user_id TEXT
                )
                """
            )
            conn.commit()

    def record_emotion(
        self,
        text: str,
        label: str,
        backend: str,
        score: Optional[float] = None,
        user_id: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        ts = int(timestamp or time.time())
        d = datetime.utcfromtimestamp(ts).date().isoformat()
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO emotions (timestamp, date, label, backend, score, text, user_id) VALUES (?,?,?,?,?,?,?)",
                (ts, d, label, backend, score, text, user_id),
            )
            conn.commit()

    def get_daily_report(self, day: Optional[str] = None, user_id: Optional[str] = None) -> Dict[str, Any]:
        # day format: YYYY-MM-DD, default today
        if day is None:
            day = date.today().isoformat()
        with self._connect() as conn:
            cur = conn.cursor()
            if user_id:
                cur.execute(
                    "SELECT label, COUNT(*) as cnt, AVG(score) as avg_score FROM emotions WHERE date = ? AND user_id = ? GROUP BY label",
                    (day, user_id),
                )
                rows = cur.fetchall()

                cur.execute("SELECT COUNT(*) FROM emotions WHERE date = ? AND user_id = ?", (day, user_id))
                total = cur.fetchone()[0]
            else:
                cur.execute(
                    "SELECT label, COUNT(*) as cnt, AVG(score) as avg_score FROM emotions WHERE date = ? GROUP BY label",
                    (day,)
                )
                rows = cur.fetchall()

                cur.execute("SELECT COUNT(*) FROM emotions WHERE date = ?", (day,))
                total = cur.fetchone()[0]

        distribution = {row[0]: int(row[1]) for row in rows}
        averages = {row[0]: (row[2] if row[2] is not None else None) for row in rows}
        percentages = {k: (v / total * 100 if total > 0 else 0) for k, v in distribution.items()}

        return {
            "date": day,
            "total": total,
            "distribution": distribution,
            "percentages": percentages,
            "average_scores": averages,
        }

    def get_monthly_report(self, year: int, month: int, user_id: Optional[str] = None) -> Dict[str, Any]:
        # returns aggregated counts per label for the month and per-day totals
        start = date(year, month, 1)
        if month == 12:
            end = date(year + 1, 1, 1)
        else:
            end = date(year, month + 1, 1)

        start_ts = int(datetime(start.year, start.month, start.day).timestamp())
        end_ts = int(datetime(end.year, end.month, end.day).timestamp())

        with self._connect() as conn:
            cur = conn.cursor()
            if user_id:
                cur.execute(
                    "SELECT label, COUNT(*) as cnt FROM emotions WHERE timestamp >= ? AND timestamp < ? AND user_id = ? GROUP BY label",
                    (start_ts, end_ts, user_id),
                )
                rows = cur.fetchall()

                cur.execute(
                    "SELECT date, COUNT(*) as cnt FROM emotions WHERE timestamp >= ? AND timestamp < ? AND user_id = ? GROUP BY date ORDER BY date",
                    (start_ts, end_ts, user_id),
                )
                per_day = cur.fetchall()
            else:
                cur.execute(
                    "SELECT label, COUNT(*) as cnt FROM emotions WHERE timestamp >= ? AND timestamp < ? GROUP BY label",
                    (start_ts, end_ts),
                )
                rows = cur.fetchall()

                cur.execute(
                    "SELECT date, COUNT(*) as cnt FROM emotions WHERE timestamp >= ? AND timestamp < ? GROUP BY date ORDER BY date",
                    (start_ts, end_ts),
                )
                per_day = cur.fetchall()

        distribution = {row[0]: int(row[1]) for row in rows}
        per_day_dict = {row[0]: int(row[1]) for row in per_day}

        return {"year": year, "month": month, "distribution": distribution, "per_day": per_day_dict}

    def get_recent(self, limit: int = 50):
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("SELECT timestamp, date, label, backend, score, text, user_id FROM emotions ORDER BY timestamp DESC LIMIT ?", (limit,))
            rows = cur.fetchall()
        return [
            {
                "timestamp": r[0],
                "date": r[1],
                "label": r[2],
                "backend": r[3],
                "score": r[4],
                "text": r[5],
                "user_id": r[6],
            }
            for r in rows
        ]

    def purge_older_than(self, days: int) -> int:
        """Delete records older than `days`. Returns number of rows deleted."""
        cutoff = int(time.time()) - int(days) * 86400
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM emotions WHERE timestamp < ?", (cutoff,))
            deleted = cur.rowcount
            conn.commit()
            cur.execute("VACUUM")
        return deleted
