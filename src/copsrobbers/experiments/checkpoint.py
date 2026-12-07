"""Single-writer task ledger and transactional result store."""

import json
import sqlite3
from contextlib import contextmanager, closing
from datetime import datetime, timezone
from pathlib import Path

from copsrobbers.datasets.schema import FIELDS, KEYS, OPTIONAL_TABLES
from copsrobbers.datasets.writer import write_rows
from copsrobbers.identity import json_text


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def writer_lock(directory):
    with closing(sqlite3.connect(Path(directory) / "writer.sqlite3", timeout=0)) as conn:
        try:
            conn.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError(f"Another command is writing to {directory}") from exc
        yield


class Checkpoint:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.db = sqlite3.connect(self.directory / "checkpoint.sqlite3")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS rows (
                name TEXT NOT NULL, row_key TEXT NOT NULL, data TEXT NOT NULL,
                PRIMARY KEY (name, row_key)
            ) WITHOUT ROWID;
        """)
        self.dirty = set(FIELDS)

    def close(self):
        self.db.close()

    def put(self, table, row):
        unexpected = set(row) - set(FIELDS[table])
        if unexpected:
            raise ValueError(f"Unexpected {table} fields: {unexpected}")
        key = json_text(tuple(row[field] for field in KEYS[table]))
        self.db.execute("INSERT OR REPLACE INTO rows VALUES (?, ?, ?)", (table, key, json_text(row)))
        self.dirty.add(table)

    def get(self, table, *key):
        row = self.db.execute("SELECT data FROM rows WHERE name=? AND row_key=?",
                              (table, json_text(key))).fetchone()
        return json.loads(row[0]) if row else None

    def rows(self, table):
        cursor = self.db.execute("SELECT data FROM rows WHERE name=? ORDER BY row_key", (table,))
        return (json.loads(row[0]) for row in cursor)

    def edges(self, graph):
        prefix = json_text([graph])[:-1]
        cursor = self.db.execute("SELECT data FROM rows WHERE name='edges' AND row_key >= ? AND row_key < ?",
                                 (prefix + ",", prefix + "-"))
        for item, in cursor:
            row = json.loads(item)
            yield row["source"], row["target"]

    def delete(self, table, *key):
        self.db.execute("DELETE FROM rows WHERE name=? AND row_key=?", (table, json_text(key)))
        self.dirty.add(table)

    def has_successful_attempt(self, task_id):
        prefix = json_text([task_id])[:-1]
        rows = self.db.execute("SELECT data FROM rows WHERE name='attempts' AND row_key >= ? AND row_key < ?",
                               (prefix + ",", prefix + "-"))
        return any(json.loads(row[0])["status"] == "completed" for row in rows)

    def delete_episode_moves(self, episode):
        prefix = json_text([episode])[:-1] + ","
        for table in ("moves", "episode_steps"):
            self.db.execute("DELETE FROM rows WHERE name=? AND row_key >= ? AND row_key < ?",
                            (table, prefix, prefix[:-1] + "-"))
            self.dirty.add(table)

    def publish(self, target=None):
        directory = Path(target) if target is not None else self.directory / "csv"
        for table in sorted(FIELDS if target is not None else self.dirty):
            path = directory / f"{table}.csv"
            if table in OPTIONAL_TABLES - {"generation_plan"} and not path.exists():
                if self.db.execute("SELECT 1 FROM rows WHERE name=? LIMIT 1", (table,)).fetchone() is None:
                    continue
            write_rows(path, FIELDS[table], self.rows(table))
        if target is None:
            self.dirty.clear()

    def recover(self):
        with self.db:
            for task in [row for row in self.rows("tasks") if row["status"] == "running"]:
                status = "completed" if self.has_successful_attempt(task["task_id"]) else "interrupted"
                task.update(status=status, updated_at_utc=utc_now(), last_error="Writer stopped")
                self.put("tasks", task)
                attempt = self.get("attempts", task["task_id"], task["attempt_count"])
                attempt.update(status="interrupted", finished_at_utc=utc_now(), error_message="Writer stopped")
                self.put("attempts", attempt)
