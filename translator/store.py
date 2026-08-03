"""SQLite persistence: sermons + settings, written OFF the hot path (D16).

A dedicated writer thread consumes a queue — the same pattern as the audio
pipeline — so the translation loop never blocks on disk I/O. WAL mode keeps
readers (settings at launch, future exports) from blocking the writer.

The store must never take the app down: writer-side failures are recorded
on `last_error` and swallowed. The in-memory web history (webserver.py)
remains the live buffer per D9 — this is the archive.
"""

import os
import queue
import sqlite3
import threading
import time

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  REAL NOT NULL,
    ended_at    REAL,
    language    TEXT);
CREATE TABLE IF NOT EXISTS utterances(
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       INTEGER NOT NULL REFERENCES sessions(id),
    ts               REAL NOT NULL,
    input_text       TEXT,
    translation_text TEXT);
CREATE TABLE IF NOT EXISTS settings(
    key   TEXT PRIMARY KEY,
    value TEXT);
"""


class Store:
    """put()-only writes from any thread; reads open their own connection."""

    def __init__(self, db_path):
        self.db_path = db_path
        self.last_error = None
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        with sqlite3.connect(db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
        self._q = queue.Queue()
        self._session_id = None  # writer-thread state; FIFO order guards it
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    # ------------------------- writer thread ------------------------------
    def _writer(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        while True:
            job = self._q.get()
            if job is None:
                break
            try:
                job(conn)
                conn.commit()
            except Exception as e:  # persistence must never crash the app
                self.last_error = e
        conn.close()

    # ------------------------- write API (enqueue only) -------------------
    def start_session(self, language):
        def job(conn):
            cur = conn.execute(
                "INSERT INTO sessions(started_at, language) VALUES(?, ?)",
                (time.time(), language))
            self._session_id = cur.lastrowid
        self._q.put(job)

    def end_session(self):
        def job(conn):
            if self._session_id is not None:
                conn.execute("UPDATE sessions SET ended_at=? WHERE id=?",
                             (time.time(), self._session_id))
        self._q.put(job)

    def add_utterance(self, input_text, translation_text):
        ts = time.time()

        def job(conn):
            conn.execute(
                "INSERT INTO utterances(session_id, ts, input_text, "
                "translation_text) VALUES(?, ?, ?, ?)",
                (self._session_id, ts, input_text, translation_text))
        self._q.put(job)

    def set_setting(self, key, value):
        def job(conn):
            conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)))
        self._q.put(job)

    # ------------------------- reads (own connection) ---------------------
    def get_setting(self, key, default=None):
        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute("SELECT value FROM settings WHERE key=?",
                               (key,)).fetchone()
            return row[0] if row else default
        finally:
            conn.close()

    def session_utterances(self, session_id=None):
        """(ts, input_text, translation_text) rows; latest session by default."""
        conn = sqlite3.connect(self.db_path)
        try:
            if session_id is None:
                row = conn.execute("SELECT MAX(id) FROM sessions").fetchone()
                session_id = row[0]
            return conn.execute(
                "SELECT ts, input_text, translation_text FROM utterances "
                "WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        finally:
            conn.close()

    # ------------------------- lifecycle -----------------------------------
    def flush(self, timeout=5.0):
        """Block until everything queued so far is committed (tests, export)."""
        done = threading.Event()
        self._q.put(lambda conn: done.set())
        done.wait(timeout)

    def close(self, timeout=5.0):
        self._q.put(None)
        self._thread.join(timeout)
