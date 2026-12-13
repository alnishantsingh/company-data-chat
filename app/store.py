"""SQLite persistence: documents, chunks, knowledge graph, conversation memory."""
import sqlite3
import threading
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "rag.db"
DB_PATH.parent.mkdir(exist_ok=True)
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, name TEXT UNIQUE, added TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc_id INTEGER, idx INTEGER, text TEXT);
CREATE TABLE IF NOT EXISTS entities(id INTEGER PRIMARY KEY, name TEXT UNIQUE, kind TEXT);
CREATE TABLE IF NOT EXISTS mentions(entity_id INTEGER, chunk_id INTEGER);
CREATE TABLE IF NOT EXISTS edges(a INTEGER, b INTEGER, weight INTEGER, PRIMARY KEY(a,b));
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, session TEXT, role TEXT, content TEXT, ts TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, session TEXT, question TEXT, answer TEXT, confidence REAL);
CREATE INDEX IF NOT EXISTS ix_m_e ON mentions(entity_id);
CREATE INDEX IF NOT EXISTS ix_m_c ON mentions(chunk_id);
"""


def conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


_db = conn()
_db.executescript(SCHEMA)


def q(sql, args=(), one=False):
    with _lock:
        cur = _db.execute(sql, args)
        rows = cur.fetchall()
    return (rows[0] if rows else None) if one else rows


def x(sql, args=()):
    with _lock:
        cur = _db.execute(sql, args)
        _db.commit()
        return cur.lastrowid


def xmany(sql, rows):
    with _lock:
        _db.executemany(sql, rows)
        _db.commit()
