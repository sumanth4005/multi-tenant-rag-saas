"""SQLite storage. Every table that holds customer data carries tenant_id.

API keys are never stored: only their SHA-256 hash. The raw key is shown once, at creation.
"""
import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import date

SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
    key_hash TEXT NOT NULL UNIQUE, daily_quota INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, tenant_id INTEGER NOT NULL REFERENCES tenants(id),
    title TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, tenant_id INTEGER NOT NULL REFERENCES tenants(id),
    doc_id INTEGER NOT NULL REFERENCES documents(id), text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS usage (
    tenant_id INTEGER NOT NULL, day TEXT NOT NULL, queries INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, day));
CREATE INDEX IF NOT EXISTS chunks_by_tenant ON chunks(tenant_id);
"""


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def split_chunks(text: str, max_sentences: int = 2) -> list[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return [" ".join(sents[i:i + max_sentences]) for i in range(0, len(sents), max_sentences)]


class Store:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)

    # --- tenants & auth -------------------------------------------------
    def create_tenant(self, name: str, daily_quota: int = 1000) -> tuple[int, str]:
        raw = "sk_" + secrets.token_urlsafe(24)
        cur = self.conn.execute("INSERT INTO tenants (name, key_hash, daily_quota) VALUES (?,?,?)",
                                (name, hash_key(raw), daily_quota))
        self.conn.commit()
        return cur.lastrowid, raw

    def tenant_for_key(self, raw: str | None):
        if not raw:
            return None
        h = hash_key(raw)
        row = self.conn.execute("SELECT id, name, key_hash, daily_quota FROM tenants WHERE key_hash = ?", (h,)).fetchone()
        if row and hmac.compare_digest(row[2], h):
            return {"id": row[0], "name": row[1], "daily_quota": row[3]}
        return None

    # --- documents --------------------------------------------------------
    def add_document(self, tenant_id: int, title: str, text: str) -> tuple[int, list[tuple[int, str]]]:
        cur = self.conn.execute("INSERT INTO documents (tenant_id, title, text) VALUES (?,?,?)", (tenant_id, title, text))
        doc_id = cur.lastrowid
        chunks = []
        for ch in split_chunks(text):
            c = self.conn.execute("INSERT INTO chunks (tenant_id, doc_id, text) VALUES (?,?,?)", (tenant_id, doc_id, ch))
            chunks.append((c.lastrowid, ch))
        self.conn.commit()
        return doc_id, chunks

    def chunks_for_tenant(self, tenant_id: int):
        return self.conn.execute(
            "SELECT c.id, c.doc_id, d.title, c.text, c.tenant_id FROM chunks c JOIN documents d ON d.id = c.doc_id "
            "WHERE c.tenant_id = ? AND d.tenant_id = ?", (tenant_id, tenant_id)).fetchall()

    def doc_count(self, tenant_id: int) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM documents WHERE tenant_id = ?", (tenant_id,)).fetchone()[0]

    # --- usage / quota ----------------------------------------------------
    def record_query(self, tenant_id: int) -> int:
        today = date.today().isoformat()
        self.conn.execute("INSERT INTO usage (tenant_id, day, queries) VALUES (?,?,1) "
                          "ON CONFLICT(tenant_id, day) DO UPDATE SET queries = queries + 1", (tenant_id, today))
        self.conn.commit()
        return self.queries_today(tenant_id)

    def queries_today(self, tenant_id: int) -> int:
        row = self.conn.execute("SELECT queries FROM usage WHERE tenant_id = ? AND day = ?",
                                (tenant_id, date.today().isoformat())).fetchone()
        return row[0] if row else 0
