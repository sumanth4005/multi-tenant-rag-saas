"""FastAPI service: tenant-isolated RAG with API keys, rate limits and daily quotas.

Endpoints
  POST /tenants     (admin)   create a tenant, returns its API key once
  POST /documents   (tenant)  ingest a document
  POST /query       (tenant)  cited answer or refusal
  GET  /usage       (tenant)  queries used today / quota
Auth: `X-API-Key` for tenants, `X-Admin-Token` for admin (env ADMIN_TOKEN).
"""
import os
import time

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from answer import answer
from retrieval import TenantIndexes
from store import Store


class TokenBucket:
    """Per-tenant burst limit: `capacity` requests, refilled at `rate` per second."""

    def __init__(self, capacity: int = 10, rate: float = 5.0, clock=time.monotonic):
        self.capacity, self.rate, self.clock = capacity, rate, clock
        self.state = {}

    def allow(self, key) -> bool:
        now = self.clock()
        tokens, last = self.state.get(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens < 1:
            self.state[key] = (tokens, now)
            return False
        self.state[key] = (tokens - 1, now)
        return True


class TenantIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    daily_quota: int = Field(default=1000, ge=1)


class DocIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=200_000)


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=3, ge=1, le=10)


def create_app(db_path: str = ":memory:", admin_token: str | None = None, bucket: TokenBucket | None = None) -> FastAPI:
    app = FastAPI(title="Multi-tenant RAG API")
    store, indexes = Store(db_path), TenantIndexes()
    bucket = bucket or TokenBucket()
    admin_token = admin_token or os.getenv("ADMIN_TOKEN", "dev-admin-token")
    for cid, did, title, text, tid in store.conn.execute(
            "SELECT c.id, c.doc_id, d.title, c.text, c.tenant_id FROM chunks c JOIN documents d ON d.id = c.doc_id"):
        indexes.add(tid, cid, did, title, text)          # rebuild indexes on restart

    def tenant(x_api_key: str | None = Header(default=None)):
        t = store.tenant_for_key(x_api_key)
        if t is None:
            raise HTTPException(401, "invalid or missing API key")
        return t

    def admin(x_admin_token: str | None = Header(default=None)):
        if x_admin_token != admin_token:
            raise HTTPException(401, "admin token required")

    @app.post("/tenants", dependencies=[Depends(admin)])
    def create_tenant(body: TenantIn):
        tid, raw = store.create_tenant(body.name, body.daily_quota)
        return {"tenant_id": tid, "api_key": raw, "note": "Store this key now; it is not shown again."}

    @app.post("/documents")
    def add_document(body: DocIn, t=Depends(tenant)):
        doc_id, chunks = store.add_document(t["id"], body.title, body.text)
        for cid, text in chunks:
            indexes.add(t["id"], cid, doc_id, body.title, text)
        return {"doc_id": doc_id, "chunks": len(chunks)}

    @app.post("/query")
    def query(body: QueryIn, t=Depends(tenant)):
        if not bucket.allow(t["id"]):
            raise HTTPException(429, "rate limit exceeded, slow down")
        if store.queries_today(t["id"]) >= t["daily_quota"]:
            raise HTTPException(429, "daily quota exceeded")
        store.record_query(t["id"])
        hits = indexes.search(t["id"], body.question, body.k)
        return answer(body.question, hits)

    @app.get("/usage")
    def usage(t=Depends(tenant)):
        return {"tenant": t["name"], "queries_today": store.queries_today(t["id"]),
                "daily_quota": t["daily_quota"], "documents": store.doc_count(t["id"])}

    app.state.store, app.state.indexes = store, indexes
    return app


app = create_app(os.getenv("RAG_DB", ":memory:"))   # set RAG_DB=rag.db to persist
