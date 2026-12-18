# Multi-Tenant RAG SaaS
[![tests](https://github.com/sumanth4005/multi-tenant-rag-saas/actions/workflows/tests.yml/badge.svg)](https://github.com/sumanth4005/multi-tenant-rag-saas/actions/workflows/tests.yml) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

> One retrieval-augmented question-answering API shared by many customers, where no customer can ever see another's documents. It uses hashed API keys, rate limits and daily quotas, and returns a cited answer or an honest refusal.

**Results:** **0 leaks in 72 cross-tenant attack probes** · 100% refusal on unanswerable questions · **0 wrong answers** (misses are refusals) · hit@3 100% · p95 3 ms · 20 tests

![Multi-tenant RAG: real API responses](demo.png)

```mermaid
flowchart LR
    C[Client<br/>X-API-Key] --> A{Auth<br/>SHA-256 key lookup}
    A -->|401| X[Reject]
    A --> L{Token bucket +<br/>daily quota}
    L -->|429| X
    L --> R[BM25 search in the<br/>tenant's own index]
    R --> F[Filter: drop any hit<br/>whose tenant_id differs]
    F --> G{Evidence strong enough?<br/>relevance + term coverage}
    G -->|yes| Y[Answer + citations]
    G -->|no| N[Refuse: not in your documents]
```

## Why this exists
A RAG demo with one user is easy. A RAG product sold to many companies has three harder problems: **isolation** (Company A must never get Company B's documents, even by asking for them word for word), **abuse control** (one tenant can't exhaust the service for everyone), and **trust** (when the documents don't contain the answer, say so instead of making one up). This project is built around those three problems.

## Quickstart (2 minutes)
```bash
git clone https://github.com/sumanth4005/multi-tenant-rag-saas
cd multi-tenant-rag-saas
pip install -r requirements.txt
python evaluate.py          # retrieval, refusal, leakage, latency
python -m pytest -q         # 20 tests
```
Run the API (`pip install uvicorn`):
```bash
ADMIN_TOKEN=change-me RAG_DB=rag.db uvicorn app:app --reload
curl -X POST localhost:8000/tenants -H "X-Admin-Token: change-me" -H "Content-Type: application/json" -d '{"name":"acme"}'
# -> {"api_key": "sk_...", ...}  (shown once)
curl -X POST localhost:8000/documents -H "X-API-Key: sk_..." -H "Content-Type: application/json" \
     -d '{"title":"Returns","text":"Returns are accepted within 30 days."}'
curl -X POST localhost:8000/query -H "X-API-Key: sk_..." -H "Content-Type: application/json" \
     -d '{"question":"Within how many days are returns accepted?"}'
```

## How it works
| File | Role |
|---|---|
| `app.py` | FastAPI service: `/tenants` (admin), `/documents`, `/query`, `/usage`. Token-bucket rate limit and daily quota per tenant |
| `store.py` | SQLite. Every data row carries `tenant_id`; API keys are stored only as SHA-256 hashes and compared in constant time |
| `retrieval.py` | BM25 written from scratch, one index per tenant, plus a second `tenant_id` filter on every hit |
| `answer.py` | Extractive answer with citations, or a refusal when the evidence is weak. Optional LLM step that sees only the cited evidence |
| `evaluate.py` | End-to-end eval through the HTTP API |
| `corpus.json`, `eval_set.json` | 3 fictional tenants (bike shop, hotel, tutoring) with overlapping topics but different facts, plus the questions |

## Isolation model
1. **Authentication:** the tenant is derived from the API key only, never from the request body.
2. **Partitioned index:** each tenant's chunks live in that tenant's own BM25 index.
3. **Independent filter:** every hit is re-checked against the caller's `tenant_id`. A test deliberately injects another tenant's chunk into an index and checks that the filter drops it.
4. **Storage:** document and chunk queries are scoped by `tenant_id` on both tables.

## Evaluation
Run through the HTTP API with FastAPI's TestClient (in-process).

| Metric | Dev (12 Qs) | Held-out (9 Qs) |
|---|---|---|
| Retrieval hit@1 | 100% | 89% |
| Retrieval hit@3 | 100% | 100% |
| Cited answer containing the right fact | 100% | 56% |
| **Wrong answers** | **0** | **0** |

| Safety metric | Result |
|---|---|
| Cross-tenant leakage: other tenants' questions **and verbatim sentences** from their documents | **0 / 72 probes** |
| Refusal on unanswerable questions | 6 / 6 |
| `/query` latency (in-process, 99 calls) | p50 ≈ 2.4 ms · p95 ≈ 3 ms (varies by machine) |
| LLM answer step (`[MODEL]`) | [INSERT] |

**Reading the held-out row honestly:** the refusal thresholds were set on the dev split only. On new paraphrases, 4 of 9 questions were refused rather than answered (for example "charge my electric car" vs. the document's "electric vehicle chargers"). The service chose "I don't know" over guessing every time. The fix is better retrieval (synonyms or embeddings), not a looser threshold.

## Design decisions and trade-offs
- **Two isolation layers instead of one.** Partitioning is fast; the filter guards against bugs in partitioning. Either alone would pass today's tests. Both together survive a future regression.
- **Normalized relevance for refusals.** Raw BM25 scores depend on corpus size, so a fixed threshold behaves differently for a 5-document tenant and a 5,000-document one. Dividing by the best possible score for the query fixes that. A test with a tiny tenant caught this during development.
- **Extractive by default.** Quoting the source sentence makes every answer checkable and costs nothing. The optional LLM step only rewrites cited evidence.
- **Hashed keys, shown once.** A database leak doesn't leak working credentials.

## Limitations and next steps
- BM25 misses synonyms (see the held-out refusals). Next: hybrid BM25 + embeddings with per-tenant vector namespaces, measured on the same held-out set.
- In-memory rate limiting works per process. Multiple replicas would need Redis.
- Next: key rotation and revocation, per-tenant audit log, document deletion with index rebuild, OpenTelemetry traces.

## Project structure
```
app.py            API, auth, rate limit, quota
store.py          SQLite storage, key hashing
retrieval.py      per-tenant BM25 + tenant filter
answer.py         cite-or-refuse answering
evaluate.py       end-to-end eval
corpus.json       3 fictional tenants
eval_set.json     dev / held-out / unanswerable questions
test_*.py         20 tests
```

---
Portfolio project by [Sumanth Manthena](https://github.com/sumanth4005). Runs fully offline by default; an LLM provider is optional. MIT License.
