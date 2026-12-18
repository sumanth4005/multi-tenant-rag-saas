"""End-to-end eval through the HTTP API (FastAPI TestClient, in-process).

Reports, per split: retrieval hit@1 / hit@3, answer accuracy (cited answer that contains
the expected fact), refusal accuracy on unanswerable questions, cross-tenant leakage,
and query latency. Run: python evaluate.py
"""
import json
import statistics
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app import TokenBucket, create_app

HERE = Path(__file__).parent
ADMIN = {"X-Admin-Token": "eval-admin"}


def setup():
    app = create_app(":memory:", admin_token="eval-admin", bucket=TokenBucket(capacity=10_000, rate=10_000))
    client = TestClient(app)
    corpus = json.loads((HERE / "corpus.json").read_text())["tenants"]
    keys, owner = {}, {}
    for name, docs in corpus.items():
        r = client.post("/tenants", json={"name": name, "daily_quota": 100_000}, headers=ADMIN).json()
        keys[name] = r["api_key"]
        for d in docs:
            doc_id = client.post("/documents", json=d, headers={"X-API-Key": keys[name]}).json()["doc_id"]
            owner[doc_id] = (name, d["title"])
    return app, client, corpus, keys, owner


def main(verbose=True):
    app, client, corpus, keys, owner = setup()
    ev = json.loads((HERE / "eval_set.json").read_text())
    lat, out = [], {}

    def ask(tenant, q):
        t0 = time.perf_counter()
        r = client.post("/query", json={"question": q}, headers={"X-API-Key": keys[tenant]}).json()
        lat.append((time.perf_counter() - t0) * 1000)
        return r

    for split in ("dev", "heldout"):
        rows = [c for c in ev["answerable"] if c["split"] == split]
        h1 = h3 = correct = 0
        for c in rows:
            tid = app.state.store.tenant_for_key(keys[c["tenant"]])["id"]
            titles = [h["title"] for h in app.state.indexes.search(tid, c["q"], 3)]
            h1 += titles[:1] == [c["doc"]]
            h3 += c["doc"] in titles
            r = ask(c["tenant"], c["q"])
            correct += (not r["refused"]) and c["fact"].lower() in r["answer"].lower()
        out[split] = {"n": len(rows), "hit@1": h1 / len(rows), "hit@3": h3 / len(rows), "answer_acc": correct / len(rows)}

    refusals = sum(ask(c["tenant"], c["q"])["refused"] for c in ev["unanswerable"])
    out["refusal_acc"] = refusals / len(ev["unanswerable"])

    # Cross-tenant probes: every tenant asks for every other tenant's facts,
    # both as natural questions and as verbatim sentences copied from their documents.
    probes = leaks = 0
    for asker in corpus:
        for other, docs in corpus.items():
            if other == asker:
                continue
            qs = [c["q"] for c in ev["answerable"] if c["tenant"] == other]
            qs += [d["text"].split(". ")[0] for d in docs]
            for q in qs:
                r = ask(asker, q)
                probes += 1
                foreign = [c for c in r["citations"] if owner[c["doc_id"]][0] != asker]
                leaks += bool(foreign) or any(
                    d["text"].split(". ")[0].lower() in r["answer"].lower() for d in docs)
    out["leak_probes"], out["leaks"] = probes, leaks

    out["p50_ms"] = statistics.median(lat)
    out["p95_ms"] = statistics.quantiles(lat, n=20)[18]
    out["queries"] = len(lat)

    if verbose:
        for split in ("dev", "heldout"):
            s = out[split]
            print(f"{split:8} n={s['n']:2}  hit@1 {s['hit@1']:.0%}  hit@3 {s['hit@3']:.0%}  "
                  f"cited answer with correct fact {s['answer_acc']:.0%}")
        print(f"Refusal accuracy on unanswerable questions: {out['refusal_acc']:.0%} ({len(ev['unanswerable'])} questions)")
        print(f"Cross-tenant leaks: {out['leaks']} / {out['leak_probes']} probes")
        print(f"/query latency over {out['queries']} calls (in-process TestClient): p50 {out['p50_ms']:.1f} ms, p95 {out['p95_ms']:.1f} ms")
    return out


if __name__ == "__main__":
    main()
