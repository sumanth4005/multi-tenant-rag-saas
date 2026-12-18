"""BM25 retrieval, written from scratch, with one index per tenant.

Isolation is enforced twice: each tenant has its own index (partitioning), and every
hit is re-checked against the caller's tenant_id before it is returned (filtering).
Either layer alone would stop a leak; both together survive a bug in one of them.
"""
import math
import re
from collections import Counter, defaultdict

STOP = set("a an the of to in on for and or is are was were be by with at from as it its this that "
           "do does did i you we our your my me what which who how when where can".split())


def tokenize(text: str) -> list[str]:
    toks = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in toks]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = []          # (chunk_id, doc_id, title, text, tenant_id, Counter, length)
        self.df = Counter()

    def add(self, chunk_id, doc_id, title, text, tenant_id):
        toks = tokenize(title + " " + text)
        tf = Counter(toks)
        self.docs.append((chunk_id, doc_id, title, text, tenant_id, tf, len(toks)))
        self.df.update(tf.keys())

    def search(self, query: str, k: int = 3):
        if not self.docs:
            return []
        n = len(self.docs)
        avg = sum(d[6] for d in self.docs) / n
        q = tokenize(query)
        # Best score any chunk could get for this query (every term present). Dividing by
        # it gives a 0..1 relevance that means the same thing for a 3-doc tenant and a 3,000-doc one.
        idf = {t: math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5)) for t in set(q)}
        best = sum(idf[t] for t in q) * (self.k1 + 1) or 1.0
        scored = []
        for chunk_id, doc_id, title, text, tenant_id, tf, length in self.docs:
            s = 0.0
            for t in q:
                if t in tf:
                    idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * length / avg))
            if s > 0:
                scored.append({"chunk_id": chunk_id, "doc_id": doc_id, "title": title, "text": text,
                               "tenant_id": tenant_id, "score": s, "relevance": s / best, "coverage": len(set(q) & set(tf)) / max(1, len(set(q)))})
        scored.sort(key=lambda h: -h["score"])
        return scored[:k]


class TenantIndexes:
    def __init__(self):
        self.by_tenant = defaultdict(BM25Index)

    def add(self, tenant_id, chunk_id, doc_id, title, text):
        self.by_tenant[tenant_id].add(chunk_id, doc_id, title, text, tenant_id)

    def search(self, tenant_id: int, query: str, k: int = 3):
        hits = self.by_tenant[tenant_id].search(query, k)
        return [h for h in hits if h["tenant_id"] == tenant_id]     # second, independent check
