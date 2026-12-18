"""Turn retrieved chunks into an answer with citations, or refuse.

Offline default is extractive: the answer is the best-matching chunk, quoted with its
source. It refuses when the evidence is weak (low normalized relevance or low
query-term coverage), so the service never invents an answer it can't cite.
Thresholds were picked on the dev split only (lowest correct dev hit: relevance 0.14).
An optional LLM step can rewrite the cited evidence; it is told to use only that evidence.
"""
MIN_RELEVANCE = 0.12      # BM25 score / best possible score for the query
MIN_COVERAGE = 0.5
REFUSAL = "I don't have that in your documents."


def answer(question: str, hits: list[dict], llm=None) -> dict:
    if not hits or hits[0]["relevance"] < MIN_RELEVANCE or hits[0]["coverage"] < MIN_COVERAGE:
        return {"answer": REFUSAL, "citations": [], "refused": True}
    top = hits[0]
    cites = [{"doc_id": h["doc_id"], "title": h["title"], "chunk_id": h["chunk_id"]}
             for h in hits[:2] if h is top or h["score"] >= 0.6 * top["score"]]
    text = f"{top['text']} [{top['title']}]"
    if llm is not None:
        evidence = "\n".join(f"[{h['title']}] {h['text']}" for h in hits[:2])
        text = llm(question, evidence)
    return {"answer": text, "citations": cites, "refused": False}
