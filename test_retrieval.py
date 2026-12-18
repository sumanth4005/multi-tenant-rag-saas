from answer import REFUSAL, answer
from evaluate import main
from retrieval import BM25Index, tokenize
from store import split_chunks


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("What are the Dogs allowed?") == ["dog", "allowed"]


def test_bm25_ranks_matching_chunk_first():
    idx = BM25Index()
    idx.add(1, 1, "Parking", "Valet parking costs 35 dollars per night.", 1)
    idx.add(2, 2, "Pets", "Dogs under 40 pounds are welcome.", 1)
    assert idx.search("how much is parking")[0]["title"] == "Parking"


def test_empty_index_returns_nothing():
    assert BM25Index().search("anything") == []


def test_split_chunks_two_sentences_each():
    assert split_chunks("A one. B two. C three.") == ["A one. B two.", "C three."]


def test_weak_evidence_is_refused():
    weak = [{"chunk_id": 1, "doc_id": 1, "title": "T", "text": "x", "score": 0.4, "relevance": 0.05, "coverage": 1.0}]
    assert answer("q", weak) == {"answer": REFUSAL, "citations": [], "refused": True}


def test_optional_llm_gets_only_cited_evidence():
    seen = {}

    def fake_llm(question, evidence):
        seen["evidence"] = evidence
        return "Returns are accepted for 30 days. [Returns]"

    hits = [{"chunk_id": 1, "doc_id": 7, "title": "Returns", "text": "Returns within 30 days.", "score": 5.0, "relevance": 0.8, "coverage": 1.0}]
    r = answer("returns?", hits, llm=fake_llm)
    assert "[Returns] Returns within 30 days." in seen["evidence"] and r["citations"][0]["doc_id"] == 7


def test_eval_bar():
    out = main(verbose=False)
    assert out["leaks"] == 0 and out["leak_probes"] >= 60
    assert out["refusal_acc"] == 1.0
    assert out["dev"]["hit@3"] == 1.0 and out["heldout"]["hit@3"] == 1.0
