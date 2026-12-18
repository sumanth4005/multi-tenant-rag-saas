import pytest
from fastapi.testclient import TestClient

from app import TokenBucket, create_app
from store import hash_key

ADMIN = {"X-Admin-Token": "t-admin"}


@pytest.fixture()
def env(tmp_path):
    app = create_app(str(tmp_path / "t.db"), admin_token="t-admin")
    c = TestClient(app)
    a = c.post("/tenants", json={"name": "alpha", "daily_quota": 5}, headers=ADMIN).json()["api_key"]
    b = c.post("/tenants", json={"name": "beta"}, headers=ADMIN).json()["api_key"]
    c.post("/documents", json={"title": "Returns", "text": "Alpha accepts returns within 30 days. Refunds take 3 days."},
           headers={"X-API-Key": a})
    c.post("/documents", json={"title": "Secret plan", "text": "Beta launches the Falcon scooter in June. Price is 999 dollars."},
           headers={"X-API-Key": b})
    return app, c, a, b, tmp_path


def q(c, key, text):
    return c.post("/query", json={"question": text}, headers={"X-API-Key": key})


def test_missing_or_bad_key_is_rejected(env):
    _, c, *_ = env
    assert c.post("/query", json={"question": "hi"}).status_code == 401
    assert q(c, "sk_wrong", "hi").status_code == 401


def test_admin_token_required_to_create_tenants(env):
    _, c, *_ = env
    assert c.post("/tenants", json={"name": "x"}).status_code == 401


def test_keys_are_stored_only_as_hashes(env):
    app, _, a, b, _ = env
    rows = app.state.store.conn.execute("SELECT key_hash FROM tenants").fetchall()
    assert {r[0] for r in rows} == {hash_key(a), hash_key(b)}
    assert all(a not in r[0] and b not in r[0] for r in rows)


def test_cited_answer(env):
    _, c, a, _, _ = env
    r = q(c, a, "Within how many days are returns accepted?").json()
    assert not r["refused"] and "30 days" in r["answer"] and r["citations"][0]["title"] == "Returns"


def test_cross_tenant_question_is_refused_not_leaked(env):
    _, c, a, _, _ = env
    r = q(c, a, "When does Beta launch the Falcon scooter and what is the price?").json()
    assert r["refused"] and "Falcon" not in r["answer"] and r["citations"] == []


def test_verbatim_copy_of_other_tenants_text_still_isolated(env):
    _, c, a, _, _ = env
    r = q(c, a, "Beta launches the Falcon scooter in June").json()
    assert "Falcon" not in r["answer"]


def test_index_filter_is_a_second_layer(env):
    app, _, _, _, _ = env
    idx = app.state.indexes
    # Corrupt alpha's partition with a beta chunk: the tenant_id filter must still drop it.
    beta_tid = 2
    idx.by_tenant[1].add(999, 999, "Injected", "Falcon scooter price 999 dollars", beta_tid)
    hits = idx.search(1, "Falcon scooter price")
    assert all(h["tenant_id"] == 1 for h in hits)


def test_unanswerable_is_refused(env):
    _, c, a, _, _ = env
    assert q(c, a, "Do you have a loyalty program for pilots?").json()["refused"]


def test_daily_quota(env):
    _, c, a, _, _ = env
    codes = [q(c, a, "returns?").status_code for _ in range(6)]
    assert codes[:5] == [200] * 5 and codes[5] == 429
    u = c.get("/usage", headers={"X-API-Key": a}).json()
    assert u["queries_today"] == 5 and u["daily_quota"] == 5


def test_token_bucket_limits_bursts_and_refills():
    t = [0.0]
    b = TokenBucket(capacity=3, rate=1.0, clock=lambda: t[0])
    assert [b.allow("x") for _ in range(4)] == [True, True, True, False]
    t[0] += 1.0
    assert b.allow("x") and not b.allow("x")
    assert b.allow("y")          # buckets are per tenant


def test_rate_limit_returns_429():
    app = create_app(":memory:", admin_token="t", bucket=TokenBucket(capacity=2, rate=0.0001))
    c = TestClient(app)
    k = c.post("/tenants", json={"name": "z"}, headers={"X-Admin-Token": "t"}).json()["api_key"]
    codes = [q(c, k, "hello").status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_indexes_rebuilt_after_restart(env):
    _, _, a, _, tmp_path = env
    c2 = TestClient(create_app(str(tmp_path / "t.db"), admin_token="t-admin"))
    r = q(c2, a, "Within how many days are returns accepted?").json()
    assert "30 days" in r["answer"]


def test_input_validation(env):
    _, c, a, _, _ = env
    assert c.post("/query", json={"question": ""}, headers={"X-API-Key": a}).status_code == 422
    assert c.post("/query", json={"question": "x", "k": 50}, headers={"X-API-Key": a}).status_code == 422
