import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

temp = tempfile.TemporaryDirectory()
os.environ["LAB_DB"] = str(Path(temp.name) / "test.db")
os.environ["OLLAMA_MODEL"] = ""

import app
import engine

client = TestClient(app.app)


def test_retrieval():
    answer = app.engine.answer("How much paid leave do I get?", "v1")
    assert answer["trace"][0]["title"] == "Annual leave"
    assert "20 days" in answer["answer"]
    assert app.engine.answer("gym membership", "v1")["source"] is None
    assert app.engine.answer("laptop payroll", "v1")["source"] is None


def test_model_must_quote_exactly(monkeypatch):
    monkeypatch.setattr(engine, "MODEL", "mock")
    monkeypatch.setattr(engine, "generate", lambda *args: ("900 days", 12))
    a = app.engine.answer("paid leave", "v1")
    assert a["source"] is None and a["tokens"] == 12


def test_release_cycle():
    assert client.get("/health").json()["policies"] == 8
    assert "ModelOps AI" in client.get("/").text
    assert len(client.get("/api/catalog").json()["cases"]) == 12
    def call(action, status=200, **data):
        revision = client.get("/api/state").json()["revision"]
        r = client.post("/api/action", json={"revision": revision, "action": action, "data": data})
        assert r.status_code == status, r.text
        return r.json()
    call("ask", 400, q=" ")
    call("activate", 400, v="v3")
    runs = call("compare")["runs"]
    assert {v: r["count"] for v,r in runs.items()} == {"v1":12, "v2":7, "v3":12, "v4":12}
    call("activate", 400, v="v2")
    assert call("activate", v="v3")["active"] == "v3"
    question = call("ask", q="Can I work remotely?")["log"][0]
    assert question["v"] == "v3" and "two days" in question["answer"]
    call("rate", id=question["id"], vote=-1)
    call("add", 400, id=question["id"], index=2, fact="five weeks")
    s = call("add", id=question["id"], index=2, fact="two days")
    assert s["runs"] == {} and s["log"][0]["vote"] == -1
    call("activate", 400, v="v1")
    assert call("test", v="v1")["runs"]["v1"]["count"] == 13
    assert call("rollback")["active"] == "v1"
    assert call("remove", id=0)["runs"] == {}
    assert client.post("/api/action", json={"revision":0,"action":"compare"}).status_code == 409
    assert "modelops_requests_total 1" in client.get("/metrics").text

def test_policy_scope():
    lab = app.engine
    state = lab.initial()
    lab.act(state, "ask", {"q": "Do contractors get paid leave?"})
    assert state["log"][0]["source"]
    lab.act(state, "add", {"id": 1, "index": -1})
    lab.act(state, "compare", {})
    assert [state["runs"][v]["count"] for v in ("v1","v2","v3","v4")] == [12,7,12,13]
    assert state["runs"]["v4"]["passed"]


def test_serverless_isolation(monkeypatch):
    monkeypatch.setattr(app, "hosted", True)
    monkeypatch.setattr(app, "signing_key", os.urandom(32))
    def post(snapshot, **changes):
        payload = {"snapshot":snapshot, "action":"ask", "revision":0, "data":{"q":"paid leave"}}
        return client.post("/api/action", json={**payload, **changes})

    initial = client.get("/api/state").json()
    result = post(initial["snapshot"]).json()
    assert result["log"][0]["q"] == "paid leave"
    assert client.get("/api/state").json()["log"] == []
    assert post(result["snapshot"]).status_code == 409
    assert post("bad").status_code == 409
    assert post(initial["snapshot"], action="activate", data={"v":"v4"}).status_code == 400
    restored = client.post("/api/resume", json={"snapshot":result["snapshot"], "revision":0, "action":"resume"})
    assert restored.json()["log"] == result["log"]


def test_comparison_uses_only_fixed_model_outputs(monkeypatch):
    lab = engine.Engine()
    fixed = {q: lab.answer(q, "v1") for q, _, _ in engine.CASES}
    lab.baseline = {"v1": fixed}
    calls = []
    original = lab.answer

    def observe(question, version):
        calls.append(question)
        return original(question, version)

    monkeypatch.setattr(lab, "answer", observe)
    extra = [["When do we get paid?", 7, "last working day"]]
    lab.evaluate("v1", extra, compare=True)
    assert calls == [extra[0][0]]
    calls.clear()
    lab.evaluate("v1", extra)
    assert len(calls) == 13
