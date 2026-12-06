import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from docflow.api.app import create_app  # noqa: E402
from docflow.data.generator import generate_world, write_world  # noqa: E402
from docflow.engine.service import build_service  # noqa: E402
from docflow.llm.config import Settings  # noqa: E402


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("api")
    w = generate_world(60, seed=8)
    write_world(w, d)
    return w, d / "master", tmp_path_factory.mktemp("db")


@pytest.fixture(params=["memory", "sqlite", "memory+langgraph"])
def client(request, world):
    w, master, dbdir = world
    executor = "simple"
    if request.param.endswith("langgraph"):
        pytest.importorskip("langgraph")
        executor = "langgraph"
    pytest.importorskip("sqlalchemy") if request.param == "sqlite" else None
    url = f"sqlite:///{dbdir}/{request.param}.db" if request.param == "sqlite" else ""
    svc = build_service("workflows/invoice_match.yaml", master, url, Settings(mode="mock"), executor)
    return TestClient(create_app(svc)), w


def payload(case):
    return {"documents": [{"doc_id": d.doc_id, "text": d.text} for d in case.documents]}


def test_health_and_workflow(client):
    c, _ = client
    assert c.get("/health").json()["workflow"] == "invoice_three_way_match"
    assert [s["id"] for s in c.get("/workflow").json()["steps"]][0] == "classify"


def test_create_get_list_review_flow(client):
    c, w = client
    exc = next(x for x in w.cases if x.expected_status == "exception")
    r = c.post("/runs", json=payload(exc))
    assert r.status_code == 201
    run = r.json()
    assert run["status"] == "awaiting_review" and len(run["events"]) >= 4
    assert c.get(f"/runs/{run['run_id']}").json()["run_id"] == run["run_id"]
    assert run["run_id"] in [x["run_id"] for x in c.get("/runs", params={"status": "awaiting_review"}).json()]

    assert c.post(f"/runs/{run['run_id']}/review", json={"action": "correct", "reviewer": "a"}).status_code == 422
    ok = c.post(f"/runs/{run['run_id']}/review", json={"action": "approve", "reviewer": "alice"})
    assert ok.status_code == 200 and ok.json()["outcome"] == "human_approved"
    again = c.post(f"/runs/{run['run_id']}/review", json={"action": "approve", "reviewer": "bob"})
    assert again.status_code == 409


def test_errors(client):
    c, w = client
    assert c.get("/runs/nope").status_code == 404
    assert c.post("/runs/nope/review", json={"action": "approve", "reviewer": "a"}).status_code == 404
    assert c.post("/runs", json={"documents": []}).status_code == 422
    dup = {"documents": [{"doc_id": "a", "text": "x"}, {"doc_id": "a", "text": "y"}]}
    assert c.post("/runs", json=dup).status_code == 422
    assert c.get("/runs", params={"status": "bogus"}).status_code == 422
    assert c.post("/runs/nope/review", json={"action": "approve"}).status_code == 422  # reviewer missing


def _invoice_doc(run):
    return next(d for d, c in run["data"]["classifications"].items() if c["doc_type"] == "invoice")


def test_queue_stats_and_correction_becomes_labelled_example(client):
    c, w = client
    exc = [x for x in w.cases if x.expected_status == "exception"][:3]
    runs = [c.post("/runs", json=payload(x)).json() for x in exc]
    q = c.get("/queue").json()
    ids = [i["run_id"] for i in q]
    assert all(r["run_id"] in ids for r in runs)
    confs = [i["overall_confidence"] for i in q]
    assert confs == sorted(confs) and len(q[0]["lowest_fields"]) == 3
    stats0 = c.get("/stats").json()
    assert stats0["awaiting_review"] >= 3

    run = runs[0]
    inv = _invoice_doc(run)
    bad = c.post(f"/runs/{run['run_id']}/review",
                 json={"action": "correct", "reviewer": "alice", "corrections": {inv: {"total": "not a number"}}})
    assert bad.status_code == 422 and c.get(f"/runs/{run['run_id']}").json()["status"] == "awaiting_review"

    ok = c.post(f"/runs/{run['run_id']}/review",
                json={"action": "correct", "reviewer": "alice", "corrections": {inv: {"total": "1,234.50"}}})
    assert ok.status_code == 200 and ok.json()["outcome"] == "human_corrected"
    assert run["run_id"] not in [i["run_id"] for i in c.get("/queue").json()]
    ex = [e for e in c.get("/examples").json() if e["run_id"] == run["run_id"]]
    assert len(ex) == 1 and ex[0]["truth"]["total"] == 1234.5 and ex[0]["corrected_fields"] == ["total"]
    stats1 = c.get("/stats").json()
    assert stats1["examples"] == stats0.get("examples", 0) + 1 and stats1["human_corrected"] >= 1
