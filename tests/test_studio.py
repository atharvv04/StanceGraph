"""Small Studio service test fixtures exercise the public wire contract."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import pytest
from fastapi.testclient import TestClient

from stancegraph.laboratory import LabParameters, run_lab
from stancegraph.studio import create_app


@pytest.fixture
def client(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def wrap(payload):
        return dict(schema_version="1.2", dataset_id="study", view="retrospective",
                    state="ready", kind="published_human_annotations", payload=payload)

    write("registry.json", {"version": 1, "datasets": [
        {"id": "study", "graphs": ["actor_claim"], "resources": ["coverage", "evidence"],
         "windows": {"discursive": [{"id": "2020", "start": "2020-01-01", "stop": "2021-01-01"}]}},
    ], "experiments": [{"id": "historical"}]})
    write("research.json", {})
    write("datasets/study/coverage.json", wrap({"observations": 2}))
    write("datasets/study/evidence.json", wrap([
        {"id": "1", "actor": "Research Speaker", "actor_id": "a", "claim_id": "care", "day": "2020-03-01", "native_label": "1"},
        {"id": "2", "actor": "Second Speaker", "actor_id": "b", "claim_id": "care", "day": "2021-01-01", "native_label": "0"},
    ]))
    write("datasets/study/graph/actor_claim/2020.json", wrap({
        "projection": "actor_claim", "nodes": [
            {"id": "actor:a", "label": "Research Speaker", "kind": "person"},
            {"id": "actor:b", "label": "Second Speaker", "kind": "person"},
            {"id": "claim:care", "label": "Health Care", "kind": "claim"},
        ], "edges": [
            {"id": "support", "source": "actor:a", "target": "claim:care", "native_label": "1", "count": 2},
            {"id": "opposition", "source": "actor:b", "target": "claim:care", "native_label": "0", "count": 1},
        ],
    }))
    write("experiments/historical.json", {**wrap({"historical_format": "1", "datasets": {}}),
                                        "schema_version": "1.1", "kind": "human_label_benchmark"})
    return TestClient(create_app(tmp_path))


def test_registry_and_historical_shape(client):
    assert client.get("/api/health").json()["datasets"] == 1
    result = client.get("/api/v1/experiments/historical")
    assert result.status_code == 200
    data = result.json()
    assert data["schema_version"] == "1.1"
    assert "scores" not in data["payload"]
    assert "reproducibility" not in data["payload"]
    assert client.get("/api/v1/experiments/not-listed").status_code == 404
    assert client.get("/api/v1/datasets/not-listed/resources/coverage").status_code == 404
    assert client.get("/api/v1/datasets/study/resources/sensitivity").json()["state"] == "unavailable"


def test_graph_neighborhood_filters_and_lookup(client):
    route = "/api/v1/datasets/study/graph"
    params = {"mode": "actor_claim", "window": "2020", "focus": "actor:a"}
    response = client.get(route, params=params).json()["payload"]
    assert {row["id"] for row in response["nodes"]} == {"actor:a", "claim:care"}
    assert [row["id"] for row in response["edges"]] == ["support"]
    deeper = client.get(route, params={**params, "depth": 2}).json()["payload"]
    assert deeper["eligible_nodes"] == 3
    assert client.get(route, params={**params, "window": "other"}).status_code == 404
    assert client.get(route, params={**params, "limit": 201}).status_code == 422
    lookup = client.get("/api/v1/datasets/study/lookup", params={**params, "q": "research", "kind": "person"})
    assert lookup.json()["payload"]["rows"][0]["id"] == "actor:a"


def test_lookup_and_evidence_pagination_respect_original_windows(client):
    route = "/api/v1/datasets/study/evidence"
    response = client.get(route, params={"window": "2020", "label": "1", "q": "Speaker"})
    assert response.json()["payload"]["total"] == 1
    assert response.json()["payload"]["rows"][0]["id"] == "1"
    page = client.get(route, params={"offset": 1, "limit": 1}).json()["payload"]
    assert page["total"] == 2
    assert [r["id"] for r in page["rows"]] == ["2"]


def test_laboratory_is_the_research_function_and_input_is_bounded(client):
    path = "/api/v1/laboratory"
    settings = {"seed": 11, "contribution_multiplier": 3, "missing_fraction": .2,
                "copies_per_selected_statement": 2, "known_change_actors": 3}
    expected = run_lab(LabParameters(**settings))
    result = client.post(path, json=settings)
    assert result.status_code == 200
    assert result.headers["cache-control"] == "no-store"
    blob = result.json()
    assert blob["kind"] == "synthetic_demonstration"
    payload = blob["payload"]
    assert payload["counts"] == expected["counts"]
    assert payload["methods"]["equal_actor"]["metrics"] == expected["methods"]["equal_actor"]["metrics"]
    assert {"duplicate", "injected_change", "extra_contribution"} <= {row["stage"] for row in payload["trace"]}
    assert client.post(path, json={"contribution_multiplier": 7}).status_code == 422
    assert client.post(path, json={"seed": "11"}).status_code == 422
    assert client.post(path, content=b" " * 2049, headers={"Content-Type": "application/json"}).status_code == 413
    assert client.post(path, content=b"{}").status_code == 415


def test_missing_bundle_is_unavailable(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/health").status_code == 503
        assert client.get("/api/v1/registry").status_code == 503


def test_matrix_preserves_signed_counts_and_scope(client):
    path = "/api/v1/datasets/study/matrix"
    result = client.get(path, params={"window": "2020", "claim": "care"}).json()["payload"]
    assert result["actor_total"] == 2 and result["claim_total"] == 1
    assert [(e["native_label"], e["count"]) for e in result["edges"]] == [("1", 2), ("0", 1)]
    row = client.get(path, params={"window": "2020", "offset": 1}).json()["payload"]
    assert [e["native_label"] for e in row["edges"]] == ["0"]
    assert client.get(path, params={"window": "unknown"}).status_code == 404


def test_invalid_request_omits_submitted_values_and_missing_static_is_graceful(client, tmp_path):
    response = client.post("/api/v1/laboratory", json={"seed": "invalid-test-value"})
    assert response.status_code == 422 and "invalid-test-value" not in response.text
    assert client.get('/api/v1/datasets/study/evidence', params={"limit": 500}).status_code == 422
    assert client.get('/api/v1/datasets/study/evidence', params={"offset": 11111}).status_code == 422
    with TestClient(create_app(tmp_path, tmp_path / 'missing-dist')) as broken:
        assert broken.get('/api/health').status_code == 503
        assert broken.get('/studio/graph').status_code == 503
        assert broken.get('/studio/unregistered').status_code == 404


def test_unreadable_bundle_returns_generic_failure(tmp_path):
    (tmp_path / 'registry.json').write_text('invalid-json', encoding='utf-8')
    with TestClient(create_app(tmp_path)) as failed:
        response = failed.get('/api/v1/registry')
        assert response.status_code == 503
        assert str(tmp_path) not in response.text and 'invalid-json' not in response.text


def test_laboratory_rejects_over_capacity_then_recovers(client, monkeypatch):
    connected = Barrier(3, timeout=5)
    release = Event()

    def delayed(settings, **kwargs):
        connected.wait()
        assert release.wait(5)
        return run_lab(settings, **kwargs)

    monkeypatch.setattr("stancegraph.studio.run_lab", delayed)
    route = "/api/v1/laboratory"
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(client.post, route, json={"seed": seed}) for seed in (173, 195)]
        try:
            connected.wait()
            retry = client.post(route, json={"seed": 112})
            assert retry.status_code == 429 and retry.headers["retry-after"] == "1"
        finally:
            release.set()
        assert all(f.result().status_code == 200 for f in futures)
    assert client.post(route, json={"seed": 173}).status_code == 200

