"""HTTP API: endpoints, validation, auth, request ids, metrics, dashboard."""

from __future__ import annotations

import json


def test_health_reports_policies(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and "greedy" in body["policies"] and body["auth_required"] is False


def test_metrics_are_prometheus_text(client) -> None:
    client.get("/health")
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "dispatch_http_requests_total" in r.text and 'route="/health"' in r.text


def test_scenarios_and_policies_lists(client) -> None:
    scenarios = client.get("/api/scenarios").json()
    assert {s["name"] for s in scenarios} >= {"baseline", "surge"}
    policies = client.get("/api/policies").json()
    assert {p["name"] for p in policies} == {"nearest", "greedy", "local_search", "ortools", "ppo"}
    assert all("description" in p for p in policies)


def test_run_episode_and_fetch_replay(client) -> None:
    r = client.post("/api/episodes", json={"scenario": "tiny", "policy": "greedy", "seed": 1000})
    assert r.status_code == 200
    body = r.json()
    assert body["metrics"]["n_delivered"] == body["metrics"]["n_orders"] > 0
    assert len(body["digest"]) == 64
    replay = client.get(f"/api/episodes/{body['episode_id']}/replay")
    assert replay.status_code == 200
    assert len(replay.json()["vehicles"]) == 3
    summary = client.get(f"/api/episodes/{body['episode_id']}")
    assert summary.status_code == 200 and summary.json()["seed"] == 1000


def test_same_request_is_reproducible(client) -> None:
    a = client.post("/api/episodes", json={"scenario": "tiny", "policy": "local_search", "seed": 7}).json()
    b = client.post("/api/episodes", json={"scenario": "tiny", "policy": "local_search", "seed": 7}).json()
    assert a["digest"] == b["digest"] and a["episode_id"] != b["episode_id"]


def test_unknown_names_are_404(client) -> None:
    assert client.post("/api/episodes", json={"scenario": "nowhere", "policy": "greedy"}).status_code == 404
    assert client.post("/api/episodes", json={"scenario": "tiny", "policy": "oracle"}).status_code == 404
    assert client.get("/api/episodes/doesnotexist").status_code == 404
    assert client.get("/api/episodes/doesnotexist/replay").status_code == 404


def test_validation_errors_are_422(client) -> None:
    assert client.post("/api/episodes", json={"scenario": "tiny", "policy": "greedy", "seed": -1}).status_code == 422
    assert client.post("/api/episodes", json={"scenario": "tiny", "policy": "greedy", "seed": 2**40}).status_code == 422
    assert client.post("/api/episodes", json={"scenario": "../etc", "policy": "greedy"}).status_code == 422
    assert client.post("/api/episodes", json={"scenario": "tiny", "policy": "greedy", "bogus": 1}).status_code == 422
    assert (
        client.post(
            "/api/compare", json={"scenario": "tiny", "policy_a": "greedy", "policy_b": "nearest", "seeds": 500}
        ).status_code
        == 422
    )


def test_malformed_json_is_rejected(client) -> None:
    r = client.post("/api/episodes", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_overrides_change_the_world(client) -> None:
    r = client.post(
        "/api/episodes",
        json={
            "scenario": "tiny",
            "policy": "greedy",
            "seed": 1000,
            "overrides": {"n_vehicles": 2, "expected_orders": 10},
        },
    )
    assert r.status_code == 200
    replay = client.get(f"/api/episodes/{r.json()['episode_id']}/replay").json()
    assert len(replay["vehicles"]) == 2


def test_override_bounds_are_enforced(client) -> None:
    r = client.post("/api/episodes", json={"scenario": "tiny", "policy": "greedy", "overrides": {"n_vehicles": 999}})
    assert r.status_code == 422


def test_compare_returns_paired_statistics(client) -> None:
    r = client.post(
        "/api/compare", json={"scenario": "tiny", "policy_a": "local_search", "policy_b": "greedy", "seeds": 3}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["seeds"] == [1000, 1001, 1002]
    cost = body["paired"]["cost"]
    assert cost["n"] == 3 and cost["ci_low"] <= cost["mean_diff"] <= cost["ci_high"]
    assert len(body["per_seed"]["greedy"]) == 3


def test_whatif_runs_several_scenarios(client) -> None:
    r = client.post("/api/whatif", json={"policy": "greedy", "scenarios": ["tiny", "tiny"], "seeds": 2})
    assert r.status_code == 200
    assert set(r.json()["scenarios"]) == {"tiny"}
    assert r.json()["scenarios"]["tiny"]["on_time_rate"] <= 1.0


def test_request_id_is_echoed_or_generated(client) -> None:
    r = client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert r.headers["x-request-id"] == "trace-123"
    r2 = client.get("/health")
    assert len(r2.headers["x-request-id"]) == 32


def test_episode_counter_increments(client) -> None:
    before = client.get("/metrics").text
    client.post("/api/episodes", json={"scenario": "tiny", "policy": "nearest", "seed": 3})
    after = client.get("/metrics").text
    line = [
        ln for ln in after.splitlines() if ln.startswith('dispatch_episodes_total{policy="nearest",scenario="tiny"}')
    ]
    assert line and ("nearest" not in before or line[0] not in before)


def test_dashboard_is_served(client) -> None:
    index = client.get("/")
    assert index.status_code == 200 and "<canvas" in index.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_openapi_lists_the_routes(client) -> None:
    spec = client.get("/openapi.json").json()
    assert {"/api/episodes", "/api/compare", "/api/whatif", "/health"} <= set(spec["paths"])


def test_api_key_protects_api_routes_only(auth_client) -> None:
    assert auth_client.get("/health").status_code == 200
    assert auth_client.get("/metrics").status_code == 200
    denied = auth_client.get("/api/scenarios")
    assert denied.status_code == 401 and denied.json()["detail"]
    assert auth_client.get("/api/scenarios", headers={"X-API-Key": "wrong"}).status_code == 401
    assert auth_client.get("/api/scenarios", headers={"X-API-Key": "secret-key"}).status_code == 200


def test_structured_log_line_is_json(capfd, client) -> None:
    client.get("/health", headers={"X-Request-ID": "log-check"})
    captured = capfd.readouterr()
    lines = [ln for ln in (captured.err + captured.out).splitlines() if '"log-check"' in ln]
    assert lines
    record = json.loads(lines[-1])
    assert record["request_id"] == "log-check" and record["status"] == 200 and "duration_ms" in record
