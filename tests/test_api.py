"""HTTP contract.

Only the rejection paths and the read-only routes are exercised: a valid request
would run the full agent pipeline, which needs an API key and several model
calls. Validation happens before the orchestrator is touched, so these stay fast
and offline.
"""

import importlib
import sys

import pytest

from src.api import app as api
from src.database import sql_manager
from src.retrieval.health import RetrieverUnavailable

SESSION_A = "session-aaaaaaaaaaaa"
SESSION_B = "session-bbbbbbbbbbbb"


@pytest.fixture
def client():
    api.app.config.update(TESTING=True)
    return api.app.test_client()


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Give each history test its own SQLite file, never the real one."""
    monkeypatch.setattr(sql_manager, "DB_PATH", str(tmp_path / "audit.db"))
    sql_manager.init_db()
    return sql_manager


@pytest.fixture(autouse=True)
def clear_limiter_state():
    """The counters are module state, so they must not leak between tests."""
    api._rate_windows.clear()
    api._daily_counts.clear()
    yield
    api._rate_windows.clear()
    api._daily_counts.clear()


@pytest.fixture(autouse=True)
def fake_api_key(monkeypatch):
    """The pipeline is stubbed below, so any key will do. The missing-key test
    deletes it again to exercise the not-configured path."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")


def test_health_is_ok(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_root_lists_the_endpoints(client):
    body = client.get("/").get_json()
    assert body["service"] == "reguard-ai"
    assert "audit" in body["endpoints"]


def test_audit_rejects_a_missing_clause(client):
    response = client.post("/api/audit", json={})
    assert response.status_code == 400
    assert "required" in response.get_json()["error"]


def test_audit_rejects_a_short_clause(client):
    response = client.post("/api/audit", json={"clause_text": "too short"})
    assert response.status_code == 400
    assert "at least" in response.get_json()["error"]


def test_audit_rejects_an_overlong_clause(client):
    response = client.post("/api/audit", json={"clause_text": "x" * 10001})
    assert response.status_code == 400
    assert "at most" in response.get_json()["error"]


@pytest.mark.parametrize("value", [123, ["a", "list"], {"nested": "object"}, True])
def test_audit_rejects_a_non_string_clause_as_json(client, value):
    """A wrong type used to reach .strip() and return an HTML 500."""
    response = client.post("/api/audit", json={"clause_text": value})

    assert response.status_code == 400
    assert response.is_json
    assert "string" in response.get_json()["error"]


def test_audit_rejects_a_non_object_body(client):
    response = client.post("/api/audit", json=["not", "an", "object"])

    assert response.status_code == 400
    assert response.get_json()["error"] == "Request body must be a JSON object."


def test_audit_rejects_a_body_that_is_not_json(client):
    response = client.post("/api/audit", data="clause_text=hello", content_type="text/plain")

    assert response.status_code == 400
    assert response.is_json


def test_wrong_method_is_method_not_allowed(client):
    assert client.get("/api/audit").status_code == 405


def test_errors_are_json_not_html(client):
    """The frontend parses JSON, so an HTML error page breaks it confusingly."""
    response = client.post("/api/audit", json={"clause_text": 1})
    assert response.content_type.startswith("application/json")


def test_every_response_carries_a_request_id(client):
    """A reported failure has to be findable in the log."""
    response = client.post("/api/audit", json={})

    request_id = response.headers["X-Request-Id"]
    assert request_id
    assert response.get_json()["request_id"] == request_id


def test_a_caller_supplied_request_id_is_reused(client):
    response = client.get("/api/health", headers={"X-Request-Id": "trace-123"})
    assert response.headers["X-Request-Id"] == "trace-123"


def test_errors_carry_a_machine_readable_code(client):
    """The frontend prints `error`; the code is what a caller can branch on."""
    body = client.post("/api/audit", json={}).get_json()

    assert body["code"] == "invalid_request"
    assert isinstance(body["error"], str)


@pytest.mark.parametrize("path", ["/api/nope", "/api/audit/details"])
def test_unknown_routes_answer_with_json_not_the_default_html(client, path):
    """Flask's default 404 page is HTML, which the frontend cannot parse."""
    response = client.get(path)

    assert response.status_code == 404
    assert response.is_json
    assert response.get_json()["code"] == "not_found"


def test_wrong_method_answers_with_json_and_says_which_method_is_allowed(client):
    response = client.get("/api/audit")

    assert response.status_code == 405
    assert response.is_json
    assert response.get_json()["code"] == "method_not_allowed"


def test_an_oversized_body_is_rejected_rather_than_buffered(client):
    """A clause is a paragraph; anything at the body cap is not one."""
    payload = {"clause_text": "x" * (api.MAX_BODY_BYTES + 1)}
    response = client.post("/api/audit", json=payload)

    assert response.status_code == 413
    assert response.get_json()["code"] == "body_too_large"


def test_rate_limit_blocks_a_caller_that_exceeds_its_window():
    """One audit is several model calls, so a loop must not be free."""
    allowed = [
        api.rate_limit("10.0.0.1", now=1000.0)[0]
        for _ in range(api.RATE_LIMIT_PER_MINUTE + 1)
    ]

    assert allowed[: api.RATE_LIMIT_PER_MINUTE] == [True] * api.RATE_LIMIT_PER_MINUTE
    assert allowed[-1] is False


def test_rate_limit_forgets_a_caller_once_the_window_passes():
    for _ in range(api.RATE_LIMIT_PER_MINUTE + 1):
        api.rate_limit("10.0.0.2", now=1000.0)

    allowed, _remaining, _retry = api.rate_limit(
        "10.0.0.2", now=1000.0 + api.RATE_LIMIT_WINDOW_SECONDS
    )
    assert allowed is True


def test_rate_limit_counts_each_caller_separately():
    """One noisy client must not lock everyone else out."""
    for _ in range(api.RATE_LIMIT_PER_MINUTE + 1):
        api.rate_limit("10.0.0.3", now=1000.0)

    assert api.rate_limit("10.0.0.4", now=1000.0)[0] is True


def test_the_rate_limit_reports_when_to_retry():
    for _ in range(api.RATE_LIMIT_PER_MINUTE + 1):
        api.rate_limit("10.0.0.5", now=1000.0)

    _allowed, _remaining, retry_after = api.rate_limit("10.0.0.5", now=1000.0)
    assert 0 < retry_after <= api.RATE_LIMIT_WINDOW_SECONDS


def test_a_spoofed_forwarded_for_cannot_reset_the_limit(client, monkeypatch):
    """The client sets X-Forwarded-For, so only the proxy's own entry is trusted.

    Under the old code each made-up address looked like a new caller, so a loop
    with a fresh header on every request was never limited.
    """
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 2)

    responses = [
        client.post(
            "/api/audit",
            json={"clause_text": "too short"},
            headers={"X-Forwarded-For": f"9.9.9.{i}, 10.0.0.1"},
        )
        for i in range(3)
    ]

    assert responses[-1].status_code == 429
    assert responses[-1].get_json()["code"] == "rate_limited"


def test_the_daily_cap_blocks_once_it_is_reached(client, monkeypatch):
    monkeypatch.setattr(api, "DAILY_AUDIT_LIMIT", 1)

    class StubOrchestrator:
        def run(self, policy_name, full_text, clause_text):
            return {"status": "remediated"}

    monkeypatch.setattr(api, "get_orchestrator", lambda: StubOrchestrator())

    first = client.post("/api/audit", json={"clause_text": "The loan is disbursed immediately."})
    second = client.post("/api/audit", json={"clause_text": "The loan is disbursed immediately."})

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.get_json()["code"] == "daily_limit_reached"


def test_invalid_requests_do_not_use_up_the_daily_allowance(client, monkeypatch):
    """A rejected request must not cost the caller one of the day's audits."""
    monkeypatch.setattr(api, "DAILY_AUDIT_LIMIT", 1)

    class StubOrchestrator:
        def run(self, policy_name, full_text, clause_text):
            return {"status": "remediated"}

    monkeypatch.setattr(api, "get_orchestrator", lambda: StubOrchestrator())

    assert client.post("/api/audit", json={"clause_text": "too short"}).status_code == 400
    assert client.post("/api/audit", json={"clause_text": "The loan is disbursed immediately."}).status_code == 200


def test_a_missing_api_key_is_refused_before_any_pipeline_work(client, monkeypatch):
    """With no key every model call fails, so the request is answered up front."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def must_not_run():
        raise AssertionError("the pipeline must not start without an API key")

    monkeypatch.setattr(api, "get_orchestrator", must_not_run)

    response = client.post("/api/audit", json={"clause_text": "The loan is disbursed immediately."})

    assert response.status_code == 503
    assert response.get_json()["code"] == "not_configured"
    assert response.get_json()["error"] == "The server has no Gemini API key configured."


def test_request_validation_still_runs_before_the_api_key_check(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert client.post("/api/audit", json={}).status_code == 400


def test_the_per_minute_limit_is_configurable(monkeypatch):
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 2)

    allowed = [api.rate_limit("10.0.0.9", now=1000.0)[0] for _ in range(3)]

    assert allowed == [True, True, False]


def test_the_default_rate_limit_is_six_a_minute():
    assert api.RATE_LIMIT_PER_MINUTE == 6
    assert api.RATE_LIMIT_WINDOW_SECONDS == 60


def test_the_daily_cap_starts_again_on_a_new_day(monkeypatch):
    monkeypatch.setattr(api, "DAILY_AUDIT_LIMIT", 1)

    assert api.daily_cap(now=1000.0)[0] is True
    assert api.daily_cap(now=1000.0)[0] is False
    assert api.daily_cap(now=1000.0 + 24 * 3600)[0] is True


def test_readiness_is_503_when_the_index_does_not_match(client, monkeypatch):
    from src.retrieval import health

    stale = dict(health.corpus_status())
    stale["index_matches_corpus"] = False
    monkeypatch.setattr(health, "corpus_status", lambda *args, **kwargs: stale)

    response = client.get("/api/ready")

    assert response.status_code == 503
    assert response.get_json()["status"] == "degraded"


def test_readiness_reports_the_parts_retrieval_depends_on(client):
    """The deployment failure this guards against had no corpus at all."""
    response = client.get("/api/ready")
    body = response.get_json()

    assert body["retrieval"]["corpus_file"] is True
    assert body["retrieval"]["onnx_model"] is True
    assert body["retrieval"]["regulatory_chunks"] > 0
    assert body["retrieval"]["retrieval_ready"] is True
    assert response.status_code == 200


def test_readiness_does_not_import_the_retrieval_stack(client):
    """A readiness probe has to stay cheap.

    Importing the retriever pulls in ChromaDB, onnxruntime and LangChain - tens of
    seconds and hundreds of megabytes on a cold container. A probe that slow gets
    the instance marked unhealthy and restarted when the host uses it as a health
    check, which presents as a permanent 502. Everything this route needs is on the
    filesystem, so none of those imports should happen.
    """
    heavy = ("chromadb", "onnxruntime", "langchain_chroma", "langchain_community")
    for name in heavy:
        sys.modules.pop(name, None)

    assert client.get("/api/ready").status_code == 200

    assert [name for name in heavy if name in sys.modules] == []


def test_health_does_not_import_the_retrieval_stack(client):
    """The liveness probe is even cheaper, and must stay that way."""
    heavy = ("chromadb", "onnxruntime", "langchain_chroma", "langchain_community")
    for name in heavy:
        sys.modules.pop(name, None)

    assert client.get("/api/health").status_code == 200

    assert [name for name in heavy if name in sys.modules] == []


def test_metrics_serves_the_measured_results(client):
    """The dashboard reads the same artefact the report quotes."""
    body = client.get("/api/metrics").get_json()

    assert "hybrid" in body["retrieval"]["strategies"]
    assert body["retrieval"]["strategies"]["hybrid"]["macro"]["recall@4"] is not None
    assert body["retrieval"]["verdict"]["best_ndcg@8"]
    assert body["ml"]["shipped_model"]["name"]
    assert body["benchmark"]["total_clauses"] == 24


def test_metrics_drops_the_per_clause_arrays(client):
    """96 rows of per-clause scores are noise on a dashboard."""
    body = client.get("/api/metrics").get_json()

    for entry in body["retrieval"]["strategies"].values():
        assert "per_clause" not in entry


def test_a_missing_index_answers_503_not_500(client, monkeypatch):
    """A retrieval problem is a temporary outage, not a pipeline crash."""
    class BrokenOrchestrator:
        def run(self, policy_name, full_text, clause_text):
            raise RetrieverUnavailable("no index")

    monkeypatch.setattr(api, "get_orchestrator", lambda: BrokenOrchestrator())

    response = client.post("/api/audit", json={"clause_text": "The loan is disbursed immediately."})
    body = response.get_json()

    assert response.status_code == 503
    assert body["code"] == "retrieval_unavailable"


def test_a_successful_audit_returns_the_result_with_a_request_id(client, monkeypatch):
    class StubOrchestrator:
        def run(self, policy_name, full_text, clause_text):
            return {"status": "remediated", "policy_id": 7}

    monkeypatch.setattr(api, "get_orchestrator", lambda: StubOrchestrator())

    response = client.post("/api/audit", json={"clause_text": "The loan is disbursed immediately."})
    body = response.get_json()

    assert response.status_code == 200
    assert body["status"] == "remediated"
    assert body["policy_id"] == 7
    assert body["request_id"] == response.headers["X-Request-Id"]


def test_audit_runs_round_trip_in_the_database(temp_db):
    run_id = temp_db.insert_audit_run(SESSION_A, "x" * 200, "remediated", '{"status": "remediated"}')

    listed = temp_db.list_audit_runs(SESSION_A)
    assert listed[0]["id"] == run_id
    assert listed[0]["status"] == "remediated"
    assert len(listed[0]["preview"]) == 120

    run = temp_db.get_audit_run(SESSION_A, run_id)
    assert run["clause_text"] == "x" * 200
    assert run["result"] == {"status": "remediated"}

    assert temp_db.delete_audit_run(SESSION_A, run_id) is True
    assert temp_db.get_audit_run(SESSION_A, run_id) is None


def test_audit_history_is_newest_first(temp_db):
    first = temp_db.insert_audit_run(SESSION_A, "one", "remediated", "{}")
    second = temp_db.insert_audit_run(SESSION_A, "two", "flagged_unverified", "{}")

    ids = [run["id"] for run in temp_db.list_audit_runs(SESSION_A)]
    assert ids == [second, first]


def test_another_session_cannot_see_a_run(temp_db):
    run_id = temp_db.insert_audit_run(SESSION_A, "clause", "remediated", "{}")

    assert temp_db.get_audit_run(SESSION_B, run_id) is None
    assert temp_db.delete_audit_run(SESSION_B, run_id) is False
    assert temp_db.list_audit_runs(SESSION_B) == []


def test_listing_audits_needs_a_valid_session(client):
    response = client.get("/api/audits")

    assert response.status_code == 400
    assert response.get_json()["code"] == "invalid_session"


def test_a_malformed_session_id_is_rejected(client):
    response = client.get("/api/audits", headers={"X-Session-Id": "too-short"})

    assert response.status_code == 400
    assert response.get_json()["code"] == "invalid_session"


def test_a_successful_audit_is_saved_to_the_history(client, monkeypatch, temp_db):
    class StubOrchestrator:
        def run(self, policy_name, full_text, clause_text):
            return {"status": "remediated"}

    monkeypatch.setattr(api, "get_orchestrator", lambda: StubOrchestrator())

    response = client.post(
        "/api/audit",
        json={"clause_text": "The loan is disbursed immediately."},
        headers={"X-Session-Id": SESSION_A},
    )

    assert response.status_code == 200
    runs = temp_db.list_audit_runs(SESSION_A)
    assert len(runs) == 1
    assert runs[0]["status"] == "remediated"


def test_a_failed_save_does_not_break_the_audit(client, monkeypatch):
    class StubOrchestrator:
        def run(self, policy_name, full_text, clause_text):
            return {"status": "remediated"}

    monkeypatch.setattr(api, "get_orchestrator", lambda: StubOrchestrator())

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(api, "insert_audit_run", boom)

    response = client.post(
        "/api/audit",
        json={"clause_text": "The loan is disbursed immediately."},
        headers={"X-Session-Id": SESSION_A},
    )

    assert response.status_code == 200
    assert response.get_json()["status"] == "remediated"


def test_a_run_can_be_fetched_and_deleted_over_http(client, temp_db):
    run_id = temp_db.insert_audit_run(SESSION_A, "clause text here", "remediated", '{"status": "remediated"}')

    got = client.get(f"/api/audits/{run_id}", headers={"X-Session-Id": SESSION_A})
    assert got.status_code == 200
    assert got.get_json()["result"] == {"status": "remediated"}

    deleted = client.delete(f"/api/audits/{run_id}", headers={"X-Session-Id": SESSION_A})
    assert deleted.status_code == 200
    assert deleted.get_json()["deleted"] is True

    assert client.get(f"/api/audits/{run_id}", headers={"X-Session-Id": SESSION_A}).status_code == 404


def test_another_session_gets_a_404_over_http(client, temp_db):
    run_id = temp_db.insert_audit_run(SESSION_A, "clause text here", "remediated", "{}")

    response = client.get(f"/api/audits/{run_id}", headers={"X-Session-Id": SESSION_B})

    assert response.status_code == 404


def test_history_works_on_a_brand_new_database(tmp_path, monkeypatch):
    """A fresh deployment has no audit_runs table until the app starts.

    init_db() used to run only when the orchestrator was first created, so the
    history routes answered with a 500 until one audit had been run. Reloading
    the app module simulates that cold start against an empty file.
    """
    monkeypatch.setattr(sql_manager, "DB_PATH", str(tmp_path / "brand_new.db"))
    importlib.reload(api)
    client = api.app.test_client()

    headers = {"X-Session-Id": SESSION_A}
    listed = client.get("/api/audits", headers=headers)

    assert listed.status_code == 200
    assert listed.get_json() == {"runs": []}
    assert client.get("/api/audits/1", headers=headers).status_code == 404
    assert client.delete("/api/audits/1", headers=headers).status_code == 404



