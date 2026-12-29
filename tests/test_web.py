"""Web UI and API tests, exercised through the WSGI app directly."""

from __future__ import annotations

import io
import json

import pytest

from claims_triage.web import case_from_payload, create_app


def call(app, method, path, payload=None, address="203.0.113.7"):
    body = json.dumps(payload).encode() if payload is not None else b""
    captured = {}

    def start_response(status, headers):
        captured["status"] = status
        captured["headers"] = dict(headers)

    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "CONTENT_LENGTH": str(len(body)),
        "REMOTE_ADDR": address,
        "wsgi.input": io.BytesIO(body),
    }
    raw = b"".join(app(environ, start_response))
    return captured, raw


def call_json(app, method, path, payload=None, address="203.0.113.7"):
    captured, raw = call(app, method, path, payload, address)
    return captured, json.loads(raw)


@pytest.fixture()
def app(monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "LLM_KEYLESS"):
        monkeypatch.delenv(name, raising=False)
    return create_app()


def test_health_and_page(app):
    captured, data = call_json(app, "GET", "/api/health")
    assert captured["status"].startswith("200")
    assert data == {"status": "ok", "service": "claims-triage"}
    captured, raw = call(app, "GET", "/")
    page = raw.decode()
    assert "Multi-agent claims triage" in page
    assert "visitor" in page.lower()
    assert captured["headers"]["X-Content-Type-Options"] == "nosniff"


def test_samples_listed(app):
    _, data = call_json(app, "GET", "/api/samples")
    ids = [sample["id"] for sample in data["samples"]]
    assert ids == ["CASE-CLEAN", "CASE-MISSING-DOCS", "CASE-INJECTION", "CASE-DUPLICATE"]


def test_clean_sample_runs_without_key(app):
    _, data = call_json(app, "POST", "/api/triage", {"sample_id": "CASE-CLEAN"})
    assert data["decision"] == "recommend_approve"
    assert data["final_status"] == "recommend_approve"
    assert data["paused_for_human"] is False
    assert data["llm_report"]["used"] is False
    assert {finding["worker"] for finding in data["findings"]} == {
        "coverage",
        "history",
        "document",
        "amount",
    }
    assert data["audit_chain_head"]


def test_injection_sample_pauses_then_human_rejects(app):
    _, data = call_json(app, "POST", "/api/triage", {"sample_id": "CASE-INJECTION"})
    assert data["decision"] == "escalate_to_human"
    assert data["paused_for_human"] is True
    assert "prompt_injection_detected" in data["hard_rules_triggered"]
    session_id = data["session_id"]

    _, final = call_json(
        app,
        "POST",
        "/api/human",
        {"session_id": session_id, "action": "reject", "reviewer": "Sam"},
    )
    assert final["final_status"] == "rejected_by_human"
    assert any("human reviewer Sam chose reject" in line for line in final["audit_log"])

    # The session is single use.
    captured, _ = call_json(
        app,
        "POST",
        "/api/human",
        {"session_id": session_id, "action": "approve", "reviewer": "Sam"},
    )
    assert captured["status"].startswith("410")


def test_failure_scenarios(app):
    _, flaky = call_json(
        app,
        "POST",
        "/api/triage",
        {"sample_id": "CASE-CLEAN", "failure_scenario": "flaky_history"},
    )
    assert flaky["decision"] == "recommend_approve"
    assert flaky["degraded_workers"] == []

    _, degraded = call_json(
        app,
        "POST",
        "/api/triage",
        {"sample_id": "CASE-CLEAN", "failure_scenario": "failing_history"},
    )
    assert degraded["degraded_workers"] == ["history"]

    _, escalated = call_json(
        app,
        "POST",
        "/api/triage",
        {"sample_id": "CASE-CLEAN", "failure_scenario": "failing_coverage"},
    )
    assert escalated["decision"] == "escalate_to_human"
    assert escalated["paused_for_human"] is True


def test_custom_case_and_validation(app):
    payload = {
        "claim_type": "motor",
        "amount": 1450,
        "incident_date": "2026-06-10",
        "filed_date": "2026-06-12",
        "description": "Rear-end collision.",
        "documents": [
            {"kind": "police_report", "text": "Officers attended."},
            {"kind": "repair_estimate", "text": "Bumper and paint."},
        ],
    }
    _, data = call_json(app, "POST", "/api/triage", payload)
    assert data["case_id"] == "CASE-CUSTOM"
    assert data["decision"] == "recommend_approve"

    captured, error = call_json(app, "POST", "/api/triage", {"sample_id": "NOPE"})
    assert captured["status"].startswith("400")
    assert "unknown sample" in error["error"]

    captured, _ = call_json(
        app, "POST", "/api/triage", {**payload, "claim_type": "spaceship"}
    )
    assert captured["status"].startswith("400")

    captured, _ = call_json(app, "POST", "/api/triage", {**payload, "amount": "lots"})
    assert captured["status"].startswith("400")

    captured, _ = call_json(app, "POST", "/api/triage", {**payload, "description": "  "})
    assert captured["status"].startswith("400")


def test_custom_case_flags(app):
    case = case_from_payload(
        {
            "claim_type": "travel",
            "amount": 640,
            "incident_date": "2026-05-20",
            "filed_date": "2026-05-25",
            "description": "Flight cancelled.",
            "documents": [],
            "duplicate_prior": True,
            "prior_claims": 2,
            "excluded_cause": True,
        }
    )
    assert len(case.prior_claims) == 3
    assert case.cause_tags == ("wear_and_tear",)
    with pytest.raises(ValueError, match="prior_claims"):
        case_from_payload(
            {
                "incident_date": "2026-05-20",
                "filed_date": "2026-05-25",
                "description": "x",
                "prior_claims": 99,
            }
        )


def test_visitor_key_never_echoed_and_bad_provider_rejected(app, monkeypatch):
    # A visitor key for a provider with no reachable endpoint in tests:
    # point the chain at groq but make the transport fail fast by using
    # an obviously invalid key shape is not enough, so instead check the
    # validation path and that a key is absent from every response field.
    captured, error = call_json(
        app,
        "POST",
        "/api/triage",
        {
            "sample_id": "CASE-CLEAN",
            "visitor_key": "secret-test-key",
            "visitor_provider": "unknown-provider",
        },
    )
    assert captured["status"].startswith("400")
    assert "secret-test-key" not in json.dumps(error)


def test_unknown_route_and_bad_json(app):
    captured, _ = call_json(app, "GET", "/nope")
    assert captured["status"].startswith("404")

    body = b"not json"
    captured = {}

    def start_response(status, headers):
        captured["status"] = status

    environ = {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": "/api/triage",
        "CONTENT_LENGTH": str(len(body)),
        "REMOTE_ADDR": "203.0.113.7",
        "wsgi.input": io.BytesIO(body),
    }
    b"".join(app(environ, start_response))
    assert captured["status"].startswith("400")
