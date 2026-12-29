"""Optional LLM layer and real-data external check tests.

No network and no real key anywhere here: providers are fakes, and the
external check runs on a tiny in-memory fixture shaped like the real
portfolio. Live model behaviour needs a free key and is not claimed.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from claims_triage.external_data import analyse_rows, parse_csv
from claims_triage.llm_layer import LlmConfig, Provider, apply_llm_layer
from claims_triage.models import (
    ClaimCase,
    ClaimType,
    Decision,
    Document,
    Finding,
    Judgement,
    Policy,
    Severity,
)

CASE = ClaimCase(
    case_id="T-1",
    claim_type=ClaimType.MOTOR,
    incident_date=date(2026, 6, 1),
    filed_date=date(2026, 6, 3),
    amount=900.0,
    description="Rear bumper damage in a car park.",
    policy=Policy("P-1", (ClaimType.MOTOR,), date(2026, 1, 1), date(2026, 12, 31), 5000.0),
    documents=(Document("invoice", "Garage invoice for bumper repair."),),
)
JUDGEMENT = Judgement(Decision.RECOMMEND_APPROVE, 1, "Clean case.")
FINDINGS = [Finding("amount", "amount_plausible", Severity.INFO, "18% of limit", 0.9)]
CONFIG = LlmConfig(
    providers=(
        Provider("first", "https://example.invalid/v1", "model-a", "FIRST_KEY"),
        Provider("second", "https://example.invalid/v1", "model-b", "SECOND_KEY"),
    )
)
ENV = {"FIRST_KEY": "test-key-1", "SECOND_KEY": "test-key-2"}


def reply(summary="Clean case, nothing unusual.", suspected=False):
    return {
        "choices": [
            {"message": {"content": json.dumps(
                {"summary": summary, "injection_suspected": suspected}
            )}}
        ]
    }


def test_no_key_means_deterministic_unchanged():
    judgement, report = apply_llm_layer(CASE, JUDGEMENT, FINDINGS, CONFIG, environ={})
    assert judgement is JUDGEMENT
    assert not report.used and report.reason == "no key available"


def test_success_adds_summary_without_changing_decision():
    judgement, report = apply_llm_layer(
        CASE, JUDGEMENT, FINDINGS, CONFIG, environ=ENV,
        transport=lambda *a: reply(), cache=_fresh_cache(),
    )
    assert judgement.decision is Decision.RECOMMEND_APPROVE
    assert report.used and report.provider == "first" and report.summary


def test_model_can_only_escalate_never_downgrade():
    judgement, report = apply_llm_layer(
        CASE, JUDGEMENT, FINDINGS, CONFIG, environ=ENV,
        transport=lambda *a: reply(suspected=True), cache=_fresh_cache(),
    )
    assert judgement.decision is Decision.ESCALATE_TO_HUMAN
    assert report.escalated_by_model
    already = Judgement(Decision.ESCALATE_TO_HUMAN, 10, "Hard rule.")
    judgement2, report2 = apply_llm_layer(
        CASE, already, FINDINGS, CONFIG, environ=ENV,
        transport=lambda *a: reply(suspected=False), cache=_fresh_cache(),
    )
    assert judgement2.decision is Decision.ESCALATE_TO_HUMAN
    assert not report2.escalated_by_model


def test_quota_error_falls_back_to_next_provider():
    calls = []

    def transport(url, headers, payload, timeout):
        calls.append(payload["model"])
        if payload["model"] == "model-a":
            raise RuntimeError("429 quota")
        return reply()

    _judgement, report = apply_llm_layer(
        CASE, JUDGEMENT, FINDINGS, CONFIG, environ=ENV,
        transport=transport, cache=_fresh_cache(),
    )
    assert calls == ["model-a", "model-b"]
    assert report.provider == "second"


def test_timeout_and_malformed_fall_back_to_deterministic():
    def timeout(*a):
        raise TimeoutError

    judgement, report = apply_llm_layer(
        CASE, JUDGEMENT, FINDINGS, CONFIG, environ=ENV,
        transport=timeout, cache=_fresh_cache(),
    )
    assert judgement is JUDGEMENT and not report.used

    judgement, report = apply_llm_layer(
        CASE, JUDGEMENT, FINDINGS, CONFIG, environ=ENV,
        transport=lambda *a: {"choices": [{"message": {"content": "not json"}}]},
        cache=_fresh_cache(),
    )
    assert judgement is JUDGEMENT and not report.used


def test_cache_makes_repeat_free():
    calls = []

    def transport(*a):
        calls.append(1)
        return reply()

    cache = _fresh_cache()
    apply_llm_layer(CASE, JUDGEMENT, FINDINGS, CONFIG, environ=ENV,
                    transport=transport, cache=cache)
    _, report = apply_llm_layer(CASE, JUDGEMENT, FINDINGS, CONFIG, environ=ENV,
                                 transport=transport, cache=cache)
    assert len(calls) == 1 and report.cached and report.used
    # A request with no key available does not receive the cached
    # summary another request paid quota for.
    _, report = apply_llm_layer(CASE, JUDGEMENT, FINDINGS, CONFIG, environ={},
                                 transport=transport, cache=cache)
    assert len(calls) == 1 and not report.used
    assert report.reason == "no key available"


def test_visitor_key_used_once_and_not_logged(caplog):
    seen = {}

    def transport(url, headers, payload, timeout):
        seen.update(headers)
        return reply()

    with caplog.at_level("DEBUG"):
        apply_llm_layer(
            CASE, JUDGEMENT, FINDINGS, CONFIG, environ={},
            visitor_key="visitor-secret", visitor_provider="second",
            transport=transport, cache=_fresh_cache(),
        )
    assert seen["Authorization"] == "Bearer visitor-secret"
    assert "visitor-secret" not in caplog.text


def test_output_cap_leaves_room_for_reasoning_tokens():
    # Live reasoning models spent most of a 220-token cap thinking
    # before writing the JSON reply, so the cap must stay well above
    # the visible two-sentence summary.
    seen = {}

    def transport(url, headers, payload, timeout):
        seen.update(payload)
        return reply()

    apply_llm_layer(CASE, JUDGEMENT, FINDINGS, CONFIG, environ=ENV,
                    transport=transport, cache=_fresh_cache())
    assert seen["max_tokens"] >= 400


def test_default_chain_pools_both_groq_models():
    from claims_triage.llm_layer import DEFAULT_PROVIDERS

    groq = [p for p in DEFAULT_PROVIDERS if p.env_key == "GROQ_API_KEY"]
    assert [p.model for p in groq] == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def _fresh_cache():
    from claims_triage.llm_layer import _Cache

    return _Cache()


# Shaped like the real file: Date_last_renewal in DD/MM/YYYY, rows
# deliberately shuffled so ordering must come from the parsed date.
FIXTURE = """ID;Date_last_renewal;Premium;N_claims_year;Cost_claims_year
1;01/01/2018;320;1;900
1;01/01/2016;300;0;0
1;01/01/2017;300;1;600
2;01/01/2017;400;0;0
2;01/01/2016;400;1;2000
3;01/01/2017;500;2;7000
3;01/01/2016;500;2;5000
4;01/01/2016;250;0;0
"""


def test_external_check_aggregates():
    result = analyse_rows(parse_csv(FIXTURE))
    assert result.rows == 8
    assert result.claim_rate == pytest.approx(5 / 8)
    assert result.repeat_claim_rate == pytest.approx(2 / 8)
    # Prior-year claims predict next-year claims in the fixture.
    assert result.next_year_claim_rate_by_prior["2+"] == 1.0
    assert result.cost_to_premium_median > 0
    assert 0 < result.top_decile_cost_share <= 1


def test_external_check_real_file_shape():
    result = analyse_rows(parse_csv(FIXTURE))
    assert result.contracts == 4
    assert result.claim_rate_by_renewal_year["2016"] == pytest.approx(0.5)
    assert result.loss_ratio > 0
    # Shuffled rows still order by parsed renewal date.
    assert result.next_year_claim_rate_by_prior["0"] == 1.0


def test_external_data_imports_without_graph_dependencies():
    # The external check is stdlib only; importing it must not pull in
    # langgraph through the package __init__.
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys; sys.modules['langgraph'] = None; "
        "from claims_triage.external_data import analyse_rows; "
        "print('ok')"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout
