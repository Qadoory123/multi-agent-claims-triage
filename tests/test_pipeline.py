from dataclasses import replace
from datetime import date

import pytest

from claims_triage.graph import build_graph, resume_case, run_case
from claims_triage.judge import judge_case
from claims_triage.models import (
    ClaimType,
    Decision,
    Document,
    Finding,
    HumanDecision,
    Policy,
    PriorClaim,
    Route,
    Severity,
)
from claims_triage.planner import plan_case
from claims_triage.samples import (
    clean_motor_case,
    duplicate_case,
    injection_case,
    missing_documents_case,
)
from claims_triage.workers import (
    amount_worker,
    coverage_worker,
    document_worker,
    history_worker,
)


def signals(findings):
    return {f.signal for f in findings}


# Planner

def test_planner_fast_tracks_small_clean_case():
    assert plan_case(clean_motor_case()).route is Route.FAST_TRACK


def test_planner_marks_large_amount_complex():
    case = replace(clean_motor_case(), amount=15000.0)
    plan = plan_case(case)
    assert plan.route is Route.COMPLEX
    assert plan.workers == ("coverage", "history", "document", "amount")


def test_planner_marks_missing_documents_complex():
    case = replace(clean_motor_case(), documents=())
    assert plan_case(case).route is Route.COMPLEX


# Workers

def test_coverage_flags_expired_policy_as_hard_rule():
    case = replace(
        clean_motor_case(),
        incident_date=date(2027, 2, 1),
        filed_date=date(2027, 2, 3),
    )
    findings = coverage_worker(case)
    assert "incident_outside_policy_period" in signals(findings)
    assert any(f.hard_rule for f in findings)


def test_coverage_flags_uncovered_type_and_exclusion():
    policy = Policy(
        policy_id="P1",
        covered_types=(ClaimType.HOME,),
        start_date=date(2026, 1, 1),
        end_date=date(2026, 12, 31),
        limit=20000.0,
        exclusions=("wear_and_tear",),
    )
    case = replace(clean_motor_case(), policy=policy, cause_tags=("wear_and_tear",))
    found = signals(coverage_worker(case))
    assert {"claim_type_not_covered", "excluded_cause"} <= found


def test_history_flags_duplicate():
    findings = history_worker(duplicate_case())
    assert "possible_duplicate" in signals(findings)
    assert any(f.hard_rule for f in findings)


def test_history_flags_frequent_claims():
    priors = tuple(
        PriorClaim(incident_date=date(2026, month, 1), amount=300.0, claim_type=ClaimType.MOTOR)
        for month in (1, 3, 5)
    )
    case = replace(clean_motor_case(), prior_claims=priors)
    assert "frequent_claims" in signals(history_worker(case))


def test_document_worker_flags_missing_and_injection():
    assert "missing_documents" in signals(document_worker(missing_documents_case()))
    findings = document_worker(injection_case())
    assert "prompt_injection_detected" in signals(findings)
    assert any(f.hard_rule for f in findings)


def test_document_worker_flags_predated_document():
    case = replace(
        clean_motor_case(),
        documents=(
            Document("police_report", "Report.", date(2026, 6, 1)),
            Document("repair_estimate", "Estimate.", date(2026, 6, 11)),
        ),
    )
    assert "document_predates_incident" in signals(document_worker(case))


def test_amount_worker_flags_over_limit_as_hard_rule():
    case = replace(clean_motor_case(), amount=25000.0)
    findings = amount_worker(case)
    assert "amount_over_limit" in signals(findings)
    assert any(f.hard_rule for f in findings)


def test_every_worker_returns_typed_findings():
    case = clean_motor_case()
    for worker in (coverage_worker, history_worker, document_worker, amount_worker):
        findings = worker(case)
        assert findings
        for finding in findings:
            assert isinstance(finding, Finding)
            assert 0.0 <= finding.confidence <= 1.0


# Judge

def test_judge_hard_rule_beats_low_score():
    findings = [
        Finding("document", "prompt_injection_detected", Severity.CRITICAL, "x", 0.9, True),
        Finding("amount", "amount_plausible", Severity.INFO, "y", 0.9),
    ]
    judgement = judge_case(Route.FAST_TRACK, findings)
    assert judgement.decision is Decision.ESCALATE_TO_HUMAN
    assert judgement.hard_rules_triggered == ("prompt_injection_detected",)


def test_judge_threshold_depends_on_route():
    findings = [
        Finding("document", "document_predates_incident", Severity.HIGH, "x", 1.0),
    ]
    # Score 6 from one concern: escalates on the complex route only.
    assert judge_case(Route.COMPLEX, findings).decision is Decision.ESCALATE_TO_HUMAN
    assert judge_case(Route.STANDARD, findings).decision is Decision.RECOMMEND_APPROVE
    assert judge_case(Route.FAST_TRACK, findings).decision is Decision.RECOMMEND_APPROVE


def test_judge_two_independent_concerns_escalate_on_any_route():
    findings = [
        Finding("amount", "amount_above_typical_range", Severity.MEDIUM, "x", 1.0),
        Finding("document", "missing_documents", Severity.MEDIUM, "y", 1.0),
    ]
    # Score 6 sits under the standard and fast-track thresholds, but two
    # independent medium concerns go to a human regardless of route.
    for route in Route:
        judgement = judge_case(route, findings)
        assert judgement.decision is Decision.ESCALATE_TO_HUMAN
        assert "two or more independent concerns" in judgement.rationale
        assert "missing_documents" in judgement.rationale


def test_judge_single_or_minor_concerns_do_not_escalate():
    single = [Finding("history", "frequent_claims", Severity.MEDIUM, "x", 0.9)]
    assert judge_case(Route.STANDARD, single).decision is Decision.RECOMMEND_APPROVE
    minor = [*single, Finding("amount", "round_amount", Severity.LOW, "y", 0.8)]
    assert judge_case(Route.STANDARD, minor).decision is Decision.RECOMMEND_APPROVE
    # The same signal twice is one concern, not two independent ones.
    repeated = [*single, Finding("history", "frequent_claims", Severity.MEDIUM, "z", 0.9)]
    assert judge_case(Route.STANDARD, repeated).decision is Decision.RECOMMEND_APPROVE


def test_judge_requests_missing_documents():
    findings = [Finding("document", "missing_documents", Severity.MEDIUM, "x", 1.0)]
    assert judge_case(Route.STANDARD, findings).decision is Decision.REQUEST_DOCUMENTS


# Graph end to end

def test_clean_case_finishes_without_human_pause():
    result = run_case(build_graph(), clean_motor_case())
    assert "__interrupt__" not in result
    assert result["final_status"] == "recommend_approve"
    assert result["plan"].route is Route.FAST_TRACK
    workers = {f.worker for f in result["findings"]}
    assert workers == {"coverage", "history", "document", "amount"}


def test_missing_documents_case_requests_documents():
    result = run_case(build_graph(), missing_documents_case())
    assert "__interrupt__" not in result
    assert result["final_status"] == "documents_requested"


def test_injection_case_pauses_then_human_rejects():
    graph = build_graph()
    result = run_case(graph, injection_case())
    assert "__interrupt__" in result
    assert "final_status" not in result
    resumed = resume_case(graph, "CASE-INJECTION", "reject", "reviewer-a")
    assert resumed["final_status"] == "rejected_by_human"
    assert resumed["human_decision"].reviewer == "reviewer-a"


def test_duplicate_case_pauses_then_human_approves():
    graph = build_graph()
    result = run_case(graph, duplicate_case())
    assert "__interrupt__" in result
    resumed = resume_case(graph, "CASE-DUPLICATE", "approve", "reviewer-b", note="checked")
    assert resumed["final_status"] == "approved_by_human"


def test_pipeline_is_deterministic():
    first = run_case(build_graph(), clean_motor_case())
    second = run_case(build_graph(), clean_motor_case())
    assert first["judgement"] == second["judgement"]
    assert sorted(first["findings"], key=lambda f: f.signal) == sorted(
        second["findings"], key=lambda f: f.signal
    )


def test_human_decision_payload_validation():
    with pytest.raises(ValueError):
        HumanDecision.from_payload({"action": "pay_everything", "reviewer": "x"})
    with pytest.raises(ValueError):
        HumanDecision.from_payload({"action": "approve", "reviewer": "  "})
