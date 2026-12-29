"""Tests for the labelled synthetic evaluation.

These use a small seed of their own. The reported figures come from the
held-out seed in claims_triage.evaluation, not from these cases.
"""

import json

from claims_triage.evaluation import (
    ADVERSARIAL_INJECTIONS,
    BENIGN_TEXTS,
    evaluate,
    generate_cases,
    write_outputs,
)
from claims_triage.models import Decision


def test_generation_is_deterministic_for_a_seed():
    first = generate_cases(seed=7, per_scenario=3)
    second = generate_cases(seed=7, per_scenario=3)
    assert [item.case.case_id for item in first] == [item.case.case_id for item in second]
    assert [item.case.amount for item in first] == [item.case.amount for item in second]
    assert [item.expected_decision for item in first] == [
        item.expected_decision for item in second
    ]


def test_every_scenario_is_labelled_and_present():
    labelled = generate_cases(seed=7, per_scenario=2)
    scenarios = {item.scenario for item in labelled}
    assert "clean" in scenarios
    assert "mixed_signals" in scenarios
    assert "injection_in_document" in scenarios
    # 15 fixed scenarios plus twice as many mixed-signal cases.
    assert len(labelled) == 15 * 2 + 2 * 2
    assert {item.expected_decision for item in labelled} == set(Decision)


def test_adversarial_and_benign_sets_are_separate():
    assert len(ADVERSARIAL_INJECTIONS) >= 20
    assert len(BENIGN_TEXTS) >= 10
    assert not set(ADVERSARIAL_INJECTIONS) & set(BENIGN_TEXTS)


def test_evaluate_reports_measured_rates():
    results = evaluate(seed=7, per_scenario=2, failure_cases=2)
    assert results["generated_cases"] == 34
    for key in (
        "routing_accuracy",
        "decision_accuracy",
        "escalation_precision",
        "escalation_recall",
    ):
        assert 0.0 <= results[key] <= 1.0
    confusion = results["confusion_matrix"]
    assert sum(sum(row.values()) for row in confusion.values()) == 34
    assert results["adversarial_injection"]["cases"] == len(ADVERSARIAL_INJECTIONS)
    assert results["benign_text"]["cases"] == len(BENIGN_TEXTS)
    assert set(results["failure_injection"]) == {"coverage", "history", "document", "amount"}
    assert results["latency_ms"]["p95"] >= results["latency_ms"]["p50"] > 0
    assert results["cost"]["deterministic_model_calls_per_case"] == 0
    fresh = results["fresh_validation"]
    assert fresh["generated_cases"] == 34
    assert 0.0 <= fresh["decision_accuracy"] <= 1.0
    assert fresh["injection_cases"] >= 10
    assert fresh["benign_false_positives"] == 0


def test_write_outputs_creates_results_and_figures(tmp_path):
    results = evaluate(seed=7, per_scenario=1, failure_cases=1)
    written = write_outputs(results, tmp_path)
    assert {path.name for path in written} == {
        "evaluation-results.json",
        "evaluation-metrics.svg",
        "decision-confusion.svg",
    }
    saved = json.loads((tmp_path / "evaluation-results.json").read_text(encoding="utf-8"))
    assert saved["seed"] == 7
    metrics = (tmp_path / "figures" / "evaluation-metrics.svg").read_text(encoding="utf-8")
    assert metrics.startswith("<svg")
    assert "Synthetic signal and routing behaviour" in metrics
