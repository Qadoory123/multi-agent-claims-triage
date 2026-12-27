"""Judge: combines worker findings into one recommendation.

Hard rules beat scores. Any finding flagged ``hard_rule`` escalates the
case to a human whatever the total score says. Otherwise the judge sums
severity scores and compares them with a threshold set by the planner
route, so complex cases escalate on weaker evidence than fast-track ones.
"""

from __future__ import annotations

from .models import Decision, Finding, Judgement, Route

# Escalate when the summed severity score reaches this value.
ESCALATION_THRESHOLD: dict[Route, int] = {
    Route.FAST_TRACK: 9,
    Route.STANDARD: 7,
    Route.COMPLEX: 5,
}


def judge_case(route: Route, findings: list[Finding]) -> Judgement:
    ordered = sorted(findings, key=lambda f: (f.worker, f.signal))
    score = sum(f.severity.score for f in ordered)
    hard = tuple(f.signal for f in ordered if f.hard_rule)

    if hard:
        return Judgement(
            decision=Decision.ESCALATE_TO_HUMAN,
            risk_score=score,
            rationale=(
                "Escalated to a human because a hard rule was triggered: "
                + ", ".join(hard)
                + "."
            ),
            hard_rules_triggered=hard,
        )

    threshold = ESCALATION_THRESHOLD[route]
    if score >= threshold:
        concerns = [f.signal for f in ordered if f.severity.score > 0]
        return Judgement(
            decision=Decision.ESCALATE_TO_HUMAN,
            risk_score=score,
            rationale=(
                f"Escalated to a human: risk score {score} reached the "
                f"{route.value} threshold of {threshold} "
                f"({', '.join(concerns)})."
            ),
        )

    if any(f.signal == "missing_documents" for f in ordered):
        return Judgement(
            decision=Decision.REQUEST_DOCUMENTS,
            risk_score=score,
            rationale=(
                "Required documents are missing, so documents are requested "
                "before any approval recommendation."
            ),
        )

    return Judgement(
        decision=Decision.RECOMMEND_APPROVE,
        risk_score=score,
        rationale=(
            f"No hard rule was triggered and the risk score {score} is below "
            f"the {route.value} threshold of {threshold}."
        ),
    )
