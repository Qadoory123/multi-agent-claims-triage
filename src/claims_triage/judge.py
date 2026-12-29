"""Judge: combines worker findings into one recommendation.

Hard rules beat scores. Any finding flagged ``hard_rule`` escalates the
case to a human whatever the total score says. Two or more distinct
medium-or-higher soft concerns also escalate whatever the route: one
concern on its own is routine, but distinct concerns stacking up is
exactly what a human should look at, and a summed score can sit just
under a route threshold while that is happening. Otherwise the judge
sums severity scores and compares them with a threshold set by the
planner route, so complex cases escalate on weaker evidence than
fast-track ones.

Worker failure arrives here as an ordinary finding. A failed critical
worker is a hard rule, so it escalates. A failed non-critical worker is
a high-severity degraded flag: complex cases escalate on it alone,
simpler cases can still finish, and the judgement names the missing
workers either way so a degraded decision never looks complete.
"""

from __future__ import annotations

from .models import Decision, Finding, Judgement, Route, Severity

# Escalate when the summed severity score reaches this value.
ESCALATION_THRESHOLD: dict[Route, int] = {
    Route.FAST_TRACK: 9,
    Route.STANDARD: 7,
    Route.COMPLEX: 5,
}


def judge_case(
    route: Route, findings: list[Finding], threshold_offset: int = 0
) -> Judgement:
    """Decide a case from its findings.

    ``threshold_offset`` shifts every route threshold by the same amount
    and exists for threshold-sensitivity analysis in evaluation. The
    pipeline itself always uses the default offset of zero.
    """
    ordered = sorted(findings, key=lambda f: (f.worker, f.signal))
    score = sum(f.severity.score for f in ordered)
    # Deduplicated: the same hard rule can fire in several documents,
    # and listing it once per document adds noise, not information.
    hard = tuple(dict.fromkeys(f.signal for f in ordered if f.hard_rule))
    degraded = tuple(
        dict.fromkeys(
            f.worker
            for f in ordered
            if f.signal in ("critical_worker_failed", "worker_failed_degraded")
        )
    )
    degraded_note = (
        f" Judged without the {', '.join(degraded)} checks, which failed."
        if degraded
        else ""
    )

    if hard:
        return Judgement(
            decision=Decision.ESCALATE_TO_HUMAN,
            risk_score=score,
            rationale=(
                "Escalated to a human because a hard rule was triggered: "
                + ", ".join(hard)
                + "."
                + degraded_note
            ),
            hard_rules_triggered=hard,
            degraded_workers=degraded,
        )

    # Distinct soft concerns: distinct signals, medium or higher, not
    # hard rules (handled above) and not worker-failure flags, whose
    # escalation behaviour is defined separately below. Two of these
    # escalate on every route, even when their summed score sits under
    # the route threshold.
    soft_concerns = tuple(
        dict.fromkeys(
            f.signal
            for f in ordered
            if not f.hard_rule
            and f.severity in (Severity.MEDIUM, Severity.HIGH)
            and f.signal not in ("critical_worker_failed", "worker_failed_degraded")
        )
    )
    if len(soft_concerns) >= 2:
        return Judgement(
            decision=Decision.ESCALATE_TO_HUMAN,
            risk_score=score,
            rationale=(
                "Escalated to a human: two or more distinct concerns "
                f"were found ({', '.join(soft_concerns)}), so a human "
                "reviews the case even though no single concern or the "
                "total score required it." + degraded_note
            ),
            degraded_workers=degraded,
        )

    threshold = ESCALATION_THRESHOLD[route] + threshold_offset
    if score >= threshold:
        concerns = [f.signal for f in ordered if f.severity.score > 0]
        return Judgement(
            decision=Decision.ESCALATE_TO_HUMAN,
            risk_score=score,
            rationale=(
                f"Escalated to a human: risk score {score} reached the "
                f"{route.value} threshold of {threshold} "
                f"({', '.join(concerns)})."
                + degraded_note
            ),
            degraded_workers=degraded,
        )

    if any(f.signal == "missing_documents" for f in ordered):
        return Judgement(
            decision=Decision.REQUEST_DOCUMENTS,
            risk_score=score,
            rationale=(
                "Required documents are missing, so documents are requested "
                "before any approval recommendation." + degraded_note
            ),
            degraded_workers=degraded,
        )

    return Judgement(
        decision=Decision.RECOMMEND_APPROVE,
        risk_score=score,
        rationale=(
            f"No hard rule was triggered and the risk score {score} is below "
            f"the {route.value} threshold of {threshold}." + degraded_note
        ),
        degraded_workers=degraded,
    )
