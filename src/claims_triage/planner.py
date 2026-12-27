"""Planner: classifies a case and decides which workers check it."""

from __future__ import annotations

from .models import ClaimCase, Plan, Route

ALL_WORKERS = ("coverage", "history", "document", "amount")

# Amount bands as a share of the policy limit.
FAST_TRACK_MAX_SHARE = 0.10
COMPLEX_MIN_SHARE = 0.50


def plan_case(case: ClaimCase) -> Plan:
    """Route a case by amount band, documents and claim history.

    All four workers run for every case, because each check is cheap and
    separable. The route instead controls how cautiously the judge treats
    the combined findings: complex cases escalate on weaker evidence.
    """
    reasons: list[str] = []
    share = case.amount / case.policy.limit if case.policy.limit else 1.0

    if share >= COMPLEX_MIN_SHARE:
        reasons.append(f"amount is {share:.0%} of the policy limit")
    if len(case.prior_claims) >= 3:
        reasons.append(f"{len(case.prior_claims)} prior claims on record")
    if not case.documents:
        reasons.append("no documents supplied")

    if reasons:
        return Plan(route=Route.COMPLEX, reasons=tuple(reasons), workers=ALL_WORKERS)

    if share <= FAST_TRACK_MAX_SHARE and not case.prior_claims:
        return Plan(
            route=Route.FAST_TRACK,
            reasons=(f"amount is {share:.0%} of the policy limit, no prior claims",),
            workers=ALL_WORKERS,
        )

    return Plan(
        route=Route.STANDARD,
        reasons=(f"amount is {share:.0%} of the policy limit",),
        workers=ALL_WORKERS,
    )
