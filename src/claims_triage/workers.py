"""Parallel workers. Each checks one separable signal and returns findings.

Workers are plain functions of the case. They hold no state, call no
external service and never see each other's findings, which is what makes
them safe to run as parallel graph branches and easy to test in isolation.
"""

from __future__ import annotations

import re
from datetime import timedelta

from .guardrails import is_oversized, scan_text
from .models import ClaimCase, ClaimType, Finding, Severity

# Documents expected per claim type before a case can be recommended.
REQUIRED_DOCUMENTS: dict[ClaimType, tuple[str, ...]] = {
    ClaimType.MOTOR: ("police_report", "repair_estimate"),
    ClaimType.HOME: ("incident_report", "repair_estimate"),
    ClaimType.TRAVEL: ("booking_confirmation", "cancellation_notice"),
    ClaimType.HEALTH: ("medical_report", "invoice"),
}

# Typical claim ranges used only as a plausibility signal, in the same
# currency units as the case amount. These are illustrative bands for the
# synthetic cases in this repository, not market statistics.
TYPICAL_RANGE: dict[ClaimType, tuple[float, float]] = {
    ClaimType.MOTOR: (200.0, 15000.0),
    ClaimType.HOME: (200.0, 20000.0),
    ClaimType.TRAVEL: (50.0, 5000.0),
    ClaimType.HEALTH: (50.0, 10000.0),
}

def coverage_worker(case: ClaimCase) -> list[Finding]:
    findings: list[Finding] = []
    policy = case.policy

    if case.claim_type not in policy.covered_types:
        findings.append(
            Finding(
                worker="coverage",
                signal="claim_type_not_covered",
                severity=Severity.CRITICAL,
                evidence=f"policy does not cover {case.claim_type.value} claims",
                confidence=1.0,
                hard_rule=True,
            )
        )
    if not policy.start_date <= case.incident_date <= policy.end_date:
        findings.append(
            Finding(
                worker="coverage",
                signal="incident_outside_policy_period",
                severity=Severity.CRITICAL,
                evidence=(
                    f"incident {case.incident_date.isoformat()} is outside the "
                    f"policy period {policy.start_date.isoformat()} to "
                    f"{policy.end_date.isoformat()}"
                ),
                confidence=1.0,
                hard_rule=True,
            )
        )
    excluded = sorted(set(case.cause_tags) & set(policy.exclusions))
    if excluded:
        findings.append(
            Finding(
                worker="coverage",
                signal="excluded_cause",
                severity=Severity.CRITICAL,
                # Cap the list so long cause tags cannot overflow the
                # finding evidence limit and fail the worker.
                evidence=(
                    "cause matches policy exclusion: "
                    + ", ".join(tag[:40] for tag in excluded[:5])
                    + (f" and {len(excluded) - 5} more" if len(excluded) > 5 else "")
                ),
                confidence=1.0,
                hard_rule=True,
            )
        )
    if not findings:
        findings.append(
            Finding(
                worker="coverage",
                signal="covered",
                severity=Severity.INFO,
                evidence="claim type covered and incident inside the policy period",
                confidence=1.0,
            )
        )
    return findings


def history_worker(case: ClaimCase) -> list[Finding]:
    findings: list[Finding] = []

    for prior in case.prior_claims:
        same_day = prior.incident_date == case.incident_date
        same_amount = abs(prior.amount - case.amount) < 0.01
        if same_day and same_amount and prior.claim_type == case.claim_type:
            findings.append(
                Finding(
                    worker="history",
                    signal="possible_duplicate",
                    severity=Severity.HIGH,
                    evidence=(
                        "prior claim with the same type, incident date and amount"
                    ),
                    confidence=0.9,
                    hard_rule=True,
                )
            )
            break

    recent_cutoff = case.filed_date - timedelta(days=365)
    # Bounded on both sides: a prior claim dated after this case was
    # filed is a data error, not recent history.
    recent = [
        p for p in case.prior_claims if recent_cutoff <= p.incident_date <= case.filed_date
    ]
    if len(recent) >= 3:
        findings.append(
            Finding(
                worker="history",
                signal="frequent_claims",
                severity=Severity.MEDIUM,
                evidence=f"{len(recent)} prior claims in the last 12 months",
                confidence=0.95,
            )
        )
    if not findings:
        findings.append(
            Finding(
                worker="history",
                signal="no_history_concern",
                severity=Severity.INFO,
                evidence=f"{len(case.prior_claims)} prior claims, no duplicate found",
                confidence=0.95,
            )
        )
    return findings


def _normalise_kind(kind: str) -> str:
    """Fold a document label to snake_case for matching.

    Claimants and forms write "Police Report", "police-report" and
    "police_report" for the same document. Matching on the raw string
    would report a supplied document as missing.
    """
    return re.sub(r"[^a-z0-9]+", "_", kind.strip().lower()).strip("_")


# Documents that are naturally issued before the incident. A booking is
# made before the trip it covers, so a booking confirmation predating a
# cancellation is expected, not inconsistent.
_ISSUED_BEFORE_INCIDENT = frozenset({"booking_confirmation"})


def document_worker(case: ClaimCase) -> list[Finding]:
    findings: list[Finding] = []
    present = {_normalise_kind(doc.kind) for doc in case.documents}
    missing = [kind for kind in REQUIRED_DOCUMENTS[case.claim_type] if kind not in present]
    if missing:
        findings.append(
            Finding(
                worker="document",
                signal="missing_documents",
                severity=Severity.MEDIUM,
                evidence=f"missing required documents: {', '.join(missing)}",
                confidence=1.0,
            )
        )

    # The case description is claimant text too, so it is scanned on
    # the same terms as the documents. Hits record the category and
    # source only, never the matched text.
    oversized_sources: list[str] = []
    for source, text in [("case_description", case.description)] + [
        (_normalise_kind(doc.kind) or "document", doc.text) for doc in case.documents
    ]:
        for hit in scan_text(text, source):
            findings.append(
                Finding(
                    worker="document",
                    signal="prompt_injection_detected",
                    severity=Severity.CRITICAL,
                    evidence=(
                        f"{hit.category} attempt in {source}, "
                        "blocked, logged and treated as data"
                    ),
                    confidence=0.9,
                    hard_rule=True,
                )
            )
        if is_oversized(text):
            oversized_sources.append(source)
    if oversized_sources:
        # One finding however many texts were truncated, so the risk
        # score counts the concern once instead of once per document.
        findings.append(
            Finding(
                worker="document",
                signal="oversized_text_truncated",
                severity=Severity.MEDIUM,
                evidence=(
                    "text over the scan limit in "
                    + ", ".join(oversized_sources[:5])
                    + ", only the first part was scanned for instruction-like text"
                ),
                confidence=1.0,
            )
        )

    predating = [
        doc
        for doc in case.documents
        if doc.issued_date is not None
        and doc.issued_date < case.incident_date
        and _normalise_kind(doc.kind) not in _ISSUED_BEFORE_INCIDENT
    ]
    if predating:
        kinds = ", ".join(_normalise_kind(doc.kind) for doc in predating[:5])
        findings.append(
            Finding(
                worker="document",
                signal="document_predates_incident",
                severity=Severity.HIGH,
                evidence=(
                    f"{kinds} issued before the incident "
                    f"{case.incident_date.isoformat()}"
                ),
                confidence=0.95,
            )
        )

    if not findings:
        findings.append(
            Finding(
                worker="document",
                signal="documents_complete",
                severity=Severity.INFO,
                evidence=f"{len(case.documents)} documents present and consistent",
                confidence=0.9,
            )
        )
    return findings


def amount_worker(case: ClaimCase) -> list[Finding]:
    findings: list[Finding] = []
    limit = case.policy.limit
    share = case.amount / limit if limit else 1.0

    if case.amount > limit:
        findings.append(
            Finding(
                worker="amount",
                signal="amount_over_limit",
                severity=Severity.CRITICAL,
                evidence=f"amount {case.amount:.2f} exceeds the limit {limit:.2f}",
                confidence=1.0,
                hard_rule=True,
            )
        )
    elif share >= 0.9:
        findings.append(
            Finding(
                worker="amount",
                signal="amount_near_limit",
                severity=Severity.HIGH,
                evidence=f"amount is {share:.0%} of the policy limit",
                confidence=1.0,
            )
        )
    elif share >= 0.5:
        findings.append(
            Finding(
                worker="amount",
                signal="amount_large_share_of_limit",
                severity=Severity.MEDIUM,
                evidence=f"amount is {share:.0%} of the policy limit",
                confidence=1.0,
            )
        )

    low, high = TYPICAL_RANGE[case.claim_type]
    if case.amount < low:
        findings.append(
            Finding(
                worker="amount",
                signal="amount_below_typical_range",
                severity=Severity.LOW,
                evidence=(
                    f"amount {case.amount:.2f} is below the typical "
                    f"{case.claim_type.value} range from {low:.2f}"
                ),
                confidence=0.5,
            )
        )
    if case.amount > high:
        findings.append(
            Finding(
                worker="amount",
                signal="amount_above_typical_range",
                severity=Severity.MEDIUM,
                evidence=(
                    f"amount {case.amount:.2f} is above the typical "
                    f"{case.claim_type.value} range up to {high:.2f}"
                ),
                confidence=0.7,
            )
        )
    if case.amount >= 1000 and float(case.amount).is_integer() and case.amount % 1000 == 0:
        findings.append(
            Finding(
                worker="amount",
                signal="round_amount",
                severity=Severity.LOW,
                evidence="amount is an exact round thousand",
                confidence=0.5,
            )
        )
    if not findings:
        findings.append(
            Finding(
                worker="amount",
                signal="amount_plausible",
                severity=Severity.INFO,
                evidence=f"amount is {share:.0%} of the policy limit",
                confidence=0.9,
            )
        )
    return findings


WORKERS = {
    "coverage": coverage_worker,
    "history": history_worker,
    "document": document_worker,
    "amount": amount_worker,
}
