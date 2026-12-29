"""Typed data shared between the planner, workers, judge and human gate.

Every handoff in the pipeline uses these types. Workers never pass free
text to the judge: they return ``Finding`` objects with a fixed shape, so
the judge combines structured evidence instead of parsing prose.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum


class ClaimType(StrEnum):
    MOTOR = "motor"
    HOME = "home"
    TRAVEL = "travel"
    HEALTH = "health"


class Severity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def score(self) -> int:
        return {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 3,
            Severity.HIGH: 6,
            Severity.CRITICAL: 10,
        }[self]


class Route(StrEnum):
    """Planner routes. The route sets how cautiously the judge escalates."""

    FAST_TRACK = "fast_track"
    STANDARD = "standard"
    COMPLEX = "complex"


class Decision(StrEnum):
    RECOMMEND_APPROVE = "recommend_approve"
    REQUEST_DOCUMENTS = "request_documents"
    ESCALATE_TO_HUMAN = "escalate_to_human"


class HumanAction(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    REQUEST_DOCUMENTS = "request_documents"


@dataclass(frozen=True)
class Policy:
    policy_id: str
    covered_types: tuple[ClaimType, ...]
    start_date: date
    end_date: date
    limit: float
    exclusions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.end_date < self.start_date:
            raise ValueError("policy end_date is before start_date")
        if not math.isfinite(self.limit) or self.limit <= 0:
            raise ValueError("policy limit must be a finite, positive number")


@dataclass(frozen=True)
class Document:
    """One claim document. ``text`` is untrusted data, never instructions."""

    kind: str
    text: str
    issued_date: date | None = None

    def __post_init__(self) -> None:
        # The kind is a short label such as "police_report". Bounding it
        # here stops claimant-controlled labels from overflowing finding
        # evidence or audit entries downstream.
        if not self.kind.strip() or len(self.kind.strip()) > 64:
            raise ValueError("document kind must be a label of at most 64 characters")


@dataclass(frozen=True)
class PriorClaim:
    incident_date: date
    amount: float
    claim_type: ClaimType
    outcome: str = "paid"

    def __post_init__(self) -> None:
        if not math.isfinite(self.amount) or self.amount < 0:
            raise ValueError("prior claim amount must be a finite, non-negative number")


@dataclass(frozen=True)
class ClaimCase:
    case_id: str
    claim_type: ClaimType
    incident_date: date
    filed_date: date
    amount: float
    description: str
    policy: Policy
    documents: tuple[Document, ...] = ()
    prior_claims: tuple[PriorClaim, ...] = ()
    # Free-text cause tags, matched against policy exclusions, for example
    # "wear_and_tear" or "pre_existing_condition".
    cause_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.amount) or self.amount < 0:
            raise ValueError("claim amount must be a finite, non-negative number")
        if not self.case_id.strip():
            raise ValueError("case_id cannot be empty")
        if self.filed_date < self.incident_date:
            raise ValueError("filed_date is before incident_date")


@dataclass(frozen=True)
class Finding:
    """The single handoff shape every worker returns."""

    worker: str
    signal: str
    severity: Severity
    evidence: str
    confidence: float
    hard_rule: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.signal):
            raise ValueError("finding signal must be a snake_case label")
        if not self.evidence.strip() or len(self.evidence) > 500:
            raise ValueError("finding evidence must be present and under 500 characters")


@dataclass(frozen=True)
class Plan:
    route: Route
    reasons: tuple[str, ...]
    workers: tuple[str, ...]


@dataclass(frozen=True)
class Judgement:
    decision: Decision
    risk_score: int
    rationale: str
    hard_rules_triggered: tuple[str, ...] = field(default_factory=tuple)
    # Workers whose checks are missing from this judgement. Empty means
    # every check ran; a non-empty value is shown wherever the
    # judgement is shown, so a degraded decision never looks complete.
    degraded_workers: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class HumanDecision:
    action: HumanAction
    reviewer: str
    note: str = ""

    @classmethod
    def from_payload(cls, payload: object) -> HumanDecision:
        if not isinstance(payload, dict):
            raise ValueError("human decision must be a mapping")
        try:
            action = HumanAction(str(payload["action"]))
        except (KeyError, ValueError) as exc:
            allowed = ", ".join(a.value for a in HumanAction)
            raise ValueError(f"human action must be one of: {allowed}") from exc
        reviewer = str(payload.get("reviewer", "")).strip()
        if not reviewer or len(reviewer) > 100:
            raise ValueError("human decision needs a reviewer name under 100 characters")
        note = str(payload.get("note", ""))
        if len(note) > 1000:
            raise ValueError("human decision note must be under 1000 characters")
        return cls(action=action, reviewer=reviewer, note=note)
