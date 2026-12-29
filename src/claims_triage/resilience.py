"""Worker failure handling: retry once, then degrade safely.

A worker can fail by raising, by running past its time budget, or by
returning a malformed handoff. All three are treated the same way: the
worker is retried once, and if it fails again the failure becomes a
typed finding for the judge instead of an exception that kills the
case. Coverage and document checks are critical, because they carry
the hard rules, so their failure escalates to a human. History and
amount checks degrade with a visible flag, and complex cases still
escalate on that flag alone.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass

from .models import ClaimCase, Finding, Severity

logger = logging.getLogger("claims_triage.resilience")

WorkerFn = Callable[[ClaimCase], list[Finding]]

CRITICAL_WORKERS = frozenset({"coverage", "document"})
MAX_FINDINGS_PER_WORKER = 20
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_ATTEMPTS = 2


class WorkerFailure(Exception):
    """A worker failed in a way the pipeline can describe and contain."""


@dataclass(frozen=True)
class WorkerOutcome:
    findings: list[Finding]
    attempts: int
    recovered: bool
    audit: tuple[str, ...]


def _validate(name: str, findings: object) -> list[Finding]:
    if not isinstance(findings, list) or not findings:
        raise WorkerFailure(f"{name} worker returned no findings")
    if len(findings) > MAX_FINDINGS_PER_WORKER:
        raise WorkerFailure(
            f"{name} worker returned {len(findings)} findings, "
            f"over the limit of {MAX_FINDINGS_PER_WORKER}"
        )
    for finding in findings:
        if not isinstance(finding, Finding):
            raise WorkerFailure(f"{name} worker returned a non-finding handoff")
        if finding.worker != name:
            raise WorkerFailure(
                f"{name} worker returned a finding labelled {finding.worker}"
            )
    return findings


def _call(name: str, fn: WorkerFn, case: ClaimCase, timeout: float | None):
    if timeout is None:
        return fn(case)
    # The worker runs in its own thread so a slow worker cannot hold
    # the case open. A timed-out thread is left to finish on its own;
    # workers are pure functions of the case, so it cannot corrupt
    # state, and the retry uses a fresh call.
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"{name}-worker")
    try:
        return pool.submit(fn, case).result(timeout=timeout)
    except FutureTimeout as exc:
        raise WorkerFailure(f"{name} worker timed out after {timeout:.2f}s") from exc
    finally:
        pool.shutdown(wait=False)


def run_worker(
    name: str,
    fn: WorkerFn,
    case: ClaimCase,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    timeout_seconds: float | None = DEFAULT_TIMEOUT_SECONDS,
) -> WorkerOutcome:
    """Run one worker with retries and turn failure into a finding."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    audit: list[str] = []
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            findings = _validate(name, _call(name, fn, case, timeout_seconds))
        except Exception as exc:  # contained on purpose, see module docstring
            last_error = exc
            logger.warning(
                "worker attempt failed: worker=%s attempt=%d error=%s",
                name,
                attempt,
                type(exc).__name__,
            )
            if attempt < max_attempts:
                audit.append(
                    f"{name} worker failed on attempt {attempt} "
                    f"({type(exc).__name__}), retrying"
                )
            continue
        if attempt > 1:
            audit.append(f"{name} worker recovered on attempt {attempt}")
        signals = ", ".join(f.signal for f in findings)
        audit.append(f"{name} worker: {signals}")
        return WorkerOutcome(
            findings=findings,
            attempts=attempt,
            recovered=attempt > 1,
            audit=tuple(audit),
        )

    critical = name in CRITICAL_WORKERS
    audit.append(
        f"{name} worker failed after {max_attempts} attempts "
        f"({type(last_error).__name__}), "
        + ("escalating to a human" if critical else "continuing degraded")
    )
    logger.error(
        "worker failed permanently: worker=%s critical=%s", name, critical
    )
    finding = Finding(
        worker=name,
        signal="critical_worker_failed" if critical else "worker_failed_degraded",
        severity=Severity.CRITICAL if critical else Severity.HIGH,
        evidence=(
            f"{name} checks could not be completed after "
            f"{max_attempts} attempts, so this case "
            + (
                "needs a human to check them manually"
                if critical
                else "was judged without them and is flagged degraded"
            )
        ),
        confidence=1.0,
        hard_rule=critical,
    )
    return WorkerOutcome(
        findings=[finding],
        attempts=max_attempts,
        recovered=False,
        audit=tuple(audit),
    )


def make_flaky_worker(fn: WorkerFn, fail_times: int) -> WorkerFn:
    """Wrap a worker so it raises on its first calls, for failure demos.

    This is how failure injection is shown in the demo and tests: the
    real worker still produces the findings once it stops failing.
    """
    calls = {"count": 0}

    def flaky(case: ClaimCase) -> list[Finding]:
        calls["count"] += 1
        if calls["count"] <= fail_times:
            raise RuntimeError("injected worker failure")
        return fn(case)

    return flaky


def make_failing_worker() -> WorkerFn:
    """A worker that always fails, for failure demos and tests."""

    def failing(case: ClaimCase) -> list[Finding]:
        raise RuntimeError("injected worker failure")

    return failing
