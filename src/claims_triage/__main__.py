"""Command line demo: run the sample cases through the pipeline.

Escalated cases pause at the human gate. In this demo a named demo
reviewer resumes them, which stands in for a real reviewer interface.
The last two runs inject worker failures into the real graph: one
worker fails once and recovers on retry, and one critical worker
fails permanently and escalates the case to a human.
"""

from __future__ import annotations

import logging

from .graph import build_graph, resume_case, run_case
from .resilience import make_failing_worker, make_flaky_worker
from .samples import SAMPLE_CASES, clean_motor_case
from .workers import WORKERS


def _show(graph, case) -> None:
    result = run_case(graph, case)
    print(f"\n{case.case_id}: {case.claim_type.value}, amount {case.amount:.2f}")
    for line in result.get("audit_log", []):
        if not line.startswith("final status"):
            print(f"  {line}")
    judgement = result["judgement"]
    print(f"  judge rationale: {judgement.rationale}")
    if judgement.degraded_workers:
        print(f"  degraded, missing checks: {', '.join(judgement.degraded_workers)}")
    if "__interrupt__" not in result:
        print(f"  final status: {result['final_status']}")
    else:
        print("  paused for human approval, demo reviewer rejects the case")
        result = resume_case(graph, case.case_id, "reject", "demo-reviewer")
        for line in result.get("audit_log", [])[-2:]:
            print(f"  {line}")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="  log: %(message)s")
    graph = build_graph()
    for make_case in SAMPLE_CASES:
        _show(graph, make_case())

    print("\nFailure injection, history worker fails once then recovers:")
    flaky = build_graph(
        worker_overrides={"history": make_flaky_worker(WORKERS["history"], 1)}
    )
    _show(flaky, clean_motor_case())

    print("\nFailure injection, coverage worker fails permanently:")
    failing = build_graph(worker_overrides={"coverage": make_failing_worker()})
    _show(failing, clean_motor_case())


if __name__ == "__main__":
    main()
