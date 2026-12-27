"""Command line demo: run the sample cases through the pipeline.

Escalated cases pause at the human gate. In this demo a named demo
reviewer resumes them, which stands in for a real reviewer interface.
"""

from __future__ import annotations

from .graph import build_graph, resume_case, run_case
from .samples import SAMPLE_CASES


def main() -> None:
    graph = build_graph()
    for make_case in SAMPLE_CASES:
        case = make_case()
        result = run_case(graph, case)
        print(f"\n{case.case_id}: {case.claim_type.value}, amount {case.amount:.2f}")
        for line in result.get("audit_log", []):
            if not line.startswith("final status"):
                print(f"  {line}")
        judgement = result["judgement"]
        print(f"  judge rationale: {judgement.rationale}")
        if "__interrupt__" not in result:
            print(f"  final status: {result['final_status']}")
        if "__interrupt__" in result:
            print("  paused for human approval, demo reviewer rejects the case")
            result = resume_case(graph, case.case_id, "reject", "demo-reviewer")
            for line in result.get("audit_log", [])[-2:]:
                print(f"  {line}")


if __name__ == "__main__":
    main()
