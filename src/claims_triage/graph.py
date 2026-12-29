"""LangGraph wiring: planner, parallel workers, judge, human gate.

The graph pauses at the human approval gate with a LangGraph interrupt
whenever the judge escalates. Nothing is final for an escalated case until
a human resumes the graph with a decision. Low-risk cases finish without
pausing. State is checkpointed in memory, which suits a demo session; a
deployment would swap in a persistent checkpointer.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .audit import audit_chain_head
from .judge import judge_case
from .llm_layer import LlmConfig, LlmReport, apply_llm_layer
from .models import (
    ClaimCase,
    ClaimType,
    Decision,
    Document,
    Finding,
    HumanAction,
    HumanDecision,
    Judgement,
    Plan,
    Policy,
    PriorClaim,
    Route,
    Severity,
)
from .planner import plan_case
from .resilience import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_TIMEOUT_SECONDS,
    WorkerFn,
    run_worker,
)
from .workers import WORKERS


class TriageState(TypedDict, total=False):
    case: ClaimCase
    plan: Plan
    findings: Annotated[list[Finding], operator.add]
    judgement: Judgement
    human_decision: HumanDecision
    final_status: str
    audit_log: Annotated[list[str], operator.add]
    # Hash-chain head over the finished audit log, set at finalise so a
    # stored log can later be checked for edits against this value.
    audit_chain_head: str
    # Optional model layer report as a plain dict, empty when off.
    llm_report: dict


def _planner_node(state: TriageState) -> TriageState:
    plan = plan_case(state["case"])
    return {
        "plan": plan,
        "audit_log": [f"planner routed case as {plan.route.value}: {'; '.join(plan.reasons)}"],
    }


def _make_worker_node(
    name: str,
    fn: WorkerFn,
    max_attempts: int,
    timeout_seconds: float | None,
):
    def node(state: TriageState) -> TriageState:
        # Failure is contained here: a worker that raises, times out or
        # returns a malformed handoff is retried once, then reported
        # to the judge as a failure finding. It never kills the case.
        outcome = run_worker(
            name,
            fn,
            state["case"],
            max_attempts=max_attempts,
            timeout_seconds=timeout_seconds,
        )
        return {"findings": outcome.findings, "audit_log": list(outcome.audit)}

    return node


def _judge_node(state: TriageState) -> TriageState:
    judgement = judge_case(state["plan"].route, state.get("findings", []))
    return {
        "judgement": judgement,
        "audit_log": [
            f"judge decided {judgement.decision.value} "
            f"(risk score {judgement.risk_score})"
        ],
    }


def _make_llm_node(config: LlmConfig, visitor_key: str | None, visitor_provider: str | None):
    # Held in a one-item holder so the key can be dropped as soon as the
    # node has run: a graph paused at the human gate must not keep a
    # visitor key alive in its closure while it waits.
    key_holder = [visitor_key]

    def node(state: TriageState) -> TriageState:
        # Optional, one call at most, can only add a summary or raise
        # the case to a human. Any failure leaves the judgement as is.
        try:
            judgement, report = apply_llm_layer(
                state["case"],
                state["judgement"],
                state.get("findings", []),
                config=config,
                visitor_key=key_holder[0],
                visitor_provider=visitor_provider,
            )
        except Exception:  # the optional layer must never kill a case
            judgement = state["judgement"]
            report = LlmReport(used=False, reason="model layer error")
        finally:
            key_holder[0] = None
        entry = (
            f"optional model layer used via {report.provider or 'cache'}"
            if report.used
            else f"optional model layer not used ({report.reason})"
        )
        return {
            "judgement": judgement,
            "llm_report": {
                "used": report.used,
                "provider": report.provider,
                "cached": report.cached,
                "summary": report.summary,
                "injection_suspected": report.injection_suspected,
                "escalated_by_model": report.escalated_by_model,
                "reason": report.reason,
            },
            "audit_log": [entry],
        }

    return node


def _route_after_judge(state: TriageState) -> str:
    if state["judgement"].decision is Decision.ESCALATE_TO_HUMAN:
        return "human_gate"
    return "finalise"


def _human_gate_node(state: TriageState) -> TriageState:
    judgement = state["judgement"]
    payload = interrupt(
        {
            "case_id": state["case"].case_id,
            "decision": judgement.decision.value,
            "risk_score": judgement.risk_score,
            "rationale": judgement.rationale,
            "findings": [
                {
                    "worker": f.worker,
                    "signal": f.signal,
                    "severity": f.severity.value,
                    "evidence": f.evidence,
                }
                for f in state.get("findings", [])
            ],
            "degraded_workers": list(judgement.degraded_workers),
            # Head of the audit hash chain at pause time, so the log the
            # reviewer saw can be checked later for edits.
            "audit_chain_head": audit_chain_head(state.get("audit_log", [])),
            "allowed_actions": [a.value for a in HumanAction],
        }
    )
    decision = HumanDecision.from_payload(payload)
    return {
        "human_decision": decision,
        "audit_log": [f"human reviewer {decision.reviewer} chose {decision.action.value}"],
    }


def _finalise_node(state: TriageState) -> TriageState:
    human = state.get("human_decision")
    if human is not None:
        status = {
            HumanAction.APPROVE: "approved_by_human",
            HumanAction.REJECT: "rejected_by_human",
            HumanAction.REQUEST_DOCUMENTS: "documents_requested_by_human",
        }[human.action]
    elif state["judgement"].decision is Decision.REQUEST_DOCUMENTS:
        status = "documents_requested"
    else:
        status = "recommend_approve"
    final_entry = f"final status: {status}"
    return {
        "final_status": status,
        "audit_log": [final_entry],
        "audit_chain_head": audit_chain_head(
            [*state.get("audit_log", []), final_entry]
        ),
    }


def build_graph(
    checkpointer=None,
    worker_overrides: dict[str, WorkerFn] | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    timeout_seconds: float | None = DEFAULT_TIMEOUT_SECONDS,
    llm_config: LlmConfig | None = None,
    visitor_key: str | None = None,
    visitor_provider: str | None = None,
):
    """Build and compile the triage graph.

    Pass a checkpointer to control where paused state lives. The default
    is in-memory, so a paused case survives only for the process lifetime.
    ``worker_overrides`` replaces individual workers, which is how the
    demo and tests inject failures into the real graph instead of
    simulating them around it.
    """
    overrides = worker_overrides or {}
    unknown = sorted(set(overrides) - set(WORKERS))
    if unknown:
        raise ValueError(f"unknown workers in overrides: {', '.join(unknown)}")
    builder = StateGraph(TriageState)
    builder.add_node("planner", _planner_node)
    for name, default_fn in WORKERS.items():
        builder.add_node(
            f"{name}_worker",
            _make_worker_node(
                name,
                overrides.get(name, default_fn),
                max_attempts,
                timeout_seconds,
            ),
        )
    builder.add_node("judge", _judge_node)
    if llm_config is not None:
        builder.add_node(
            "llm_layer", _make_llm_node(llm_config, visitor_key, visitor_provider)
        )
    builder.add_node("human_gate", _human_gate_node)
    builder.add_node("finalise", _finalise_node)

    builder.add_edge(START, "planner")
    for name in WORKERS:
        builder.add_edge("planner", f"{name}_worker")
        builder.add_edge(f"{name}_worker", "judge")
    if llm_config is not None:
        builder.add_edge("judge", "llm_layer")
        builder.add_conditional_edges(
            "llm_layer",
            _route_after_judge,
            {"human_gate": "human_gate", "finalise": "finalise"},
        )
    else:
        builder.add_conditional_edges(
            "judge", _route_after_judge, {"human_gate": "human_gate", "finalise": "finalise"}
        )
    builder.add_edge("human_gate", "finalise")
    builder.add_edge("finalise", END)
    if checkpointer is None:
        # Register the pipeline's own types so checkpointing them is
        # explicit instead of relying on permissive deserialisation.
        allowed = [
            (cls.__module__, cls.__name__)
            for cls in (
                ClaimCase,
                ClaimType,
                Decision,
                Document,
                Finding,
                HumanAction,
                HumanDecision,
                Judgement,
                Plan,
                Policy,
                PriorClaim,
                Route,
                Severity,
            )
        ]
        checkpointer = InMemorySaver(
            serde=JsonPlusSerializer(allowed_msgpack_modules=allowed)
        )
    return builder.compile(checkpointer=checkpointer)


def run_case(graph, case: ClaimCase, thread_id: str | None = None) -> dict:
    """Run one case. Escalated cases return with an ``__interrupt__`` entry."""
    config = {"configurable": {"thread_id": thread_id or case.case_id}}
    return graph.invoke({"case": case}, config=config)


def resume_case(graph, case_id: str, action: str, reviewer: str, note: str = "") -> dict:
    """Resume a paused case with the human decision."""
    config = {"configurable": {"thread_id": case_id}}
    payload = {"action": action, "reviewer": reviewer, "note": note}
    return graph.invoke(Command(resume=payload), config=config)
