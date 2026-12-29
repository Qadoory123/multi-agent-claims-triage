"""Multi-agent claims triage pipeline.

Exports are loaded lazily so stdlib-only submodules such as
``claims_triage.external_data`` can be imported without the graph
dependencies installed. The external check script relies on that.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "ClaimCase": "models",
    "ClaimType": "models",
    "Decision": "models",
    "Document": "models",
    "GuardrailHit": "guardrails",
    "LlmConfig": "llm_layer",
    "LlmReport": "llm_layer",
    "Policy": "models",
    "PriorClaim": "models",
    "Route": "models",
    "apply_llm_layer": "llm_layer",
    "audit_chain_head": "audit",
    "build_audit_chain": "audit",
    "build_graph": "graph",
    "classifier_score": "injection_classifier",
    "make_failing_worker": "resilience",
    "make_flaky_worker": "resilience",
    "resume_case": "graph",
    "run_case": "graph",
    "scan_text": "guardrails",
    "verify_audit_chain": "audit",
    "wrap_untrusted": "guardrails",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f".{module_name}", __name__)
    return getattr(module, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
