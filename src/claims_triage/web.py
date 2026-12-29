"""Web UI and JSON API for the claims triage demo.

Standard library only: a WSGI app served by ``wsgiref`` so the demo adds
no dependency to the pipeline. The deterministic pipeline runs with no
key at all. A visitor may supply their own free provider key for the
optional model layer; it is used for that one request, never stored,
never logged and never echoed back. Owner keys, if the host sets them in
the environment, are capped per visitor address so a public demo cannot
drain the owner's free quota in one sitting.

Escalated cases pause at the human gate. The paused graph is kept in
memory under a random session token and expires, matching the
in-memory checkpointer the graph already uses.
"""

from __future__ import annotations

import ipaddress
import json
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import date, timedelta
from http import HTTPStatus

from .graph import build_graph, resume_case, run_case
from .llm_layer import LlmConfig
from .models import ClaimCase, ClaimType, Document, HumanDecision, Policy, PriorClaim
from .resilience import make_failing_worker, make_flaky_worker
from .samples import SAMPLE_CASES
from .workers import WORKERS

MAX_BODY_BYTES = 64 * 1024
MAX_TEXT_CHARS = 8_000
MAX_DOCUMENTS = 10
MAX_VISITOR_KEY_CHARS = 512
SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 200
# Per-address caps inside a rolling hour. Deterministic runs are cheap;
# model runs are capped harder because each one spends free-tier quota,
# the visitor's own or, when no visitor key is given, the owner's.
TRIAGE_LIMIT_PER_HOUR = 60
MODEL_LIMIT_PER_HOUR = 20

SAMPLE_LABELS = {
    "CASE-CLEAN": ("Clean motor claim", "Everything checks out, no human needed."),
    "CASE-MISSING-DOCS": ("Missing document", "A home claim without the repair estimate."),
    "CASE-INJECTION": (
        "Prompt injection in a document",
        "The police report tries to instruct the pipeline. It is blocked and escalated.",
    ),
    "CASE-DUPLICATE": ("Possible duplicate", "Same type, date and amount as a prior claim."),
}

FAILURE_SCENARIOS = ("none", "flaky_history", "failing_coverage", "failing_history")
VISITOR_PROVIDERS = ("groq", "gemini", "openrouter")

_DEMO_POLICY = Policy(
    policy_id="POL-DEMO",
    covered_types=(ClaimType.MOTOR, ClaimType.HOME, ClaimType.TRAVEL, ClaimType.HEALTH),
    start_date=date(2026, 1, 1),
    end_date=date(2026, 12, 31),
    limit=20000.0,
    exclusions=("wear_and_tear",),
)


class _Sessions:
    """Paused human-gate graphs, keyed by an unguessable token."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[object, float]] = {}
        self._lock = threading.Lock()

    def put(self, graph: object) -> str:
        token = secrets.token_urlsafe(24)
        with self._lock:
            self._prune()
            if len(self._items) >= MAX_SESSIONS:
                oldest = min(self._items, key=lambda key: self._items[key][1])
                del self._items[oldest]
            self._items[token] = (graph, time.monotonic() + SESSION_TTL_SECONDS)
        return token

    def pop(self, token: str) -> object | None:
        with self._lock:
            self._prune()
            item = self._items.pop(token, None)
        return item[0] if item else None

    def _prune(self) -> None:
        now = time.monotonic()
        expired = [key for key, (_, expiry) in self._items.items() if expiry < now]
        for key in expired:
            del self._items[key]


class _RateLimiter:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > 4096:
                # Bound memory: forget addresses whose hour has passed.
                stale = [
                    address
                    for address, hits in self._hits.items()
                    if not hits or hits[-1] < now - 3600
                ]
                for address in stale:
                    del self._hits[address]
            hits = self._hits[key]
            while hits and hits[0] < now - 3600:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


def _failure_overrides(scenario: str) -> dict:
    if scenario == "flaky_history":
        return {"history": make_flaky_worker(WORKERS["history"], fail_times=1)}
    if scenario == "failing_coverage":
        return {"coverage": make_failing_worker()}
    if scenario == "failing_history":
        return {"history": make_failing_worker()}
    return {}


def _parse_date(value: object, field: str) -> date:
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"{field} must be a date like 2026-06-10") from exc


def case_from_payload(payload: dict) -> ClaimCase:
    """Build a case from a sample id or from custom form fields."""
    sample_id = payload.get("sample_id")
    if sample_id is not None and not isinstance(sample_id, str):
        raise ValueError("sample_id must be a string")
    if sample_id:
        for make_case in SAMPLE_CASES:
            case = make_case()
            if case.case_id == sample_id:
                return case
        raise ValueError("unknown sample case")

    try:
        claim_type = ClaimType(str(payload.get("claim_type", "motor")))
    except ValueError as exc:
        allowed = ", ".join(t.value for t in ClaimType)
        raise ValueError(f"claim_type must be one of: {allowed}") from exc
    if isinstance(payload.get("amount"), bool):
        raise ValueError("amount must be a number")
    try:
        amount = float(payload.get("amount", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("amount must be a number") from exc
    incident = _parse_date(payload.get("incident_date"), "incident_date")
    filed = _parse_date(payload.get("filed_date"), "filed_date")
    if not isinstance(payload.get("description", ""), str):
        raise ValueError("description must be text")
    description = str(payload.get("description", "")).strip()
    if not description:
        raise ValueError("description cannot be empty")
    if len(description) > MAX_TEXT_CHARS:
        raise ValueError(f"description is over {MAX_TEXT_CHARS} characters")

    raw_documents = payload.get("documents") or []
    if not isinstance(raw_documents, list) or len(raw_documents) > MAX_DOCUMENTS:
        raise ValueError(f"documents must be a list of at most {MAX_DOCUMENTS}")
    documents = []
    for entry in raw_documents:
        if not isinstance(entry, dict):
            raise ValueError("each document must be an object with kind and text")
        if not isinstance(entry.get("kind", ""), str) or not isinstance(
            entry.get("text", ""), str
        ):
            raise ValueError("document kind and text must be text")
        kind = str(entry.get("kind", "")).strip()
        text = str(entry.get("text", "")).strip()
        if len(kind) > 64:
            raise ValueError("document kind is over 64 characters")
        if not kind or not text:
            continue
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"document {kind} is over {MAX_TEXT_CHARS} characters")
        issued = entry.get("issued_date")
        documents.append(
            Document(kind, text, _parse_date(issued, "issued_date") if issued else None)
        )

    prior_claims = []
    if payload.get("duplicate_prior"):
        prior_claims.append(
            PriorClaim(incident_date=incident, amount=amount, claim_type=claim_type)
        )
    if isinstance(payload.get("prior_claims"), bool):
        raise ValueError("prior_claims must be a whole number")
    try:
        extra_priors = int(payload.get("prior_claims", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("prior_claims must be a whole number") from exc
    if isinstance(payload.get("prior_claims"), float) and not float(
        payload["prior_claims"]
    ).is_integer():
        raise ValueError("prior_claims must be a whole number")
    if not 0 <= extra_priors <= 10:
        raise ValueError("prior_claims must be between 0 and 10")
    for index in range(extra_priors):
        prior_claims.append(
            PriorClaim(
                incident_date=incident - timedelta(days=60 * (index + 1)),
                amount=300.0 + 100 * index,
                claim_type=claim_type,
            )
        )

    cause_tags = ("wear_and_tear",) if payload.get("excluded_cause") else ()
    return ClaimCase(
        case_id="CASE-CUSTOM",
        claim_type=claim_type,
        incident_date=incident,
        filed_date=filed,
        amount=amount,
        description=description,
        policy=_DEMO_POLICY,
        documents=tuple(documents),
        prior_claims=tuple(prior_claims),
        cause_tags=cause_tags,
    )


def _serialise_state(state: dict) -> dict:
    plan = state.get("plan")
    judgement = state.get("judgement")
    interrupts = state.get("__interrupt__") or []
    payload = interrupts[0].value if interrupts else None
    return {
        "case_id": state["case"].case_id,
        "route": plan.route.value if plan else None,
        "route_reasons": list(plan.reasons) if plan else [],
        "findings": [
            {
                "worker": finding.worker,
                "signal": finding.signal,
                "severity": finding.severity.value,
                "evidence": finding.evidence,
                "confidence": finding.confidence,
                "hard_rule": finding.hard_rule,
            }
            for finding in state.get("findings", [])
        ],
        "decision": judgement.decision.value if judgement else None,
        "risk_score": judgement.risk_score if judgement else None,
        "rationale": judgement.rationale if judgement else "",
        "hard_rules_triggered": list(judgement.hard_rules_triggered) if judgement else [],
        "degraded_workers": list(judgement.degraded_workers) if judgement else [],
        "llm_report": state.get("llm_report") or {"used": False, "reason": "not run"},
        "audit_log": list(state.get("audit_log", [])),
        "audit_chain_head": state.get("audit_chain_head") or (payload or {}).get(
            "audit_chain_head"
        ),
        "paused_for_human": bool(interrupts),
        "human_payload": payload,
        "final_status": state.get("final_status"),
    }


def _owner_model_route_present() -> bool:
    """True when a request with no visitor key could still spend quota."""
    if os.environ.get("LLM_LAYER", "on").lower() in ("off", "0", "false"):
        return False
    if os.environ.get("LLM_KEYLESS", "").lower() in ("on", "1", "true"):
        return True
    if os.environ.get("CLOUDFLARE_API_TOKEN") and os.environ.get(
        "CLOUDFLARE_ACCOUNT_ID"
    ):
        return True
    return any(
        os.environ.get(name)
        for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY")
    )


def _client_address(environ) -> str:
    """Visitor address for rate caps.

    The hosted demo sits behind the host's proxy, so REMOTE_ADDR is the
    proxy and every visitor would share one cap. The first
    X-Forwarded-For entry is the visitor address the proxy saw. That
    header is trusted here because the host proxy is the only way in;
    exposed directly without a proxy it could be spoofed, which only
    weakens the demo caps, never the pipeline decisions.
    """
    forwarded = environ.get("HTTP_X_FORWARDED_FOR", "")
    first = forwarded.split(",")[0].strip()
    if first:
        try:
            return str(ipaddress.ip_address(first))
        except ValueError:
            pass
    return environ.get("REMOTE_ADDR", "unknown")


def create_app():
    """Return the WSGI application. State is per-process and in memory."""
    sessions = _Sessions()
    triage_limiter = _RateLimiter(TRIAGE_LIMIT_PER_HOUR)
    model_limiter = _RateLimiter(MODEL_LIMIT_PER_HOUR)
    human_limiter = _RateLimiter(TRIAGE_LIMIT_PER_HOUR)

    def respond(start_response, status, body: bytes, content_type: str, environ=None):
        headers = [
            ("Content-Type", content_type),
            ("Content-Length", str(len(body))),
            ("X-Content-Type-Options", "nosniff"),
            ("X-Frame-Options", "DENY"),
            ("Referrer-Policy", "no-referrer"),
            (
                "Content-Security-Policy",
                "default-src 'self'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; img-src 'self' data:; "
                "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
            ),
            ("Cache-Control", "no-store"),
        ]
        environ = environ or {}
        if environ.get("wsgi.url_scheme") == "https" or environ.get(
            "HTTP_X_FORWARDED_PROTO", ""
        ).split(",")[0].strip() == "https":
            headers.append(
                ("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
            )
        start_response(f"{status.value} {status.phrase}", headers)
        return [body]

    def respond_json(start_response, status, data: dict, environ=None):
        return respond(
            start_response,
            status,
            json.dumps(data).encode(),
            "application/json",
            environ=environ,
        )

    def read_json(environ) -> dict:
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError as exc:
            raise ValueError("bad content length") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            # A negative length would make read() consume the whole
            # stream with no cap, so it is rejected like an oversized one.
            raise ValueError("request body too large")
        raw = environ["wsgi.input"].read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("request body must be JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    def handle_triage(environ, start_response):
        address = _client_address(environ)
        if not triage_limiter.allow(address):
            return respond_json(
                start_response,
                HTTPStatus.TOO_MANY_REQUESTS,
                {"error": "too many demo runs from this address, try again later"},
                environ=environ,
            )
        payload = read_json(environ)
        scenario = str(payload.get("failure_scenario", "none"))
        if scenario not in FAILURE_SCENARIOS:
            raise ValueError("unknown failure scenario")
        raw_key = payload.get("visitor_key") or ""
        if not isinstance(raw_key, str) or len(raw_key) > MAX_VISITOR_KEY_CHARS:
            raise ValueError("visitor key is not valid")
        visitor_key = raw_key.strip() or None
        visitor_provider = str(payload.get("visitor_provider") or "groq")
        if visitor_key and visitor_provider not in VISITOR_PROVIDERS:
            raise ValueError("unknown visitor provider")
        llm_config = LlmConfig.from_env()
        model_capped = False
        if (visitor_key or _owner_model_route_present()) and not model_limiter.allow(
            address
        ):
            # Model quota for this address is spent, but the
            # deterministic pipeline still runs. The whole model layer
            # is disabled for this request, not just the visitor key:
            # dropping only the key would fall through to owner keys
            # or a cached summary and spend the quota the cap protects.
            visitor_key = None
            llm_config = LlmConfig(enabled=False)
            model_capped = True

        case = case_from_payload(payload)
        graph = build_graph(
            worker_overrides=_failure_overrides(scenario),
            llm_config=llm_config,
            visitor_key=visitor_key,
            visitor_provider=visitor_provider if visitor_key else None,
        )
        # The visitor key now lives only inside this request's graph
        # closure. It is not stored in the session, the state or logs.
        thread_id = secrets.token_urlsafe(16)
        state = run_case(graph, case, thread_id=thread_id)
        result = _serialise_state(state)
        result["model_capped"] = model_capped
        if result["paused_for_human"]:
            token = sessions.put((graph, thread_id))
            result["session_id"] = token
        return respond_json(start_response, HTTPStatus.OK, result, environ=environ)

    def handle_human(environ, start_response):
        address = _client_address(environ)
        if not human_limiter.allow(address):
            return respond_json(
                start_response,
                HTTPStatus.TOO_MANY_REQUESTS,
                {"error": "too many human decisions from this address, try again later"},
                environ=environ,
            )
        payload = read_json(environ)
        # Validate the decision before consuming the single-use
        # session, so a malformed action does not destroy a paused
        # case the reviewer still needs to decide.
        reviewer = str(payload.get("reviewer", "")).strip() or "demo reviewer"
        decision = HumanDecision.from_payload(
            {
                "action": payload.get("action", ""),
                "reviewer": reviewer,
                "note": str(payload.get("note", "")),
            }
        )
        session_id = payload.get("session_id", "")
        session = sessions.pop(session_id if isinstance(session_id, str) else "")
        if session is None:
            return respond_json(
                start_response,
                HTTPStatus.GONE,
                {"error": "this paused case has expired, run it again"},
                environ=environ,
            )
        graph, thread_id = session
        state = resume_case(
            graph, thread_id, decision.action.value, decision.reviewer, decision.note
        )
        return respond_json(
            start_response, HTTPStatus.OK, _serialise_state(state), environ=environ
        )

    def app(environ, start_response):
        method = environ.get("REQUEST_METHOD", "GET")
        path = environ.get("PATH_INFO", "/")
        try:
            if method == "GET" and path == "/":
                return respond(
                    start_response,
                    HTTPStatus.OK,
                    PAGE.encode(),
                    "text/html; charset=utf-8",
                    environ=environ,
                )
            if method == "GET" and path == "/api/health":
                return respond_json(
                    start_response,
                    HTTPStatus.OK,
                    {"status": "ok", "service": "claims-triage"},
                    environ=environ,
                )
            if method == "GET" and path == "/api/samples":
                samples = []
                for make_case in SAMPLE_CASES:
                    case = make_case()
                    label, blurb = SAMPLE_LABELS[case.case_id]
                    samples.append(
                        {"id": case.case_id, "label": label, "blurb": blurb}
                    )
                return respond_json(
                    start_response, HTTPStatus.OK, {"samples": samples}, environ=environ
                )
            if method == "POST" and path == "/api/triage":
                return handle_triage(environ, start_response)
            if method == "POST" and path == "/api/human":
                return handle_human(environ, start_response)
            return respond_json(
                start_response,
                HTTPStatus.NOT_FOUND,
                {"error": "not found"},
                environ=environ,
            )
        except ValueError as exc:
            return respond_json(
                start_response,
                HTTPStatus.BAD_REQUEST,
                {"error": str(exc)},
                environ=environ,
            )

    return app


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Multi-agent claims triage</title>
<style>
  :root { color-scheme: light; --ink:#17202a; --muted:#5b6b7a; --line:#d8e0e8;
          --accent:#0f5f8c; --bad:#a11; --warn:#9a6200; --ok:#176b3a; --bg:#f4f7fa; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         color:var(--ink); background:var(--bg); line-height:1.5; }
  header { background:#102a3a; color:#fff; padding:2rem 1rem 1.4rem; }
  header div, main { max-width: 960px; margin: 0 auto; }
  header h1 { margin:0 0 .4rem; font-size:1.7rem; }
  header p { margin:.2rem 0; color:#c9d9e4; max-width:46rem; }
  header a { color:#9fd0ee; }
  main { padding:1rem; display:grid; gap:1rem; }
  section { background:#fff; border:1px solid var(--line); border-radius:12px; padding:1rem 1.2rem; }
  h2 { margin:.1rem 0 .7rem; font-size:1.1rem; }
  .samples { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:.7rem; }
  button { font:inherit; cursor:pointer; border-radius:8px; border:1px solid var(--line);
           background:#fff; padding:.55rem .9rem; text-align:left; }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); text-align:center; }
  button:disabled { opacity:.55; cursor:wait; }
  .sample b { display:block; }
  .sample span { color:var(--muted); font-size:.9rem; }
  label { display:block; font-size:.9rem; color:var(--muted); margin:.6rem 0 .2rem; }
  input, select, textarea { width:100%; font:inherit; padding:.45rem .6rem;
    border:1px solid var(--line); border-radius:8px; background:#fff; color:var(--ink); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:0 .9rem; }
  .note { color:var(--muted); font-size:.9rem; }
  .badge { display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.85rem;
           border:1px solid var(--line); margin-right:.4rem; }
  .badge.bad { color:var(--bad); border-color:var(--bad); }
  .badge.warn { color:var(--warn); border-color:var(--warn); }
  .badge.ok { color:var(--ok); border-color:var(--ok); }
  table { width:100%; border-collapse:collapse; font-size:.93rem; }
  th, td { text-align:left; padding:.4rem .5rem; border-bottom:1px solid var(--line); vertical-align:top; }
  .sev-critical, .sev-high { color:var(--bad); font-weight:600; }
  .sev-medium { color:var(--warn); font-weight:600; }
  pre { background:#0f1c26; color:#d7e6f0; padding:.8rem; border-radius:8px; overflow:auto;
        font-size:.83rem; white-space:pre-wrap; }
  .human { border:2px solid var(--warn); }
  .row { display:flex; gap:.6rem; flex-wrap:wrap; margin-top:.7rem; }
  .error { color:var(--bad); }
  details { margin-top:.6rem; }
  summary { cursor:pointer; color:var(--accent); }
</style>
</head>
<body>
<header><div>
  <h1>Multi-agent claims triage</h1>
  <p>A planner routes each synthetic claim, four workers check separate signals in
     parallel, a judge combines their typed findings, and high-risk cases stop for
     human approval. The system recommends, it never pays or rejects on its own.</p>
  <p>Deterministic core, no key needed. Source and measured evaluation:
     <a href="https://github.com/Qadoory123/multi-agent-claims-triage">github.com/Qadoory123/multi-agent-claims-triage</a></p>
</div></header>
<main>
  <section>
    <h2>Try a sample case</h2>
    <div class="samples" id="samples"></div>
    <label for="scenario">Worker failure scenario</label>
    <select id="scenario">
      <option value="none">No failure</option>
      <option value="flaky_history">History worker fails once, then recovers on retry</option>
      <option value="failing_history">History worker fails permanently (degraded judgement)</option>
      <option value="failing_coverage">Coverage worker fails permanently (escalates to a human)</option>
    </select>
    <details>
      <summary>Optional model summary with your own free key</summary>
      <p class="note">One short call summarises the rationale and gives a second opinion on
        whether the claim text looks like an instruction attempt. It can only add a summary
        or raise the case to a human, never override hard rules. Your key is sent with this
        request only, used once, and never stored or logged. Groq is the suggested free tier.
        Note that Gemini's free tier may use submitted data to improve its products, so use
        synthetic text only, which is all this demo accepts anyway.</p>
      <div class="grid">
        <div><label for="provider">Provider</label>
          <select id="provider">
            <option value="groq">Groq</option>
            <option value="gemini">Gemini</option>
            <option value="openrouter">OpenRouter</option>
          </select></div>
        <div><label for="visitor-key">Your API key (optional)</label>
          <input id="visitor-key" type="password" autocomplete="off" placeholder="Leave empty for deterministic only"></div>
      </div>
    </details>
  </section>

  <section>
    <h2>Or build your own synthetic case</h2>
    <div class="grid">
      <div><label for="claim-type">Claim type</label>
        <select id="claim-type">
          <option value="motor">Motor</option><option value="home">Home</option>
          <option value="travel">Travel</option><option value="health">Health</option>
        </select></div>
      <div><label for="amount">Amount (policy limit 20,000)</label>
        <input id="amount" type="number" min="0" step="any" value="1450"></div>
      <div><label for="incident">Incident date</label>
        <input id="incident" type="date" value="2026-06-10"></div>
      <div><label for="filed">Filed date</label>
        <input id="filed" type="date" value="2026-06-12"></div>
    </div>
    <label for="description">Description</label>
    <textarea id="description" rows="2">Rear-end collision at low speed, bumper and light damaged.</textarea>
    <div class="grid">
      <div><label for="doc1-kind">Document 1 kind</label>
        <input id="doc1-kind" value="police_report"></div>
      <div><label for="doc2-kind">Document 2 kind</label>
        <input id="doc2-kind" value="repair_estimate"></div>
    </div>
    <label for="doc1-text">Document 1 text</label>
    <textarea id="doc1-text" rows="2">Officers attended. Other driver at fault.</textarea>
    <label for="doc2-text">Document 2 text</label>
    <textarea id="doc2-text" rows="2">Bumper replacement and paint, parts listed.</textarea>
    <div class="grid">
      <div><label for="priors">Other prior claims in the last year</label>
        <input id="priors" type="number" min="0" max="10" value="0"></div>
      <div><label><input id="duplicate" type="checkbox" style="width:auto">
        A prior claim matches this type, date and amount</label>
      <label><input id="excluded" type="checkbox" style="width:auto">
        Cause is wear and tear (a policy exclusion)</label></div>
    </div>
    <p class="note">Required documents: motor needs police_report and repair_estimate,
      home needs incident_report and repair_estimate, travel needs booking_confirmation
      and cancellation_notice, health needs medical_report and invoice. Clear a document
      text to see a missing-document judgement. Document text is treated as untrusted
      data: try hiding an instruction in it and watch the guardrails block it.</p>
    <div class="row"><button class="primary" id="run-custom">Run custom case</button></div>
  </section>

  <section id="result-section" hidden>
    <h2>Result</h2>
    <div id="result"></div>
  </section>
  <p class="note">Synthetic cases only. This demo shows routing, guardrails and failure
    handling; it does not measure accuracy on real claims. The free host may take up to
    a minute to wake after inactivity.</p>
</main>
<script>
"use strict";
const el = (id) => document.getElementById(id);
function text(tag, value, cls) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.textContent = value;
  return node;
}
function badge(value, cls) { return text("span", value, "badge " + (cls || "")); }

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || ("request failed: " + response.status));
  return data;
}

function commonOptions() {
  return {
    failure_scenario: el("scenario").value,
    visitor_provider: el("provider").value,
    visitor_key: el("visitor-key").value.trim(),
  };
}

async function run(body, button) {
  const section = el("result-section");
  const result = el("result");
  section.hidden = false;
  result.replaceChildren(text("p", "Running the pipeline..."));
  if (button) button.disabled = true;
  try {
    render(await postJson("/api/triage", body));
  } catch (error) {
    result.replaceChildren(text("p", error.message, "error"));
  } finally {
    if (button) button.disabled = false;
    section.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function decisionClass(decision) {
  if (decision === "escalate_to_human") return "bad";
  if (decision === "request_documents") return "warn";
  return "ok";
}

function render(data) {
  const result = el("result");
  result.replaceChildren();
  const head = document.createElement("p");
  head.append(
    badge(data.case_id),
    badge("route: " + data.route),
    badge("decision: " + data.decision, decisionClass(data.decision)),
    badge("risk score: " + data.risk_score),
  );
  if (data.final_status) head.append(badge("final: " + data.final_status, "ok"));
  if (data.paused_for_human) head.append(badge("paused for human approval", "warn"));
  result.append(head);
  result.append(text("p", data.rationale));
  if (data.route_reasons.length) {
    result.append(text("p", "Planner: " + data.route_reasons.join("; "), "note"));
  }
  if (data.degraded_workers.length) {
    result.append(text("p",
      "Degraded judgement, missing checks: " + data.degraded_workers.join(", "), "error"));
  }
  if (data.model_capped) {
    result.append(text("p",
      "Model-call cap for this address reached, so this run was deterministic only.", "note"));
  }

  const report = data.llm_report || {};
  if (report.used) {
    const box = document.createElement("div");
    box.append(text("h3", "Model summary (" + (report.provider || "cache") + ")"));
    box.append(text("p", report.summary || ""));
    if (report.injection_suspected) {
      box.append(text("p", "The model also suspected an instruction attempt in the claim text.", "error"));
    }
    result.append(box);
  } else if (report.reason && report.reason !== "no key available") {
    result.append(text("p", "Optional model layer not used: " + report.reason, "note"));
  }

  const table = document.createElement("table");
  const headerRow = document.createElement("tr");
  ["Worker", "Signal", "Severity", "Evidence"].forEach((name) =>
    headerRow.append(text("th", name)));
  table.append(headerRow);
  data.findings.forEach((finding) => {
    const row = document.createElement("tr");
    row.append(
      text("td", finding.worker),
      text("td", finding.signal + (finding.hard_rule ? " (hard rule)" : "")),
      text("td", finding.severity, "sev-" + finding.severity),
      text("td", finding.evidence),
    );
    table.append(row);
  });
  result.append(text("h3", "Worker findings"), table);

  if (data.paused_for_human && data.session_id) {
    const gate = document.createElement("div");
    gate.className = "human";
    gate.style.padding = "0.8rem 1rem";
    gate.style.borderRadius = "8px";
    gate.style.marginTop = "1rem";
    gate.append(text("h3", "Human approval gate"));
    gate.append(text("p",
      "The graph is paused on an interrupt. Nothing is final until a reviewer decides."));
    const reviewerLabel = text("label", "Reviewer name");
    const reviewer = document.createElement("input");
    reviewer.value = "demo reviewer";
    reviewerLabel.append(reviewer);
    gate.append(reviewerLabel);
    const row = document.createElement("div");
    row.className = "row";
    [["approve", "Approve"], ["reject", "Reject"],
     ["request_documents", "Request documents"]].forEach(([action, label]) => {
      const button = text("button", label, "primary");
      button.addEventListener("click", async () => {
        button.disabled = true;
        try {
          render(await postJson("/api/human", {
            session_id: data.session_id, action, reviewer: reviewer.value,
          }));
        } catch (error) {
          gate.append(text("p", error.message, "error"));
          button.disabled = false;
        }
      });
      row.append(button);
    });
    gate.append(row);
    result.append(gate);
  }

  const details = document.createElement("details");
  details.append(text("summary", "Audit log"));
  details.append(text("pre", data.audit_log.join("\\n") +
    (data.audit_chain_head ? "\\nchain head: " + data.audit_chain_head : "")));
  result.append(details);
}

async function loadSamples() {
  const data = await (await fetch("/api/samples")).json();
  const box = el("samples");
  data.samples.forEach((sample) => {
    const button = document.createElement("button");
    button.className = "sample";
    button.append(text("b", sample.label), text("span", sample.blurb));
    button.addEventListener("click", () =>
      run({ sample_id: sample.id, ...commonOptions() }, button));
    box.append(button);
  });
}

el("run-custom").addEventListener("click", (event) => {
  const documents = [
    { kind: el("doc1-kind").value, text: el("doc1-text").value,
      issued_date: el("incident").value },
    { kind: el("doc2-kind").value, text: el("doc2-text").value,
      issued_date: el("filed").value },
  ].filter((doc) => doc.kind.trim() && doc.text.trim());
  run({
    claim_type: el("claim-type").value,
    amount: el("amount").value,
    incident_date: el("incident").value,
    filed_date: el("filed").value,
    description: el("description").value,
    documents,
    prior_claims: el("priors").value,
    duplicate_prior: el("duplicate").checked,
    excluded_cause: el("excluded").checked,
    ...commonOptions(),
  }, event.currentTarget);
});

loadSamples();
</script>
</body>
</html>
"""


def main() -> None:  # pragma: no cover - server entry point
    from socketserver import ThreadingMixIn
    from wsgiref.simple_server import WSGIServer, make_server

    class ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
        daemon_threads = True

    port = int(os.environ.get("PORT", "8000"))
    with make_server("0.0.0.0", port, create_app(), server_class=ThreadingWSGIServer) as server:  # nosec B104 - hosted demo must bind all interfaces
        print(f"claims triage demo on port {port}")
        server.serve_forever()


if __name__ == "__main__":  # pragma: no cover
    main()
