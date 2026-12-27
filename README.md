# Multi-agent claims triage

A multi-agent pipeline for insurance claims triage, built with LangGraph.
A planner routes each case, four workers check separate signals in
parallel, a judge combines their typed findings, and high-risk cases stop
for human approval before any recommendation is final. The system
recommends, it never pays, rejects or contacts a claimant on its own.

Status: in progress. The core pipeline works and is tested. Evaluation on
a measured case set and a live demo are not built yet, so there are no
accuracy results to report at this stage. The design and the checks
behind it are documented in [docs/design.md](docs/design.md).

## How it works

```text
case
  |
  v
planner -------- routes as fast_track, standard or complex by amount
  |              band, documents present and claim history
  |
  +--> coverage worker ------ policy active, claim type covered, exclusions
  +--> history worker ------- duplicate claims, recent claim frequency
  +--> document worker ------ completeness, date consistency,
  |                           prompt injection detection
  +--> amount worker -------- amount against limit and typical range
  |
  v
judge ------------ combines findings, applies hard rules, decides:
                   recommend approve, request documents, or escalate
  |
  +-- low risk --> final recommendation with rationale
  |
  +-- hard rule or high risk score
        |
        v
      human approval gate (graph interrupt, resumes with the decision)
```

- Typed handoffs. Every worker returns the same finding shape: worker,
  signal, severity, evidence and confidence. The judge never parses free
  text from workers.
- Hard rules beat scores. An incident outside the policy period, an
  uncovered claim type, an excluded cause, an amount over the limit, a
  possible duplicate or a detected prompt injection always escalates to a
  human, whatever the total risk score.
- Route-aware thresholds. Complex cases escalate on weaker evidence than
  fast-track cases.
- Human gate. Escalated cases pause on a LangGraph interrupt with the
  findings and rationale. Nothing is final until a named reviewer resumes
  the graph with approve, reject or request documents.
- Audit log. Every node appends to a per-case audit log in the graph
  state.

## Design choices in short

- The core pipeline is deterministic and needs no API key. It runs free,
  gives the same output for the same case, and can be evaluated
  reproducibly.
- An optional language model step can summarise the judge rationale. It is
  limited to one call per case, it cannot override the hard rules, and the
  pipeline falls back to the deterministic rationale when no key is set or
  the free quota is exhausted. The reasoning and the free-tier limits
  behind this are in [docs/design.md](docs/design.md).
- Cases are synthetic. No real claims, no personal data, and no external
  dataset licence to depend on.
- Document text is treated as untrusted data. Instructions hidden in a
  claim document are detected, logged and ignored, never followed.

## How to run

Requires Python 3.11 or newer. No API key is needed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m claims_triage
pytest -q
```

The demo runs four hand-written synthetic cases: a clean motor claim, a
home claim missing a document, a claim whose document contains a prompt
injection attempt, and a possible duplicate claim. The last two pause at
the human gate and a demo reviewer resumes them.

Example output for the injection case:

```text
CASE-INJECTION: motor, amount 980.00
  planner routed case as fast_track: amount is 5% of the policy limit, no prior claims
  amount worker: amount_plausible
  coverage worker: covered
  document worker: prompt_injection_detected
  history worker: no_history_concern
  judge decided escalate_to_human (risk score 10)
  judge rationale: Escalated to a human because a hard rule was triggered: prompt_injection_detected.
  paused for human approval, demo reviewer rejects the case
  human reviewer demo-reviewer chose reject
  final status: rejected_by_human
```

## Limitations

Synthetic cases measure whether the pipeline detects the signals it was
built to check and routes cases correctly. They do not measure accuracy
on real insurance claims, and no such claim is made here. Typical amount
ranges in the amount worker are illustrative bands for the synthetic
cases, not market statistics. Paused human-approval state is checkpointed
in memory, so it survives only for the process lifetime.
