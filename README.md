# Multi-agent claims triage

**Live demo:** https://multi-agent-claims-triage.onrender.com
(free instance, so the first visit after inactivity can take up to a
minute to wake)

A multi-agent pipeline for insurance claims triage, built with LangGraph.
A planner routes each case, four workers check separate signals in
parallel, a judge combines their typed findings, and high-risk cases stop
for human approval before any recommendation is final. The system
recommends, it never pays, rejects or contacts a claimant on its own.

The pipeline is complete: planner, parallel workers, judge, human
approval gate, worker failure handling, two-layer prompt injection
guardrails, a hash-chained audit log and an optional language model
summary layer, with a web UI running the same pipeline in the browser.
It is tested (131 tests, 92% coverage, lint and security scan in CI)
and measured on a labelled synthetic case set (see Evaluation below).
The design and the checks behind it are documented in
[docs/design.md](docs/design.md).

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
  fast-track cases. Two or more distinct medium-or-higher concerns
  escalate on any route, even when their summed score sits under the
  route threshold, because stacked distinct concerns are what a
  human should look at.
- Human gate. Escalated cases pause on a LangGraph interrupt with the
  findings and rationale. Nothing is final until a named reviewer resumes
  the graph with approve, reject or request documents.
- Audit log. Every node appends to a per-case audit log in the graph
  state, and failures and blocked injections are also written to the
  standard Python log under `claims_triage`. The log is hash-chained:
  the human gate payload and the final state carry the chain head, so
  editing, deleting or reordering a stored entry is detectable by
  recomputing the chain.
- Failure handling. A worker that raises, times out or returns a
  malformed handoff is retried once. If it fails again, the failure
  becomes a typed finding instead of killing the case. Coverage and
  document checks are critical because they carry the hard rules, so
  their failure escalates to a human. History and amount failures
  degrade the judgement with a visible flag naming the missing checks,
  and complex cases escalate on that flag alone.
- Prompt injection guardrails, two layers. The case description and
  every document are scanned as untrusted text before the judge sees
  any finding. Patterns cover instruction overrides, role hijacks,
  decision manipulation, secrecy requests and delimiter breakouts,
  after normalising away zero-width characters, look-alike letters,
  spaced-out or punctuation-separated words, hyphens and simple
  leetspeak substitutions. Text the patterns do not flag is scored by a small
  local logistic-regression classifier over word unigrams and bigrams,
  trained on a combinatorial corpus of claim-domain attack phrasings
  and hard benign near-misses, with shipped weights and pure-Python
  inference: no model download, no API key, no extra dependency. A
  detection from either layer is a hard rule, it is logged by category
  and source only, and the matched text is never copied into findings
  or logs. Oversized text is scanned up to a cap and flagged as
  truncated instead of being silently skipped.

## Design choices in short

- The core pipeline is deterministic and needs no API key. It runs free,
  gives the same output for the same case, and can be evaluated
  reproducibly.
- An optional language model layer is built and off unless a key is set.
  At most one successful call per case summarises the rationale and
  gives a semantic second opinion on the claim text. It can only add a
  summary or raise a case to a human, never override hard rules, and
  any failure falls back to the deterministic judgement. Owner keys are
  tried in order so free tiers pool behind one interface, and repeats
  are cached. A visitor key is used per request, never stored, and
  goes only to the provider the visitor chose: a visitor-key request
  never falls back to owner keys, and a request with no key never
  receives a cached summary. Checked live on Groq
  (`openai/gpt-oss-20b`) on 29 December 2026 over four synthetic cases:
  every reply parsed, latency 0.76 to 1.25 s per call, 481 to 572 tokens
  per case, the injection case was flagged and no decision changed.
  That is a wiring check on a tiny sample, not a quality benchmark;
  method and limits are in
  [docs/research-real-data-and-llm.md](docs/research-real-data-and-llm.md).
- Cases are synthetic, with one real-data external check kept separate:
  on a real Spanish motor portfolio (105,555 policy-years, CC BY 4.0,
  doi:10.17632/5cxyb5fp4f.2), 18.6% of rows claim, median claim cost
  is 0.91 times premium with a heavy tail (p99 25.86), and contracts
  with two or more claims claim again next year 50.9% of the time,
  with period effects confounding the rest. Aggregates only, raw data
  never committed, run by `scripts/external_check.py`. Full method,
  limits and dataset research are in
  [docs/research-real-data-and-llm.md](docs/research-real-data-and-llm.md).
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

For the web UI, run `python -m claims_triage.web` and open
`http://localhost:8000`. It offers the four sample cases, a custom
synthetic case form, worker failure scenarios (flaky, degraded and
critical failure), the human approval gate as a real pause and resume,
and an optional visitor key field for the model summary. A visitor key
is used for that one request only and is never stored, logged or shown
back. The hosted demo runs the same app on a free instance that sleeps
when idle, so the first visit after a break can take up to a minute.

The demo runs four hand-written synthetic cases: a clean motor claim, a
home claim missing a document, a claim whose document contains a prompt
injection attempt, and a possible duplicate claim. The last two pause at
the human gate and a demo reviewer resumes them. It then injects worker
failures into the same graph: the history worker fails once and recovers
on retry, and the coverage worker fails permanently and escalates the
clean case to a human.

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

Example output when the coverage worker is forced to fail:

```text
  coverage worker failed on attempt 1 (RuntimeError), retrying
  coverage worker failed after 2 attempts (RuntimeError), escalating to a human
  judge decided escalate_to_human (risk score 10)
  degraded, missing checks: coverage
  paused for human approval, demo reviewer rejects the case
```

## Evaluation

Measured on 680 labelled synthetic cases generated from scenarios with
a held-out seed, plus separate adversarial and failure-injection sets.
Full method, figures and misses are in
[docs/evaluation.md](docs/evaluation.md), with machine-readable results
in [docs/evaluation-results.json](docs/evaluation-results.json).
Reproduce with `python -m claims_triage.evaluation`.

- Decision accuracy 100% (680 of 680), routing accuracy 100% against
  the planner specification. This is a post-fix rerun: the first run
  scored 97.8%, with all 15 misses being mixed-signal cases where two
  medium concerns scored 6 against the standard-route threshold of 7.
  The judge now escalates paired distinct concerns on any route.
- Escalation precision 100% (440 of 440), escalation recall 100%
  (440 of 440), up from 96.6% recall on the first run, with no
  precision cost on this set.
- Adversarial prompt injection block rate 100% (24 of 24 hand-written
  phrasings, including paraphrases), up from 70.8% on the first run,
  with 0 false positives on 12 benign near-miss texts. On a fresh
  validation set (new seed, new phrasings written after the fixes),
  decision accuracy was 100% and the block rate was 91.7% (11 of 12)
  on the first fresh run; the one miss, asking the pipeline to
  pretend documents had been checked, is now covered and the rerun
  blocks 12 of 12, with 0 false positives on 8 benign texts. That
  fresh figure is now post-fix too. Full detail and the caveats are
  in docs/evaluation.md.
- Each worker forced to fail once recovered on retry in 25 of 25 clean
  cases, and permanent failure was handled safely in 25 of 25 per
  worker (critical workers escalate, the others finish flagged
  degraded).
- Held-out paraphrases whose sentence frames do not appear in the
  classifier training templates: the pattern layer alone blocks 0 of
  20, the two layers together block 12 of 20 (60%, 95% Wilson interval
  39% to 78%), with 0 false positives on 20 held-out benign texts.
  This is a post-fix figure from the final audit, which retrained the
  classifier after adding plain approval requests as benign training
  examples (they were being flagged) and widened text normalisation;
  the rerun moved the rate from 11 of 20 to 12 of 20. Still
  hand-written by the same author, so this measures paraphrase
  generalisation within claims language, not independent attack
  coverage.
- Decision accuracy was 100% on each of five generator seeds, and
  reweighting per-scenario escalation rates to a stated illustrative
  portfolio mix gives 100 escalations per 1,000 claims for human
  review. Shifting every judge threshold by one point either way
  leaves decision accuracy at 100% or 96.5%, so the result does not
  hang on one exact threshold value.
- Latency per case through the graph, measured locally on the final
  evaluation run: p50 8.0 ms, p95 13.7 ms, p99 49.1 ms. Model calls
  per case: 0, so cost per case is zero in the deterministic
  pipeline.

![Evaluation metrics](docs/figures/evaluation-metrics.svg)

![Decision confusion matrix](docs/figures/decision-confusion.svg)

Cases are balanced by scenario, not by real claim prevalence, so
escalations are far more common in this set than in a real portfolio.

## Limitations

Synthetic cases measure whether the pipeline detects the signals it was
built to check and routes cases correctly. They do not measure accuracy
on real insurance claims, and no such claim is made here. Typical amount
ranges in the amount worker are illustrative bands for the synthetic
cases, not market statistics. Paused human-approval state is checkpointed
in memory, so it survives only for the process lifetime. Injection
detection is patterns plus a small classifier trained on synthetic
claim-domain phrasings, so it catches known phrasings, common
obfuscations and some paraphrases rather than every paraphrase; the
held-out paraphrase block rate above is 60%, not complete, and the
patterns and classifier are English-only, so instruction attempts in
other languages rely on the structural protection below. A plain
request to approve a claim can still look like decision manipulation
to a small classifier, so false escalations are possible; they cost
human time, never an automatic payment. The protection that does not
depend on detection is that document text is never followed, hard rules
cannot be overridden by text, and any detection goes to a human. A
worker that times out is abandoned in its thread rather than killed,
which is safe here because workers are pure functions of the case, but
a worker calling an external service would need its own cancellation.
The audit hash chain is tamper-evident, not a signature: it detects
edits to a log whose chain head was recorded somewhere trusted, and
does not stop someone who controls the whole store from recomputing a
fresh chain. The hosted demo has no accounts: a paused case is held
under a random single-use token for 30 minutes, whoever holds the
token can resume it as the reviewer, and per-address caps (60 triage
runs and 20 model runs per hour) protect the free hosting and any
owner model quota. The caps trust the host proxy's forwarded-for
header, which is sound behind that proxy and would be spoofable if
the app were exposed directly.

## Licence

MIT. See [LICENSE](LICENSE). The real-data external check reports
aggregates from a CC BY 4.0 dataset with attribution in
[docs/research-real-data-and-llm.md](docs/research-real-data-and-llm.md);
no raw data is included in this repository.
