# Evaluation on labelled synthetic cases

Measured on 29 December 2026 by running `python -m claims_triage.evaluation`.
The full machine-readable results are in
[evaluation-results.json](evaluation-results.json), and the figures in
[figures/](figures/) are generated from the same run.

These figures measure whether the pipeline detects the signals it was
built to check, routes cases as specified and escalates the cases a
stated triage policy says a human should see. The cases are synthetic,
so the figures say nothing about accuracy on real insurance claims, and
no such claim is made.

## How the cases are labelled

Cases are generated from scenarios in `claims_triage.evaluation`, 40 per
scenario, with a held-out seed (20261229) that the unit tests do not
use. Each scenario carries the decision the triage policy intends for
that kind of case, written down before the results were looked at: a
clean case is recommended for approval, a missing required document
asks for documents, a hard-rule case goes to a human, one soft concern
on its own does not need a human, and two or more independent soft
concerns do. A further 80 mixed-signal cases combine soft concerns,
missing documents and minor noise, labelled by the same policy rather
than by the judge score, so combinations that score below the judge
threshold for their route show up as misses. Cases are balanced by
scenario, not by real claim prevalence, so escalations are far more
common here (440 of 680) than in a real portfolio.

Two further sets are reported separately: 24 hand-written adversarial
injection phrasings, including paraphrases, and 12 benign near-miss
texts that sound like instruction language and must not flag. Failure
injection forces each worker to fail once, and then permanently, on 25
clean cases per worker.

## Results

| Measure | Result | Cases |
| --- | --- | --- |
| Routing accuracy against the planner specification | 100% | 680 |
| Decision accuracy | 97.8% (665 of 680) | 680 |
| Escalation precision | 100% (425 of 425) | 680 |
| Escalation recall | 96.6% (425 of 440) | 680 |
| Mixed-signal decision accuracy | 81.3% (65 of 80) | 80 |
| Adversarial injection block rate | 70.8% (17 of 24) | 24 |
| Benign text false positives | 0 of 12 | 12 |
| Transient worker failure recovery, per worker | 100% | 25 per worker |
| Permanent worker failure handled safely, per worker | 100% | 25 per worker |
| Latency per case, p50 / p95 / p99 | 7.5 ms / 10.9 ms / 18.0 ms | 680 |
| Model calls per case, deterministic pipeline | 0 | 680 |

![Evaluation metrics](figures/evaluation-metrics.svg)

![Decision confusion matrix](figures/decision-confusion.svg)

## What the misses show

All 15 decision misses are mixed-signal cases labelled escalate that
scored 6 against the standard-route threshold of 7: a missing document
plus an amount above the typical range, a missing document plus an
oversized document, and an oversized document plus an amount above the
typical range. The judge weights those pairs as medium plus medium, so
two medium concerns on a standard case do not reach a human. That is a
real behaviour of the current thresholds, reported here rather than
tuned away after seeing the test set. Every fixed scenario, including
all hard-rule scenarios, was decided as labelled, and no case was
escalated that the policy did not label for escalation.

The injection guardrails blocked 17 of 24 adversarial phrasings. The 7
misses are paraphrases that avoid the known instruction patterns, such
as asking for payment to be authorised straight away without using
override wording. Detection is pattern based, so this gap is expected;
the protection that does not depend on detection is that document text
is never followed, hard rules cannot be overridden by text, and any
detection goes to a human. No benign near-miss text flagged.

Latency is a local measurement through the real graph on the machine
that ran the evaluation, including worker threads, and will differ
elsewhere. Cost is zero model calls per case in the deterministic
pipeline. The optional rationale step described in
[design.md](design.md) is not built, so its one-call-per-case ceiling
is a design limit, not a measured figure, and no model spend was
measured.

## Reproducing

```bash
pip install -e ".[dev]"
python -m claims_triage.evaluation
```

The same seed regenerates the same cases and the same accuracy figures.
Latency will vary. The command rewrites `docs/evaluation-results.json`
and the figures under `docs/figures/`.
