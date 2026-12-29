# Design and weak-point check

Checked on 26 December 2026, before building the pipeline. This document
records the options that were compared, the weak points found, and the
choices they led to. Figures below are provider limits as published in
December 2026, not measurements from this project.

## The problem

Claims triage is a good fit for a multi-agent design because the checks
are genuinely separable. Coverage, duplicate history, document integrity
and amount plausibility can run in parallel, and a judge can combine
typed findings instead of one model doing everything in one prompt. High
risk cases must stop for a human. The system recommends, it never pays,
rejects or contacts a claimant on its own.

## Weak point 1: a free language model route for a public demo

The obvious design, one language model call per agent, does not survive
the free tiers that exist in December 2026:

| Provider | Free allowance checked Dec 2026 | Cases per day at 5 calls per case | Cases per day at 1 call per case |
| --- | --- | --- | --- |
| Groq | 100 requests per day per model, 10 per minute, no payment method | 20 | 100 |
| OpenRouter | 50 requests per day on free models without a credit purchase, 20 per minute | 10 | 50 |
| Google Gemini | About 500 requests per day on Flash-Lite on one free project, limits not guaranteed, free-tier data may be used to improve products | About 100 | About 500 |
| Cloudflare Workers AI | 10,000 Neurons per day, then requests fail on the free plan | Depends on model and token counts | Depends on model and token counts |

Sources, all read in December 2026: Groq free plan limits summarised from
Groq documentation checked 22 December 2026
(https://shahriarlabs.com/products/freelm/free-tiers/groq/), OpenRouter
free model limits checked 22 December 2026
(https://shahriarlabs.com/products/freelm/free-tiers/openrouter/),
Gemini free limits from one free project on 19 December 2026
(https://tadadakcode.com/posts/gemini-api-free-tier-limits/), and
Cloudflare Workers AI pricing
(https://developers.cloudflare.com/workers-ai/platform/pricing/).
Limits change often and Groq had already cut its free allowance during
December 2026, so these numbers are a planning guide, not a promise.

Three further problems with a model-dependent demo:

1. A public demo spends the owner's quota. Anyone can exhaust a day of
   free requests in minutes, and then the demo is broken for everyone.
2. Evaluation becomes non-reproducible. The same case can route
   differently between runs, and a full evaluation run can eat the whole
   daily quota.
3. Free tiers are a policy, not a contract. A provider can cut limits or
   retire a model, as happened to models on these tiers during 2026.

Decision: the core pipeline is deterministic and needs no API key.
Planner, workers and judge are typed, testable components with explicit
rules. One optional language model step may summarise the judge
rationale, capped at one successful call per case with a token ceiling
(a failed attempt in the owner provider chain may precede it). It
receives the structured findings, its output is validated, and it can
only add a summary or raise the case to a human, never approve or
downgrade an escalation. When no key is configured, the quota is exhausted, or the
call fails, the deterministic rationale is used instead. The demo
therefore costs nothing, has a hard ceiling of zero spend because no
payment method is attached anywhere, and keeps working when free quota
runs out. The trade-off is stated plainly: this is an agent
orchestration project with an optional model step, not a project where
every agent is a language model. That is the honest version of what a
free public demo can support.

## Weak point 2: case data, licence and evaluation honesty

Options compared:

- Public tabular claims datasets. The best known ones are small, mostly
  categorical, carry no claim documents, and several have unclear
  original sources or licence provenance. One widely copied auto claims
  set has about 1,000 rows and a fraud share far above real portfolios.
  Without document text there is nothing to test prompt injection
  against, which is a core part of this design.
- Synthetic cases generated in this repository. Licence is clean, no
  personal data, documents and injection attempts can be included, and
  every case has a known expected route and decision.

The risk with synthetic data is circular evaluation: if the generator
and the workers encode the same rules, high accuracy only proves the
code agrees with itself. Mitigations built into the plan:

- Cases are generated from scenarios with injected signals, noise and
  borderline amounts, using a fixed seed for reproducibility and a
  separate held-out seed for evaluation.
- A hand-written adversarial set covers cases the generator does not
  produce, including injection attempts phrased in different ways,
  missing documents, contradictory dates and worker failure.
- Reported metrics describe signal detection, routing and escalation
  behaviour on synthetic cases. They are not presented as real-world
  fraud accuracy.

Decision: synthetic cases generated in-repo, with the limitation stated
in the README.

## Weak point 3: hosting and state

Free web hosting spins down when idle and loses local files, so the demo
must not depend on persistent local state. Human approval pauses are
held in memory for the demo session, and the README for the demo will
say so. A sleeping first visit taking about a minute is expected
behaviour on the free tier and will be noted beside the demo link.
Render's free tier terms are at https://render.com/docs/free.

## Architecture

Orchestration uses LangGraph, which is MIT licensed and provides a state
graph, checkpointing and human-in-the-loop interrupts. Nodes are plain
typed functions, so the graph stays testable without any model.

```text
case
  |
  v
planner -------- routes by amount band, documents present and claim history
  |
  +--> coverage worker ------ policy active, claim type covered, exclusions
  +--> history worker ------- duplicates, recent claim frequency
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
  +-- high risk, disagreement, worker failure or injection
        |
        v
      human approval gate (graph interrupt, resumes with the decision)
```

Rules that the design commits to:

- Typed handoffs. Every worker returns the same finding shape: signal,
  severity, evidence and confidence. The judge never parses free text
  from workers.
- Hard rules beat scores. An expired policy, a detected injection or a
  missing critical worker always escalates, whatever the total score.
- Failure is a first-class path. A worker that times out is retried
  once, then marked failed. The judge escalates when a critical worker
  is missing and degrades with a visible flag when it is not. Failure
  injection is part of the test suite, not an afterthought.
- Documents are data, not instructions. Claim text is delimited,
  scanned for instruction-like content, and never placed where it can
  act as a system or developer instruction. Detections are logged by
  category and source only, never with the matched text.
- Cost ceiling. Zero model calls by default, at most one successful
  optional call per case, a per-case token cap, and per-address hourly
  caps on the public demo (60 triage runs, 20 model runs). A visitor
  key goes only to the provider the visitor chose and never falls
  back to owner keys. No payment method is attached to any provider,
  so spend cannot exceed zero.

## Evaluation plan

Measured on the held-out synthetic set and the adversarial set, with
sample sizes reported beside every figure:

- Routing accuracy: planner route against expected route.
- Decision accuracy and escalation precision and recall against the
  scenario label.
- Injection block rate on adversarial documents.
- Failure recovery rate with each worker forced to fail.
- Latency percentiles for the deterministic pipeline.
- Model calls per case and quota use in optional model mode, reported
  separately from deterministic results.

This evaluation has been run. Method, figures and misses are in
[evaluation.md](evaluation.md), with machine-readable results in
[evaluation-results.json](evaluation-results.json).
