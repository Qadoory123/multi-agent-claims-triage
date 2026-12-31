# Design and weak-point check

Written before building the pipeline. Provider limits below are as
published in December 2026, not measurements from this project.

## The problem

The checks are separable: coverage, duplicate history, document
integrity and amount can run in parallel, and a judge combines typed
findings instead of one model doing everything in one prompt. High-risk
cases stop for a human. The system recommends; it never pays, rejects
or contacts a claimant.

## Weak point 1: a free language model route for a public demo

The obvious design, one language model call per agent, does not survive
the free tiers that exist in December 2026:

| Provider | Free allowance checked Dec 2026 | Cases per day at 5 calls per case | Cases per day at 1 call per case |
| --- | --- | --- | --- |
| Groq | 100 requests per day per model, 10 per minute, no payment method | 20 | 100 |
| OpenRouter | 50 requests per day on free models without a credit purchase, 20 per minute | 10 | 50 |
| Google Gemini | About 500 requests per day on Flash-Lite on one free project, limits not guaranteed, free-tier data may be used to improve products | About 100 | About 500 |
| Cloudflare Workers AI | 10,000 Neurons per day, then requests fail on the free plan | Depends on model and token counts | Depends on model and token counts |

Sources: Groq free plan limits
(https://shahriarlabs.com/products/freelm/free-tiers/groq/), OpenRouter
free model limits
(https://shahriarlabs.com/products/freelm/free-tiers/openrouter/),
Gemini free limits from one free project
(https://tadadakcode.com/posts/gemini-api-free-tier-limits/), and
Cloudflare Workers AI pricing
(https://developers.cloudflare.com/workers-ai/platform/pricing/).
Limits change often and Groq had already cut its free allowance during
December 2026, so these numbers are a planning guide, not a promise.

Three more problems: a public demo spends the owner's quota (anyone
can exhaust a day of requests in minutes), evaluation stops being
reproducible and can eat the daily quota, and free tiers are a policy,
not a contract. Providers cut limits and retired models during 2026.

Decision: deterministic core, no API key needed. One optional model
step may summarise the judge rationale, capped at one successful call
per case with a token ceiling (a failed attempt in the owner chain may
precede it). Output is validated; it can only add a summary or raise
the case to a human. No key, exhausted quota or a failed call falls
back to the deterministic rationale. No payment method is attached
anywhere, so spend cannot exceed zero. Plainly: not every agent here
is a language model. That is what a free public demo can support.

## Weak point 2: case data, licence and evaluation honesty

Options compared:

Public tabular claims datasets are small, mostly categorical, carry no
documents, and several have unclear licence provenance. One widely
copied auto claims set has about 1,000 rows and a fraud share far above
real portfolios. No document text means nothing to test prompt
injection against.

Synthetic cases generated in-repo have a clean licence, no personal
data, and known expected routes and decisions. The risk is circular
evaluation: if generator and workers encode the same rules, high
accuracy only proves the code agrees with itself. So evaluation uses a
held-out seed, a hand-written adversarial set (injection phrasings,
missing documents, contradictory dates, worker failure), and metrics
described as signal detection and routing on synthetic cases, never
real-world fraud accuracy. Decision: synthetic, limitation in the
README.

## Weak point 3: hosting and state

Free hosting spins down when idle and loses local files, so human
approval pauses live in memory for the demo session and the first
visit can take about a minute. Render's free tier terms:
https://render.com/docs/free.

## Architecture

LangGraph (MIT) for the state graph, checkpointing and human
interrupts. Nodes are plain typed functions, testable without a model.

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

Rules:

- Typed handoffs: signal, severity, evidence, confidence. The judge
  never parses free text from workers.
- Hard rules beat scores: expired policy, detected injection or a
  missing critical worker always escalates.
- A timed-out worker is retried once, then marked failed. Critical
  missing workers escalate; others degrade with a visible flag.
  Failure injection is in the test suite.
- Documents are data, not instructions: delimited, scanned, never
  placed where they can act as system instructions. Detections logged
  by category and source only.
- Cost ceiling: zero model calls by default, at most one successful
  optional call per case, token cap, per-address hourly caps on the
  demo (60 triage runs, 20 model runs). A visitor key goes only to
  the chosen provider. No payment method attached anywhere.

## Evaluation plan

Routing and decision accuracy, escalation precision and recall,
injection block rate, failure recovery per worker, latency percentiles,
model calls per case, sample sizes beside every figure. This has been
run; method, figures and misses are in
[evaluation.md](evaluation.md), with machine-readable results in
[evaluation-results.json](evaluation-results.json).
