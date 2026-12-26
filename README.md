# Multi-agent claims triage

A multi-agent pipeline for insurance claims triage. A planner routes each
case, parallel workers check separate signals, a judge combines their
findings, and high-risk cases stop for human approval before any
recommendation is final.

Status: in progress. The design and the checks behind it are documented in
[docs/design.md](docs/design.md). The pipeline code, evaluation and live
demo are not built yet, so there are no results to report at this stage.

## Design choices in short

- The core pipeline is deterministic and needs no API key. It runs free,
  gives the same output for the same case, and can be evaluated
  reproducibly.
- An optional language model step can summarise the judge rationale. It is
  limited to one call per case, it cannot override the hard rules, and the
  pipeline falls back to the deterministic rationale when no key is set or
  the free quota is exhausted. The reasoning and the free-tier limits
  behind this are in [docs/design.md](docs/design.md).
- Cases are synthetic and generated in this repository. No real claims,
  no personal data, and no external dataset licence to depend on.
- Document text is treated as untrusted data. Instructions hidden in a
  claim document are detected, logged and ignored, never followed.

## How to run

Nothing to run yet. Setup and run instructions will be added with the
first working version of the pipeline.

## Limitations

Synthetic cases measure whether the pipeline detects the signals it was
built to check and routes cases correctly. They do not measure accuracy
on real insurance claims, and no such claim is made here.
