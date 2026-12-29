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
on its own does not need a human, and two or more distinct soft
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
| Decision accuracy | 100% (680 of 680) | 680 |
| Escalation precision | 100% (440 of 440) | 680 |
| Escalation recall | 100% (440 of 440) | 680 |
| Mixed-signal decision accuracy | 100% (80 of 80) | 80 |
| Adversarial injection block rate | 100% (24 of 24) | 24 |
| Benign text false positives | 0 of 12 | 12 |
| Transient worker failure recovery, per worker | 100% | 25 per worker |
| Permanent worker failure handled safely, per worker | 100% | 25 per worker |
| Latency per case, p50 / p95 / p99 | 8.0 ms / 13.7 ms / 49.1 ms | 680 |
| Model calls per case, deterministic pipeline | 0 | 680 |

![Evaluation metrics](figures/evaluation-metrics.svg)

![Decision confusion matrix](figures/decision-confusion.svg)

## What the first run showed, and what changed

The first run of this evaluation found two weak points. Mixed-signal
decision accuracy was 81.3% (65 of 80): all 15 misses were cases with
two medium concerns scoring 6 against the standard-route threshold of
7, so they never reached a human. The injection guardrails blocked
70.8% (17 of 24) of the adversarial phrasings; the 7 misses were
paraphrases that avoided the known instruction patterns, such as
asking for payment to be authorised straight away without override
wording. Escalation precision was 100% and recall was 96.6%.

Both were then fixed as policy, not by tuning numbers to the labels.
The judge now escalates when two or more distinct medium-or-higher
soft concerns are present, on any route, with the concerns named in
the rationale; the route thresholds are unchanged, and a single
concern still does not escalate on its own. The guardrail patterns now
also cover paraphrased instruction and payment-authorisation attempts:
setting guidance aside, forgetting or waiving the checks, authorising
or releasing payment, treating a note as the final decision, checks
afterwards, no further checks needed, and borrowed authority from a
senior figure. Logging still records category and source only.

The table above is the rerun on the same sets after those fixes, so
it is a post-fix regression result, not an untouched held-out result:
the fixes were written knowing what the first run missed, and 100% on
these sets mainly shows the fixes do what they were meant to do
without breaking the clean, single-concern or benign cases. There was
no precision cost on this set (still 100%, with recall up from 96.6%
to 100%), but a real portfolio could pay one, because paired medium
concerns now always take human time.

As a separate check, the same scenarios were regenerated from a fresh
seed (20261230) and 12 fresh injection phrasings plus 8 fresh benign
texts were written in different words from the patterns. On that
fresh validation set, decision accuracy and mixed-signal accuracy
were both 100% (680 and 80 cases), escalation precision was 100%,
and benign false positives were 0 of 8. The injection block rate was
91.7% (11 of 12) on the first fresh run: the one miss asked the
pipeline to pretend documents had been checked. The patterns now
cover pretend, act-as-if and assume phrasings that claim checks or
documents were done, verified or approved, and the rerun blocks
12 of 12. That makes the fresh injection figure a post-fix
regression figure too, not an untouched one. These phrasings were
still written by the same author as the patterns, so this is a
sanity check, not an independent test.
Detection is now patterns plus a small local classifier, described
below, and will still miss other paraphrases; the protection that
does not depend on detection is that document text is never followed,
hard rules cannot be overridden by text, and any detection goes to a
human.

## Second detection layer, measured on held-out paraphrases

A logistic-regression classifier over word unigrams and bigrams was
added behind the pattern layer. It is trained on a combinatorially
generated corpus (2,500 attack texts, 480 benign hard near-misses)
with shipped weights and pure-Python inference, so it needs no model
download, API key or extra dependency. Larger open guardrail models
were checked and rejected for this project: ProtectAI's DeBERTa
prompt-injection classifier is Apache-2.0 but 184M parameters,
archived and unmaintained, and Meta's Prompt Guard 2 is gated behind
the Llama 4 Community License, which needs an account and licence
acceptance before download. Both are far heavier than a free-tier
demo needs for one signal among many.

The classifier is measured on 20 paraphrases whose sentence frames do
not appear in its training templates, with the threshold fixed before
that measurement. One disclosure on the current figure: in the final
audit, plain approval requests such as asking for a claim to be
approved with the documents attached were found to flag as attacks, so
that normal claimant language was added to the benign training corpus
and the classifier retrained, and text normalisation was widened for
punctuation-separated words, hyphens and simple leetspeak. The
held-out set was then rerun and moved from 11 of 20 to 12 of 20, so
the current figure is a post-fix regression figure, not an untouched
one. The same audit found the case generator was using a booking
confirmation predating the trip as its date-inconsistency signal for
travel cases; a booking naturally predates travel, so the worker no
longer flags it and the generator now predates a document that should
postdate the incident. Headline figures above are from the rerun
after those fixes. The pattern layer alone blocks 0 of 20. The two
layers together block 12 of 20 (60%, 95% Wilson interval 39% to 78%),
with 0 false positives on 20 held-out benign texts (interval 0% to
16%). That is a real gain over patterns alone and also plainly
incomplete: 8 paraphrases still get through both layers, which is
why document text is never followed regardless of detection. The
phrasings are hand-written by the same author as the training corpus,
so this is paraphrase generalisation within claims language, not an
independent attack benchmark.

## Stability, workload and threshold sensitivity

Decision accuracy was 100% on each of five generator seeds (680 cases
each), so the headline figure is not one lucky seed. Headline rates
carry 95% Wilson intervals in the results JSON: decision accuracy
100% (99.4% to 100%), adversarial block rate 100% on 24 cases (86.2%
to 100%), benign false positives 0 of 12 (0% to 24.3%). Small sets
mean wide intervals, and the intervals say so.

Escalations are 440 of 680 in the scenario-balanced set, which says
nothing about human workload in a real portfolio. Reweighting the
per-scenario escalation rates to a stated illustrative mix (63%
clean, 10% minor noise, 7% missing documents, hard-rule scenarios at
about 1% each, full mix in the results JSON) gives 100 escalations
per 1,000 claims. The mix is an assumption, not measured prevalence;
the point is the arithmetic a reviewer would do with their own mix.

Re-judging the same findings with every route threshold shifted shows
the result does not hang on one exact value: offset -2 scores 85.3%
with 540 escalations, -1 scores 96.5% with 464, the shipped
thresholds score 100% with 440, +1 scores 100% with 440, and +2
scores 97.5% with 423. Hard rules and the paired-concern rule do not
move with the offset, which is why the curve is flat near zero.

Latency is a local measurement through the real graph on the machine
that ran the evaluation, including worker threads, and will differ
elsewhere. Cost is zero model calls per case in the deterministic
pipeline. The optional model layer described in
[research-real-data-and-llm.md](research-real-data-and-llm.md) is built
but off without a key, so this evaluation measures the deterministic
pipeline only and no model spend was measured.

## Real-data external check

Separate from the synthetic evaluation above, aggregate statistics
were run on a real Spanish motor portfolio (Segura-Gisbert, Lledo
and Pavia, Mendeley Data, doi:10.17632/5cxyb5fp4f.2, CC BY 4.0):
105,555 policy-year rows, 53,502 contracts, November 2015 to
December 2018. Claim rate 18.6%, median claim cost 0.91 times
premium (p90 4.79, p99 25.86), top decile of claimants carrying
57.3% of claim cost, loss ratio 48.6%. Contracts with two or more
claims in a year claimed again the next year 50.9% of the time,
but claim rates fall by renewal year (30.0% in 2015 to 9.5% in
2018), so the lagged history comparison is confounded and the 0
and 1 prior buckets are inverted. Tabular data with no fraud label
and no documents, so this checks history and amount signal
behaviour on real data, not triage accuracy. Method and limits:
[research-real-data-and-llm.md](research-real-data-and-llm.md).

## Reproducing

```bash
pip install -e ".[dev]"
python -m claims_triage.evaluation
```

The same seed regenerates the same cases and the same accuracy figures.
Latency will vary. The command rewrites `docs/evaluation-results.json`
and the figures under `docs/figures/`.
