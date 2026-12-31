# Evaluation on labelled synthetic cases

Measured in December 2026 with `python -m claims_triage.evaluation`.
Machine-readable results: [evaluation-results.json](evaluation-results.json);
figures in [figures/](figures/) come from the same run.

The cases are synthetic. These figures measure signal detection,
routing and escalation against a stated triage policy, nothing about
accuracy on real claims.

## How the cases are labelled

Scenarios in `claims_triage.evaluation`, 40 cases each, held-out seed
20261229 that the unit tests do not use. Labels follow the triage
policy, written before results were looked at: clean approves, missing
document asks for documents, hard rule goes to a human, one soft
concern does not, two or more distinct soft concerns do. Another 80
mixed-signal cases combine soft concerns, missing documents and noise,
labelled by policy, not judge score, so below-threshold combinations
show as misses. Balanced by scenario, not prevalence, so escalations
(440 of 680) are far more common than in a real portfolio.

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

Fixed as policy, not by tuning numbers to the labels. The judge now
escalates on two or more distinct medium-or-higher soft concerns, any
route, concerns named in the rationale; thresholds unchanged, a single
concern still does not escalate alone. Patterns now also cover
paraphrased instruction and payment attempts: setting guidance aside,
waiving checks, authorising payment, treating a note as the final
decision, checks afterwards, borrowed authority. Logging still records
category and source only.

The table is a post-fix rerun on the same sets, not an untouched
held-out result. The fixes were written knowing the misses, so 100%
mainly shows they work without breaking clean, single-concern or
benign cases. No precision cost here (100%, recall 96.6% to 100%), but
a real portfolio could pay one: paired medium concerns now always take
human time.

Fresh check: same scenarios, seed 20261230, 12 new injection phrasings
and 8 benign texts in different words. Decision and mixed-signal
accuracy both 100% (680 and 80 cases), escalation precision 100%,
benign false positives 0 of 8. Injection block rate 91.7% (11 of 12);
the miss (pretend documents were checked) is now covered, rerun 12 of
12, so that figure is post-fix too. Same author as the patterns: a
sanity check, not an independent test. Detection will still miss other
paraphrases; document text is never followed regardless.

## Second detection layer, measured on held-out paraphrases

A logistic-regression classifier (word unigrams and bigrams) sits
behind the patterns, trained on 2,500 generated attack texts and 480
benign near-misses, shipped weights, pure-Python inference. Bigger open
models were rejected: ProtectAI's DeBERTa is Apache-2.0 but 184M
parameters and archived; Meta's Prompt Guard 2 needs an account and
Llama 4 licence acceptance. Too heavy for one signal on a free demo.

Measured on 20 paraphrases whose frames are not in the training
templates, threshold fixed beforehand. Disclosure: the final audit
found plain approval requests flagging as attacks, so that language
joined the benign corpus, the classifier retrained, and normalisation
widened (punctuation-separated words, hyphens, leetspeak). Rerun moved
11 of 20 to 12 of 20, so this is post-fix. The same audit fixed the
generator using a booking confirmation predating the trip as a date
inconsistency; bookings naturally predate travel, so the worker no
longer flags it and the generator predates a document that should
postdate the incident. Headline figures are from that rerun.

Patterns alone block 0 of 20. Both layers block 12 of 20 (60%, 95%
Wilson interval 39% to 78%), 0 false positives on 20 benign texts
(interval 0% to 16%). Better than patterns, still incomplete: 8 get
through. Same author throughout, so paraphrase generalisation within
claims language, not an independent benchmark.

## Stability, workload and threshold sensitivity

100% decision accuracy on each of five seeds (680 cases each). Wilson
intervals in the JSON: decision 100% (99.4% to 100%), adversarial block
100% on 24 cases (86.2% to 100%), benign false positives 0 of 12 (0%
to 24.3%). Small sets, wide intervals.

440 of 680 escalations says nothing about real workload. Reweighting
to an illustrative mix (63% clean, 10% minor noise, 7% missing
documents, hard-rule scenarios about 1% each, full mix in the JSON)
gives 100 escalations per 1,000 claims. The mix is an assumption.

Shifting every threshold: offset -2 scores 85.3% (540 escalations),
-1 scores 96.5% (464), shipped 100% (440), +1 100% (440), +2 97.5%
(423). Hard rules and the paired-concern rule do not move with the
offset, hence the flat curve near zero.

Latency is local, through the real graph with worker threads, and
will differ elsewhere. Zero model calls per case. The optional model
layer ([research-real-data-and-llm.md](research-real-data-and-llm.md))
is off without a key, so this measures the deterministic pipeline only.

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
