# Real data and free LLM research, checked 29 December 2026

Two questions were searched hard: is there real claims data this
project can honestly use, and is there a real LLM layer that runs for
free. Short answers: yes for a narrow external check, and yes as an
optional layer with a key, no as an uncapped free backbone.

## Real data

No public dataset gives real claim documents, coverage wording,
history, amount and a trustworthy fraud label together. Fraud-labelled
sets are mostly old, categorical and weakly documented. Clean real
datasets are policy portfolios with no fraud label.

| Candidate | Real, period, size | Licence verified at source | Verdict |
| --- | --- | --- | --- |
| Spanish motor portfolio, Segura-Gisbert, Lledo and Pavia, Mendeley doi:10.17632/5cxyb5fp4f.2 | Real anonymised insurer data, Nov 2015 to Dec 2018, 105,555 policy rows, premium, claim count and cost, history, seniority. Tabular only | CC BY 4.0 on the Mendeley page | **Used** for the external check below |
| Spanish motor portfolio 2022 to 2024, Mendeley sw4jmdb2sm | Real, 354,140 policy-years, richer coverage split | Article is CC BY, dataset licence badge not verified | Usable once licence is confirmed live |
| freMTPL2, OpenML 41214/41215 | Real French motor, 678,013 policies, 26,639 claim amounts | OpenML reported CC0, CASdatasets GPL-2/GPL-3, licence conflict | Rejected as headline data, fetch-only at best |
| FEMA NFIP redacted claims | Real US flood claims since 1978, millions of rows | Terms require citation and non-endorsement notice, no clean open licence | Usable with conditions, flood-specific |
| Kaggle vehicle fraud, fraud_oracle | Claimed real, 1994 to 1996, 15,420 rows, 923 fraud, no amount, no text | Kaggle says CC0, provenance undocumented | Rejected as evidence |
| Kaggle insurance_claims, 1,000 rows | Fraud rate about 25%, planted-looking hobby signal | Mendeley CC BY 4.0, depositor may not be originator | Rejected |
| Healthcare provider fraud, Kaggle | Provider-level potential fraud label, leakage by design | CC0 claimed, origin undocumented | Rejected as evidence |
| Porto Seguro, Allstate severity | Real competition data, anonymised features | Competition rules bar redistribution | Rejected, features cannot map to named workers |
| COIL 2000, UCI | Real Dutch customers, no claims | Non-commercial research and education only | Rejected, wrong task |

### External check implemented

`scripts/external_check.py` runs aggregate statistics on the Spanish
portfolio: claim rate, repeat-claim rate, next-year claim rate by
prior-year claim count (lagged, so no leakage from history columns
that may include the current year), claim cost relative to premium,
and cost concentration. It checks whether the history and amount
signals behave sensibly on a real book. It does not validate fraud
detection, coverage rules or document checks, because the data has
none of those, and the documents worker stays not externally
evaluated. Raw data is never committed; only aggregates are reported,
with CC BY attribution. Tests use a tiny fixture and never touch the
network. The file host bot-checks some scripted downloads, so the
documented fallback is downloading the CSV in a browser and passing
its path.

### External check results, run 29 December 2026

Run on the downloaded archive, SHA-256 verified against the Mendeley
page, aggregates only. Source: Segura-Gisbert, Lledo and Pavia,
Dataset of an actual motor vehicle insurance portfolio, Mendeley
Data, doi:10.17632/5cxyb5fp4f.2, CC BY 4.0.

| Measure | Result |
| --- | --- |
| Policy-year rows / contracts | 105,555 / 53,502 |
| Rows with at least one claim | 18.6% |
| Rows with two or more claims | 9.6% |
| Claim rate by renewal year | 2015: 30.0%, 2016: 28.3%, 2017: 17.8%, 2018: 9.5% |
| Next-year claim rate by prior-year claims | 0 prior: 1.5%, 1 prior: 0.6%, 2 or more: 50.9% |
| Claim cost / premium, claimants | median 0.91, p90 4.79, p99 25.86 |
| Share of claim cost from top decile of claimants | 57.3% |
| Loss ratio, total claim cost / total premium | 48.6% |

What this does and does not show. The amount signal behaves as
expected on real data: claim cost is heavy-tailed relative to
premium, the median claimant costs about one annual premium, the
top decile of claimants carries 57.3% of cost, and the book loss
ratio is 48.6%. The history signal is only partly supported:
contracts with two or more claims in a year claim again the next
year 50.9% of the time, but the 0 and 1 prior buckets are inverted
(1.5% against 0.6%) and claim rates fall sharply by renewal year,
so period and observation-window effects confound the lagged
comparison. The lifetime history column was not used as a
predictor: it is constant per contract and includes later years,
so using it would leak. This is a signal-behaviour check on a
Spanish motor portfolio from 2015 to 2018 with no fraud label and
no documents, not triage accuracy.

## Free LLM routes

There is no genuinely free, high-volume, production-grade hosted LLM
API that can sit uncapped behind a public demo at zero spend. Several
routes free-tier guides still list were removed recently. Sized at one
call per case, about 800 input and 150 output tokens:

| Route | Free limit | Key | Data use | Verdict |
| --- | --- | --- | --- | --- |
| Groq | 100 requests/day/model, 10 RPM | Visitor or owner | No training, no retention by default | Best visitor-key option |
| Google Gemini Flash-Lite | About 500/day in one checked free project, limits per project and unpublished | Visitor or owner | Free-tier content is used to improve Google products, human review possible | Fallback with loud warning, synthetic data only |
| OpenRouter free models | 20 RPM, 50/day under $10 lifetime credits | Visitor or owner | Upstream providers may train, depends on endpoint | Fallback, pin free model IDs, disable paid fallthrough |
| Cloudflare Workers AI | 10,000 Neurons/day, hard stop, roughly 280 to 1,200 cases/day by model | Owner account plus token and account ID | No training on customer content reported | Best owner-pool candidate if the owner creates the account |
| Pollinations keyless | 100 replies/day/IP, serial, best effort | None | Anonymous is not private | Opt-in fallback only, synthetic data, labelled |
| Mistral | No free API usage, HTTP 402 | Key exists, does not work free | Not applicable | Rejected |
| GitHub Models | Retired 30 July 2026 | Dead | Not applicable | Rejected |
| Cerebras, SambaNova, Together, Hugging Face hosted | Payment method, credits or PRO required | Card or purchase | Not applicable | Rejected, not zero spend |
| Cohere trial, NVIDIA NIM trial | Trial terms bar production or public serving | Trial key | NVIDIA may collect content to improve products | Rejected for a public demo |
| Fireworks, Bytez | Finite starter credit or 7B cap, 1 concurrent | Key | Unclear | Not sustainable as primary |
| Local/browser Qwen2.5-1.5B | Apache-2.0, about 0.9 GB download, WebLLM or GGUF | None | Nothing leaves the device | Opt-in paraphrase only, weak injection judge |
| OmniRoute, FreeLLMAPI, free-claude-code | Self-hosted routers pooling your own keys, billion-token claims double-count tiers | Your keys | Terms risk follows each provider, cookie routes risk bans | Pattern adopted in own code, tools not integrated |

### Layer implemented

`claims_triage.llm_layer` is the optional layer, off unless a key is
present: at most one call per case, short prompt, output capped,
temperature 0, providers tried in order (Gemini, Groq, OpenRouter,
Cloudflare, keyless Pollinations only with `LLM_KEYLESS=on`), exact
repeats served from cache, visitor key used per request and never
stored or logged, untrusted claim text wrapped as data. The model may
add a plain summary or raise a case to a human. It can never approve,
downgrade an escalation or override a hard rule. Timeout, quota error
or malformed reply falls back to the deterministic judgement.

No live model results are claimed: no key exists yet. Tests use fake
providers for success, quota fallback, timeout, malformed output,
cache and no-key paths. Verifying live quality and exact quotas needs
a free key created by the project owner, Groq first for privacy, or a
Cloudflare account for an owner pool.
