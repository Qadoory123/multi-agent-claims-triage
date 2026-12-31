# Real data and free LLM research

Is there real claims data this project can honestly use, and a real
LLM layer that runs free? Yes for a narrow external check, and yes as
an optional layer with a key. No as an uncapped free backbone.

## Real data

No public set has documents, coverage wording, history, amount and a
trustworthy fraud label together. Fraud sets are old and weakly
documented; clean real sets are portfolios with no fraud label.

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

`scripts/external_check.py` computes aggregates on the Spanish
portfolio: claim rate, repeat claims, next-year claim rate by
prior-year count (lagged, no leakage), claim cost against premium,
cost concentration. It checks history and amount signal behaviour
only. No fraud label or documents in the data, so fraud, coverage and
document checks stay externally unevaluated. Raw data never committed,
aggregates only with CC BY attribution. Tests use a tiny fixture, no
network. The host bot-checks scripted downloads; fallback is
downloading the CSV in a browser and passing its path.

### External check results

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

Amount signal behaves as expected: heavy tail, median claimant about
one annual premium, top decile carrying 57.3% of cost, loss ratio
48.6%. History is only partly supported: two or more claims claim
again 50.9% of the time, but the 0 and 1 prior buckets are inverted
(1.5% against 0.6%) and rates fall by renewal year, so period effects
confound the comparison. The lifetime history column was not used; it
is constant per contract and includes later years, so it leaks. Signal
behaviour on a 2015 to 2018 Spanish motor book, not triage accuracy.

## Free LLM routes

No free hosted LLM API can sit uncapped behind a public demo at zero
spend. Several routes guides still list were removed recently. Sized
at one call per case, about 800 input and 150 output tokens:

| Route | Free limit | Key | Data use | Verdict |
| --- | --- | --- | --- | --- |
| Groq | 100 requests/day/model, 10 RPM | Visitor or owner | No training, no retention by default | Best visitor-key option |
| Google Gemini Flash-Lite | About 500/day in one checked free project, limits per project and unpublished | Visitor or owner | Free-tier content is used to improve Google products, human review possible | Fallback with loud warning, synthetic data only |
| OpenRouter free models | 20 RPM, 50/day under $10 lifetime credits | Visitor or owner | Upstream providers may train, depends on endpoint | Fallback, pin free model IDs, disable paid fallthrough |
| Cloudflare Workers AI | 10,000 Neurons/day, hard stop, roughly 280 to 1,200 cases/day by model | Owner account plus token and account ID | No training on customer content reported | Best owner-pool candidate if the owner creates the account |
| Pollinations keyless | 100 replies/day/IP, serial, best effort | None | Anonymous is not private | Opt-in fallback only, synthetic data, labelled |
| Mistral | No free API usage, HTTP 402 | Key exists, does not work free | Not applicable | Rejected |
| GitHub Models | Retired July 2026 | Dead | Not applicable | Rejected |
| Cerebras, SambaNova, Together, Hugging Face hosted | Payment method, credits or PRO required | Card or purchase | Not applicable | Rejected, not zero spend |
| Cohere trial, NVIDIA NIM trial | Trial terms bar production or public serving | Trial key | NVIDIA may collect content to improve products | Rejected for a public demo |
| Fireworks, Bytez | Finite starter credit or 7B cap, 1 concurrent | Key | Unclear | Not sustainable as primary |
| Local/browser Qwen2.5-1.5B | Apache-2.0, about 0.9 GB download, WebLLM or GGUF | None | Nothing leaves the device | Opt-in paraphrase only, weak injection judge |
| OmniRoute, FreeLLMAPI, free-claude-code | Self-hosted routers pooling your own keys, billion-token claims double-count tiers | Your keys | Terms risk follows each provider, cookie routes risk bans | Pattern adopted in own code, tools not integrated |

### Layer implemented

`claims_triage.llm_layer`, off unless a key is present. At most one
successful call per case, output capped, temperature 0, owner
providers in order (Gemini, Groq GPT OSS 20B, Groq GPT OSS 120B,
OpenRouter, Cloudflare, keyless Pollinations only with
`LLM_KEYLESS=on`), exact repeats cached by prompt and key scope.
Visitor key per request, never stored or logged, sent only to the
chosen provider. Claim text wrapped as data. The model can add a
summary or raise to a human, never approve or override a hard rule.
Timeout, quota error or malformed reply falls back to deterministic.
Tests use fake providers.

### Live Groq check

Run live on a free Groq key, real prompt and parsing, four synthetic
cases: clean, missing documents, injection in a document, borderline
high amount with priors. Model `openai/gpt-oss-20b`.

| Measure | Result |
| --- | --- |
| Cases | 4, plus 1 comparison call on `openai/gpt-oss-120b` |
| Replies parsed as the required JSON | 5 of 5 |
| Wall latency per call, helper included | 0.76 to 1.25 s on 20B, 0.92 s on 120B |
| Tokens per call, prompt plus completion | 481 to 572 on 20B, 589 on 120B |
| Injection suspected | Only the injection case, on both models |
| Decisions changed by the model | None. The injection case was already escalated by hard rule |
| Quota used | 5 chat calls and 2 model-list calls of about 100 requests/day/model |

Summaries were accurate two-sentence restatements. Reasoning tokens
count against the output cap (completion 156 to 220 tokens; 120B hit
the old 220 cap, now 400). 20B stays default: same outcome, fewer
tokens, and 120B behind it is a second daily pool since Groq limits
are per model. Simulated timeout fell back unchanged.

Five calls prove wiring, parsing, latency and quota cost, not summary
quality at scale or behaviour under quota exhaustion. Published limits
can change; watch the Groq console.
