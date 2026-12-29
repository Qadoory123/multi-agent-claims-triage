"""External check on real portfolio data, kept separate from evaluation.

The labelled evaluation uses synthetic cases, so it cannot say whether
the amount and history signals behave sensibly on a real book. This
module runs a small, honest check on a real Spanish motor portfolio
(Segura-Gisbert, Lledo and Pavia, Mendeley Data, CC BY 4.0,
doi:10.17632/5cxyb5fp4f.2): 105,555 policy rows, November 2015 to
December 2018, tabular only, no fraud label and no documents.

It answers three narrow questions with aggregate statistics only:
how often claims occur, whether prior-year claim count predicts
next-year claims (the history signal), and how claim cost is spread
relative to premium (the amount signal). It does not validate fraud
detection, coverage rules or document checks, because the data has
none of those. Raw data is never committed to this repository: the
script downloads it or reads a local copy, and only aggregates are
reported. Tests and CI never touch the network.
"""

from __future__ import annotations

import csv
import io
import itertools
import json
import statistics
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DATASET_DOI = "10.17632/5cxyb5fp4f.2"
DATASET_PAGE = "https://data.mendeley.com/datasets/5cxyb5fp4f/2"
DATASET_API = "https://data.mendeley.com/public-api/datasets/5cxyb5fp4f"
LICENCE = "CC BY 4.0"
ATTRIBUTION = (
    "Segura-Gisbert, Lledo and Pavia, Dataset of an actual motor vehicle "
    f"insurance portfolio, Mendeley Data, doi:{DATASET_DOI}, {LICENCE}"
)


@dataclass(frozen=True)
class ExternalCheck:
    rows: int
    contracts: int
    claim_rate_by_renewal_year: dict[str, float]
    loss_ratio: float
    claim_rate: float
    repeat_claim_rate: float
    # Next-year claim rate by prior-year claim count bucket.
    next_year_claim_rate_by_prior: dict[str, float]
    # Claim cost relative to premium, claimants only.
    cost_to_premium_median: float
    cost_to_premium_p90: float
    cost_to_premium_p99: float
    # Share of total claim cost from the top decile of claimants.
    top_decile_cost_share: float


def _float(row: dict, key: str) -> float:
    try:
        return float(str(row.get(key, "")).replace(",", "."))
    except ValueError:
        return 0.0


def analyse_rows(rows: list[dict]) -> ExternalCheck:
    """Aggregate statistics from parsed portfolio rows. Pure, testable."""
    if not rows:
        raise ValueError("no rows to analyse")
    claims = [_float(r, "N_claims_year") for r in rows]
    claim_rate = sum(c > 0 for c in claims) / len(rows)
    repeat_rate = sum(c >= 2 for c in claims) / len(rows)

    # History signal without leakage: for each policyholder, order rows
    # by renewal year and ask whether last year's claim count predicts
    # this year's claims. History columns that may include the current
    # year are deliberately not used.
    by_policyholder: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_policyholder[str(row.get("ID", ""))].append(row)
    buckets: dict[str, list[float]] = defaultdict(list)
    for history in by_policyholder.values():
        ordered = sorted(history, key=_renewal_date)
        for previous, current in itertools.pairwise(ordered):
            prior = _float(previous, "N_claims_year")
            bucket = "0" if prior == 0 else "1" if prior == 1 else "2+"
            buckets[bucket].append(1.0 if _float(current, "N_claims_year") > 0 else 0.0)
    next_year = {
        bucket: round(statistics.mean(values), 4)
        for bucket, values in sorted(buckets.items())
        if values
    }

    ratios = sorted(
        _float(r, "Cost_claims_year") / _float(r, "Premium")
        for r in rows
        if _float(r, "N_claims_year") > 0 and _float(r, "Premium") > 0
    )
    costs = sorted(
        (_float(r, "Cost_claims_year") for r in rows if _float(r, "Cost_claims_year") > 0),
        reverse=True,
    )
    top_decile = costs[: max(1, len(costs) // 10)] if costs else []
    by_year: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        year = _renewal_date(row).year
        if year:
            by_year[str(year)].append(1.0 if _float(row, "N_claims_year") > 0 else 0.0)
    total_premium = sum(_float(r, "Premium") for r in rows)
    return ExternalCheck(
        rows=len(rows),
        contracts=len(by_policyholder),
        claim_rate_by_renewal_year={
            year: round(statistics.mean(values), 4)
            for year, values in sorted(by_year.items())
        },
        loss_ratio=round(sum(costs) / total_premium, 4) if total_premium else 0.0,
        claim_rate=round(claim_rate, 4),
        repeat_claim_rate=round(repeat_rate, 4),
        next_year_claim_rate_by_prior=next_year,
        cost_to_premium_median=round(statistics.median(ratios), 3) if ratios else 0.0,
        cost_to_premium_p90=round(ratios[int(len(ratios) * 0.9)], 3) if ratios else 0.0,
        cost_to_premium_p99=round(ratios[int(len(ratios) * 0.99)], 3) if ratios else 0.0,
        top_decile_cost_share=round(sum(top_decile) / sum(costs), 4) if costs else 0.0,
    )


def _renewal_date(row: dict) -> datetime:
    """Renewal date from the real file (Date_last_renewal, DD/MM/YYYY).

    Falls back to an ISO Date_renewal column so older fixtures still
    parse. Unparseable dates sort first instead of crashing the check.
    """
    raw = str(row.get("Date_last_renewal") or row.get("Date_renewal") or "").strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return datetime.min


def parse_csv(text: str) -> list[dict]:
    sample = text[:2048]
    delimiter = ";" if sample.count(";") > sample.count(",") else ","
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


def download_csv(timeout: float = 60.0) -> str:
    """Fetch the portfolio CSV via the Mendeley public API.

    Raises on any failure; callers report that plainly instead of
    inventing numbers. Some networks are bot-checked by the file host,
    in which case downloading from the dataset page in a browser and
    passing the local path is the documented fallback.
    """
    with urllib.request.urlopen(DATASET_API, timeout=timeout) as response:  # nosec B310
        metadata = json.loads(response.read().decode("utf-8"))
    for file_info in metadata.get("files", []):
        if file_info.get("filename", "").lower().endswith(".csv") and "motor" in (
            file_info["filename"].lower()
        ):
            url = file_info["content_details"]["download_url"]
            if not url.startswith("https://data.mendeley.com/"):
                raise RuntimeError("unexpected download host in dataset metadata")
            request = urllib.request.Request(url, headers={"User-Agent": "claims-triage/0.1"})
            with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
                return response.read().decode("utf-8-sig")
    raise RuntimeError("portfolio CSV not found in dataset metadata")


def run_external_check(local_path: str | Path | None = None) -> ExternalCheck:
    if local_path is not None:
        text = Path(local_path).read_text(encoding="utf-8-sig")
    else:
        text = download_csv()
    return analyse_rows(parse_csv(text))
