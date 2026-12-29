"""Run the real-data external check and print aggregate results.

Usage:
    python scripts/external_check.py [path-to-downloaded-csv]

Without a path it tries to download from Mendeley Data. If the file
host bot-checks the download, fetch "Motor vehicle insurance data.csv"
from https://data.mendeley.com/datasets/5cxyb5fp4f/2 in a browser and
pass its path. Raw data is never committed to this repository.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from claims_triage.external_data import ATTRIBUTION, run_external_check


def main() -> int:
    local = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        result = run_external_check(local)
    except Exception as exc:
        print(f"external check could not run: {type(exc).__name__}: {exc}")
        print("Download the CSV from the dataset page and pass its path.")
        return 1
    print(json.dumps(dataclasses.asdict(result), indent=2))
    print(f"Source: {ATTRIBUTION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
