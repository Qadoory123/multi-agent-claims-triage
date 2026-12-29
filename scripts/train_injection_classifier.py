"""Regenerate the shipped injection-classifier weights.

Run from the repository root:

    python scripts/train_injection_classifier.py

Training is deterministic: the same corpus and seed produce the same
weights file, so a diff here means the corpus or hyperparameters changed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from claims_triage.injection_classifier import train


def main() -> None:
    weights = train()
    path = (
        Path(__file__).resolve().parents[1]
        / "src" / "claims_triage" / "classifier_weights.json"
    )
    path.write_text(json.dumps(weights, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")
    print(f"wrote {path} ({len(weights['features'])} features, "
          f"{weights['training_attack_texts']} attack texts, "
          f"{weights['training_benign_texts']} benign texts)")


if __name__ == "__main__":
    main()
