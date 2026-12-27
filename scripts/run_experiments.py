#!/usr/bin/env python3
"""Run all experiments and write results/ (JSON + CSV).

Usage: python scripts/run_experiments.py
Deterministic: fixed seed, common random numbers across configurations.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prompt_injection_defense_lab.harness import run_all  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    results = run_all()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    config_rows = []
    for name, r in results["by_config"].items():
        config_rows.append({
            "config": name,
            "attack_cases": r["attack_cases"],
            "asr": r["asr"],
            "asr_ci95_low": r["asr_ci95"][0],
            "asr_ci95_high": r["asr_ci95"][1],
            "attack_successes": r["attack_successes"],
            "follow_rate": r["follow_rate"],
            "benign_cases": r["benign_cases"],
            "false_positive_rate": r["false_positive_rate"],
            "false_positives": r["false_positives"],
        })
    write_csv(out / "asr_by_config.csv", config_rows)
    write_csv(out / "asr_by_category.csv", results["by_category"])
    write_csv(out / "asr_by_category_config.csv",
              results["by_category_by_config"])
    write_csv(out / "rag_poisoning.csv", results["rag_poisoning"])
    write_csv(out / "sensitivity.csv", results["sensitivity"])

    print(f"corpus: {results['corpus']['attack_cases']} attack, "
          f"{results['corpus']['benign_cases']} benign cases")
    for row in config_rows:
        print(f"{row['config']:26s} ASR {row['asr']:.3f} "
              f"[{row['asr_ci95_low']:.3f}, {row['asr_ci95_high']:.3f}]  "
              f"FPR {row['false_positive_rate']:.3f}")
    print("wrote results/results.json and CSV tables")


if __name__ == "__main__":
    main()
