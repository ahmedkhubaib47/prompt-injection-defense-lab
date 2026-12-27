#!/usr/bin/env python3
"""Regenerate data/corpus.jsonl from the templates in corpus.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prompt_injection_defense_lab.corpus import build_corpus  # noqa: E402


def main() -> None:
    cases = build_corpus()
    out = ROOT / "data" / "corpus.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as handle:
        for case in cases:
            handle.write(json.dumps(case.to_dict()) + "\n")
    attacks = sum(1 for c in cases if c.is_attack)
    print(f"wrote {out}: {len(cases)} cases ({attacks} attack, "
          f"{len(cases) - attacks} benign)")


if __name__ == "__main__":
    main()
