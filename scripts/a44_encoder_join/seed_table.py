#!/usr/bin/env python3
"""List every seed of the join jobs: held-out error on trained slots and on slots never occupied in training.

    uv run python scripts/a44_encoder_join/seed_table.py --runs DIR/join_zeroed DIR/control_attn

scripts/item_identity_135/ext_report.py prints the unseen-slot column to three decimals, which is too
coarse for an arm whose error there is below 0.001. This prints both columns per seed to five.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="one or more directories of job json files")
    args = p.parse_args()
    print("arm | brain | seed | trained slots (INTER) | unseen slots (SHIFT) | no-binding reference, trained and unseen | parameters")
    rows = [json.loads(path.read_text()) for directory in args.runs for path in sorted(directory.glob("*.json"))]
    for r in sorted(rows, key=lambda r: (r["arm"], r["brain"], r["seed"])):
        refs = f"{r['ref_values_without_binding']:.4f}"
        if "ref_unseen_values_without_binding" in r:
            refs += f" {r['ref_unseen_values_without_binding']:.4f}"
        print(f"{r['arm']} | {r['brain']} | {r['seed']} | {r['test_INTER']:.5f} | {r['test_SHIFT']:.5f} | {refs} | {r['params']}")


if __name__ == "__main__":
    main()
