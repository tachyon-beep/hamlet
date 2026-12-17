#!/usr/bin/env python3
"""Tabulate jobs written by flat_types_train.py and flat_spread_train.py.

    uv run python scripts/a44_encoder_join/flat_report.py --runs DIR/flat_types DIR/flat_spread

One row per (probe, arm, steps, lr, schedule): n seeds, then the range and every seed's held-out
error relative to predicting the training mean (that predictor scores 1.0), then the mean error on
the first 1,000 training worlds. For flat_spread the two extra columns are the ranges of the
held-out error under each placement.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def span(values):
    return f"{min(values):.4f} to {max(values):.4f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="one or more directories of job json files")
    args = p.parse_args()
    groups = {}
    for directory in args.runs:
        for path in sorted(directory.glob("*.json")):
            r = json.loads(path.read_text())
            groups.setdefault((r["probe"], r["arm"], r["steps"], r["lr"], r["schedule"]), []).append(r)
    print("probe | arm | steps lr schedule | n | held-out range | per seed | train | n_train n_test input_dim")
    for (probe, arm, steps, lr, schedule), rs in groups.items():
        rs.sort(key=lambda r: r["seed"])
        held = [r["held_out"] for r in rs]
        seeds = " ".join(f"s{r['seed']}={r['held_out']:.4f}" for r in rs)
        sizes = f"{rs[0].get('n_train', '-')} {rs[0]['n_test']} {rs[0].get('input_dim', '-')}"
        print(
            f"{probe} | {arm} | {steps} {lr:g} {schedule} | {len(rs)} | {span(held)} | {seeds} | "
            f"{st.mean(r['train_rel'] for r in rs):.4f} | {sizes}"
        )
        if probe == "flat_spread":
            for placement in ("lowest", "random"):
                print(f"      held-out worlds placed {placement}: {span([r[f'held_out_{placement}'] for r in rs])}")


if __name__ == "__main__":
    main()
