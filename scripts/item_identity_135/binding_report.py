#!/usr/bin/env python3
"""Tabulate the item-binding training jobs in one runs directory.

    uv run python scripts/item_identity_135/binding_report.py --runs DIR/runs > DIR/results.txt

Reads every job_*.json in the directory and prints one row per (arm, brain): mean±sd over seeds of
the held-out error relative to the null model, under each slot regime and each probe.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.a44_encoder_join.artifacts import BUDGET

TRAIN_KEY = {"AF": "test_AF", "INTER": "test_INTER", "BLOCK": "test_BLOCK", "SPREAD": "test_SPREAD"}


def ms(rs, k):
    v = [r[k] for r in rs]
    return f"{st.mean(v):.3f}±{(st.stdev(v) if len(v) > 1 else 0):.3f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True, help="directory of job_*.json files written by binding_train.py")
    args = p.parse_args()
    results = [json.loads(f.read_text()) for f in sorted(args.runs.glob("job_*.json"))]
    groups = {}
    for r in results:
        group = groups.setdefault((r["arm"], r["brain"], r.get("join"), *(r.get(k) for k in BUDGET)), [])
        if any(r["seed"] == previous["seed"] for previous in group):
            raise ValueError(f"duplicate seed for {r['arm']} {r['brain']}")
        group.append(r)
    print(
        f"{'arm':34s} {'brain':24s} n steps | held-out(train regime) [min,max] | AF | BF | INTER | SHIFT(ood) | swap "
        "| swap pred-shift | reassign vs new | vs old | train"
    )
    for (arm, brain, join, *budget), rs in groups.items():
        if "error" in rs[0]:
            print(f"{arm:34s} {brain:24s} ERROR {rs[0]['error']}")
            continue
        reg = arm.split("(")[1].rstrip(")")
        k = TRAIN_KEY[reg]
        v = [r[k] for r in rs]
        print(
            f"{arm:34s} {brain:24s} {len(rs)} {rs[0]['steps']} | {ms(rs, k)} [{min(v):.3f},{max(v):.3f}] | {ms(rs, 'test_AF')} "
            f"| {ms(rs, 'test_BF')} | {ms(rs, 'test_INTER')} | {ms(rs, 'test_SHIFT')} | {ms(rs, 'probe_swap')} "
            f"| {ms(rs, 'probe_swap_pred_shift_rel')} | {ms(rs, 'probe_reassign_vs_new')} | {ms(rs, 'probe_reassign_vs_old')} "
            f"| {ms(rs, 'train_rel')}  n_test={rs[0]['n_test']} degr={rs[0]['degradations']} "
            f"sec={st.mean(r['train_seconds'] for r in rs):.0f}"
        )
        print(f"join={join} " + " ".join(f"{k}={v}" for k, v in zip(BUDGET, budget, strict=True)))
        print(f"{'':60s}curve(seed{rs[0]['seed']}, every 500): {rs[0]['curve_every_500']}")


if __name__ == "__main__":
    main()
