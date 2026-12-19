#!/usr/bin/env python3
"""Tabulate jobs written by binding_train.py, state_train.py and types_train.py.

    uv run python scripts/item_identity_135/ext_report.py --runs DIR/join_* > join_encoding.txt

One row per (task, arm, brain, join, steps, lr, schedule): n seeds, then mean±sd [min,max] over seeds of the
held-out error relative to the null model (null = 1.0) under INTER and SHIFT. Reference lines are computed
by each job on its own held-out INTER tensors and are the same for every seed. Probe lines follow.
`train` is the error on the first 1,000 training worlds. For an arm trained under SPREAD the held-out error
is the SPREAD line, not the INTER column.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.a44_encoder_join.artifacts import BUDGET


def stat(rs, k, digits=4):
    v = [r[k] for r in rs]
    return f"{st.mean(v):.{digits}f}±{(st.stdev(v) if len(v) > 1 else 0):.{digits}f} [{min(v):.{digits}f},{max(v):.{digits}f}]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="one or more directories of job json files")
    args = p.parse_args()
    groups = {}
    for d in args.runs:
        for f in sorted(d.glob("*.json")):
            r = json.loads(f.read_text())
            if "error" in r:
                print(f"ERROR {d.name}/{f.name}: {r['error']}")
                continue
            key = (r.get("task", "binding"), r["arm"], r["brain"], r["join"], *(r.get(k) for k in BUDGET))
            group = groups.setdefault(key, [])
            if any(r["seed"] == previous["seed"] for previous in group):
                raise ValueError(f"duplicate seed in {f}")
            group.append(r)
    print("task | arm | brain | join | steps lr schedule | n | INTER mean±sd [min,max] | SHIFT mean±sd [min,max] | train | sec/job | refs")
    for key, rs in groups.items():
        task, arm, brain, join, steps, lr, schedule, *counts = key
        refs = " ".join(f"{k[4:]}={rs[0][k]:.4f}" for k in rs[0] if k.startswith("ref_"))
        print(
            f"{task} | {arm} | {brain} | {join} | {steps} {lr:g} {schedule} | {len(rs)} | {stat(rs, 'test_INTER')} | "
            f"{stat(rs, 'test_SHIFT', 3)} | {st.mean(r['train_rel'] for r in rs):.4f} | {st.mean(r['train_seconds'] for r in rs):.0f} | "
            + " ".join(f"{name}={size}" for name, size in zip(BUDGET[3:], counts, strict=True))
            + f" {refs}"
        )
        shared = [k for k in rs[0] if all(k in r for r in rs)]
        probes = [k for k in shared if k.startswith(("probe_", "swap_", "reorder_")) and not isinstance(rs[0][k], bool)]
        if "test_SPREAD" in shared:
            print(f"      SPREAD (items at random slots of the whole arena) mean±sd [min,max]: {stat(rs, 'test_SPREAD')}")
        if "(SPREAD)" in arm:
            # the binding probes re-deal items into slots 0..n-1, which is not this arm's training regime
            print("      trained under SPREAD: the SPREAD line is this arm's held-out error; binding probes are not reported")
            probes = []
        for k in probes:
            v = [r[k] for r in rs]
            print(f"      {k}: mean {st.mean(v):.4g} max {max(v):.4g} min {min(v):.4g}")
        for k in (k for k in shared if isinstance(rs[0][k], bool)):
            print(f"      {k}: {sum(r[k] for r in rs)}/{len(rs)} seeds")
        if "input_constant_columns" in rs[0]:
            print(f"      input columns constant over the training set: {rs[0]['input_constant_columns']}")


if __name__ == "__main__":
    main()
