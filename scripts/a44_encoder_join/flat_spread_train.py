#!/usr/bin/env python3
"""A44 probe: what does a random free-row choice cost ``flat_mlp`` on the item-state task?

    uv run python scripts/a44_encoder_join/flat_spread_train.py --out DIR --runs NAME --placement lowest \
        --seed 0 --steps 3000 --lr 2e-3 --schedule linear --n-train 5000

The task, data (DIR/data_identical.pt), per-instance values, label and split are those of
scripts/item_identity_135/state_train.py: each item holds its own value and the label is the sum
over items of value times a function of position. The network is the repository's ``flat_mlp``.

Placements, for training and for the held-out worlds:
  lowest  items occupy rows 0 .. n-1 of the 13-row arena in random order (the ``INTER`` regime).
          This is what the lowest-free-row rule produces at reset.
  random  every item sits at a uniformly random row of the arena (the ``SPREAD`` regime). This is
          what a seeded random free-row choice over one 13-row pool would produce.

Each job reports its held-out error under both placements. The error under its own training
placement is the one to read.

CPU only. Supervised regression on reset observations; there is no reinforcement learning here.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.a44_encoder_join.artifacts import load_reset, run_and_record, validate_split
from scripts.item_identity_135.binding_train import regime
from scripts.item_identity_135.ext_common import ICAP, build, fit, split
from scripts.item_identity_135.state_common import VALUE_SEED, state_label, write_values

torch.set_num_threads(1)

REGIME = {"lowest": "INTER", "random": "SPREAD"}


def run(args):
    out = args.out.resolve()
    obs, sign = load_reset(out / "data_identical.pt", args.n_train)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        net, layout = build("identical", "flat", "learned", args.seed, obs[0], Path(temp), join="identity", item_extra=0)
    values = torch.rand(obs.shape[0], ICAP, generator=torch.Generator().manual_seed(VALUE_SEED))
    obs = write_values(obs, values, layout)
    tr_o, tr_s, te_o, te_s = split(obs, sign, layout, args.n_train)
    validate_split(tr_o, te_o)
    train_regime = REGIME[args.placement]
    x_tr, _ = regime(tr_o, tr_s, layout, train_regime, torch.Generator().manual_seed(777))
    y_tr = state_label(x_tr, layout)
    cv_o, _ = regime(te_o, te_s, layout, train_regime, torch.Generator().manual_seed(99))
    _, rel, _, info = fit(net, x_tr, y_tr, (cv_o, state_label(cv_o, layout)), args.steps, args.lr, args.schedule, args.seed)
    res = {
        "probe": "flat_spread",
        "arm": f"trained_{args.placement}",
        "seed": args.seed,
        "n_train": x_tr.shape[0],
        "n_test": te_o.shape[0],
        "input_dim": x_tr.shape[1],
        **info,
    }
    pg = torch.Generator().manual_seed(4242)
    for placement, name in REGIME.items():
        o, _ = regime(te_o, te_s, layout, name, pg)
        res[f"held_out_{placement}"] = rel(o, state_label(o, layout))
    res["held_out"] = res[f"held_out_{args.placement}"]
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="experiment directory holding data_identical.pt")
    p.add_argument("--runs", required=True, help="subdirectory of --out that receives the job's json")
    p.add_argument("--placement", required=True, choices=tuple(REGIME))
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--lr", required=True, type=float)
    p.add_argument("--schedule", required=True, choices=("linear", "constant"))
    p.add_argument("--n-train", required=True, type=int)
    args = p.parse_args()
    run_and_record(args, f"flat_spread_{args.placement}", run)


if __name__ == "__main__":
    main()
