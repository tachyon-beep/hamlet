#!/usr/bin/env python3
"""Train one job of the item-STATE experiment: can a brain bind a changing item value to item position?

    uv run python scripts/item_identity_135/state_train.py --out DIR --runs NAME --arm join --brain imlp \
        --join identity --seed 0 --steps 12000 --lr 1e-3 --schedule constant --n-train 5000

Reads DIR/data_identical.pt (real reset observations; every item has one exposed `charge` row). Each item's
charge value is drawn uniform on [0, 1) per instance and written into the value lane of its variable row
(state_common.py; checked by state_verify.py). Slots are then shuffled exactly as in binding_train.py.
Label: sum over items of value_i * g(position_i). Item type plays no part in the label.

Arms: `join`    the value reaches its item only through the item_slot / owner_slot join (--join picks its code);
      `on_row`  the value is also appended to the item row as one extra lane (rows widened outside the tree).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.a44_encoder_join.artifacts import load_reset, run_and_record, validate_split
from scripts.item_identity_135.binding_common import g, item_rows
from scripts.item_identity_135.binding_train import paired_regimes, regime
from scripts.item_identity_135.ext_common import BRAINS, ICAP, build, constant_lanes, fit, ref_rel, split
from scripts.item_identity_135.join_encoding import JOINS
from scripts.item_identity_135.state_common import VALUE_SEED, slot_values, state_label, write_values

torch.set_num_threads(1)


def run(args):
    out = args.out.resolve()
    obs, sign = load_reset(out / "data_identical.pt", args.n_train)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        net, layout = build(
            "identical", args.brain, "learned", args.seed, obs[0], Path(temp), join=args.join, item_extra=int(args.arm == "on_row")
        )
    values = torch.rand(obs.shape[0], ICAP, generator=torch.Generator().manual_seed(VALUE_SEED))
    obs = write_values(obs, values, layout)
    tr_o, tr_s, te_o, te_s = split(obs, sign, layout, args.n_train)
    validate_split(tr_o, te_o)

    def feed(o):
        return torch.cat([o, slot_values(o, layout)], 1) if args.arm == "on_row" else o

    x_tr, _ = regime(tr_o, tr_s, layout, "INTER", torch.Generator().manual_seed(777))
    y_tr = state_label(x_tr, layout)
    cv_o, _ = regime(te_o, te_s, layout, "INTER", torch.Generator().manual_seed(99))
    predict, rel, mu, info = fit(
        net, feed(x_tr), y_tr, (feed(cv_o), state_label(cv_o, layout)), args.steps, args.lr, args.schedule, args.seed
    )
    const, width = constant_lanes(feed(x_tr))
    res = {
        "task": "state",
        "arm": args.arm,
        "brain": args.brain,
        "join": args.join,
        "seed": args.seed,
        "n_train": x_tr.shape[0],
        "n_test": te_o.shape[0],
        "input_dim": feed(x_tr).shape[1],
        **info,
    }
    res["input_constant_columns"] = f"{const}/{width}"
    pg = torch.Generator().manual_seed(4242)
    for name, o, _ in paired_regimes(te_o, te_s, layout, pg):
        y = state_label(o, layout)
        res[f"test_{name}"] = rel(feed(o), y)
        if name == "INTER":  # references on the SAME held-out tensors
            r = item_rows(o, layout)
            gi = g(r[:, :, 1], r[:, :, 2]) * r[:, :, 0]
            v, n = slot_values(o, layout), r[:, :, 0].sum(1)
            res["ref_values_without_binding"] = ref_rel(v.sum(1) / n * gi.sum(1), y, mu)  # knows every value and position
            res["ref_positions_only"] = ref_rel(0.5 * gi.sum(1), y, mu)  # knows positions; every value at its mean
            # probe: values re-dealt among the items of each world (items stay); error against the new and the old label
            perm = torch.rand(o.shape[0], ICAP, generator=pg).masked_fill(r[:, :, 0] == 0, 2.0).argsort(1)
            o2 = write_values(o, v.gather(1, perm), layout)  # INTER occupies slots 0..n-1, and perm lists those first
            assert torch.allclose(slot_values(o2, layout).sum(1), v.sum(1), atol=1e-5)
            res["probe_redeal_vs_new"] = rel(feed(o2), state_label(o2, layout))
            res["probe_redeal_vs_old"] = rel(feed(o2), y)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="experiment directory holding data_identical.pt")
    p.add_argument("--runs", required=True, help="subdirectory of --out that receives the job's json")
    p.add_argument("--arm", required=True, choices=("join", "on_row"))
    p.add_argument("--brain", required=True, choices=BRAINS)
    p.add_argument("--join", required=True, choices=JOINS, help="join-lane transform (join_encoding.py)")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--lr", required=True, type=float)
    p.add_argument("--schedule", required=True, choices=("linear", "constant"))
    p.add_argument("--n-train", required=True, type=int)
    args = p.parse_args()
    run_and_record(args, f"state_{args.arm}_{args.brain}_{args.join}", run)


if __name__ == "__main__":
    main()
