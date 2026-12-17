#!/usr/bin/env python3
"""A44 probe: how well does ``flat_mlp`` read an item's group from three ways of publishing it?

    uv run python scripts/a44_encoder_join/flat_types_train.py --out DIR --runs NAME --arm onehot \
        --seed 0 --steps 3000 --lr 2e-3 --schedule linear --n-train 5000

The task, data (DIR/data_none.pt), type assignment, label, split, optimiser and budget are those of
scripts/item_identity_135/types_train.py: four item types with weights +1, -1, +0.5 and -0.5, and a
label that needs each type bound to its item's position. The type reaches the network through the
arm's channel only.

Arms:
  ordinal  one lane per item row holding (type index + 1) / 4: a selector lane read raw.
  onehot   four lanes per item row, a one-hot of the type: a selector lane expanded for ``flat_mlp``.
  blocks   no lane. Each item sits in its type's block of rows (rows 3t .. 3t + 2, lowest free row
           first): a block per group, where the row position is the group.

Worlds where one type has more than 3 items are dropped in every arm, because a block here has 3
rows. The item arena has 13 rows, so the four blocks use rows 0 to 11.

Limits: items take the lowest rows of a 3-row block and a world holds 2 to 4 items. A larger block
with a random row choice is not run here; flat_spread_train.py measures that effect on the state task.

CPU only. Supervised regression on reset observations; there is no reinforcement learning here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.item_identity_135.binding_common import ICAP, permute_slots
from scripts.item_identity_135.binding_train import regime
from scripts.item_identity_135.ext_common import build, fit, split
from scripts.item_identity_135.types_train import N_TYPES, TYPE_SEED, type_label

torch.set_num_threads(1)

ARMS = ("ordinal", "onehot", "blocks")
BLOCK = 3
EXTRA_LANES = {"ordinal": 1, "onehot": N_TYPES, "blocks": 0}


def fits_blocks(mark):
    """Worlds in which no type has more items than a block has rows."""
    return torch.stack([(mark == t + 1).sum(1) <= BLOCK for t in range(N_TYPES)]).all(0)


def to_blocks(obs, mark, layout):
    """Move every item into its type's block, lowest free row first; empty rows fill what is left."""
    perm = torch.zeros(obs.shape[0], ICAP, dtype=torch.long)
    for b in range(obs.shape[0]):
        used, taken = set(), [0] * N_TYPES
        row = mark[b].long().tolist()
        for slot, t in enumerate(row):
            if t:
                perm[b, slot] = BLOCK * (t - 1) + taken[t - 1]
                taken[t - 1] += 1
                used.add(int(perm[b, slot]))
        free = [r for r in range(ICAP) if r not in used]
        for slot, t in enumerate(row):
            if not t:
                perm[b, slot] = free.pop(0)
    return permute_slots(obs, mark, perm, layout)


def channel(arm, mark):
    if arm == "ordinal":
        return mark / N_TYPES
    if arm == "onehot":
        return torch.cat([(mark == t + 1).float() for t in range(N_TYPES)], 1)
    return mark.new_zeros((mark.shape[0], 0))


def prepare(arm, obs, mark, layout, gen):
    keep = fits_blocks(mark)
    obs, mark = regime(obs[keep], mark[keep], layout, "INTER", gen)  # type independent of slot, as types_train.py
    if arm == "blocks":
        obs, mark = to_blocks(obs, mark, layout)
    return torch.cat([obs, channel(arm, mark)], 1), type_label(obs, mark, layout)


def run(args):
    out = args.out.resolve()
    data = torch.load(out / "data_none.pt")
    obs, sign = data["obs_af"], data["sign_af"]
    net, layout = build("none", "flat", "none", args.seed, obs[0], out / "packs", join="identity", item_extra=EXTRA_LANES[args.arm])
    types = torch.randint(0, N_TYPES, sign.shape, generator=torch.Generator().manual_seed(TYPE_SEED))
    mark = torch.where(sign != 0, types + 1, 0).float()
    tr_o, tr_m, te_o, te_m = split(obs, mark, layout, args.n_train)
    x_tr, y_tr = prepare(args.arm, tr_o, tr_m, layout, torch.Generator().manual_seed(777))
    cv = prepare(args.arm, te_o, te_m, layout, torch.Generator().manual_seed(99))
    _, rel, _, info = fit(net, x_tr, y_tr, cv, args.steps, args.lr, args.schedule, args.seed)
    x_te, y_te = prepare(args.arm, te_o, te_m, layout, torch.Generator().manual_seed(4242))
    return {
        "probe": "flat_types",
        "arm": args.arm,
        "seed": args.seed,
        "n_train": x_tr.shape[0],
        "n_test": x_te.shape[0],
        "input_dim": x_tr.shape[1],
        "held_out": rel(x_te, y_te),
        **info,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="experiment directory holding data_none.pt")
    p.add_argument("--runs", required=True, help="subdirectory of --out that receives the job's json")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--lr", required=True, type=float)
    p.add_argument("--schedule", required=True, choices=("linear", "constant"))
    p.add_argument("--n-train", required=True, type=int)
    args = p.parse_args()
    res = run(args)
    dest = args.out.resolve() / args.runs
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"flat_types_{args.arm}_{args.steps}_{args.schedule}_s{args.seed}.json").write_text(json.dumps(res))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
