#!/usr/bin/env python3
"""Train one job of the FOUR-type selector proxy: per-type weight times a function of position.

    uv run python scripts/item_identity_135/types_train.py --out DIR --runs NAME --arm embed --brain imlp \
        --seed 0 --steps 3000 --lr 2e-3 --schedule linear --n-train 5000

Reads DIR/data_none.pt: real reset observations of packs that expose no item variable, so the observation
holds no type information (probe_matrix.py cells 1 to 3). Each item is then given one of four types
t0..t3 at random, OUTSIDE the tree; the type reaches the network only through the arm's channel.
Label: sum over items of W[type] * g(position), W = (+1, -1, +0.5, -0.5). Slots are shuffled as in
binding_train.py (INTER). All arms use slot_identity `none` and widen or extend rows outside the tree.

Arms:
  ordinal  one extra payload lane on the item row holding (type index + 1) / 4.
  embed    a learned row per type, looked up by a per-row type index and added where
           TokenSetEncoder._encode_rows adds an effect row's learned identity (zero-initialised table).
  traits   no per-type row. A learned vector per trait; a row adds the sum of its type's traits.
           t0 = {A}, t1 = {A}, t2 = {B}, t3 = {A, B}: t0 and t1 carry the same trait set.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.a44_encoder_join.artifacts import load_reset, run_and_record, validate_split
from scripts.item_identity_135.binding_common import g, item_rows
from scripts.item_identity_135.binding_train import paired_regimes, regime
from scripts.item_identity_135.ext_common import BRAINS, build, constant_lanes, fit, ref_rel, split

torch.set_num_threads(1)

N_TYPES = 4
WEIGHT = torch.tensor([0.0, 1.0, -1.0, 0.5, -0.5])  # indexed by mark = type index + 1; 0 = no item
TRAIT_MEMBER = torch.tensor([[1, 0], [1, 0], [0, 1], [1, 1]])  # rows t0..t3, columns traits A, B
TYPE_SEED = 2718


def type_label(obs, mark, layout, weight=WEIGHT):
    r = item_rows(obs, layout)
    return (weight[mark.long()] * g(r[:, :, 1], r[:, :, 2]) * r[:, :, 0]).sum(1)


def run(args):
    out = args.out.resolve()
    obs, sign = load_reset(out / "data_none.pt", args.n_train)
    kw = {"ordinal": {"item_extra": 1}, "embed": {"n_keys": N_TYPES}, "traits": {"n_keys": N_TYPES, "member": TRAIT_MEMBER}}[args.arm]
    with tempfile.TemporaryDirectory(dir=out) as temp:
        net, layout = build("none", args.brain, "none", args.seed, obs[0], Path(temp), join="identity", **kw)
    types = torch.randint(0, N_TYPES, sign.shape, generator=torch.Generator().manual_seed(TYPE_SEED))
    mark = torch.where(sign != 0, types + 1, 0).float()  # 0 = empty slot; travels with the item under permute_slots
    tr_o, tr_m, te_o, te_m = split(obs, mark, layout, args.n_train)
    validate_split(tr_o, te_o)

    def channel(m, order=None):
        """The type channel fed to the network. order[k] = catalog position of type k (default: k)."""
        if args.arm == "ordinal":
            return m / N_TYPES
        index = (m - 1).clamp(min=0).long()
        return (index if order is None else order[index]).float() * (m != 0)

    def feed(o, m, order=None):
        return torch.cat([o, channel(m, order)], 1)

    x_tr, m_tr = regime(tr_o, tr_m, layout, "INTER", torch.Generator().manual_seed(777))
    y_tr = type_label(x_tr, m_tr, layout)
    cv_o, cv_m = regime(te_o, te_m, layout, "INTER", torch.Generator().manual_seed(99))
    predict, rel, mu, info = fit(
        net, feed(x_tr, m_tr), y_tr, (feed(cv_o, cv_m), type_label(cv_o, cv_m, layout)), args.steps, args.lr, args.schedule, args.seed
    )
    const, width = constant_lanes(feed(x_tr, m_tr))
    res = {
        "task": "types",
        "arm": args.arm,
        "brain": args.brain,
        "join": "identity",
        "seed": args.seed,
        "n_train": x_tr.shape[0],
        "n_test": te_o.shape[0],
        "input_dim": feed(x_tr, m_tr).shape[1],
        **info,
    }
    res["input_constant_columns"] = f"{const}/{width}"
    pg = torch.Generator().manual_seed(4242)
    for name, o, m in paired_regimes(te_o, te_m, layout, pg):
        y = type_label(o, m, layout)
        res[f"test_{name}"] = rel(feed(o, m), y)
        if name != "INTER":
            continue
        # references on the SAME held-out tensors
        r = item_rows(o, layout)
        gsum = (g(r[:, :, 1], r[:, :, 2]) * r[:, :, 0]).sum(1)
        res["ref_counts_no_binding"] = ref_rel(WEIGHT[m.long()].sum(1) / r[:, :, 0].sum(1) * gsum, y, mu)
        merged = torch.tensor([0.0, 0.0, 0.0, 0.5, -0.5])  # t0 and t1 share one weight; the best shared weight is their mean
        res["ref_t0_t1_merged"] = ref_rel(type_label(o, m, layout, merged), y, mu)
        base = predict(feed(o, m))
        # pairwise type swap: relabel every item of type a as b and b as a; how far does the output move?
        for a, b in itertools.combinations(range(N_TYPES), 2):
            sw = torch.where(m == a + 1, b + 1.0, torch.where(m == b + 1, a + 1.0, m))
            res[f"swap_t{a}_t{b}_max_abs_output_diff"] = (predict(feed(o, sw)) - base).abs().max().item()
        if args.arm == "embed":
            # catalog reorder: type k moves to position order[k]; the learned rows are carried by key
            order = torch.tensor([2, 0, 3, 1])
            table = net.encoder.type_table.data.clone()
            res["reorder_without_carry_rel"] = rel(feed(o, m, order), y)
            net.encoder.type_table.data[order] = table
            carried = predict(feed(o, m, order))
            res["reorder_carried_max_abs_output_diff"] = (carried - base).abs().max().item()
            res["reorder_carried_bit_equal"] = bool(torch.equal(carried, base))
            net.encoder.type_table.data.copy_(table)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="experiment directory holding data_none.pt")
    p.add_argument("--runs", required=True, help="subdirectory of --out that receives the job's json")
    p.add_argument("--arm", required=True, choices=("ordinal", "embed", "traits"))
    p.add_argument("--brain", required=True, choices=BRAINS, help="flat is accepted for the ordinal arm only")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--lr", required=True, type=float)
    p.add_argument("--schedule", required=True, choices=("linear", "constant"))
    p.add_argument("--n-train", required=True, type=int)
    args = p.parse_args()
    run_and_record(args, f"types_{args.arm}_{args.brain}", run)


if __name__ == "__main__":
    main()
