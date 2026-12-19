#!/usr/bin/env python3
"""Merge the generated shards and audit the item-binding data before any training.

    uv run python scripts/item_identity_135/binding_verify.py --out DIR --shards 12 --n-train N > DIR/verify.out

For each exposure mode: merges DIR/shards/MODE_*.pt into DIR/data_MODE.pt, checks the slot-permutation
op bit-exactly against real beta-first packs, counts the observation columns that vary per token type,
and prints reference errors of untrained ideal predictors on the worlds after the first N.
"""

from __future__ import annotations

import argparse
import sys
from math import comb
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.a44_encoder_join.merge_shards import read_shards, save_dataset
from scripts.item_identity_135.binding_common import (
    ICAP,
    MODES,
    Layout,
    af_to_bf_perm,
    g,
    item_rows,
    label,
    permute_slots,
    random_occupied_perm,
    real_obs,
    sample_world,
)
from scripts.item_identity_135.packlib import expanded


def verify_mode(mode, out, n_train, expected):
    packs_dir = out / "packs"
    d = read_shards(out, mode, expected)
    obs, sign, obf, sbf = d["obs_af"], d["sign_af"], d["obs_bf"], d["sign_bf"]
    if not 2 <= n_train < len(obs):
        raise ValueError(f"{mode} training split needs at least two examples and a held-out set")
    if not torch.isfinite(obs).all() or not ((sign == 0) | (sign == 1) | (sign == -1)).all():
        raise ValueError(f"invalid observations or type markers in {mode}")
    cells, signs = sample_world(0)
    env, _, o0, s0 = real_obs("verify_ref", mode, cells, signs, "AF", packs_dir=packs_dir)
    if not torch.equal(o0[0], obs[0]) or not torch.equal(s0, sign[0]):
        raise ValueError(f"{mode} world zero differs from its reference pack")
    layout = Layout(env)
    nv = obf.shape[0]
    blocks = [layout.ve_refs[i] for i in range(0, len(layout.ve_refs), ICAP)]
    print(
        f"== {mode}: {obs.shape[0]} real alpha-first obs (dim {obs.shape[1]}), {nv} real beta-first obs; "
        f"item member VE blocks: {blocks}"
    )
    # 1. permutation op vs real env
    if nv:
        po, ps = permute_slots(obs[:nv], sign[:nv], af_to_bf_perm(sign[:nv]), layout)
        if not torch.equal(po, obf) or not torch.equal(ps, sbf):
            raise ValueError(f"{mode} permutation differs from the real beta-first observations or signs")
        differs = int((~torch.all(obs[:nv] == obf, dim=1)).sum())
        print(f"   AF -> BF matches all {nv} real BF observations and signs exactly. AF differs from BF on {differs}.")
    else:
        print("   No real beta-first samples. AF -> BF comparison skipped.")
    # round trip of a random interleaving back to AF
    gen = torch.Generator().manual_seed(1)
    io, isg = permute_slots(obs, sign, random_occupied_perm(sign, gen), layout)
    key = torch.where(isg > 0, 0, torch.where(isg < 0, 1, 2)).float() * 100 + torch.arange(ICAP).float()
    order = key.argsort(1)
    back = torch.zeros_like(order).scatter_(1, order, torch.arange(ICAP).expand(order.shape[0], -1))
    bo, bs = permute_slots(io, isg, back, layout)
    # (AF canonical order within type may differ from the original; compare labels and multisets instead)
    inter_ok = bool(torch.allclose(label(io, isg, layout), label(obs, sign, layout), atol=1e-6))
    back_ok = bool(torch.allclose(label(bo, bs, layout), label(obs, sign, layout), atol=1e-6))
    if not (inter_ok and back_ok):
        raise ValueError(f"{mode} permutation changed the label")
    print(f"   INTER label == AF label: {inter_ok}; INTER->AF-sorted is a valid AF layout with same label: {back_ok}")
    # 2. which observation columns vary at all, by token type
    cl = env.token_spec.compact_layout()
    var = obs.std(0) > 0
    per = {}
    for tt in env.token_spec.types:
        lay = cl.get_type(tt.type_name)
        if lay is not None and lay.end > lay.start:
            per[tt.type_name] = int(var[lay.start : lay.end].sum())
    print(f"   varying columns per token type (AF data): {per}")
    y = label(obs, sign, layout)
    r = item_rows(obs, layout)
    n = (sign != 0).sum(1)
    occupied = torch.arange(ICAP)[None] < n[:, None]
    if not ((n >= 2) & (n <= 4)).all() or not torch.equal(sign != 0, occupied) or not torch.equal(r[:, :, 0], occupied):
        raise ValueError(f"{mode} needs two to four contiguous occupied slots matching the markers")
    gi = g(r[:, :, 1], r[:, :, 2]) * r[:, :, 0]
    te = slice(n_train, None)
    null = ((y[te] - y[:n_train].mean()) ** 2).mean()
    if not torch.isfinite(null) or null <= 0:
        raise ValueError(f"{mode} has no finite positive reference MSE")
    # reference predictors (not trained): what an ideal reader of a given information set achieves
    zero = (y[te] ** 2).mean() / null
    k = (sign > 0).sum(1).float()
    nf = n.float()
    unbound = ((k - (nf - k)) / nf) * gi.sum(1)  # knows positions and type COUNTS, not which is where
    es = torch.zeros_like(gi)  # blind + alpha-first: E[sign | slot i, n]
    for b_n in (2, 3, 4):
        for i in range(b_n):
            p = sum(comb(b_n, j) for j in range(i + 1, b_n + 1)) / 2**b_n
            es[n == b_n, i] = 2 * p - 1
    blind_af = (es * gi).sum(1)
    print(
        f"   y: mean {y.mean():.3f} var {y.var():.3f}; n items: {[int((n == j).sum()) for j in (2, 3, 4)]}; "
        f"alpha share {float((sign > 0).sum() / (sign != 0).sum()):.3f}"
    )
    print(
        f"   reference rel-MSE on test: predict-0 (ideal blind, slots indep) {zero:.3f}"
        f" | ideal blind under alpha-first {((blind_af[te] - y[te]) ** 2).mean() / null:.3f}"
        f" | same predictor on beta-first data {((blind_af[te] + y[te]) ** 2).mean() / null:.3f}"
        f" | type-counts-but-no-binding {((unbound[te] - y[te]) ** 2).mean() / null:.3f}"
    )
    if mode != "none":
        vs, ve_, vw, vcap = layout.ve
        v = obs[:, vs:ve_].view(-1, vcap, vw)
        for bi, blk in enumerate(layout.blocks):
            pres = v[:, blk[0] : blk[0] + ICAP, 0]
            want = (sign > 0) if bi == 0 else (sign < 0)
            if not torch.equal(pres != 0, want):
                raise ValueError(f"{mode} member block {bi} disagrees with the item type")
            vals = v[:, blk[0] : blk[0] + ICAP, 1][pres != 0]
            print(
                f"   VE block {bi} presence == (slot holds {'alpha' if bi == 0 else 'beta'}): {bool(torch.equal(pres != 0, want))}; "
                f"value lane values: {sorted(set(round(x, 4) for x in vals.tolist()))}"
            )
        wi = next(i for i in range(100) if len(set(sample_world(i)[1])) == 2)
        env, _, o0, _ = real_obs("verify_ref", mode, *sample_world(wi), "AF", packs_dir=packs_dir)
        x = expanded(env, o0, "variable_element")
        feats = ("presence",) + env.token_spec.get_type("variable_element").payload_features
        ia = [i for i in layout.blocks[0] if x[i, 0] != 0][0]
        ib = [i for i in layout.blocks[1] if x[i, 0] != 0][0]
        lanes = [(feats[j], round(x[ia, j].item(), 4), round(x[ib, j].item(), 4)) for j in range(x.shape[1]) if x[ia, j] != x[ib, j]]
        print(f"   expanded alpha and beta member rows differ in these lanes on a real two-type world: {lanes}")
    return d


def verify_all(out, n_train, expected):
    """Audit all three modes before creating any training artifact."""
    for mode in MODES:
        path = out / f"data_{mode}.pt"
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    verified = {mode: verify_mode(mode, out, n_train, expected) for mode in MODES}
    for mode, data in verified.items():
        if any(not torch.equal(data[k], verified["none"][k]) for k in ("sign_af", "sign_bf")):
            raise ValueError(f"{mode} worlds do not match the other exposure modes")
    for mode, data in verified.items():
        save_dataset(out, mode, data)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="experiment directory holding shards/ (data_<mode>.pt is written here)")
    p.add_argument("--shards", type=int, required=True, help="number of shards required per exposure mode")
    p.add_argument("--n-train", type=int, required=True, help="worlds before this index are the training split of the reference numbers")
    args = p.parse_args()
    verify_all(args.out.resolve(), args.n_train, args.shards)


if __name__ == "__main__":
    main()
