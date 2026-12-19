#!/usr/bin/env python3
"""Generate real-environment reset observations for the item-binding experiment: one compiled pack per world.

    uv run python scripts/item_identity_135/binding_generate.py --out DIR --mode MODE --lo LO --hi HI --nverify N

Writes one shard, DIR/shards/MODE_<LO>.pt, holding the alpha-first observation of worlds LO..HI-1
and, for worlds with index below N, the beta-first observation too. Run several shards in parallel
from the shell. Each process uses its own temporary pack under DIR.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.item_identity_135.binding_common import MODES, real_obs, sample_world


def stack(tensors):
    return torch.stack(tensors) if tensors else torch.zeros(0)


def work(mode, lo, hi, nverify, packs_dir):
    obs_af, sg_af, obs_bf, sg_bf = [], [], [], []
    for idx in range(lo, hi):
        cells, signs = sample_world(idx)
        _, _, o, s = real_obs(f"g_{mode}_{os.getpid()}", mode, cells, signs, "AF", packs_dir=packs_dir)
        obs_af.append(o[0])
        sg_af.append(s)
        if idx < nverify:
            _, _, o, s = real_obs(f"g_{mode}_{os.getpid()}", mode, cells, signs, "BF", packs_dir=packs_dir)
            obs_bf.append(o[0])
            sg_bf.append(s)
    return stack(obs_af), stack(sg_af), stack(obs_bf), stack(sg_bf)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="experiment directory (shards go to <out>/shards)")
    p.add_argument("--mode", choices=MODES, required=True, help="what the item variables expose")
    p.add_argument("--lo", type=int, required=True, help="first world index")
    p.add_argument("--hi", type=int, required=True, help="one past the last world index")
    p.add_argument("--nverify", type=int, required=True, help="worlds with index below this also get a beta-first observation")
    args = p.parse_args()
    out = args.out.resolve()
    t = time.time()
    if not (0 <= args.lo < args.hi and args.nverify >= 0):
        p.error("require 0 <= lo < hi and nverify >= 0")
    (out / "shards").mkdir(parents=True, exist_ok=True)
    path = out / "shards" / f"{args.mode}_{args.lo:06d}.pt"
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        oa, sa, ob, sb = work(args.mode, args.lo, args.hi, args.nverify, Path(tmp))
    with path.open("xb") as stream:
        torch.save({"obs_af": oa, "sign_af": sa, "obs_bf": ob, "sign_bf": sb}, stream)
    print(args.mode, args.lo, args.hi, tuple(oa.shape), tuple(ob.shape), "seconds", round(time.time() - t, 1))


if __name__ == "__main__":
    main()
