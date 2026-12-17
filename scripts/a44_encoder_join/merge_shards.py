#!/usr/bin/env python3
"""Merge the shards of one exposure mode into DIR/data_MODE.pt, without the audit.

    uv run python scripts/a44_encoder_join/merge_shards.py --out DIR --mode identical --shards 12

The concatenation is the one scripts/item_identity_135/binding_verify.py uses: shards in file-name
order, key by key. binding_verify.py also audits the data and needs all three modes; the A44 probes
read one mode each, so this script merges one mode and checks only the shard count.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

MODES = ("none", "identical", "different")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="experiment directory holding shards/")
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--shards", required=True, type=int, help="the number of shards that must be present")
    args = p.parse_args()
    out = args.out.resolve()
    files = sorted((out / "shards").glob(f"{args.mode}_*.pt"))
    if len(files) != args.shards:
        raise SystemExit(f"expected {args.shards} shards of mode {args.mode}, found {len(files)}")
    shards = [torch.load(f) for f in files]
    data = {k: torch.cat([s[k] for s in shards if s[k].numel()]) for k in shards[0]}
    torch.save(data, out / f"data_{args.mode}.pt")
    print(args.mode, {k: tuple(v.shape) for k, v in data.items()})


if __name__ == "__main__":
    main()
