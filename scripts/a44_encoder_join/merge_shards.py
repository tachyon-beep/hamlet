#!/usr/bin/env python3
"""Merge the shards of one exposure mode into DIR/data_MODE.pt, without the audit.

    uv run python scripts/a44_encoder_join/merge_shards.py --out DIR --mode identical --shards 12

Check the contiguous world ranges, paired tensor shapes and beta-first verification prefix.
The full cross-mode semantic audit is in scripts/item_identity_135/binding_verify.py.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch

MODES = ("none", "identical", "different")


def read_shards(out, mode, expected):
    """Require the complete numeric sequence and consistent tensors before any publication."""
    if mode not in MODES or expected < 1:
        raise ValueError("unknown exposure mode or invalid shard count")
    files = {}
    for path in (out / "shards").glob(f"{mode}_*.pt"):
        match = re.fullmatch(rf"{mode}_([0-9]+)\.pt", path.name)
        if not match or int(match[1]) in files:
            raise ValueError(f"invalid or duplicate starting index in {path.name}")
        files[int(match[1])] = path
    if len(files) != expected:
        raise ValueError(f"expected {expected} shards of mode {mode}, found {len(files)}")
    parts = {key: [] for key in ("obs_af", "sign_af", "obs_bf", "sign_bf")}
    offset = verified = 0
    width = None
    for start, path in sorted(files.items()):
        if start != offset:
            raise ValueError(f"expected world {offset}, found {start}")
        data = torch.load(path, weights_only=True)
        if set(data) != set(parts) or any(not isinstance(t, torch.Tensor) or t.dtype != torch.float32 for t in data.values()):
            raise ValueError(f"invalid shard fields in {path.name}")
        obs = data["obs_af"]
        if obs.ndim != 2 or obs.numel() == 0:
            raise ValueError(f"empty or malformed shard {path.name}")
        if width is None:
            width = obs.shape[1]
        for suffix in ("af", "bf"):
            x, y = data[f"obs_{suffix}"], data[f"sign_{suffix}"]
            if suffix == "bf" and x.shape == y.shape == (0,):
                continue
            if x.ndim != 2 or x.shape[1] != width or y.shape != (len(x), 13):
                raise ValueError(f"mismatched {suffix} observations and signs in {path.name}")
            if suffix == "bf":
                if verified != offset or len(x) > len(obs):
                    raise ValueError(f"beta-first samples must be a prefix in {path.name}")
                verified += len(x)
            parts[f"obs_{suffix}"].append(x)
            parts[f"sign_{suffix}"].append(y)
        offset += len(obs)
    return {k: torch.cat(rows) if rows else torch.zeros(0) for k, rows in parts.items()}


def save_dataset(out, mode, combined):
    if mode not in MODES:
        raise ValueError("unknown exposure mode")
    with (out / f"data_{mode}.pt").open("xb") as stream:
        torch.save(combined, stream)


def merge(out, mode, expected):
    combined = read_shards(out, mode, expected)
    save_dataset(out, mode, combined)
    return combined


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="experiment directory holding shards/")
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--shards", required=True, type=int, help="the number of shards that must be present")
    args = p.parse_args()
    data = merge(args.out.resolve(), args.mode, args.shards)
    print(args.mode, {k: tuple(v.shape) for k, v in data.items()})


if __name__ == "__main__":
    main()
