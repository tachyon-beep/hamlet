"""Validation and collision-free results for the A44 reset experiments."""

from __future__ import annotations

import json
import math
from pathlib import Path

BUDGET = ("steps", "lr", "schedule", "requested_n_train", "n_train", "n_test", "input_dim", "batch")


def load_reset(path, n_train):
    import torch

    data = torch.load(path, weights_only=True)
    obs, sign = data["obs_af"], data["sign_af"]
    if (
        obs.ndim != 2
        or sign.shape != (len(obs), 13)
        or not 2 <= n_train < len(obs)
        or obs.dtype != torch.float32
        or sign.dtype != torch.float32
        or not torch.isfinite(obs).all()
        or not ((sign == 0) | (sign == 1) | (sign == -1)).all()
        or not (sign != 0).any(1).all()
    ):
        raise ValueError(f"invalid reset data or training split in {path}")
    return obs, sign


def validate_split(train, test):
    if len(train) < 2 or len(test) == 0:
        raise ValueError("need at least two training examples and one held-out example after filtering")


def run_and_record(args, prefix, fit):
    if args.n_train < 2 or args.steps < 1 or args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("expected a positive training budget and learning rate, at least two examples, and a non-negative seed")
    out = args.out.resolve()
    directory = (out / args.runs).resolve()
    if Path(args.runs).is_absolute() or directory == out or not directory.is_relative_to(out):
        raise ValueError("--runs must be a subdirectory of --out")
    filename = f"{prefix}_{args.steps}_{args.schedule}_lr{args.lr!r}_n{args.n_train}_s{args.seed}.json"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    result = {**fit(args), "requested_n_train": args.n_train}
    line = json.dumps(result, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line)


def grouped_results(directories, keys):
    """Group by actual sample counts as well as the requested budget, including historical controls."""
    groups = {}
    for directory in directories:
        paths = sorted(directory.glob("*.json"))
        if not paths:
            raise ValueError(f"no result files under {directory}")
        for path in paths:
            row = json.loads(path.read_text())
            key = (*[row[k] for k in keys], *[row.get(k) for k in BUDGET])
            group = groups.setdefault(key, [])
            if any(previous["seed"] == row["seed"] for previous in group):
                raise ValueError(f"duplicate seed {row['seed']} in {path}")
            group.append(row)
    for group in groups.values():
        group.sort(key=lambda row: row["seed"])
    return groups
