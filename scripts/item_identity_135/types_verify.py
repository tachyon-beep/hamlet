#!/usr/bin/env python3
"""Check that a real FOUR-type pack with no exposed item variable publishes the tensors types_train.py uses.

    uv run python scripts/item_identity_135/types_verify.py --out DIR --n 24 > DIR/types_verify.out

types_train.py assigns four types to the items of real two-type `none` observations outside the tree. For
each of the first N worlds this compiles a real four-type pack (alpha, beta, gamma, delta; one profile each;
gamma acts like alpha and delta like beta) with the same cells in the same rule order as a real two-type
pack, and compares the two reset observations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.item_identity_135.binding_common import RULE_GROUPING, sample_world
from scripts.item_identity_135.packlib import ALPHA_USE, BETA_USE, compile_pack, make_pack, rows, start

FOUR = ("alpha", "beta", "gamma", "delta")
TWO_OF = {"alpha": "alpha", "beta": "alpha", "gamma": "beta", "delta": "beta"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="directory that receives the packs")
    p.add_argument("--n", type=int, required=True, help="number of worlds to check")
    args = p.parse_args()
    packs = args.out.resolve() / "packs_types_verify"
    rng = np.random.default_rng(6)
    full = 0
    per_type = {}
    dims = set()
    for idx in range(args.n):
        cells, _ = sample_world(idx)
        types = sorted((FOUR[i] for i in rng.integers(0, 4, size=len(cells))), key=FOUR.index)
        four = make_pack(
            "four",
            packs_dir=packs,
            rule_grouping=RULE_GROUPING,
            expose="none",
            types=FOUR,
            profiles={"alpha": "pa", "beta": "pb", "gamma": "pc", "delta": "pd"},
            more_use={"gamma": ALPHA_USE, "delta": BETA_USE},
            appearance=list(zip(types, cells)),
            health_initial=1.0,
        )
        two = make_pack(
            "two",
            packs_dir=packs,
            rule_grouping=RULE_GROUPING,
            expose="none",
            appearance=[(TWO_OF[t], c) for t, c in zip(types, cells)],
            health_initial=1.0,
        )
        e4, o4, _ = start(compile_pack(four))
        e2, o2, _ = start(compile_pack(two))
        dims.add((o4.shape[1], o2.shape[1]))
        full += int(o4.shape == o2.shape and torch.equal(o4, o2))
        for t in ("self", "affordance", "item", "effect", "variable_element"):
            a, b = rows(e4, o4, t)[0], rows(e2, o2, t)[0]
            per_type[t] = per_type.get(t, 0) + int(a.shape == b.shape and torch.equal(a, b))
    print(f"worlds checked: {args.n}; (four-type dim, two-type dim) seen: {sorted(dims)}")
    print(f"whole observation bit-equal: {full}/{args.n}")
    print("rows bit-equal by token type: " + ", ".join(f"{t} {c}/{args.n}" for t, c in per_type.items()))


if __name__ == "__main__":
    main()
