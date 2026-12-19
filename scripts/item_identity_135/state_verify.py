#!/usr/bin/env python3
"""Check the value-lane write of state_common.py against REAL observations.

    uv run python scripts/item_identity_135/state_verify.py --out DIR --n 24 > DIR/state_verify.out

For each of the first N worlds two real packs are compiled and reset: the `identical` pack (charge starts at
100 of 100 on both groups) and a pack whose charge starts at a on alpha and b on beta, with a
and b drawn per world. The second observation must equal the first with a/100 and b/100 written into the
value lane by `write_values`. That shows the lane written is the one the engine publishes a charge value in,
and that nothing else in the compact observation depends on the value. It does not exercise two instances
of ONE group holding different values. The pack format cannot author that at reset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.item_identity_135.binding_common import ICAP, RULE_GROUPING, Layout, appearance, real_obs, sample_world
from scripts.item_identity_135.packlib import compile_pack, item_var, make_pack, start
from scripts.item_identity_135.state_common import slot_values, write_values


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="directory that receives the packs")
    p.add_argument("--n", type=int, required=True, help="number of worlds to check")
    args = p.parse_args()
    packs = args.out.resolve() / "packs_state_verify"
    rng = np.random.default_rng(5)
    exact = close = other_cols = 0
    for idx in range(args.n):
        cells, signs = sample_world(idx)
        a, b = (float(x) for x in rng.integers(1, 100, size=2))
        env, _, base, slot_sign = real_obs("base", "identical", cells, signs, "AF", packs_dir=packs)
        layout = Layout(env)
        extra = {"alpha": [item_var("charge", exposed=True, initial=a)], "beta": [item_var("charge", exposed=True, initial=b)]}
        path = make_pack(
            f"valued_{idx}",
            packs_dir=packs,
            rule_grouping=RULE_GROUPING,
            expose="none",
            extra_vars=extra,
            appearance=appearance(cells, signs, "AF"),
            health_initial=1.0,
        )
        _, real, _ = start(compile_pack(path))
        values = torch.where(slot_sign > 0, a / 100.0, b / 100.0).unsqueeze(0) * (slot_sign != 0)
        synth = write_values(base, values, layout)
        assert real.shape == synth.shape
        exact += int(torch.equal(real, synth))
        close += int(torch.allclose(real, synth, atol=1e-6))
        diff = (real != base)[0].nonzero().flatten().tolist()
        vs, _, vw, _ = layout.ve
        value_cols = {vs + r * vw + 1 for blk in layout.blocks for r in range(blk[0], blk[0] + ICAP)}
        other_cols += len([c for c in diff if c not in value_cols])
        assert torch.allclose(slot_values(synth, layout), values, atol=1e-6)
    print(f"worlds checked: {args.n}")
    print(f"synthesised == real valued-pack observation, bit-exact: {exact}/{args.n}; within 1e-6: {close}/{args.n}")
    print(f"columns that differ between the two real packs outside the item-member value lanes: {other_cols}")


if __name__ == "__main__":
    main()
