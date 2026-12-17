#!/usr/bin/env python3
"""Probe cells 6-7 for issue #135: what the compiler says about two item types, and which hashes move.

    uv run python scripts/item_identity_135/probe_compiler.py --out DIR > DIR/compiler.out

Cell 6 compiles a two-item pack per (exposure, vision, brain) and prints whether it compiles, the
binding degradations and advisories, and every warning raised. Cell 7 prints which pack and level
hashes change under catalog edits. Packs are written under DIR/packs. The report goes to stdout.
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.item_identity_135 import packlib
from scripts.item_identity_135.packlib import FLAT, LEVEL, X, Y, compile_pack, item_var, token_set

RULE_GROUPING = "per_placement"
LSTM = {"type": "lstm", "hidden_size": 16, "num_layers": 1, "dropout": 0.0}
BRAINS = {
    "flat_mlp": dict(encoder=FLAT),
    "set none interaction_mlp/mean": dict(encoder=token_set("none")),
    "set none linear/attention": dict(encoder=token_set("none", "linear", "attention")),
    "set none linear/mean (sums)": dict(encoder=token_set("none", "linear", "mean")),
    "set learned interaction_mlp/mean": dict(encoder=token_set("learned")),
    "set learned linear/mean (sums)": dict(encoder=token_set("learned", "linear", "mean")),
    "set none interaction_mlp + lstm": dict(encoder=token_set("none"), memory=LSTM),
}
SWAPPED_BETA_USE = [{"modify": "money", "value": "money + 1"}]


def cell_6(make_pack):
    print("=" * 20, "CELL 6", "=" * 20)
    n = 0
    for expose in ("none", "shared", "identical", "different"):
        for vis in (None, 0.3):
            for bname, bkw in BRAINS.items():
                n += 1
                # health 1.0 vs energy 0.5 so the AGENT meters are not twins
                path = make_pack(f"c_{n:02d}", expose=expose, appearance=[("alpha", X), ("beta", Y)], vision=vis, health_initial=1.0, **bkw)
                tag = f"expose={expose:9s} vision={'partial' if vis else 'global ':7s} brain={bname:34s} [{path.name}]"
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    try:
                        u = compile_pack(path)
                        lv = u.get_level(LEVEL)
                        degradations = [
                            (d.kind if hasattr(d, "kind") else d, getattr(d, "token_type", None), getattr(d, "members", None))
                            for d in lv.binding_degradations
                        ]
                        print(f"{tag} -> COMPILES  degradations={degradations} advisories={list(lv.token_advisories)}")
                    except Exception as e:
                        print(f"{tag} -> REFUSED {type(e).__name__}: {e}")
                    for x in w:
                        print("      WARNING", x.category.__name__, x.message)


def hashes(u):
    lv = u.get_level(LEVEL)
    out = {}
    for obj, pre in ((u, "pack."), (lv, "level.")):
        for a in dir(obj):
            if a.endswith("_hash") and not a.startswith("_"):
                v = getattr(obj, a)
                if isinstance(v, str) or v is None:
                    out[pre + a] = v
    out["level.resume_hash"] = u.resume_hash_for_level(LEVEL)
    return out


def cell_7(make_pack):
    print("=" * 20, "CELL 7: hashes", "=" * 20)
    for base_expose in ("none", "identical"):
        app = [("alpha", X), ("beta", Y)]
        variants = {
            "baseline": dict(),
            "reorder types": dict(types=("beta", "alpha")),
            "rename alpha->gamma": dict(rename={"alpha": "gamma"}),
            "world cap 10->12": dict(world_cap=12),
            "agent cap 3->4": dict(agent_cap=4),
            "swap beta behaviour (on_use)": dict(beta_use=SWAPPED_BETA_USE),
            "expose var on one type": dict(extra_vars=[item_var("extra", "pa", exposed=True)]),
            "appearance rule order": dict(appearance=[("beta", Y), ("alpha", X)]),
        }
        found = {}
        for i, (name, kw) in enumerate(variants.items()):
            kw = dict(kw)
            kw.setdefault("appearance", app)
            p = make_pack(f"hsh_{base_expose}_{i}", expose=base_expose, **kw)
            found[name] = hashes(compile_pack(p))
        base = found["baseline"]
        names = list(variants)[1:]
        print(f"\nbaseline exposure = {base_expose}; cell = '.' unchanged vs baseline, 'CHG' changed")
        print(f"{'hash':34s} {'baseline':10s} " + " | ".join(f"{n[:22]:22s}" for n in names))
        for k in base:
            print(f"{k:34s} {str(base[k])[:8]:10s} " + " | ".join(f"{('.' if found[n][k] == base[k] else 'CHG'):22s}" for n in names))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="directory that receives the generated packs (under <out>/packs)")
    args = p.parse_args()
    packs_dir = args.out.resolve() / "packs"
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout, format="      LOG %(levelname)s %(name)s: %(message)s")

    def make_pack(name, **kw):
        return packlib.make_pack(name, packs_dir=packs_dir, rule_grouping=RULE_GROUPING, **kw)

    cell_6(make_pack)
    cell_7(make_pack)


if __name__ == "__main__":
    main()
