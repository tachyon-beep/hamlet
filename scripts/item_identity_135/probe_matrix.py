#!/usr/bin/env python3
"""Probe cells 1-5 for issue #135: can an observation tell item type alpha from item type beta?

    uv run python scripts/item_identity_135/probe_matrix.py --out DIR > DIR/matrix.out

Every comparison compiles two real packs and compares their real reset/step observations
tensor-for-tensor. Packs are written under DIR/packs. The report goes to stdout.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.item_identity_135 import packlib
from scripts.item_identity_135.packlib import START, X, Y, act, compare, compile_pack, expanded, present, rows, start
from townlet.universe.dto.token_spec import identity_keys

RULE_GROUPING = "per_placement"


def ve_item_keys(env):
    spec = env.token_spec
    bindings = spec.get_type("variable_element").slot_bindings
    keys = identity_keys(spec)["variable_element"]
    return {b.slot_index: (b.filler_ref, k) for b, k in zip(bindings, keys) if b.scope.value == "item"}


def describe(tag, env, obs):
    print(f"   [{tag}] item rows:", present(env, obs, "item"))
    keys = ve_item_keys(env)
    for i, ref, vals in present(env, obs, "variable_element"):
        if i in keys:
            k = keys[i][1]
            print(f"   [{tag}] VE row {i} {ref} dyn={vals} IdentityKey=({k.kind},{k.name},{k.element},{k.owner_kind},{k.owner})")


def diff_lanes(ea, oa, eb, ob):
    """For the item-scope VE rows present in A and in B: which expanded lanes differ between A's row and B's row."""
    xa, xb = expanded(ea, oa, "variable_element"), expanded(eb, ob, "variable_element")
    ka, kb = ve_item_keys(ea), ve_item_keys(eb)
    ia = [i for i in ka if xa[i, 0] != 0]
    ib = [i for i in kb if xb[i, 0] != 0]
    feats = ("presence",) + ea.token_spec.get_type("variable_element").payload_features
    for i, j in zip(ia, ib):
        d = [(feats[n], round(xa[i, n].item(), 4), round(xb[j, n].item(), 4)) for n in range(xa.shape[1]) if xa[i, n] != xb[j, n]]
        lanes = d if d else "NONE (row content identical; only the row index differs)"
        print(f"   A row {i} ({ka[i][0]}) vs B row {j} ({kb[j][0]}): differing expanded lanes = {lanes}")


def cells_1_to_3(make_pack):
    print("=" * 30, "CELLS 1-3: single item at X, type A vs type B", "=" * 30)
    for expose in ("none", "shared", "identical", "different", "one"):
        print(f"--- expose={expose}")
        ua = compile_pack(make_pack(f"m_{expose}_A", expose=expose, appearance=[("alpha", X)]))
        ub = compile_pack(make_pack(f"m_{expose}_B", expose=expose, appearance=[("beta", X)]))
        ea, oa, sa = start(ua)
        eb, ob, sb = start(ub)
        compare(f"{expose}/ground (reset obs, agent at {START})", ea, oa, eb, ob)
        describe("A ground", ea, oa)
        describe("B ground", eb, ob)
        diff_lanes(ea, oa, eb, ob)
        act(ea, sa, "DOWN")
        act(eb, sb, "DOWN")
        oa = act(ea, sa, "GET")
        ob = act(eb, sb, "GET")
        compare(f"{expose}/held (after DOWN, GET)", ea, oa, eb, ob)
        describe("A held", ea, oa)
        describe("B held", eb, ob)
        oa = act(ea, sa, "USE_SLOT_0")
        ob = act(eb, sb, "USE_SLOT_0")
        compare(f"{expose}/after USE_SLOT_0 (behaviour control)", ea, oa, eb, ob)
        print("   agent VE after use  A:", present(ea, oa, "variable_element")[:2], " B:", present(eb, ob, "variable_element")[:2])


def cell_4(make_pack):
    print("=" * 30, "CELL 4: two items, slot swap / catalog reorder", "=" * 30)
    for expose in ("none", "identical"):
        print(f"--- expose={expose}")
        variants = {
            "S0 base: rules [alpha@X, beta@Y]": dict(appearance=[("alpha", X), ("beta", Y)]),
            "S1 rule order swapped: [beta@Y, alpha@X]": dict(appearance=[("beta", Y), ("alpha", X)]),
            "S2 types swapped: [beta@X, alpha@Y]": dict(appearance=[("beta", X), ("alpha", Y)]),
            "S3 catalog order (beta, alpha), rules as S0": dict(appearance=[("alpha", X), ("beta", Y)], types=("beta", "alpha")),
            "S4 item_profiles order [pb, pa], rules as S0": dict(appearance=[("alpha", X), ("beta", Y)], profile_order=["pb", "pa"]),
            "S5 S1 + types swapped: [alpha@Y, beta@X]": dict(appearance=[("alpha", Y), ("beta", X)]),
        }
        res = {}
        for n, (tag, kw) in enumerate(variants.items()):
            u = compile_pack(make_pack(f"s_{expose}_{n}", expose=expose, **kw))
            env, obs, _ = start(u)
            res[tag] = (env, obs)
            inst = [
                (it.item_type, tuple(it.position) if hasattr(it, "position") else None, it.vfs_index)
                for it in env.item_manager.worlds[0].active.values()
            ]
            print(f" {tag}: live items (type, pos, arena row) = {inst}")
            describe(tag[:2], env, obs)
        base = res["S0 base: rules [alpha@X, beta@Y]"]
        for tag, (env, obs) in list(res.items())[1:]:
            compare(f"S0 vs {tag[:44]}", base[0], base[1], env, obs)


def cell_5(make_pack):
    print("=" * 30, "CELL 5: hidden items under partial vision", "=" * 30)
    far, near, origin = [4, 4], [1, 0], [0, 0]
    for expose in ("none", "identical", "different"):
        for vr in (0.3,):
            packs = {
                "A far": [("alpha", far)],
                "B far": [("beta", far)],
                "empty": [],
                "A near": [("alpha", near)],
                "B near": [("beta", near)],
            }
            res = {}
            for n, (tag, app) in enumerate(packs.items()):
                env, obs, _ = start(compile_pack(make_pack(f"h_{expose}_{n}", expose=expose, appearance=app, vision=vr, start=origin)))
                res[tag] = (env, obs)
                it, _ = rows(env, obs, "item")
                ve, _ = rows(env, obs, "variable_element")
                keys = ve_item_keys(env)
                ve_item = ve[sorted(keys)] if keys else ve[:0]
                print(
                    f" expose={expose} vr={vr} {tag:7s}: live items={len(env.item_manager.worlds[0].active)} "
                    f"item rows abs-sum={it.abs().sum().item():.3f} "
                    f"item-scope VE rows abs-sum={ve_item.abs().sum().item():.3f} (n={ve_item.shape[0]})"
                )
            compare(f"hidden {expose}: A far vs B far", *res["A far"], *res["B far"])
            compare(f"hidden {expose}: A far vs empty world", *res["A far"], *res["empty"])
            compare(f"visible control {expose}: A near vs B near", *res["A near"], *res["B near"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="directory that receives the generated packs (under <out>/packs)")
    args = p.parse_args()
    packs_dir = args.out.resolve() / "packs"

    def make_pack(name, **kw):
        return packlib.make_pack(name, packs_dir=packs_dir, rule_grouping=RULE_GROUPING, **kw)

    cells_1_to_3(make_pack)
    cell_4(make_pack)
    cell_5(make_pack)


if __name__ == "__main__":
    main()
