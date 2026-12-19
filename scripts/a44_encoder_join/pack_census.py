#!/usr/bin/env python3
"""A44 census: the pack counts and row counts the groups-and-capacity plan compares designs on.

    uv run python scripts/a44_encoder_join/pack_census.py --scratch DIR

Nothing is written inside the repository: every compile runs with the cache off, and the one
changed pack is a copy under DIR.

Part 1 [compiled]. The six shipped packs that declare item types: brain, item rows, item-member
rows, item-scope effect rows, ``total_dims`` and compact row widths, read from the compiled token
spec of the pack's first level.

Part 2 [compiled, stand-in]. Increase the ground limit in a private copy of
``configs/test/items_smoke`` to make 39 total arena rows. Keep the three groups at 13 each.

Part 3 [counted]. Count declared item groups, published members, variable traits,
agent and affordance members and encoder types over all packs.

Part 4 [compiled]. Cross-check each item group's name, capacity, identity and
member order against every compiled level. The earlier profile-hash comparison
is preserved at revision b22e40ffb1 and in results/pack_census.txt.

Part 5 [arithmetic]. Row and width formulas for the constructed step-B packs, so the plan's
figures can be recomputed. Rows: a block per group, sum over groups of k * (1 + m + e); a pooled
arena, N * (1 + sum of m + e). Widths are the compact widths printed in part 1.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from townlet.universe.compiler import UniverseCompiler  # noqa: E402
from townlet.vfs.schema import VariableScope  # noqa: E402

CONFIGS = REPO / "configs"
ITEM_PACKS = (
    "reference/lunchbox",
    "reference/model_pack",
    "test/item_profile_rows",
    "test/items_smoke",
    "test/token_transfer_b",
    "trial_k_cold",
)


def pack_roots(base):
    """Pack roots as scripts/validate_compiler_cli.py finds them: a directory that holds levels/."""
    found = []

    def scan(path):
        if (path / "levels").is_dir():
            found.append(path)
            return
        for entry in sorted(path.iterdir()):
            if entry.is_dir():
                scan(entry)

    scan(base)
    return found


def compile_pack(path):
    return UniverseCompiler().compile(Path(path), use_cache=False, write_cache=False)


def row_counts(universe):
    level = universe.get_level(universe.available_levels[0])
    spec = level.token_spec
    members = sum(1 for b in spec.get_type("variable_element").slot_bindings if b.scope == VariableScope.ITEM)
    effects = sum(1 for b in spec.get_type("effect").slot_bindings if b.filler_ref.startswith("effect:item:"))
    compact = spec.compact_layout()
    widths = {t.type_name: len(t.dynamic_features) for t in compact.types if t.type_name in ("item", "variable_element", "effect")}
    return {
        "brain": level.brain.encoder.type,
        "item_rows": spec.get_type("item").capacity,
        "item_member_rows": members,
        "item_effect_rows": effects,
        "total_dims": spec.total_dims,
        "compact_widths": widths,
    }


def families(pack):
    """Every top-level family of a pack, whichever file holds it."""
    merged = {}
    for path in sorted(pack.rglob("*.yaml")):
        data = yaml.safe_load(path.read_text())
        if isinstance(data, dict):
            for key, value in data.items():
                merged.setdefault(key, []).append(value)
    return merged


def encoder_types(node, found):
    if isinstance(node, dict):
        encoder = node.get("encoder")
        if isinstance(encoder, dict) and "type" in encoder:
            found.add(encoder["type"])
        for value in node.values():
            encoder_types(value, found)
    elif isinstance(node, list):
        for value in node:
            encoder_types(value, found)


def declared(pack):
    fams = families(pack)
    types = [t["id"] for items in fams.get("items", []) for t in (items or {}).get("item_types") or []]
    item_groups, exposed, scopes = [], [], Counter()
    traits = any(v.get("traits") for v in fams.get("variables", []) if v)
    for family in fams.get("groups", []):
        traits = traits or bool(family.get("member_traits"))
        for group in family["groups"]:
            members = group["members"]
            scopes[group["kind"]] += sum(m["type"] != "collection" for m in members)
            if group["kind"] == "item":
                item_groups.append((group["name"], group["capacity"], group["identity"], tuple(m["id"] for m in members)))
                exposed.extend(f"{group['name']}.{m['id']}" for m in members if m.get("exposed_to"))
    encoders = set()
    encoder_types(fams, encoders)
    return {
        "types": types,
        "item_groups": item_groups,
        "exposed_item_members": exposed,
        "scopes": scopes,
        "variable_traits": traits,
        "encoders": sorted(encoders),
    }


def part_1():
    print("== Part 1 [compiled]: the six item packs ==")
    for name in ITEM_PACKS:
        print(name, row_counts(compile_pack(CONFIGS / name)))


def part_2(scratch):
    print("== Part 2 [compiled, stand-in]: items_smoke with an arena of 39 ==")
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        copy = Path(temp) / "items_smoke_arena_39"
        shutil.copytree(CONFIGS / "test" / "items_smoke", copy)
        path = copy / "items.yaml"
        data = yaml.safe_load(path.read_text())
        groups = yaml.safe_load((copy / "groups.yaml").read_text())["groups"]["groups"]
        per_agent = next(m["capacity"] for g in groups if g["kind"] == "agent" for m in g["members"] if m["type"] == "collection")
        print("as shipped: max_items_in_world", data["items"]["max_items_in_world"], "bag capacity", per_agent)
        data["items"]["max_items_in_world"] = 39 - per_agent
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        print("stand-in: max_items_in_world", 39 - per_agent, row_counts(compile_pack(copy)))


def part_3():
    print("== Part 3 [counted]: declarations over every pack ==")
    packs = pack_roots(CONFIGS)
    facts = {str(p.relative_to(CONFIGS)): declared(p) for p in packs}
    with_types = [n for n, f in facts.items() if f["types"]]
    exposing = [n for n, f in facts.items() if f["exposed_item_members"]]
    token_set = [n for n, f in facts.items() if f["encoders"] == ["token_set"]]
    print("packs", len(packs))
    print("packs with item types", len(with_types), {n: facts[n]["types"] for n in with_types})
    print("packs exposing an item variable", len(exposing), {n: facts[n]["exposed_item_members"] for n in exposing})
    print("packs with an agent-scope variable", len([n for n, f in facts.items() if f["scopes"]["agent"]]))
    print("packs with an affordance-scope variable", sorted(n for n, f in facts.items() if f["scopes"]["affordance"]))
    print("packs with a variable trait", sorted(n for n, f in facts.items() if f["variable_traits"]))
    print("encoder types", dict(Counter(tuple(f["encoders"]) for f in facts.values())))
    print("token_set packs with item types", sorted(set(token_set) & set(with_types)))
    print("token_set packs exposing an item variable", sorted(set(token_set) & set(exposing)))
    return facts


def part_4(facts):
    print("== Part 4 [compiled]: item group rosters, capacities and identities ==")
    for name, fact in facts.items():
        if not (fact["types"] or fact["item_groups"]):
            continue
        universe = compile_pack(CONFIGS / name)
        for level in universe.available_levels:
            table = universe.group_table(level)
            actual = [(g.name, g.capacity, g.identity, g.members) for g in table.of_kind("item")]
            if actual != fact["item_groups"]:
                raise ValueError(f"compiled item group mismatch in {name}/{level}")
            print(name, level, table.arena_rows, actual)


def part_5(widths):
    print("== Part 5 [arithmetic]: constructed step-B packs ==")
    item, member, effect = widths["item"], widths["variable_element"], widths["effect"]

    def blocks(capacities, members, budget):
        rows = sum(k * (1 + members + budget) for k in capacities)
        dims = sum(k * (item + members * member + budget * effect) for k in capacities)
        return rows, dims

    def pool(size, groups, members, budget, lane):
        rows = size * (1 + groups * members + budget)
        dims = size * (item + lane + groups * members * member + budget * effect)
        return rows, dims

    cases = (
        ("X: 4 agents, bag 3, ground 10; 6 observed groups, 1 exposed member each, item effect budget 1", 22, 6, 1, 1, 6),
        ("Y: 2 agents, bag 4, ground 8; 12 observed groups, no members, no item effects", 16, 12, 0, 0, 3),
        ("Z: 2 agents, bag 2, ground 6; 3 observed groups, 2 exposed members each, item effect budget 0", 10, 3, 2, 0, 4),
    )
    for label, size, groups, members, budget, tight in cases:
        print(label)
        print("  pool, selector lane (rows, dims)", pool(size, groups, members, budget, 1))
        print("  pool, selector expanded to a one-hot for flat_mlp (rows, dims)", pool(size, groups, members, budget, groups))
        print("  blocks, each group at the pool size (rows, dims)", blocks([size] * groups, members, budget))
        print(f"  blocks, each group capped at {tight} (rows, dims)", blocks([tight] * groups, members, budget))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scratch", type=Path, required=True, help="a directory outside the checkout for the one copied pack")
    args = p.parse_args()
    scratch = args.scratch.resolve()
    if REPO in scratch.parents or scratch == REPO:
        raise SystemExit("--scratch must be outside the checkout")
    scratch.mkdir(parents=True, exist_ok=True)
    part_1()
    part_2(scratch)
    facts = part_3()
    part_4(facts)
    part_5({"item": 9, "variable_element": 3, "effect": 6})


if __name__ == "__main__":
    main()
