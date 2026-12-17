"""Shared pack builder for the issue #135 item-identity scripts.

Builds copies of ``configs/test/items_smoke`` with two item types (alpha, beta), compiles them and
reads real observation tensors from a real environment. Every pack is written under the
``packs_dir`` the caller passes. Nothing is written inside the repository.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.agent.token_input import TokenInputAssembler
from townlet.universe.compiler import UniverseCompiler

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "configs" / "test" / "items_smoke"
RECURRENT_LEARNER = REPO / "configs" / "test" / "bac_remediation" / "recurrent" / "levels" / "L0_0_minimal" / "learner.yaml"
LEVEL = "L0_smoke"
X, Y, START = [3, 3], [4, 1], [3, 2]

FLAT = {"type": "flat_mlp", "hidden": [64], "activation": "relu", "dropout": 0.0, "layer_norm": False}

ALPHA_USE = [{"modify": "energy", "value": "energy + 0.3"}]
BETA_USE = [{"modify": "health", "value": "health - 0.4"}]  # opposite-sign behaviour on another meter

# How make_pack turns the authored (type, cell) placements into appearance rules.
#   per_placement: one fixed-placement rule per placement, in the order given (the probe scripts).
#   per_type:      one rule per type, its cells grouped in first-appearance order (the binding
#                  experiment: the compiler refuses two rules for one type).
# The two agree whenever every type is placed at most once.
RULE_GROUPINGS = ("per_placement", "per_type")


def token_set(slot_identity, mode="interaction_mlp", agg="mean"):
    row = {"mode": "interaction_mlp", "hidden_width": 16} if mode == "interaction_mlp" else {"mode": "linear"}
    aggregator = {"type": "mean"} if agg == "mean" else {"type": "attention", "num_heads": 4}
    return {"type": "token_set", "slot_identity": slot_identity, "row_encoder": row, "token_embed_dim": 16, "aggregator": aggregator}


def item_type(tid, profile, on_use):
    return {
        "id": tid,
        "exclusive": True,
        "item_profile": profile,
        "description": f"type {tid}",
        "duration": None,
        "cooldown": None,
        "interactions": {"local_commands": [], "inventory_commands": [], "on_pickup": [], "on_use": on_use, "on_drop": []},
        "name": tid.capitalize(),
        "icon": "x",
    }


def item_var(name, profile, *, exposed, lo=0.0, hi=100.0, initial=100.0):
    d = {
        "id": name,
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "scope": "item",
        "type": "scalar",
        "lifetime": "episode",
        "exposed_to": [],
        "item_profile": profile,
        "initial_value": initial,
        "bounds": None,
    }
    if exposed:
        d.update(
            {
                "semantic_type": "custom",
                "exposed_to": ["agent"],
                "normalization": {"kind": "minmax", "min": lo, "max": hi, "clip": True},
            }
        )
    return d


def appearance_rules(appearance, rename, rule_grouping):
    if rule_grouping == "per_placement":
        return [
            {
                "item_type": rename.get(t, t),
                "max_total": None,
                "when": None,
                "spawn_count": 1,
                "placement": {"mode": "fixed", "fixed_positions": [list(c)]},
                "schedule": None,
            }
            for t, c in appearance
        ]
    if rule_grouping == "per_type":
        grouped = {}
        for t, c in appearance:
            grouped.setdefault(t, []).append(list(c))
        return [
            {
                "item_type": rename.get(t, t),
                "max_total": None,
                "when": None,
                "spawn_count": len(cs),
                "placement": {"mode": "fixed", "fixed_positions": cs},
                "schedule": None,
            }
            for t, cs in grouped.items()
        ]
    raise ValueError(f"rule_grouping must be one of {RULE_GROUPINGS}, got {rule_grouping!r}")


def make_pack(
    name,
    *,
    packs_dir,
    rule_grouping,
    expose="none",
    types=("alpha", "beta"),
    profiles=None,
    appearance=(),
    encoder=None,
    memory=None,
    vision=None,
    world_cap=10,
    agent_cap=3,
    extra_vars=(),
    start=START,
    rename=None,
    profile_order=None,
    health_initial=0.5,
    beta_use=BETA_USE,
    more_use=None,
):
    """Write the pack ``packs_dir/name`` and return its path.

    packs_dir: directory that receives the pack (required; any existing pack of that name is replaced).
    rule_grouping: "per_placement" or "per_type" (required; see RULE_GROUPINGS).
    expose: none | identical | different | one | shared (= both types on one profile, exposed var).
    appearance: sequence of (type, cell) placements.
    beta_use: beta's on_use effects.
    more_use: on_use effects for types other than alpha and beta, as {type: effects} (required for such types).
    """
    dest = Path(packs_dir) / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC, dest)
    profiles = dict(profiles or ({"alpha": "pa", "beta": "pa"} if expose == "shared" else {"alpha": "pa", "beta": "pb"}))
    use = {"alpha": ALPHA_USE, "beta": beta_use, **(more_use or {})}
    rename = rename or {}
    cat = {
        "items": {
            "version": "1.0",
            "item_types": [item_type(rename.get(t, t), profiles[t], use[t]) for t in types],
            "max_items_per_agent": agent_cap,
            "max_items_in_world": world_cap,
        }
    }
    (dest / "items.yaml").write_text(yaml.safe_dump(cat, sort_keys=False))
    v = yaml.safe_load((dest / "variables.yaml").read_text())
    decl = [d for d in v["variables"]["declarations"] if d.get("scope") != "item"]
    for d in decl:
        if d["id"] in ("energy", "health"):
            d["initial_value"] = 0.5 if d["id"] == "energy" else health_initial
    plist = profile_order or sorted(set(profiles.values()))
    for p in plist:
        decl.append(item_var("condition", p, exposed=False))  # effects.yaml reads item.condition on every profile
    if expose in ("identical", "shared"):
        for p in plist:
            decl.append(item_var("charge", p, exposed=True))
    elif expose == "different":
        decl.append(item_var("charge", "pa", exposed=True, hi=100.0, initial=100.0))
        decl.append(item_var("charge", "pb", exposed=True, hi=200.0, initial=100.0))
    elif expose == "one":
        decl.append(item_var("charge", "pa", exposed=True))
    decl.extend(extra_vars)
    v["variables"]["item_profiles"] = plist
    v["variables"]["declarations"] = decl
    (dest / "variables.yaml").write_text(yaml.safe_dump(v, sort_keys=False))
    lvl = dest / "levels" / LEVEL
    rules = appearance_rules(appearance, rename, rule_grouping)
    (lvl / "items.yaml").write_text(yaml.safe_dump({"items_appearance": {"version": "1.0", "items": rules}}, sort_keys=False))
    a = yaml.safe_load((lvl / "arena.yaml").read_text())
    a["arena"]["zones"] = {"start": {"box": [list(start), list(start)]}}
    a["arena"]["spawn"] = {"type": "random", "zone": "start", "avoid_affordances": False}
    a["arena"]["placement"]["affordances"]["energy_station"] = {"type": "fixed", "at": [0, 4]}
    (lvl / "arena.yaml").write_text(yaml.safe_dump(a, sort_keys=False))
    if vision is not None:
        level_doc = yaml.safe_load((lvl / "level.yaml").read_text())
        level_doc["level"]["active_vision"] = "partial"
        level_doc["level"]["vision_range"] = vision
        (lvl / "level.yaml").write_text(yaml.safe_dump(level_doc, sort_keys=False))
    b = yaml.safe_load((dest / "brain.yaml").read_text())
    if encoder is not None:
        b["brain"]["encoder"] = encoder
    if memory is not None:
        b["brain"]["memory"] = memory
    (dest / "brain.yaml").write_text(yaml.safe_dump(b, sort_keys=False))
    if memory is not None and memory.get("type") == "lstm":
        rec = yaml.safe_load(RECURRENT_LEARNER.read_text())
        ln = yaml.safe_load((lvl / "learner.yaml").read_text())
        ln["learner"]["replay"] = rec["learner"]["replay"]
        ln["learner"]["update"] = rec["learner"]["update"]
        (lvl / "learner.yaml").write_text(yaml.safe_dump(ln, sort_keys=False))
    return dest


def compile_pack(path):
    return UniverseCompiler().compile(path, use_cache=False)


def start(universe):
    env = create_world_environment(universe, level=LEVEL, worlds=("w",), device="cpu")
    obs, step = start_manual_episode(env)
    return env, obs, step


def act(env, step, name):
    step(torch.tensor([env.action_ids[name]], dtype=torch.long))
    return env._get_observations()


def rows(env, obs, type_name):
    lay = env.token_spec.compact_layout().get_type(type_name)
    return obs[0, lay.start : lay.end].view(lay.capacity, lay.compact_row_width), lay


def expanded(env, obs, type_name):
    """The fixed rows a token_set network consumes (static context + dynamic lanes)."""
    r, _ = rows(env, obs, type_name)
    return TokenInputAssembler(env.token_spec).expand_type(type_name, r.unsqueeze(0))[0]


def same(a, b):
    return a.shape == b.shape and bool(torch.equal(a, b))


def present(env, obs, type_name):
    r, lay = rows(env, obs, type_name)
    b = env.token_spec.get_type(type_name).slot_bindings
    return [(i, b[i].filler_ref, [round(x, 4) for x in r[i].tolist()]) for i in range(lay.capacity) if r[i, 0] != 0]


def compare(tag, ea, oa, eb, ob):
    out = {"full": same(oa, ob)}
    for t in ("self", "item", "variable_element", "effect", "affordance"):
        out[t] = same(rows(ea, oa, t)[0], rows(eb, ob, t)[0])
    for t in ("item", "variable_element"):
        xa, xb = expanded(ea, oa, t), expanded(eb, ob, t)
        out[t + "_expanded"] = same(xa, xb)
        # multiset of present expanded rows (what a permutation-invariant reader with no slot embedding sees)
        pa = sorted(tuple(r.tolist()) for r in xa if r[0] != 0)
        pb = sorted(tuple(r.tolist()) for r in xb if r[0] != 0)
        out[t + "_present_multiset"] = pa == pb
    print(f"{tag:58s} " + " ".join(f"{k}={'SAME' if v else 'DIFF'}" for k, v in out.items()))
    return out
