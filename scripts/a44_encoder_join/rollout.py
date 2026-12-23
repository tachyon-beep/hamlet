"""Real A44 measurement worlds. Labels come from live objects before reading any token."""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

import torch
import yaml

from scripts.item_identity_135.packlib import LEVEL, item_var, make_pack, token_set
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import DESCRIPTOR_BLOCK_FEATURES
from townlet.vfs.schema import VariableScope

ARENA = 8
OFFSET = ARENA // 2
NAMES = ("charge", "wear", "heat")
CELLS = tuple((x, y) for x in range(5) for y in range(5) if (x, y) not in ((0, 4), (3, 2)))
WORLD_SEED = 184410
ACTION_SEED = 392140


def compile_probe(scratch: Path, *, members: int, brain: str, identity: str, item_join: str = "coordinates"):
    """One group. Defaults and bounds distinguish the declarations without learned keys."""
    if members not in (1, 3) or brain not in ("imlp", "attn"):
        raise ValueError("unknown probe")
    config = token_set(identity) if brain == "imlp" else token_set(identity, mode="linear", agg="attention")
    config["item_join"] = item_join
    config["token_embed_dim"] = 64
    if brain == "imlp":
        config["row_encoder"]["hidden_width"] = 64

    declarations = [item_var(name, exposed=True, hi=1.0, initial=1 - i / 2) for i, name in enumerate(NAMES[:members])]
    declarations[0]["bounds"] = [0.0, 1.0]
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        pack = make_pack(
            "probe",
            packs_dir=tmp,
            rule_grouping="per_type",
            types=("alpha",),
            include_condition=False,
            encoder=config,
            health_initial=1.0,
            world_cap=ARENA,
            agent_cap=0,
            extra_vars={"alpha": declarations},
        )
        brain_file = pack / "brain.yaml"
        doc = yaml.safe_load(brain_file.read_text())
        doc["brain"]["head"] = {"type": "q", "hidden": [64], "activation": "relu", "layer_norm": True, "dropout": 0.0}
        brain_file.write_text(yaml.safe_dump(doc, sort_keys=False))
        effects = {
            "version": "1.0",
            "traits": {},
            "max_active_effects": {"global": 0, "agent": 0, "item": 1, "affordance": 0},
            "execution_limits": {
                "max_work_per_world_tick": 100_000,
                "max_pending_per_world": 10_000,
                "max_delay_ticks": 1_000,
                "max_cascade_depth": 10,
            },
            "effect_definitions": [
                {
                    "id": "decay",
                    "scope": "item",
                    "duration": 12,
                    "reapply_policy": "renew",
                    "observable": False,
                    "subject_disclosure": None,
                    "on_spawn": [],
                    "on_despawn": [],
                    "on_interrupt": [],
                    "on_tick": [{"modify": f"item.{name}", "value": f"item.{name} - 0.0078125"} for name in NAMES[:members]],
                }
            ],
        }
        (pack / "effects.yaml").write_text(yaml.safe_dump({"effects": effects}, sort_keys=False))
        universe = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    if descriptor_rank(universe.get_level(LEVEL).token_spec) != members:
        raise ValueError("the published descriptors cannot linearly distinguish the members")
    return universe


def descriptor_rank(spec):
    """Static descriptors at slot zero have no owner coordinate signal."""
    schema = spec.get_type("variable_element")
    columns = [schema.payload_features.index(name) for name in DESCRIPTOR_BLOCK_FEATURES]
    rows = torch.tensor([schema.slot_context_payloads[i] for i in member_blocks(spec).values()])
    return int(torch.linalg.matrix_rank(rows[:, columns]))


def member_blocks(spec):
    """Read the owner slots from the compiled bindings and require a complete block for each member."""
    rows = [r for r in spec.get_type("variable_element").slot_bindings if r.scope == VariableScope.ITEM]
    width = spec.get_type("item").capacity
    blocks = {}
    for start in range(0, len(rows), width):
        first = rows[start]
        prefix = first.filler_ref.split("[")[0]
        name = prefix.split(".")[-1]
        expected = [(first.slot_index + i, f"{prefix}[{i}]") for i in range(width)]
        actual = [(r.slot_index, r.filler_ref) for r in rows[start : start + width]]
        if expected != actual or name in blocks:
            raise ValueError("ambiguous member rows in probe pack")
        blocks[name] = first.slot_index
    if set(blocks) != set(NAMES[: len(blocks)]) or len(blocks) not in (1, 3):
        raise ValueError("probe member declarations changed")
    return blocks


def _birth(env, lane, cell, values):
    manager = env.item_manager
    item = manager.spawn_item(lane, "alpha", cell, env.global_tick, initial_state=values)
    if item is None:
        raise RuntimeError("unexpected refused birth")
    if values:
        effect = env.effect_manager.spawn_effect(
            "decay",
            item.vfs_index,
            1.0,
            env.global_tick,
            vfs_registry=env.vfs_registry,
            item_manager=manager,
            world=lane,
        )
        if effect is None:
            raise RuntimeError("unexpected refused effect")
    return item


def _refresh(env, lane, rng, offset, names, tick, swapped):
    manager = env.item_manager
    current = manager.items_in_world(lane)
    if tick:
        manager.despawn_item(rng.choice(current).instance_id, env.global_tick)
        count = 1
    else:
        count = 2 if swapped is not None else rng.randint(2, OFFSET)
    # Use normal allocation and despawn to change where the same item will live.
    fillers = [_birth(env, lane, (0, 0), None) for _ in range(offset)]
    occupied = {tuple(item.position) for item in manager.items_in_world(lane) if item not in fillers}
    choices = [cell for cell in CELLS if cell not in occupied]
    cells = rng.sample(choices, count)
    if swapped is not None:
        while cells[0][0] - cells[0][1] == cells[1][0] - cells[1][1]:
            cells = rng.sample(choices, count)
    for i, cell in enumerate(cells):
        if swapped is None:
            values = {name: rng.randrange(128, 1025) / 1024 for name in names}
        else:
            triplets = ((0.875, 0.125, 0.5), (0.125, 0.875, 0.5))
            values = dict(zip(names, triplets[i ^ int(swapped)], strict=True))
        _birth(env, lane, cell, values)
    for item in fillers:
        manager.despawn_item(item.instance_id, env.global_tick)


def _state(env, names, offset):
    """Independent ground truth from the engine. Unbound reference uses only marginal sums."""
    records = []
    for lane in range(env.num_agents):
        ids, cells, values = [-1] * ARENA, [(0, 0)] * ARENA, [(0.0,) * len(names)] * ARENA
        amounts, weights = [], []
        for item in env.item_manager.items_in_world(lane):
            slot = item.vfs_index - ARENA * lane
            if not offset <= slot < offset + OFFSET or ids[slot] != -1:
                raise ValueError("unexpected occupied row")
            ids[slot] = item.instance_id
            x, y = cells[slot] = tuple(item.position)
            values[slot] = tuple(env.vfs_registry.read_item(item.item_profile, k, item.vfs_index, reader="engine") for k in names)
            amounts.append(values[slot][0])
            weights.append(0.5 + (x - y) / 4)
        y = sum(a * w for a, w in zip(amounts, weights, strict=True))
        records.append((ids, cells, values, len(amounts), y, sum(amounts) * sum(weights) / len(amounts)))
    return dict(
        zip(("ids", "cells", "values", "counts", "y", "reference"), (torch.tensor(x) for x in zip(*records, strict=True)), strict=True)
    )


def _rows(obs, spec, name):
    layout = spec.compact_layout().get_type(name)
    return obs[:, layout.start : layout.end].view(obs.shape[0], layout.capacity, layout.compact_row_width)


def _verify_tokens(data, spec):
    live = data["ids"] >= 0
    items = _rows(data["obs"], spec, "item")
    if not torch.equal(items[:, :, 0].bool(), live) or not torch.equal(items[:, :, 1:3], data["cells"] / 4):
        raise ValueError("published positions do not agree with live items")
    if not torch.equal(items[:, :, 6], live * (torch.arange(ARENA) / ARENA)):
        raise ValueError("published slot does not agree with live item")
    variables = _rows(data["obs"], spec, "variable_element")
    for name, start in member_blocks(spec).items():
        rows = variables[:, start : start + ARENA]
        if not torch.equal(rows[:, :, 0].bool(), live) or not torch.equal(rows[:, :, 1], data["values"][:, :, NAMES.index(name)]):
            raise ValueError(f"published {name} does not agree with registry")


def collect(universe, *, first, count, offset, ticks, swapped=None):
    """Consecutive trajectories. Each owns independent action and world draws keyed by trajectory number."""
    if offset not in (0, OFFSET) or not (1 <= ticks <= 8):
        raise ValueError("invalid rollout shape")
    numbers = range(first, first + count)
    env = create_world_environment(universe, level=LEVEL, worlds=tuple(f"probe-{i}" for i in numbers), device="cpu")
    _, step = start_manual_episode(env)
    names = NAMES[: len(member_blocks(env.token_spec))]
    if swapped is not None and (len(names) != 3 or ticks != 1):
        raise ValueError("equal-sum pairs need three members and one tick")
    slots = [random.Random(WORLD_SEED + i) for i in numbers]
    actions = [random.Random(ACTION_SEED + i) for i in numbers]
    allowed = [a.id for a in env.action_space.actions if a.type == "movement" or a.name == "WAIT"]
    frames = []
    for tick in range(ticks):
        if tick % 2 == 0:
            for lane, rng in enumerate(slots):
                _refresh(env, lane, rng, offset, names, tick, swapped)
        masks = env.get_action_masks().tolist()
        picked = torch.tensor([rng.choice([i for i in allowed if mask[i]]) for rng, mask in zip(actions, masks, strict=True)])
        after = step(picked)
        if after.dones.any():
            raise ValueError("probe ended early")
        state = _state(env, names, offset)
        if frames:
            same = (state["ids"] == frames[-1]["ids"]) & (state["ids"] >= 0)
            if not torch.equal(state["values"][same], frames[-1]["values"][same] - 1 / 128):
                raise ValueError("live member did not decay as declared")
        frames.append(dict(**state, actions=picked, obs=after.observations.clone()))
    result = {key: torch.stack([row[key] for row in frames], dim=1).flatten(0, 1) for key in frames[0]}
    _verify_tokens(result, env.token_spec)
    return result


def verify_pair(universe, seen, shifted):
    """Require an exact physical shift, including member rows and every unrelated lane."""
    spec = universe.get_level(LEVEL).token_spec
    expected = seen["obs"].clone()
    items = _rows(expected, spec, "item")
    items.copy_(items.roll(OFFSET, dims=1))
    items[:, :, 6] += items[:, :, 0] * OFFSET / ARENA
    variables = _rows(expected, spec, "variable_element")
    for start in member_blocks(spec).values():
        rows = variables[:, start : start + ARENA]
        rows.copy_(rows.roll(OFFSET, dims=1))
    if not torch.equal(expected, shifted["obs"]) or any(
        not torch.equal(seen[key], shifted[key]) for key in ("y", "reference", "actions", "counts")
    ):
        raise ValueError("held-out worlds are not paired")
