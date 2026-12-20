"""Finite, owned simulator evidence for the current single-agent-world profile."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from tests.test_townlet.helpers.meter_registry import env_field
from townlet.config.world_roster import WorldAcceptedEpisode
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.world.expression.ast_nodes import FunctionCall

DRAW_SITE = "pw12.snapshot.diagnostic"
PHYSICAL = (
    "positions",
    "_velocity",
    "meters",
    "dones",
    "step_counts",
    "intrinsic_weights",
    "interaction_progress",
    "last_interaction_position",
)


@dataclass(frozen=True)
class TensorReading:
    dtype: torch.dtype | str
    shape: tuple[int, ...]
    data: bytes

    @classmethod
    def capture(cls, value: torch.Tensor) -> TensorReading:
        value = value.detach().cpu().contiguous()
        return cls(value.dtype, tuple(value.shape), value.reshape(-1).view(torch.uint8).numpy().tobytes())


@dataclass(frozen=True)
class SnapshotInventory:
    items: bool
    effects: bool
    history: bool
    curiosity_scope: str
    ema_keys: frozenset[tuple[str, float]]


@dataclass(frozen=True)
class StepReading:
    tick: int
    result: tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]
    bound_world_ids: tuple[str, ...]
    _accepted: WorldAcceptedEpisode
    _sealed_rows: tuple[Mapping[str, Any], ...]

    @classmethod
    def capture(cls, env: VectorizedHamletEnv, result: tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]) -> StepReading:
        accepted = env._world_accepted
        if accepted is None:
            raise ValueError("step receipt requires an accepted ENV episode")
        env.validate_accepted_episode(accepted=accepted)
        observation = result[0]
        live = env._encode_observations()
        if observation.dtype != live.dtype or not torch.equal(observation, live):
            raise ValueError("step observation contradicts current ENV output")
        ids = env.world_ids
        return cls(env.global_tick, result, ids, accepted, tuple(_freeze(_step_row(result, row, len(ids))) for row in range(len(ids))))


@dataclass(frozen=True)
class WorldSnapshot:
    world_id: str
    row: int
    tick: int
    owned: Mapping[str, Any]
    shared: Mapping[str, Any]


def _freeze(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return TensorReading.capture(value)
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in "biufc":
        return TensorReading(value.dtype.str, tuple(value.shape), value.tobytes())
    if isinstance(value, torch.Generator):
        return _freeze({"device": str(value.device), "state": value.get_state()})
    if isinstance(value, Enum):
        return _freeze(value.value)
    if value is None or type(value) in (str, bool, int, float, bytes):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({_freeze(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(map(_freeze, value))
    if isinstance(value, (set, frozenset)):
        return frozenset(map(_freeze, value))
    if is_dataclass(value) and not isinstance(value, type):
        # Delayed commands retain source paths for diagnostics. The cursor,
        # expression and bound draw sites determine the world's future draws.
        return _freeze(
            {
                field.name: getattr(value, field.name)
                for field in fields(value)
                if not (isinstance(value, FunctionCall) and field.name == "origin")
            }
        )
    raise ValueError(f"snapshot has no owned reading for {type(value).__module__}.{type(value).__qualname__}")


def _row(value: torch.Tensor, *, row: int, worlds: int, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[0] != worlds:
        raise ValueError(f"{name} lacks the expected world axis")
    return value[row]


def _step_row(result: tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]], row: int, worlds: int) -> dict[str, Any]:
    observation, reward, done, info = result

    def lane(value: torch.Tensor, name: str) -> torch.Tensor:
        return _row(value, row=row, worlds=worlds, name=name)

    return {
        "observation": lane(observation, "observation"),
        "reward": lane(reward, "reward"),
        "done": lane(done, "done"),
        **{name: lane(info[name], name) for name in ("active_on_entry", "newly_terminal", "successor_action_masks")},
        "reward_components": {name: lane(value, name) for name, value in info["reward_components"].items()},
        "interaction": info["successful_interactions"].get(row),
    }


def _declarations(env: VectorizedHamletEnv, row: int) -> dict[str, Any]:
    values = {}
    registry = env.vfs_registry
    for name, definition in registry.variables.items():
        value = registry.get(name, reader="engine")
        scope = str(definition.scope)
        if scope in ("agent", "global"):
            values[name] = _row(value, row=row, worlds=env.num_agents, name=f"VFS {name}")
        elif scope == "affordance" and value.ndim > 1 and value.shape[:2] == (env.num_agents, registry.num_affordances):
            values[name] = value[row]
        else:
            raise ValueError(f"VFS {name} scope {scope} has no verified world projection")
    return values


def _items(env: VectorizedHamletEnv, row: int) -> dict[str, Any]:
    manager, registry = env.item_manager, env.vfs_registry
    if manager is None:
        if registry.item_vfs is not None:
            raise ValueError("item ownership is inconsistent with the absent manager")
        return {"status": "absent"}
    if manager.collections.specs != manager.catalog.collections or registry.item_vfs is None:
        raise ValueError("present items require their declared collections and item VFS")
    start = row * env.items_per_world
    stop = start + env.items_per_world
    if registry.item_vfs.shape[0] != env.num_agents * env.items_per_world:
        raise ValueError("item VFS arena lacks the expected world blocks")
    entries = tuple(manager.items_in_world(row))
    collections = {}
    for spec in manager.collections.specs:
        dynamic = spec.kind == "item"
        slots = manager.collections.slots(spec.path, owner_group=spec.owner if dynamic else None)
        values = _row(slots, row=row, worlds=env.num_agents, name=spec.path)
        owners = [entry for entry in entries if entry.item_type == spec.owner] if dynamic else [None]
        for owner in owners:
            member = values if owner is None else values[owner.vfs_index - start]
            seen: set[int] = set()
            for key in member.tolist():
                if key == -1:
                    continue
                record = manager.live_items.get(key)
                if (
                    record is None
                    or key in seen
                    or record.instance_id != key
                    or record.item_type not in spec.holds
                    or manager.worlds[row].by_row.get(record.vfs_index) is not record
                ):
                    raise ValueError(f"occupied item slot {key} lacks its registered world record")
                seen.add(key)
            owner_id = None if owner is None else owner.instance_id
            collections[spec.owner, spec.name, owner_id] = tuple(member.tolist())
    context = env.vfs_random_state()
    return {
        "status": "present",
        "world": manager.worlds[row],
        "items_in_world": entries,
        "collections": collections,
        "arena": registry.item_vfs[start:stop],
        "arena_profiles": {index: name for index, name in registry.item_vfs_index_to_profile.items() if start <= index < stop},
        "placement_rng": manager.world_rngs[row],
        "rng_origin": {
            "training_seed": context["training_seed"],
            "world_id": context["world_ids"][row],
            "episode": context["world_episode_seqs"][row],
            "placement_seed": manager.world_rngs[row].initial_seed(),
        },
    }


def _local_items(env: VectorizedHamletEnv, row: int, raw: dict[str, Any]) -> dict[str, Any]:
    if raw["status"] == "absent":
        return raw
    start = row * env.items_per_world
    state = raw["world"]
    entries = raw["items_in_world"]
    slots = {item.instance_id: item.vfs_index - start for item in entries}
    if (
        len(slots) != len(entries)
        or len(set(slots.values())) != len(entries)
        or any(not 0 <= index < env.items_per_world for index in slots.values())
    ):
        raise ValueError("invalid or duplicate registered world item slot")
    records = {}
    for item in entries:
        if env.item_manager.live_items.get(item.instance_id) is not item:
            raise ValueError("world item disagrees with the live registry")
        if state.by_row.get(item.vfs_index) is not item:
            raise ValueError("world item disagrees with its arena row")
        record = {field.name: getattr(item, field.name) for field in fields(item)}
        record.pop("instance_id")
        record["vfs_index"] = slots[item.instance_id]
        records[slots[item.instance_id]] = record
    world = {field.name: getattr(state, field.name) for field in fields(state)}
    world["free_rows"] = {index - start for index in state.free_rows}
    if set(slots.values()) & world["free_rows"] or set(slots.values()) | world["free_rows"] != set(range(env.items_per_world)):
        raise ValueError("allocated and free world item slots must partition the arena")
    if any(env.item_manager.live_items.get(key) is not item or item.instance_id != key for key, item in state.active.items()):
        raise ValueError("placed items disagree with the live registry")
    world["active"] = tuple(slots[key] for key in state.active)
    world["by_row"] = records
    links = {}
    for child, parent in state.attachments.items():
        if child not in slots or child in state.active:
            raise ValueError("spatially attached items must be live and absent from the ground")
        if parent.kind == "agent":
            if parent.identifier != row:
                raise ValueError("agent attachment names another world")
            links[slots[child]] = ("agent", 0)
        else:
            if parent.identifier not in slots:
                raise ValueError("item attachment lacks a live parent in this world")
            links[slots[child]] = ("item", slots[parent.identifier])
    world["attachments"] = links
    world["position_index"] = {position: {slots[key] for key in keys} for position, keys in state.position_index.items()}
    return {
        **raw,
        "world": world,
        "collections": {
            (group, member, None if owner is None else slots[owner]): tuple(-1 if key == -1 else slots[key] for key in values)
            for (group, member, owner), values in raw["collections"].items()
        },
        "items_in_world": tuple(records.values()),
        "arena_profiles": {index - start: name for index, name in raw["arena_profiles"].items()},
    }


def _effects(env: VectorizedHamletEnv, row: int) -> dict[str, Any]:
    manager = env.effect_manager
    if manager is None:
        return {"status": "absent"}
    scheduler = manager.scheduler
    queue = []
    if scheduler is not None:
        for tick, entries in scheduler.pending.items():
            for entry in entries:
                owner = entry.context_overrides.get("world")
                effect = entry.context_overrides.get("effect")
                if effect is not None:
                    if owner is not None and owner != effect.world:
                        raise ValueError("scheduled effect world disagrees with context")
                    owner = effect.world
                if owner is None:
                    if entry.scope in ("agent", "global"):
                        owner = entry.entity_id
                    elif entry.scope == "item":
                        owner = env.vfs_registry.item_world(entry.entity_id)
                    elif entry.scope == "affordance":
                        owner = entry.entity_id[0]
                if type(owner) is not int or not 0 <= owner < env.num_agents:
                    raise ValueError("present delayed effect has no verified world owner")
                if entry.world != owner:
                    raise ValueError("scheduled world disagrees with the owning context")
                if owner == row:
                    queue.append((tick, entry))
    return {
        "status": "present",
        "effects_in_world": manager.effects_in_world(row),
        "next_instance_id": manager.next_instance_ids[row],
        "scheduled": queue,
        "scheduler_status": "absent" if scheduler is None else "present",
        "rng": manager.streams.world_rngs.get(row),
        "command_cursors": manager.streams.cursors.get(row),
        "rng_origin": {"run_seed": manager.streams.run_seed, "episode": manager.streams.episode_seqs[row]},
        "spawn_refusals": [entry for entry in manager.spawn_refusals if entry.world == row],
    }


def _local_effects(env: VectorizedHamletEnv, row: int, raw: dict[str, Any]) -> dict[str, Any]:
    if raw["status"] == "absent":
        return raw
    world = env.world_ids[row]
    effects = raw["effects_in_world"]
    # Instance IDs already carry the stable world ID and the real spawn ordinal.
    active = {effect.instance_id: effect for effect in effects}
    if len(active) != len(effects):
        raise ValueError("duplicate active effect ID")

    def entity(scope, key):
        if scope in ("agent", "global"):
            if key != row:
                raise ValueError("effect world disagrees with entity")
            return world
        if scope == "item":
            if env.vfs_registry.item_world(key) != row:
                raise ValueError("effect belongs to a different item world")
            return key - row * env.items_per_world
        if scope == "affordance":
            if key[0] != row:
                raise ValueError("effect belongs to a different affordance world")
            return (world, key[1])
        raise ValueError("effect entity lacks a world projection")

    def local_record(effect):
        record = {field.name: getattr(effect, field.name) for field in fields(effect)}
        record["world"] = world
        if effect.scope in ("agent", "item"):
            record["target_entity_id"] = entity(effect.scope, effect.target_entity_id)
        return record

    scheduled = []
    for tick, entry in raw["scheduled"]:
        record = {field.name: getattr(entry, field.name) for field in fields(entry)}
        record["world"] = world
        overrides = dict(entry.context_overrides)
        if entry.effect_instance is not None and entry.effect_instance not in active:
            raise ValueError("delayed work lost its live effect owner")
        effect = overrides.get("effect")
        if effect is not None:
            if active.get(entry.effect_instance) is not effect:
                raise ValueError("delayed work lost its live effect owner")
            overrides["effect"] = local_record(effect)
        if entry.entity_id is not None:
            record["entity_id"] = entity(entry.scope, entry.entity_id)
        if "world" in overrides:
            overrides["world"] = entity("global", overrides["world"])
        for role in ("self", "target"):
            name = role + "_index"
            if overrides.get(name) is not None:
                overrides[name] = entity("item" if overrides[role + "_is_item"] else "agent", overrides[name])
        if overrides.get("write_mask") is not None:
            overrides["write_mask"] = _row(overrides["write_mask"], row=row, worlds=env.num_agents, name="delayed write mask")
        record["context_overrides"] = overrides
        scheduled.append((tick, record))
    refusals = [r.to_dict() | {"world": world, "key": entity(r.scope, r.key)} for r in raw["spawn_refusals"]]
    return {**raw, "effects_in_world": [local_record(effect) for effect in effects], "scheduled": scheduled, "spawn_refusals": refusals}


def _expression_history(env: VectorizedHamletEnv, row: int, ema_keys: frozenset[tuple[str, float]]) -> dict[str, Any]:
    evaluator = env.vfs_evaluator
    history = None if evaluator is None else evaluator._history
    if history is None:
        if ema_keys or (evaluator is not None and evaluator.history_spec):
            raise ValueError("configured expression history has no live buffer")
        return {"status": "absent"}
    declared = evaluator.history_spec
    if history.history_spec != declared or set(history._buffers) != set(declared) or set(history._cursor) != set(declared):
        raise ValueError("declared expression history is missing its ring or cursor storage")
    if set(history._ema) != ema_keys or any(key not in declared for key, _ in ema_keys):
        raise ValueError("declared expression history EMA keys disagree with materialized storage")
    for key, depth in declared.items():
        if history._buffers[key].shape != (env.num_agents, depth) or history._cursor[key].shape != (env.num_agents,):
            raise ValueError(f"declared expression history {key} has invalid ring or cursor storage")
    return {
        "status": "present",
        "spec": declared,
        "ring": {key: _row(value, row=row, worlds=env.num_agents, name=f"history ring {key}") for key, value in history._buffers.items()},
        "cursor": {
            key: _row(value, row=row, worlds=env.num_agents, name=f"history cursor {key}") for key, value in history._cursor.items()
        },
        "ema": {key: _row(value, row=row, worlds=env.num_agents, name=f"history EMA {key}") for key, value in history._ema.items()},
    }


def capture_world_snapshot(
    env: VectorizedHamletEnv, *, row: int, step_result: StepReading, world_ids: tuple[str, ...], inventory: SnapshotInventory
) -> WorldSnapshot:
    """Capture the specified row from its actual accepted and quiescent episode."""
    if type(world_ids) is not tuple or world_ids != env.world_ids:
        raise ValueError("snapshot world IDs must match exact ENV row order")
    if type(row) is not int or not 0 <= row < len(world_ids):
        raise ValueError("snapshot row must name an actual indexed world")
    if type(step_result.tick) is not int or step_result.tick != env.global_tick:
        raise ValueError("snapshot step must be from the current ENV tick")
    if step_result.bound_world_ids != world_ids:
        raise ValueError("step receipt contradicts current ENV row order")
    step = _freeze(_step_row(step_result.result, row, len(world_ids)))
    if step != step_result._sealed_rows[row]:
        raise ValueError(f"step observation or outcome contradicts the retained ENV row {world_ids[row]}")
    accepted = env._world_accepted
    if accepted is None or step_result._accepted is not accepted:
        raise ValueError("snapshot requires the step receipt from the actual accepted episode")
    env.validate_accepted_episode(accepted=accepted)
    if accepted.world_ids != world_ids:
        raise ValueError("accepted binding contradicts snapshot row order")
    _, _, done, info = step_result.result
    if not (
        torch.equal(info["step_counts"], env.step_counts) and torch.equal(info["positions"], env.positions) and torch.equal(done, env.dones)
    ):
        raise ValueError("step contents contradict current ENV physical state")

    def lane(value: torch.Tensor, name: str) -> torch.Tensor:
        return _row(value, row=row, worlds=len(world_ids), name=name)

    world = world_ids[row]
    items, effects, history = _items(env, row), _effects(env, row), _expression_history(env, row, inventory.ema_keys)
    for label, group, present in (
        ("items", items, inventory.items),
        ("effects", effects, inventory.effects),
        ("history", history, inventory.history),
    ):
        if (group["status"] == "present") != present:
            raise ValueError(f"snapshot inventory disagrees with the actual {label} owner")
    random_state = env.vfs_random_state()
    sequence = env.accepted_episode_seqs[world]
    if tuple(random_state["world_ids"]) != world_ids or random_state["world_episode_seqs"][row] != sequence:
        raise ValueError("VFS draw provenance contradicts the accepted world")
    draw = env._vfs_draws().stream(DRAW_SITE, (len(world_ids),)).uniform("snapshot", torch.zeros(len(world_ids), device=env.device))
    registry = env.runtime_registry
    owned = _freeze(
        {
            "physical": {name: lane(env_field(env, name), name) for name in PHYSICAL},
            "affordances": {
                "last_interaction": env.last_interaction_affordance[row],
                "layout": {name: lane(position, name) for name, position in env.affordance_layout.items()},
            },
            "telemetry": {
                "survival": registry.get_survival_time(row),
                "stage": registry.get_curriculum_stage(row),
                "epsilon": registry.get_epsilon(row),
                "intrinsic_weight": registry.get_intrinsic_weight(row),
            },
            "identity": {"episode_seq": sequence, "batch": accepted.batch_episode, "phase": env.world_phase},
            "vfs": _declarations(env, row),
            "items": _local_items(env, row, items),
            "effects": _local_effects(env, row, effects),
            "history": history,
            "vfs_draw": {
                "domain": random_state["domain"],
                "training_seed": random_state["training_seed"],
                "world_id": world,
                "episode_seq": sequence,
                "tick": step_result.tick,
                "diagnostic_site": DRAW_SITE,
                "diagnostic_sample": draw[row],
            },
        }
    )
    bank = env._exploration_runtime.snapshot_world(world_id=world)
    if bank["world_id"] != world or bank["scope"] != inventory.curiosity_scope:
        raise ValueError("snapshot inventory disagrees with the actual curiosity owner")
    bank_identity = bank["accepted_identity"]
    if (
        bank_identity["batch_episode"] != accepted.batch_episode
        or tuple(bank_identity["world_ids"]) != world_ids
        or bank_identity["world_episode_seqs"][row] != sequence
        or bank["cursor"]["accepted_episode_seq"] != sequence
    ):
        raise ValueError("curiosity cursor contradicts the accepted world")
    cache = bank["phase_cache"]
    for record in cache.values():
        if record is not None and record["event_id"].world_id != world:
            raise ValueError("curiosity phase cache contradicts the accepted world")
    frozen_bank = _freeze(bank)
    shared_provider = None
    if bank["scope"] == "per_world":
        if bank["backend"]["rng"]["world_id"] != world:
            raise ValueError("private curiosity RNG contradicts world identity")
        curiosity = MappingProxyType(
            {name: frozen_bank[name] for name in ("scope", "world_id", "backend", "cursor", "phase_cache", "future_service_counters")}
        )
    elif bank["scope"] == "shared":
        curiosity = _freeze(
            {
                "status": "shared",
                "world_id": world,
                "policy_identity": bank["policy_identity"],
                "curiosity_epoch": bank["curiosity_epoch"],
                "cursor": bank["cursor"],
                "phase_cache": cache,
            }
        )
        shared_provider = MappingProxyType(
            {
                name: frozen_bank[name]
                for name in (
                    "schema",
                    "descriptor",
                    "policy_identity",
                    "backend",
                    "bank_phase",
                    "pending_step",
                    "accepted_identity",
                    "historical_identity",
                )
            }
        )
    else:
        raise ValueError("unclassified curiosity owner")
    shared = _freeze(
        {
            "affordance_slots": tuple(env.affordance_slots),
            "clock": {"tick": env.global_tick, "hour": env.time_of_day},
            "effect_step": None if env.effect_manager is None else env.effect_manager.current_step,
            "scheduler_tick": (
                None if env.effect_manager is None or env.effect_manager.scheduler is None else env.effect_manager.scheduler.current_tick
            ),
            "raw_world_items": items,
            "raw_world_effects": effects,
            "history_commits": (
                None if env.vfs_evaluator is None or env.vfs_evaluator._history is None else env.vfs_evaluator._history._commits
            ),
            "torch_cpu_placement_rng": torch.get_rng_state(),
            "policy": "Q/target/optimizer and global epsilon belong to the shared parent learner",
        }
    )
    return WorldSnapshot(
        world,
        row,
        step_result.tick,
        MappingProxyType({**owned, "step": step, "curiosity": curiosity}),
        MappingProxyType({**shared, "curiosity_provider": shared_provider, "curiosity_bank": frozen_bank}),
    )
