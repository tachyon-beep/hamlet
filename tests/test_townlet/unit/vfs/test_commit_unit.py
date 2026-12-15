"""One engine step, or one phase's declared writes, is one commit unit.

Every engine step (an item or custom-action list, an interaction, the effects tick) and every
phase's action writes and rules together compose, then hold each bounded target to its declared
bounds once, in the worlds that ran them. Additive writes on one target fold by value, so the
result depends only on the phase-entry value and the set of deltas that fired. A pair of writes
whose result depends on their order refuses at compile unless each authors ``priority``.
"""

from __future__ import annotations

import itertools
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances, walk_to_positions
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.vfs import compile_vtc_transition_rules
from townlet.vfs.bounds import clamp_where
from townlet.vfs.schema import VariableScope
from townlet.vfs.vtc import VTCWriteTarget

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
ITEMS = CONFIGS / "test" / "items_smoke"
ITEMS_LEVEL = "L0_smoke"
EFFECTS = CONFIGS / "test" / "effects_smoke"
EFFECTS_LEVEL = "L0_effects"
WITNESS = CONFIGS / "static_epistemic_access"
WITNESS_LEVEL = "L0_simple"
CURRICULUM = CONFIGS / "default_curriculum"
L1 = "L1_full_observability"
DECAY = -0.01  # items_smoke's energy depletion per tick


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def _dump(path: Path, payload: Any) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _copy(tmp_path: Path, source: Path, name: str) -> Path:
    pack = tmp_path / name
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    return pack


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _declare(pack: Path, var_id: str, initial_value: float) -> None:
    variables = _yaml(pack / "variables.yaml")
    variables["variables"]["declarations"].append(
        {
            "id": var_id,
            "scope": "agent",
            "type": "scalar",
            "lifetime": "episode",
            "expression": None,
            "semantic_type": "custom",
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": initial_value,
        }
    )
    _dump(pack / "variables.yaml", variables)


def _write(variable_id: str, expression: str, composition: str = "additive_delta", clamp: list[float] | None = None) -> dict:
    return {
        "variable_id": variable_id,
        "expression": expression,
        "composition": composition,
        "condition": None,
        "clamp": clamp,
        "phase": None,
        "priority": None,
        "telemetry_label": None,
    }


def _rule(rule_id: str, phase: str, *writes: dict, condition: str | None = None, **extra: Any) -> dict:
    return {"id": rule_id, "priority": None, "phase": phase, "condition": condition, "writes": list(writes), **extra}


def _energy(env) -> torch.Tensor:
    return env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]].clone()


def _set_energy_before(owner: Any, method: str, env, value: float) -> Any:
    """Patch ``owner.method`` so every world's energy is ``value`` as the call begins."""
    original = getattr(owner, method)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]] = value
        return original(*args, **kwargs)

    return patch.object(owner, method, wrapped)


def _f32(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float32)


# --- engine steps commit their own lists ----------------------------------------------------


@pytest.fixture(scope="module")
def boost_universe(tmp_path_factory: pytest.TempPathFactory) -> CompiledUniverse:
    """items_smoke plus ``BOOST`` (an action write ``energy += 0.3`` at after_interactions), a rule
    ``energy += -0.3`` in the same phase when BOOST was chosen, and a rule ``energy += -0.3`` at
    after_movement when ``USE_SLOT_0`` was chosen."""
    pack = _copy(tmp_path_factory.mktemp("boost"), ITEMS, "pack")
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"].append(
        {
            "name": "BOOST",
            "when": "true",
            "description": "Add 0.3 energy",
            "writes": [
                {
                    "variable_id": "energy",
                    "expression": "0.3",
                    "condition": None,
                    "composition": "additive_delta",
                    "phase": "after_interactions",
                    "priority": 0,
                    "clamp": None,
                    "telemetry_label": "boost",
                }
            ],
            "source_affordance": None,
            "commands": [],
        }
    )
    _dump(pack / "actions.yaml", actions)
    append_rules(
        pack,
        [
            _rule("boost_drain", "after_interactions", _write("energy", "-0.3"), condition='acted("BOOST")'),
            _rule("use_drain", "after_movement", _write("energy", "-0.3"), condition='acted("USE_SLOT_0")'),
        ],
    )
    level_path = pack / "levels" / ITEMS_LEVEL / "level.yaml"
    level_doc = _yaml(level_path)
    level_doc["level"]["enabled_actions"] = {"custom": ["WAIT", "BOOST"]}
    _dump(level_path, level_doc)
    return _compile(pack)


def _episode(universe: CompiledUniverse, worlds: int = 1):
    return start_vector_action_episode(universe, level=ITEMS_LEVEL, worlds=tuple(f"commit-{i}" for i in range(worlds)))


def _holding_an_apple(universe: CompiledUniverse):
    env, step = _episode(universe)
    apple = next(item for item in env.item_manager.items_in_world(0) if item.item_type == "apple")
    walk_to_positions(env, step, torch.tensor([apple.position], device=env.device))
    step(torch.tensor([env.action_ids["GET"]]))
    assert apple.instance_id in env.item_manager.worlds[0].held
    return env, step


def test_an_item_command_over_the_bound_commits_clamped_as_an_affordance_command_does() -> None:
    """``energy + 0.3`` at 0.99, then the 0.01 decay: 0.99, whether an apple or an affordance wrote it."""
    universe = _compile(ITEMS)

    env, step = _holding_an_apple(universe)
    with _set_energy_before(env.item_handler, "handle_use_slot_action", env, 0.99):
        step(torch.tensor([env.action_ids["USE_SLOT_0"]]))
    by_item = _energy(env)

    env, step = _episode(universe)
    walk_to_affordances(env, step, ("energy_station",))
    with _set_energy_before(env.affordance_engine, "apply_instant_interaction", env, 0.99):
        step(torch.tensor([env.action_ids["INTERACT"]]))
    by_affordance = _energy(env)

    assert torch.equal(by_item, by_affordance)
    assert torch.equal(by_item, (_f32(1.0) + _f32(DECAY)).reshape(1))


def test_a_command_list_and_a_later_write_are_two_units_clamped_in_sequence(boost_universe: CompiledUniverse) -> None:
    """The apple's ``+0.3`` at 0.9 commits at 1.0 with its list; ``use_drain``'s ``-0.3`` then gives 0.7."""
    env, step = _holding_an_apple(boost_universe)
    with _set_energy_before(env.item_handler, "handle_use_slot_action", env, 0.9):
        step(torch.tensor([env.action_ids["USE_SLOT_0"]]))
    assert torch.equal(_energy(env), ((_f32(1.0) + _f32(-0.3)) + _f32(DECAY)).reshape(1))


def test_a_command_list_clamps_once_after_its_last_command(tmp_path: Path) -> None:
    """``+0.3`` then ``-0.3`` in one list at 0.9 is 0.9: no clamp runs between the commands."""
    pack = _copy(tmp_path, ITEMS, "pack")
    affordances_path = pack / "levels" / ITEMS_LEVEL / "affordances.yaml"
    affordances = _yaml(affordances_path)
    (station,) = affordances["affordances"]["affordances"]
    station["interactions"]["on_start"] = [{"modify": "energy", "value": "energy + 0.3"}, {"modify": "energy", "value": "energy - 0.3"}]
    _dump(affordances_path, affordances)
    env, step = _episode(_compile(pack))
    walk_to_affordances(env, step, ("energy_station",))
    with _set_energy_before(env.affordance_engine, "apply_instant_interaction", env, 0.9):
        step(torch.tensor([env.action_ids["INTERACT"]]))
    assert float(_energy(env)) == pytest.approx(0.9 + DECAY, abs=1e-6)


def test_an_action_write_and_a_rule_of_one_phase_compose_before_the_clamp(boost_universe: CompiledUniverse) -> None:
    """BOOST's ``+0.3`` and ``boost_drain``'s ``-0.3`` read one snapshot at 0.9 and commit 0.9."""
    env, step = _episode(boost_universe)
    with _set_energy_before(env._action_executor, "move", env, 0.9):
        step(torch.tensor([env.action_ids["BOOST"]]))
    folded = (_f32(0.9) + _f32(-0.3)) + _f32(0.3)
    assert torch.equal(_energy(env), (folded + _f32(DECAY)).reshape(1))


def test_an_effect_overshoot_is_read_clamped_by_an_after_effects_rule(tmp_path: Path) -> None:
    """``energy_regen``'s ``+0.05`` at 0.99 commits with the effects tick: ``after_effects`` reads 1.0."""
    pack = _copy(tmp_path, EFFECTS, "pack")
    _declare(pack, "seen_energy", 9.0)
    append_rules(pack, [_rule("observe", "after_effects", _write("seen_energy", "energy", composition="overwrite"))])
    env, step = start_vector_action_episode(_compile(pack), level=EFFECTS_LEVEL, worlds=("effect-0",))
    tick = env.effect_manager.tick

    def tick_with_effect(**kwargs: Any) -> Any:
        env.effect_manager.spawn_effect(
            effect_id="energy_regen",
            target_entity_id=0,
            intensity=1.0,
            current_step=env.global_tick,
            vfs_registry=kwargs["vfs_registry"],
            item_manager=kwargs["item_manager"],
        )
        return tick(**kwargs)

    entry = float(_energy(env))
    assert entry + 0.05 - 0.01 > 1.0 + 1e-3  # the effect overshoots the bound, or the test is vacuous
    with patch.object(env.effect_manager, "tick", tick_with_effect):
        step(torch.tensor([env.action_ids["WAIT"]]))
    assert env.vfs_registry.get("seen_energy", reader="engine").tolist() == [1.0]


def test_a_command_list_that_raises_leaves_the_interaction_uncounted() -> None:
    env, step = _episode(_compile(ITEMS))
    walk_to_affordances(env, step, ("energy_station",))

    def raising(**kwargs: Any) -> None:
        raise RuntimeError("the list failed")

    with patch.object(env.affordance_engine, "apply_instant_interaction", raising), pytest.raises(RuntimeError, match="the list failed"):
        step(torch.tensor([env.action_ids["INTERACT"]]))
    assert env._action_executor.interacted_slot.tolist() == [-1]
    assert env._action_executor.completed_slot.tolist() == [-1]


def _differential_run(universe: CompiledUniverse, world0: list[str], spawn_at: int | None) -> list[dict[str, torch.Tensor]]:
    """Three worlds; world 0 plays ``world0`` (an item list, an interaction, a custom-action
    write) and has an item effect spawned at tick ``spawn_at``; world 1's energy stands at 1.3
    when every tick's engine steps begin, so a commit that touched it would show."""
    worlds = 3
    env, step = _episode(universe, worlds)
    apple = next(item for item in env.item_manager.items_in_world(0) if item.item_type == "apple")
    targets = env.positions.clone()
    targets[0] = torch.tensor(apple.position)
    walk_to_positions(env, step, targets)
    energy = env.vfs_registry.agent_state_columns["energy"]
    move = env._action_executor.move
    effects_tick = env.effect_manager.tick
    trace: list[dict[str, torch.Tensor]] = []

    def overshoot_then_move(actions: torch.Tensor) -> None:
        env.vfs_registry.agent_state()[1, energy] = 1.3
        move(actions)

    for tick, action in enumerate(world0):

        def tick_with_effect(**kwargs: Any) -> Any:
            if tick == spawn_at:
                (held,) = (env.item_manager.live_items[instance] for instance in env.item_manager.worlds[0].held)
                env.effect_manager.spawn_effect(
                    effect_id="wear_and_tear",
                    target_entity_id=held.vfs_index,
                    intensity=1.0,
                    current_step=env.global_tick,
                    vfs_registry=kwargs["vfs_registry"],
                    item_manager=kwargs["item_manager"],
                )
            return effects_tick(**kwargs)

        actions = torch.full((worlds,), env.action_ids["WAIT"], dtype=torch.long)
        actions[0] = env.action_ids[action]
        with patch.object(env._action_executor, "move", overshoot_then_move), patch.object(env.effect_manager, "tick", tick_with_effect):
            result = step(actions)
        trace.append(
            {
                "obs": result.observations[1:].clone(),
                "rewards": result.rewards[1:].clone(),
                "meters": env.vfs_registry.agent_state()[1:].clone(),
            }
        )
    return trace


def test_world0s_lists_effect_and_custom_writes_commit_no_other_world(boost_universe: CompiledUniverse) -> None:
    quiet = _differential_run(boost_universe, ["WAIT"] * 4, spawn_at=None)
    loud = _differential_run(boost_universe, ["GET", "BOOST", "WAIT", "USE_SLOT_0"], spawn_at=2)
    for tick, (a, b) in enumerate(zip(quiet, loud, strict=True)):
        for key in a:
            assert torch.equal(a[key], b[key]), (tick, key)


# --- additive writes fold by value ------------------------------------------------------------

#: Values chosen so float32 addition is not associative here: every order of the three deltas
#: gives one of three results, and the authored order, its reversal and a pre-summed delta
#: each differ from the value-ordered fold.
START = 0.52
DELTAS = (-0.09, -0.01, -0.38)


@pytest.fixture
def deterministic() -> Iterator[None]:
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]


def _fold_by_program(rules: list[dict], start: float, device: torch.device) -> torch.Tensor:
    targets = {"x": VTCWriteTarget(VariableScope.AGENT, "scalar", (), bounds=None, expression=None)}
    program = compile_vtc_transition_rules(rules, targets)
    return program.apply(
        variable_bounds={},
        day_length=None,
        vfs_state={"x": torch.tensor([start, -0.0], dtype=torch.float32, device=device)},
        active_mask=torch.tensor([True, False], device=device),
        device=device,
        literals=program.bind_literals(device),
        interactions=None,
        draws=None,
    ).values["x"]


def _delta_rules(named: list[tuple[str, float]]) -> list[dict]:
    return [_rule(name, "after_effects", _write("x", repr(delta))) for name, delta in named]


def _sequential(start: float, deltas: tuple[float, ...] | list[float], device: torch.device) -> torch.Tensor:
    value = torch.tensor(start, dtype=torch.float32, device=device)
    for delta in deltas:
        value = value + torch.tensor(delta, dtype=torch.float32, device=device)
    return value


@pytest.mark.parametrize("device", DEVICES)
def test_additive_writes_fold_the_same_bits_under_every_order_and_name(deterministic: None, device: str) -> None:
    on = torch.device(device)
    expected = _sequential(START, sorted(DELTAS), on)
    # The values bite: authored order, its reversal and a pre-summed delta each land elsewhere.
    assert not torch.equal(_sequential(START, DELTAS, on), expected)
    assert not torch.equal(_sequential(START, DELTAS[::-1], on), expected)
    assert not torch.equal(torch.tensor(START, device=on) + torch.tensor(DELTAS, device=on).sum(), expected)

    results = []
    for order in itertools.permutations(DELTAS):
        results.append(_fold_by_program(_delta_rules([(f"rule_{i}", delta) for i, delta in enumerate(order)]), START, on))
    # Renamed so that id order reverses authored order.
    results.append(_fold_by_program(_delta_rules(list(zip(("zulu", "mike", "alpha"), DELTAS, strict=True))), START, on))
    for result in results:
        assert torch.equal(result[0], expected)
        assert result[1].item() == 0.0 and torch.signbit(result[1])  # no write fired: -0.0 keeps its bits


@pytest.mark.parametrize("device", DEVICES)
def test_one_rules_two_deltas_fold_by_value_when_regeneration_is_below_negated_depletion(deterministic: None, device: str) -> None:
    """A tick rule ``-p`` then ``+r`` with ``r < -p`` (here a negative depletion ``p = -0.3`` and
    ``r = 0.1``) folds ``(m + r) + -p``: ascending value, not authored order."""
    on = torch.device(device)
    rules = [_rule("tick_m", "after_effects", _write("x", "0.3"), _write("x", "0.1"))]
    result = _fold_by_program(rules, 0.12, on)
    assert torch.equal(result[0], _sequential(0.12, (0.1, 0.3), on))
    assert not torch.equal(result[0], _sequential(0.12, (0.3, 0.1), on))


def test_an_authored_drain_composes_with_a_meters_tick_deltas(tmp_path: Path) -> None:
    """``satiation += -0.25`` in ``tick`` folds with the shipped depletion, by value."""
    pack = _copy(tmp_path, CURRICULUM, "pack")
    (tick_rule,) = [rule for rule in _yaml(pack / "rules.yaml")["rules"]["rules"] if rule["id"] == "satiation_drain"]
    shipped = [float(write["expression"].strip("()")) for write in tick_rule["writes"]]
    assert all(write["composition"] == "additive_delta" for write in tick_rule["writes"])
    append_rules(pack, [_rule("drain", "tick", _write("satiation", "-0.25"))])
    env, step = start_vector_action_episode(_compile(pack), level=L1, worlds=("drain",))
    satiation = env.vfs_registry.agent_state_columns["satiation"]
    entry = float(env.vfs_registry.agent_state()[0, satiation])
    step(torch.tensor([env.action_ids["WAIT"]]))
    expected = _sequential(entry, sorted([-0.25, *shipped]), torch.device("cpu"))
    assert torch.equal(env.vfs_registry.agent_state()[0, satiation], expected)


# --- the compile refusals ---------------------------------------------------------------------

ORDERED_PAIRS = [
    ("overwrite", "overwrite"),
    ("overwrite", "additive_delta"),
    ("multiplicative_modifier", "additive_delta"),
    ("min", "max"),
    ("min", "additive_delta"),
]


def _pair_pack(tmp_path: Path, name: str, first: str, second: str, priorities: bool) -> Path:
    pack = _copy(tmp_path, WITNESS, name)
    extra: Callable[[int], dict] = (lambda p: {"priority": p}) if priorities else (lambda p: {})
    append_rules(
        pack,
        [
            _rule("a", "after_effects", _write("public_state", "0.5", composition=first), **extra(0)),
            _rule("b", "after_effects", _write("public_state", "0.25", composition=second), **extra(1)),
        ],
    )
    return pack


@pytest.mark.parametrize(("first", "second"), ORDERED_PAIRS)
def test_an_order_dependent_pair_refuses_unless_each_authors_a_priority(tmp_path: Path, first: str, second: str) -> None:
    with pytest.raises(CompilationError) as refused:
        _compile(_pair_pack(tmp_path, "implicit", first, second, priorities=False))
    message = str(refused.value)
    assert ErrorCode.VTC_WRITE_ORDER.value in message
    assert "rules `a` (" in message and "rules.yaml:" in message and "and `b` (" in message
    assert "both store `public_state` in `after_effects`. They read one snapshot, so if both fire," in message
    assert "Use `additive_delta` with value `-c`, or give each a numeric `priority`." in message
    if "overwrite" in (first, second):
        assert "`b` replaces `a` and `a`'s change is lost" in message
    _compile(_pair_pack(tmp_path, "authored", first, second, priorities=True))


def test_a_clamp_on_an_additive_write_sharing_its_target_refuses(tmp_path: Path) -> None:
    pack = _copy(tmp_path, WITNESS, "shared")
    append_rules(
        pack,
        [
            _rule("a", "after_effects", _write("public_state", "0.5", clamp=[0.0, 1.0])),
            _rule("b", "after_effects", _write("public_state", "0.25")),
        ],
    )
    with pytest.raises(CompilationError) as refused:
        _compile(pack)
    message = str(refused.value)
    assert ErrorCode.VTC_WRITE_ORDER.value in message
    assert "rule `a` (" in message and "clamps an `additive_delta` on `public_state` in `after_effects`" in message
    assert "Set `clamp: null`" in message
    alone = _copy(tmp_path, WITNESS, "alone")
    append_rules(alone, [_rule("a", "after_effects", _write("public_state", "0.5", clamp=[0.0, 1.0]))])
    _compile(alone)


def test_an_authored_overwrite_beside_a_meters_tick_deltas_refuses_naming_both(tmp_path: Path) -> None:
    pack = _copy(tmp_path, CURRICULUM, "pack")
    append_rules(pack, [_rule("reset_energy", "tick", _write("energy", "0.5", composition="overwrite"))])
    with pytest.raises(CompilationError) as refused:
        _compile(pack)
    message = str(refused.value)
    assert "rules `energy_drain` (" in message and "and `reset_energy` (" in message
    assert "both store `energy` in `tick`" in message and "`reset_energy` replaces `energy_drain`" in message


# --- tensor rules of the commit path ------------------------------------------------------------


def test_a_mask_whose_shape_only_leads_the_values_is_refused() -> None:
    """Three worlds of three affordances: a ``[worlds]`` mask leads ``[worlds, affordances]``, and
    would select affordance columns if broadcast from the right."""
    from townlet.vfs.bounds import world_cells

    value = torch.tensor([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]])
    worlds = torch.tensor([True, False, True])
    low, high = torch.tensor(0.0), torch.tensor(1.0)
    with pytest.raises(ValueError, match="is not the value's shape"):
        clamp_where(value, worlds, low, high)
    clamped = clamp_where(value, world_cells(worlds, value), low, high)
    assert clamped.tolist() == [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="does not match the world axis"):
        world_cells(torch.tensor([True, False]), value)


def test_a_clamp_keeps_the_values_dtype() -> None:
    value = torch.tensor([5, -3, 1], dtype=torch.int32)
    clamped = clamp_where(value, torch.tensor([True, True, False]), torch.tensor(0.0), torch.tensor(2.0))
    assert clamped.dtype == torch.int32
    assert clamped.tolist() == [2, 0, 1]


# --- an action write and a rule store one target by priority --------------------------------


def _priority_mix_universe(tmp_path: Path, var_type: str, action_priority: int, rule_priority: int) -> CompiledUniverse:
    """items_smoke plus an agent variable ``gauge`` that ``STAMP`` stores ``1`` into at priority
    ``action_priority`` and a rule stores ``2`` into at ``rule_priority`` when STAMP was chosen,
    both at after_interactions."""
    pack = _copy(tmp_path, ITEMS, f"mix-{var_type}-{action_priority}-{rule_priority}")
    variables = _yaml(pack / "variables.yaml")
    variables["variables"]["declarations"].append(
        {
            "id": "gauge",
            "scope": "agent",
            "type": var_type,
            "lifetime": "episode",
            "expression": None,
            "semantic_type": "custom",
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": [0.0, 0.0, 0.0] if var_type == "vec3f" else 0.0,
        }
    )
    _dump(pack / "variables.yaml", variables)
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"].append(
        {
            "name": "STAMP",
            "when": "true",
            "description": "Store 1 in gauge",
            "writes": [
                {
                    "variable_id": "gauge",
                    "expression": "1.0",
                    "condition": None,
                    "composition": "priority_write",
                    "phase": "after_interactions",
                    "priority": action_priority,
                    "clamp": None,
                    "telemetry_label": "stamp",
                }
            ],
            "source_affordance": None,
            "commands": [],
        }
    )
    _dump(pack / "actions.yaml", actions)
    append_rules(
        pack,
        [
            _rule(
                "stamp_rule",
                "after_interactions",
                _write("gauge", "2.0", composition="priority_write"),
                condition='acted("STAMP")',
                priority=rule_priority,
            )
        ],
    )
    level_path = pack / "levels" / ITEMS_LEVEL / "level.yaml"
    level_doc = _yaml(level_path)
    level_doc["level"]["enabled_actions"] = {"custom": ["WAIT", "STAMP"]}
    _dump(level_path, level_doc)
    return _compile(pack)


@pytest.mark.parametrize("var_type", ["vec3f", "scalar"])
@pytest.mark.parametrize(("action_priority", "rule_priority", "winner"), [(0, 1, 2.0), (1, 0, 1.0)], ids=["rule_wins", "action_wins"])
def test_an_action_write_and_a_rule_store_one_target_by_priority(
    tmp_path: Path, var_type: str, action_priority: int, rule_priority: int, winner: float
) -> None:
    """The two writers share one priority record per target cell: the higher priority stores, in
    either order, on a vector target as on a scalar one, and a world that did not act keeps its
    value."""
    universe = _priority_mix_universe(tmp_path, var_type, action_priority, rule_priority)
    env, step = start_vector_action_episode(universe, level=ITEMS_LEVEL, worlds=("mix-0", "mix-1"))
    step(torch.tensor([env.action_ids["STAMP"], env.action_ids["WAIT"]]))
    gauge = env.vfs_registry.get("gauge", reader="engine")
    shape = (2, 3) if var_type == "vec3f" else (2,)
    assert tuple(gauge.shape) == shape
    assert torch.equal(gauge[0], torch.full(shape[1:], winner, dtype=gauge.dtype, device=gauge.device))
    assert torch.equal(gauge[1], torch.zeros(shape[1:], dtype=gauge.dtype, device=gauge.device))
