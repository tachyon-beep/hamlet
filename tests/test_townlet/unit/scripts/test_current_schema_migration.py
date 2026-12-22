"""A 0.2.0 pack converts, names what its author still has to settle, and then compiles and steps as before."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.migration_0_2_1 import migrate, migrate_4_to_5
from scripts.migration_0_2_1.current import remaining
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiler import UniverseCompiler

#: Everything the 0.2.0 schema asked of a small spatial pack whose shops keep hours on a declared clock.
SHARED = """\
environment: {version: '1.0', affordances: [{name: WORK}]}
actions:
  version: '1.0'
  custom_actions: [{name: WAIT, when: 'true', description: Do nothing, commands: []}]
  labels: {preset: gaming}
variables:
  version: '1.0'
  traits: {}
  item_profiles: []
  declarations:
  - {id: energy, readable_by: [engine, agent], writable_by: [engine], scope: agent, type: scalar, lifetime: episode, semantic_type: custom,
     exposed_to: [agent], initial_value: 1.0, bounds: [0.0, 1.0], normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}}
  - {id: money, readable_by: [engine, agent], writable_by: [engine], scope: agent, type: scalar, lifetime: episode, semantic_type: custom,
     exposed_to: [agent], initial_value: 0.0, bounds: [0.0, 8.0], normalization: {kind: minmax, clip: true, min: 0.0, max: 8.0}}
  - {id: day_phase, readable_by: [engine, agent], writable_by: [engine], scope: global, type: scalar, lifetime: episode,
     semantic_type: temporal, exposed_to: [agent], expression: tick, initial_value: 0.0, bounds: null,
     normalization: {kind: cyclical_sin_cos, period: 24}}
brain:
  description: Flat MLP
  encoder: {type: flat_mlp, hidden: [32], activation: relu, dropout: 0.0, layer_norm: false}
  memory: {type: none}
  head: {type: q, hidden: []}
effects: {version: '1.0', traits: {}, effect_definitions: []}
experiment: {version: '1.0', experiment_name: shop, metadata: {name: shop, description: A shop with opening hours}}
items: {version: '1.0', item_types: [], max_items_per_agent: 0, max_items_in_world: 0}
stratum:
  substrate: {type: grid, grid: {topology: square, diagonals: false, distance_metric: manhattan}}
  temporal_support: enabled
"""
LEVEL = """\
learner:
  algorithm: {type: dqn, gamma: 0.99, double: true, target_sync_updates: 50}
  optimizer: {type: adam, learning_rate: 0.001, weight_decay: 0.0, schedule: {type: constant}, adam_beta1: 0.9, adam_beta2: 0.999,
    adam_eps: 1.0e-08}
  loss: {type: smooth_l1}
  replay: {type: uniform, capacity: 200, batch_size: 8, min_size: 16}
  update: {train_frequency: 4, max_grad_norm: 5.0, sequence_length: null}
  behaviour: {type: epsilon_greedy, start: 1.0, end: 0.1, decay: 0.95}
curriculum:
  active_vision: global
  vision_range: null
  active_temporal: true
  day_length: {period_of: day_phase}
  episode: {time_limit: 100}
  enabled_affordances: [WORK]
  enabled_actions: {custom: [WAIT]}
rules:
  version: '1.0'
  rules:
  - id: tick_energy
    phase: tick
    condition: null
    writes: [{variable_id: energy, expression: (-0.25), composition: additive_delta, condition: null, clamp: null, effect: null}]
affordances:
  version: '1.0'
  traits: {}
  affordances:
  - name: WORK
    interaction_type: instant
    available_when: time_in_window(day_phase, 0, 2, 24)
    requires: 'true'
    interactions: {on_start: [{modify: money, value: money + 1.0}], per_tick: [], on_completion: []}
run:
  identity: {seed: 42, worlds: 1, episodes: 5}
  envelope: {checkpoint_interval: 5, recording: null, output_subdir: L0}
evaluation: {seed: 1042, epsilon: 0.1, policy_mode: greedy_eval, reward_metric: extrinsic, curiosity_initialization: fresh,
  curiosity_update_policy: reward_statistics_only}
terminals:
  conditions:
  - {id: exhausted, when: energy <= 0.0, outcome: failure}
  - {id: tired, when: energy <= 0.0, outcome: failure}
arena:
  blocked: []
  axes: [{size: 2, boundary: clamp}, {size: 1, boundary: clamp}]
  zones: {}
  placement: {resample: every_episode, affordances: {WORK: {type: fixed, at: [1, 0]}}}
  spawn: {type: fixed, at: [0, 0]}
drive:
  extrinsic:
  - {id: alive, kind: step, when: 'true', value: 1.0 + money}
  - {id: exhausted_pay, kind: terminal, terminal: exhausted, when: 'true', value: '-5.0'}
  - {id: tired_pay, kind: terminal, terminal: tired, when: 'true', value: '-9.0'}
  shaping: []
  intrinsic: {strategy: none}
"""


@pytest.fixture
def source(tmp_path: Path) -> Path:
    pack = tmp_path / "old"
    (pack / "levels/L0").mkdir(parents=True)
    (pack / "pack.yaml").write_text(SHARED)
    (pack / "levels/L0/world.yaml").write_text(LEVEL)
    return pack


def _edit(path: Path, change: Callable[[dict[str, Any]], object]) -> None:
    fields = yaml.safe_load(path.read_text())
    change(fields)
    path.write_text(yaml.safe_dump(fields, sort_keys=False))


def _line(path: Path, text: str) -> int:
    return next(number for number, line in enumerate(path.read_text().splitlines(), 1) if text in line)


def test_a_converted_pack_lists_what_is_left_and_runs_once_that_is_settled(source: Path, tmp_path: Path) -> None:
    target = tmp_path / "new"
    command = [sys.executable, "-m", "scripts.migration_0_2_1", str(source), str(target)]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    pack, level = target / "pack.yaml", target / "levels/L0/world.yaml"
    retired = "Value error, Retired terminal 'outcome' field. List the event ID in terminals.stops to stop and use measures to judge it."
    limits = "because this pack runs commands. See docs/config-schemas/effects.md#execution-limits"
    listed = [
        f"pack.yaml:{_line(pack, 'brain:')}: Invalid brain declaration (reward): Field required",
        f"levels/L0/world.yaml:{_line(level, 'id: exhausted,')}: Invalid terminals declaration (conditions[0]): {retired}",
        f"levels/L0/world.yaml:{_line(level, 'id: tired,')}: Invalid terminals declaration (conditions[1]): {retired}",
        f"levels/L0/world.yaml:{_line(level, 'drive:')}: Invalid drive declaration (id): Field required",
        f"pack.yaml:{_line(pack, 'effects:')}: Declare effects.execution_limits, {limits}",
    ]
    assert result.stdout.splitlines() == [
        f"Migrated configurations to {target}.",
        "Settle these by hand. The converter does not choose them for you:",
        "",
        str(target),
        *(f"  {line}" for line in listed),
        "",
        "Validate each pack before training.",
    ]

    def settle_pack(fields: dict[str, Any]) -> None:
        fields["brain"]["reward"] = "wages"
        fields["effects"]["execution_limits"] = {
            "max_work_per_world_tick": 1000,
            "max_pending_per_world": 100,
            "max_delay_ticks": 100,
            "max_cascade_depth": 10,
        }

    def settle_level(fields: dict[str, Any]) -> None:
        fields["drive"]["id"] = "wages"
        for terminal in fields["terminals"]["conditions"]:
            del terminal["outcome"]

    _edit(pack, settle_pack)
    _edit(level, settle_level)
    assert remaining(target) == {}

    universe = UniverseCompiler().compile(target, write_cache=False)
    _, step = start_named_action_episode(universe, level="L0", worlds=("one",))
    # The agent gets the move it asked for and works while the shop is open. Each step pays 1 plus its money.
    paid = [step("RIGHT"), step("INTERACT")]
    with pytest.raises(ValueError, match="legal"):
        step("INTERACT")  # The shop has closed.
    paid += [step("WAIT"), step("WAIT")]
    assert [transition.dones.item() for transition in paid] == [False, False, False, True]
    # Both terminals hold at the end. The first in the list wins, and that step pays no step term.
    assert [transition.rewards.item() for transition in paid] == [1.0, 2.0, 2.0, -5.0]


def test_the_converter_writes_what_0_2_0_always_did(source: Path, tmp_path: Path) -> None:
    migrate(source, tmp_path / "new")
    shared = yaml.safe_load((tmp_path / "new/pack.yaml").read_text())
    level = yaml.safe_load((tmp_path / "new/levels/L0/world.yaml").read_text())
    clock = next(row for row in shared["variables"]["declarations"] if row["id"] == "day_phase")
    assert (clock["type"], clock["initial_value"], type(clock["initial_value"])) == ("int", 0, int)
    assert level["terminals"]["stops"] == ["exhausted", "tired"]
    assert level["arena"]["structure_disclosure"] == "whole_region"
    drive = level["drive"]
    assert (drive["delivery"], drive["novelty"]) == ("combined", "continuing")
    assert [(term["weight"], term.get("eligibility")) for term in drive["extrinsic"]] == [
        ("1.0", "continuing"),
        ("1.0", None),
        ("1.0", None),
    ]
    movement, functions = yaml.safe_load_all((tmp_path / "new/movement.yaml").read_text())
    assert movement["movement"]["attachments"] == [{"commands": "all", "move": "standard_move", "after_move": None}]
    assert [function["name"] for function in functions["functions"]["functions"]] == ["standard_move"]


def test_the_converter_keeps_choices_that_are_already_written(source: Path, tmp_path: Path) -> None:
    def choose(fields: dict[str, Any]) -> None:
        fields["terminals"]["stops"] = ["tired"]
        fields["drive"].update(delivery="0.5 * combined", novelty="live")
        fields["drive"]["extrinsic"][0].update(eligibility="live", weight="2.0")

    _edit(source / "levels/L0/world.yaml", choose)
    (source / "movement.yaml").write_text("Not a declaration this tool may replace.\n")
    migrate(source, tmp_path / "new")
    level = yaml.safe_load((tmp_path / "new/levels/L0/world.yaml").read_text())
    assert level["terminals"]["stops"] == ["tired"]
    assert (level["drive"]["delivery"], level["drive"]["novelty"]) == ("0.5 * combined", "live")
    assert (level["drive"]["extrinsic"][0]["eligibility"], level["drive"]["extrinsic"][0]["weight"]) == ("live", "2.0")
    assert (tmp_path / "new/movement.yaml").read_text() == "Not a declaration this tool may replace.\n"
    assert "standard_move" in (tmp_path / "new/movement_1.yaml").read_text()


def test_only_an_effect_with_a_visible_subject_needs_a_disclosure_choice(source: Path, tmp_path: Path) -> None:
    def effect(name: str, scope: str, observable: bool) -> dict[str, Any]:
        hooks: dict[str, list[Any]] = {hook: [] for hook in ("on_spawn", "on_tick", "on_despawn", "on_interrupt")}
        return {"id": name, "scope": scope, "duration": 4, "observable": observable, "reapply_policy": "renew", **hooks}

    rows = [effect("rested", "agent", True), effect("dusty", "affordance", False), effect("broken", "affordance", True)]
    _edit(source / "pack.yaml", lambda fields: fields["effects"].update(effect_definitions=rows))
    migrate(source, tmp_path / "new")
    written = yaml.safe_load((tmp_path / "new/pack.yaml").read_text())["effects"]["effect_definitions"]
    assert [row.get("subject_disclosure", "unset") for row in written] == [None, None, "unset"]
    (lines,) = remaining(tmp_path / "new").values()
    assert [line.split(": ", 1)[1] for line in lines if "subject_disclosure" in line] == [
        "Invalid effects declaration (effect_definitions[2].subject_disclosure): Field required"
    ]


def test_the_schema_4_route_lists_the_movement_it_does_not_write(source: Path, tmp_path: Path) -> None:
    migrate(source, tmp_path / "new")
    (tmp_path / "new/movement.yaml").unlink()
    migrate_4_to_5(tmp_path / "new", tmp_path / "again")
    (lines,) = remaining(tmp_path / "again").values()
    line = _line(tmp_path / "again/pack.yaml", "stratum:")
    assert f"pack.yaml:{line}: Attach a function to every action under movement, in L0" in lines
    assert not (tmp_path / "again/movement.yaml").exists()


def test_a_window_that_disagrees_with_the_linked_clock_is_still_refused(source: Path, tmp_path: Path) -> None:
    path = source / "levels/L0/world.yaml"
    path.write_text(path.read_text().replace("0, 2, 24)", "0, 2, 12)"))
    with pytest.raises(ValueError, match=r"world\.yaml:\d+: Window period 12 disagrees with day_length 24 in level 'L0'"):
        migrate(source, tmp_path / "new")
    assert not (tmp_path / "new").exists()
