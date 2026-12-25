"""A 0.2.1 pack converts in the default mode. The tool writes what it can and lists the rest for the author."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from scripts.migration_0_2_1.current import remaining
from townlet.universe.compiler import UniverseCompiler

#: The 0.2.1 release compiled this pack as written. It is spelled out here because a clone may lack the tag.
PACK = """\
experiment: {version: '1.0', experiment_name: shop, metadata: {name: shop, description: A shop with opening hours}}
stratum:
  substrate: {type: grid, grid: {topology: square, diagonals: false, distance_metric: manhattan}}
  temporal_support: enabled
groups:
  version: '1.0'
  traits: {}
  member_traits: {}
  groups:
  - name: agent
    kind: agent
    capacity: 1
    identity: observed
    members:
    - {id: energy, expression: null, readable_by: [engine, agent], writable_by: [engine], type: scalar, lifetime: episode,
       semantic_type: custom, exposed_to: [agent], initial_value: 1.0, bounds: [0.0, 1.0],
       normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}}
  - {name: WORK, kind: affordance, capacity: 1, identity: observed, members: []}
variables:
  version: '1.0'
  traits: {}
  declarations:
  - {id: day_phase, readable_by: [engine, agent], writable_by: [engine], type: scalar, lifetime: episode, semantic_type: temporal,
     exposed_to: [agent], expression: tick, initial_value: 0.0, bounds: null, normalization: {kind: cyclical_sin_cos, period: 24}}
items: {version: '1.0', arena_capacity: 0, max_items_in_world: 0, projection: null, item_types: [], actions: []}
actions:
  version: '1.0'
  custom_actions: [{name: WAIT, source_affordance: null, when: 'true', description: Do nothing, commands: [], writes: []}]
  labels: {preset: gaming}
effects:
  version: '1.0'
  traits: {}
  max_active_effects: {global: 0, agent: 1, item: 0, affordance: 1}
  effect_definitions:
  - {id: rested, scope: agent, duration: 4, observable: true, reapply_policy: renew, on_spawn: [], on_tick: [], on_despawn: [],
     on_interrupt: []}
  - {id: broken, scope: affordance, duration: 4, observable: true, reapply_policy: renew, on_spawn: [], on_tick: [], on_despawn: [],
     on_interrupt: []}
evaluation_worlds: {world_ids: [eval0, eval1]}
brain:
  description: Flat MLP
  encoder: {type: flat_mlp, hidden: [32], activation: relu, dropout: 0.0, layer_norm: false}
  memory: {type: none}
  head: {type: q, hidden: [], activation: relu, layer_norm: true, dropout: 0.0}
"""
LEVEL = """\
level:
  progress_measure: episode_length
  active_vision: global
  vision_range: null
  active_temporal: true
  day_length: {period_of: day_phase}
  episode: {time_limit: 100}
  enabled_affordances: [WORK]
  enabled_actions: {custom: [WAIT]}
learner:
  intrinsic: {strategy: none}
  reward_transform: {type: none}
  algorithm: {type: dqn, gamma: 0.99, double: true, target_sync_updates: 50}
  optimizer: {type: adam, learning_rate: 0.001, weight_decay: 0.0, schedule: {type: constant}, adam_beta1: 0.9, adam_beta2: 0.999,
    adam_eps: 1.0e-08}
  loss: {type: smooth_l1}
  replay: {type: uniform, capacity: 200, batch_size: 8, min_size: 16}
  update: {train_frequency: 4, max_grad_norm: 5.0, sequence_length: null}
  behaviour: {type: epsilon_greedy, start: 1.0, end: 0.1, decay: 0.95}
rules:
  version: '1.0'
  rules:
  - {id: tick_energy, priority: null, phase: tick, condition: null, writes: [{variable_id: energy, expression: (-0.25),
     composition: additive_delta, condition: null, clamp: null, phase: null, priority: null, telemetry_label: null}]}
affordances:
  version: '1.0'
  traits: {}
  affordances:
  - {name: WORK, interaction_type: instant, available_when: 'time_in_window(day_phase, 0, 2)', requires: 'true',
     interactions: {on_start: [{modify: energy, value: '1.0'}], per_tick: [], on_completion: []}}
run:
  identity: {seed: 42, worlds: 1, episodes: 5}
  envelope: {checkpoint_interval: 5, recording: null, output_subdir: L0}
evaluation: {baselines: {random: {kind: uniform_legal}}, seed: 1042, epsilon: 0.1, policy_mode: greedy_eval, reward_metric: extrinsic,
  curiosity_initialization: fresh, curiosity_update_policy: reward_statistics_only}
measures:
  episode_length: {source: {episode: live_transitions, stat: final}, aggregate: {over: worlds, by: mean}, better: higher, empty: null}
terminals:
  conditions:
  - {id: exhausted, when: energy <= 0.0, outcome: failure}
arena:
  max_structure_regions: 0
  blocked: []
  axes: [{size: 2, boundary: clamp}, {size: 1, boundary: clamp}]
  zones: {}
  placement: {resample: every_episode, affordances: {WORK: {type: fixed, at: [1, 0]}}}
  spawn: {type: fixed, at: [0, 0]}
drive:
  extrinsic:
  - {id: alive, kind: step, when: 'true', value: '1.0'}
  - {id: exhausted_pay, kind: terminal, terminal: exhausted, when: 'true', value: '-5.0'}
  shaping: []
"""


def _read(pack: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    return yaml.safe_load((pack / "pack.yaml").read_text()), yaml.safe_load((pack / "levels/L0/world.yaml").read_text())


def test_the_default_mode_converts_a_0_2_1_pack_and_lists_what_the_author_settles(tmp_path: Path) -> None:
    source, target = tmp_path / "old", tmp_path / "new"
    (source / "levels/L0").mkdir(parents=True)
    (source / "pack.yaml").write_text(PACK)
    (source / "levels/L0/world.yaml").write_text(LEVEL)
    result = subprocess.run([sys.executable, "-m", "scripts.migration_0_2_1", str(source), str(target)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (source / "pack.yaml").read_text() == PACK

    # The tool writes these and nothing else.
    shared, level = _read(source)
    del shared["experiment"]["experiment_name"]
    shared["brain"]["head"] = {"type": "q", "hidden": []}
    shared["variables"]["declarations"][0].update(type="int", initial_value=0)
    shared["effects"]["effect_definitions"][0]["subject_disclosure"] = None
    level["terminals"]["stops"] = ["exhausted"]
    level["arena"]["structure_disclosure"] = "whole_region"
    level["drive"].update(delivery="combined", novelty="continuing")
    level["drive"]["extrinsic"][0].update(eligibility="continuing", weight="1.0")
    level["drive"]["extrinsic"][1]["weight"] = "1.0"
    assert _read(target) == (shared, level)
    assert type(_read(target)[0]["variables"]["declarations"][0]["initial_value"]) is int
    assert {str(path.relative_to(target)) for path in target.rglob("*.yaml")} == {"pack.yaml", "levels/L0/world.yaml", "movement.yaml"}
    movement, functions = yaml.safe_load_all((target / "movement.yaml").read_text())
    assert movement["movement"]["attachments"] == [{"commands": "all", "move": "standard_move", "after_move": None}]
    assert [function["name"] for function in functions["functions"]["functions"]] == ["standard_move"]

    # It lists these.
    (listed,) = remaining(target).values()
    assert all(f"  {line}" in result.stdout.splitlines() for line in listed)
    expected = (
        "brain declaration (reward)",
        "drive declaration (id)",
        "Retired terminal 'outcome' field",
        "(episode_length.select)",
        "(episode_length.perspective)",
        "(effect_definitions[1].subject_disclosure)",
        "Declare effects.execution_limits",
    )
    assert len(listed) == len(expected)
    assert all(sum(text in line for line in listed) == 1 for text in expected), listed

    # With those settled, the pack compiles.
    shared["brain"]["reward"] = level["drive"]["id"] = "wages"
    del level["terminals"]["conditions"][0]["outcome"]
    level["measures"]["episode_length"].update(select="true", perspective="worker")
    shared["effects"]["effect_definitions"][1]["subject_disclosure"] = "visible"
    shared["effects"]["execution_limits"] = {
        "max_work_per_world_tick": 1000,
        "max_pending_per_world": 100,
        "max_delay_ticks": 100,
        "max_cascade_depth": 10,
    }
    (target / "pack.yaml").write_text(yaml.safe_dump(shared))
    (target / "levels/L0/world.yaml").write_text(yaml.safe_dump(level))
    assert remaining(target) == {}
    UniverseCompiler().compile(target, write_cache=False)
