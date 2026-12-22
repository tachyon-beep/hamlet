"""The observation describes the state the next action is taken in.

In the observation returned by reset() and by every step(), the registry `tick`, every
expression derived from it (L3's `day_phase`), and the `time_of_day` that gates the next
action's opening hours are the same instant; and reset() evaluates expressions before
building the observation, so none shows its declared literal or a previous episode's value.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import TEST_LEVEL_NAME, prepare_config_dir
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule
from townlet.universe.compiler import UniverseCompiler

REPO = Path(__file__).resolve().parents[4]
L3 = "L3_temporal_mechanics"


def _variable_rows(env, obs: torch.Tensor, agent: int = 0) -> dict[str, list[float]]:
    """variable_element filler_ref -> that agent's observation row (presence first)."""
    spec = env.token_spec
    bindings = spec.get_type("variable_element").slot_bindings
    return {
        bindings[slot].filler_ref: obs[agent, start:end].tolist()
        for token_type, slot, start, end in spec.row_layout()
        if token_type == "variable_element"
    }


def _registry(env, name: str) -> torch.Tensor:
    return env.vfs_registry.get(name, reader="engine")


def _global(env, name: str) -> float:
    """A world-uniform global's value: one row per world (S1), equal in every row here."""
    rows = _registry(env, name)
    assert rows.shape == (env.num_agents,) and bool((rows == rows[0]).all()), rows
    return float(rows[0])


def _wait(env) -> torch.Tensor:
    index = next(i for i, action in enumerate(env.action_space.actions) if action.name == "WAIT")
    return torch.full((env.num_agents,), index, dtype=torch.long, device=env.device)


@pytest.fixture
def l3_env():
    universe = UniverseCompiler().compile(REPO / "configs" / "default_curriculum")
    return start_vector_action_episode(universe, level=L3, worlds=("clock",))


def _observed_hour(env, obs: torch.Tensor) -> float:
    _presence, sin, cos = _variable_rows(env, obs)["day_phase"][:3]
    period = 24.0
    return round((math.atan2(sin, cos) / (2 * math.pi) * period) % period, 3) % period


def _assert_one_instant(env, obs: torch.Tensor) -> None:
    tick = env.global_tick
    assert _global(env, "tick") == float(tick)
    assert _global(env, "day_phase") == float(tick)
    assert env.time_of_day == tick % int(env.day_length)
    assert _observed_hour(env, obs) == pytest.approx(env.time_of_day, abs=1e-3)


def test_shipped_l3_clock_agrees_at_reset_and_every_step(l3_env):
    env, step = l3_env
    assert int(env.day_length) == 24
    _assert_one_instant(env, env._get_observations())
    assert env.time_of_day == 0
    for _ in range(30):
        _assert_one_instant(env, step(_wait(env)).observations)


def _wait_ticks(parent, count):
    with controlled_action_schedule(parent.runtime, parent.env, [("WAIT",) * parent.env.num_agents] * count):
        for _ in range(count):
            parent.population.step_population(parent.env)


def test_shipped_l3_second_episode_starts_at_hour_zero():
    parent = build_authored_parent(REPO / "configs/default_curriculum", tuple(f"clock-{i}" for i in range(8)), level_name=L3)
    parent.enter()
    _wait_ticks(parent, 5)
    assert parent.env.time_of_day == 5
    parent.complete()
    parent.enter(batch=1)
    assert parent.env.time_of_day == 0
    _assert_one_instant(parent.env, parent.record.observation)


def test_opening_hours_gate_the_hour_the_observation_shows(l3_env):
    """At hour eight WORK is refused. The next observed hour admits it and pays the worker."""
    env, step = l3_env
    walk_to_affordances(env, step, ("WORK",))
    for _ in range((8 - env.time_of_day) % env.day_length):
        step(_wait(env))
    assert _observed_hour(env, env._get_observations()) == pytest.approx(8.0, abs=1e-3)
    money = env.vfs_registry.agent_state_columns["money"]
    before = float(env.vfs_registry.agent_state()[0, money])
    interact = torch.tensor([env.action_ids["INTERACT"]], device=env.device)
    assert not env.get_action_masks()[0, interact.item()]
    with pytest.raises(ValueError, match="legal in the actual predecessor"):
        step(interact)
    assert float(env.vfs_registry.agent_state()[0, money]) == before and env.time_of_day == 8
    assert _observed_hour(env, step(_wait(env)).observations) == pytest.approx(9.0, abs=1e-3)
    assert env.get_action_masks()[0, interact.item()]
    result = step(interact)
    assert dict(result.info["successful_interactions"]) == {0: "WORK"}
    assert float(env.vfs_registry.agent_state()[0, money]) > before


_MM2 = {"kind": "minmax", "min": 0.0, "max": 2.0, "clip": True}
_MM100 = {"kind": "minmax", "min": 0.0, "max": 100.0, "clip": True}


def _declaration(identifier, *, scope, lifetime, expression, normalization, initial=0.0):
    return {
        "id": identifier,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "scope": scope,
        "type": "scalar",
        "lifetime": lifetime,
        "semantic_type": "custom",
        "bounds": None,
        "initial_value": initial,
        "exposed_to": ["agent"],
        "normalization": normalization,
        "expression": expression,
    }


@pytest.fixture
def expression_env(tmp_path):
    config_dir = prepare_config_dir(tmp_path)
    variables = {
        "variables": {
            "version": "1.0",
            "traits": {},
            "item_profiles": ["default_item"],
            "declarations": [
                _declaration("e_energy", scope="agent", lifetime="episode", expression="energy * 2.0", normalization=_MM2),
                _declaration("g_persist_tick", scope="global", lifetime="persistent", expression="tick", normalization=_MM100),
                _declaration("tick_mirror", scope="global", lifetime="tick", expression="tick + 1.0", normalization=_MM100),
            ],
        }
    }
    (config_dir / "variables.yaml").write_text(yaml.safe_dump(keep_pack_meters(config_dir, variables)))
    path = config_dir / "levels" / TEST_LEVEL_NAME / "run.yaml"
    data = yaml.safe_load(path.read_text())
    data["run"]["identity"]["worlds"] = 2
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    parent = build_authored_parent(config_dir, ("expression-0", "expression-1"), level_name=TEST_LEVEL_NAME)
    parent.enter()
    return parent


def test_episode_expression_publishes_its_evaluated_value_at_reset(expression_env):
    env = expression_env.env
    obs = expression_env.record.observation
    energy = env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]]
    assert torch.equal(_registry(env, "e_energy"), energy * 2.0)
    assert float(energy[0]) != 0.0  # the declared literal (0.0) would be distinguishable
    presence, lane = _variable_rows(env, obs, agent=0)["e_energy"][:2]
    assert presence == 1.0
    assert lane == pytest.approx(float(energy[0]) * 2.0 / 2.0)


def test_persistent_expression_does_not_leak_previous_episode(expression_env):
    env = expression_env.env
    for _ in range(5):
        _wait_ticks(expression_env, 1)
    assert _global(env, "g_persist_tick") == 5.0
    expression_env.complete()
    expression_env.enter(batch=1)
    obs = expression_env.record.observation
    assert _global(env, "g_persist_tick") == 0.0
    assert _variable_rows(env, obs)["g_persist_tick"][1] == 0.0


def test_tick_lifetime_expression_tracks_the_clock(expression_env):
    """r1's `tick_mirror: tick + 1` read global_tick, one ahead of the registry tick."""
    env = expression_env.env
    assert _global(env, "tick_mirror") == 1.0
    for _ in range(3):
        _wait_ticks(expression_env, 1)
        assert _global(env, "tick") == float(env.global_tick)
        assert _global(env, "tick_mirror") == float(env.global_tick) + 1.0


def _recorded_decision(env, reward, done, info, mask, hour):
    """Round-trip the actual physical readings through the recording decoder."""
    from dataclasses import asdict

    import msgpack

    from townlet.environment.interaction import interaction_record
    from townlet.environment.reward_ledger import derive_composition, reward_inputs_for_lane
    from townlet.recording.data_structures import RecordedStep, deserialize_step
    from townlet.universe.compilers.terminals import event_record

    facts = info["interaction"]
    components = info["reward_components"]
    delivered = float(reward[0])
    extrinsic, intrinsic, shaping, adjustment = (float(components[name][0]) for name in ("extrinsic", "intrinsic", "shaping", "adjustment"))
    sample = RecordedStep(
        step=facts["entry_tick"],
        action=int(facts["attempted_action"][0]),
        time_of_day=hour,
        interaction=interaction_record(facts, 0),
        active_effects=env.effect_records_for_lane(0),
        events=event_record(info["events"], 0),
        action_masks=tuple(mask.tolist()),
        successor_action_masks=tuple(info["successor_action_masks"][0].tolist()),
        reward_inputs=reward_inputs_for_lane(info, env.level.reward_program, 0),
        position=tuple(env.positions[0].tolist()),
        state=tuple(env.vfs_registry.agent_state()[0].tolist()),
        reward=delivered,
        intrinsic_reward=intrinsic,
        extrinsic_reward=extrinsic,
        shaping_reward=shaping,
        adjustment_reward=adjustment,
        composition_reward=derive_composition(delivered, extrinsic, intrinsic, shaping, adjustment),
        done=bool(done[0]),
        q_values=None,
    )
    return deserialize_step(msgpack.unpackb(msgpack.packb(asdict(sample)), raw=False))


@pytest.mark.parametrize(
    "period, window, first, open_ticks",
    [
        (2, "1, 2", 16_777_215, [True, False, True, False]),
        (7, "5, 1", 0, [True, False, False, False, False, True, True, True, False]),
        (2, "0.99999999999999999, 1.00000000000000001", 16_777_215, [True, False, True, False]),
        (2, "16777216.5, 16777217.5", 16_777_215, [True, False, True, False]),
    ],
)
def test_entry_tick_masks_resolution_and_playback_agree(tmp_path, period, window, first, open_ticks):
    import shutil

    from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.inspection import execution_summary

    pack = shutil.copytree(
        REPO / "configs/test/meters_fixtures/hours_exposed", tmp_path / "clock", ignore=shutil.ignore_patterns(".compiled")
    )
    with edit(pack / "variables.yaml") as doc:
        clock, report = doc["variables"]["declarations"]
        clock["normalization"]["period"] = period
        report["expression"] = f"where(time_in_window(day_phase, {window}), 1.0, 0.0)"
        doc["variables"]["declarations"].extend(
            [
                dict(clock, id="hour", expression=f"tick % {period}", type="int", initial_value=0, exposed_to=[], normalization=None),
                dict(report, id="cosine", expression=f"phase_cos(tick, {period})", exposed_to=[], normalization=None),
            ]
        )
        for declaration in doc["variables"]["declarations"][2:]:
            del declaration["semantic_type"]
            del declaration["normalization"]
    with edit(pack / "levels/L0/arena.yaml") as doc:
        doc["arena"]["spawn"] = {"type": "fixed", "at": [0, 0]}
    with edit(pack / "levels/L0/affordances.yaml") as doc:
        doc["affordances"]["affordances"][0]["available_when"] = f"time_in_window(tick, {window})"
    fresh = UniverseCompiler().compile(pack, use_cache=False)
    universe = CompiledUniverse.from_dict(fresh.to_dict())
    inspected = execution_summary(universe, "L0")
    assert inspected["clock"] == {"tick_dtype": "int64", "day_length": period}
    offer = inspected["affordance_order"][0]
    assert offer["available_when"] == f"time_in_window(tick, {window})" and offer["requires"] == "true"
    env, step = start_vector_action_episode(universe, level="L0", worlds=("clock",))
    # A manual receipt requires an unaltered reset. Drive the same physical step directly
    # when jumping to a distant boundary, and the whole public session for the short run.
    env.global_tick = first
    env._publish_engine_tick()
    env.time_of_day = env._clock_hour()
    env._evaluate_vfs_profiles()
    for tick, expected in enumerate(open_ticks, first):
        hour = tick % period
        assert _registry(env, "tick").dtype == _registry(env, "day_phase").dtype == torch.int64
        assert _registry(env, "tick").tolist() == _registry(env, "day_phase").tolist() == [tick]
        assert env.time_of_day == hour == _registry(env, "hour").item()
        assert _registry(env, "work_open").item() == float(expected)
        row = _variable_rows(env, env._get_observations())["day_phase"]
        assert row[1:3] == pytest.approx([math.sin(math.tau * hour / period), math.cos(math.tau * hour / period)], abs=1e-6)
        assert _registry(env, "cosine").item() == pytest.approx(row[2], abs=1e-6)
        mask = env.get_action_masks()[0]
        interact = env.action_ids["INTERACT"]
        assert bool(mask[interact]) is expected
        action = interact if expected else env.action_ids["WAIT"]
        if first:
            _, reward, done, info = env._advance_physics(torch.tensor([action]), ~env.dones, env._physical_reward)
        else:
            result = step(torch.tensor([action]))
            reward, done, info = result.rewards, result.dones, result.info
        playback = _recorded_decision(env, reward, done, info, mask, hour)
        assert playback.step == playback.events["decision_tick"] == tick
        assert playback.time_of_day == hour
        assert playback.action_masks[interact] is expected
        assert playback.action == action
        assert playback.interaction["resolved"] == (offer["name"] if expected else None)
        assert playback.interaction["completed"] is expected
