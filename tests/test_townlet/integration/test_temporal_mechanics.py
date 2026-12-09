# tests/test_townlet/integration/test_temporal_mechanics.py
"""Integration tests for temporal mechanics (Level 3).

This module consolidates all temporal mechanics tests from:
- test_temporal_integration.py (6 tests)
- test_multi_interaction.py (4 tests)
- test_vectorized_env_temporal.py (2 tests)

Plus 5 new integration tests for critical gaps.

Total: 17 tests organized into 6 test classes.

STATUS (2026-08-16, hamlet-a0832f9004 then hamlet-551be983a8): 17 tests, all
passing, and — unlike every previous claim in this docstring — that statement is
made against a suite that actually runs them.

This block twice read "ALL TESTS PASSING (17/17)" while 15 of the 17 failed. The
falsehood was invisible rather than careless: the file was `pytest.mark.slow`,
`pyproject.toml` carried `-m "not slow"` in its default addopts, and so no gate
reading ever executed a line of it. The marker is gone (the file runs in ~15s;
it was never slow), the addopts filter is gone with it, and the honest reading is
now the default one.

WHY THIS FILE CARRIES ITS OWN CONFIG PACK
-----------------------------------------
These tests were written against a pack whose affordances were Bed / Job / Bar /
Hospital, one multi-tick and one open 6pm-4am. The shipped pack has neither
property: every affordance is `interaction_type: instant` and no schedule crosses
midnight. Both engine capabilities are real — verified live on 2026-08-16, with
progress advancing 1..n and resetting on completion, `costs_per_tick` charged
every tick, and an 18->28 window open at 02:00 — but no shipped config exercises
them, so the fixture below re-parameterizes a copy of the L3 pack.

The trap this file exists to avoid: do NOT re-point these at an always-open
instant affordance to make them green. `test_wraparound_hours_cross_midnight`
would pass while exercising zero wraparound logic. A vacuous green here is
strictly worse than a red, because it is indistinguishable from coverage.

Every assertion is derived from the declared constants below, never from a
literal copied out of the vanished pack, and each is verified red by mutation:
killing the wrapping branch, ignoring `duration_ticks`, and moving
`costs_per_tick` to completion each fail a different named test.
"""

from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.declaration_docs import editable_level_document_path
from tests.test_townlet.helpers.config_builder import copy_config_pack, mutate_affordances_yaml, read_level_documents, write_level_documents
from tests.test_townlet.helpers.manual_episode import start_manual_episode, walk_to_affordances, walk_to_positions
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule

# NOT `slow`-marked. The whole file runs in ~15s, and the marker (combined with
# the `-m "not slow"` that pyproject's default addopts USED to carry) is precisely
# what hid 15 failing tests here from every gate reading — see hamlet-a0832f9004.

TEMPORAL_LEVEL = "L3_temporal_mechanics"


def _interact_idx(env) -> int:
    """Resolve the INTERACT action index from the compiled action vocabulary.

    The index is NOT a constant: the vocabulary is composed from the substrate's
    movement actions plus the pack's custom actions, so it moves whenever either
    changes. These tests previously hardcoded 4, which is UP_LEFT on an 8-way
    Grid2D — the assertions were reading a diagonal move and tracking whether it
    happened to be in bounds.
    """
    return env.action_mask_builder.action_ids["INTERACT"]


def _meter(env, name: str) -> int:
    """Resolve a meter's column from the compiled meter vocabulary.

    Same rule as `_interact_idx`: the old form hardcoded `meters[0, 3]` for money
    and `meters[0, 0]` for energy, which is a name-branch wearing an integer.
    """
    idx = env.meter_name_to_index.get(name)
    assert idx is not None, f"meter '{name}' not in compiled vocabulary {list(env.meter_name_to_index)}"
    return idx


# =============================================================================
# THE TEMPORAL TEST PACK
# =============================================================================
#
# The shipped pack declares no multi-tick affordance and no wraparound schedule,
# so the behaviour below has no config to run against. Rather than point these
# tests at an always-open instant affordance (which would go green while
# exercising none of it), the fixture re-parameterizes the shipped L3 pack.
#
# The affordance *names* are the shipped vocabulary — the compiler cross-checks
# them against environment.yaml and rejects additions with AFFORDANCE_VOCAB_MISMATCH,
# so this changes parameters only. Every assertion below is derived from these
# constants, never from a literal copied out of a vanished pack.

WRAPAROUND_AFFORDANCE = "ENTERTAINMENT"
WRAPAROUND_START = 18  # 6pm
WRAPAROUND_END = 28  # 4am next day; the schema allows end<=28 for exactly this

REST_AFFORDANCE = "SLEEP"
REST_DURATION = 5
REST_ENERGY_PER_TICK = 0.15
REST_COMPLETION_ENERGY = 0.25
REST_COMPLETION_HEALTH = 0.05
REST_MONEY_PER_TICK = 1.0  # charged per tick, not on completion

JOB_AFFORDANCE = "WORK"
JOB_DURATION = 4
JOB_PAY_PER_TICK = 5.625
JOB_COMPLETION_PAY = 5.625
JOB_OPEN_HOUR = 10  # inside the shipped 9-17 schedule


def _decay_per_interacting_tick(env, meter: str) -> float:
    """Net decay on an interaction tick, including natural recovery.

    Read from the compiled pack rather than frozen as a literal. The fixture
    below AUTHORS every affordance parameter it asserts on; the depletion rates
    it does not author must come from the artifact, or a change to `bars.yaml`
    turns these tests into an unexplained arithmetic mismatch.
    """
    for bar in env.bars_config.meters:
        if bar.name == meter:
            return float(bar.depletion.passive) + float(bar.depletion.interact) - float(bar.recovery.natural)
    raise AssertionError(f"meter '{meter}' not found in the compiled bars config")


def _apply_temporal_pack(data: dict) -> None:
    """Give the shipped L3 affordances the temporal parameters these tests need."""
    for affordance in data["affordances"]["affordances"]:
        name = affordance["name"]

        if name == WRAPAROUND_AFFORDANCE:
            affordance["opening_hours"] = {
                "enabled": True,
                "schedule": [{"start": WRAPAROUND_START, "end": WRAPAROUND_END}],
            }

        elif name == REST_AFFORDANCE:
            affordance["interaction_type"] = "multi_tick"
            affordance["duration_ticks"] = REST_DURATION
            affordance["costs"] = {}
            affordance["costs_per_tick"] = {"money": REST_MONEY_PER_TICK}
            affordance["interactions"]["on_start"] = []
            affordance["interactions"]["per_tick"] = [
                {"modify": "bar.energy", "value": f"bar.energy + {REST_ENERGY_PER_TICK}"},
            ]
            affordance["interactions"]["on_completion"] = [
                {"modify": "bar.energy", "value": f"bar.energy + {REST_COMPLETION_ENERGY}"},
                {"modify": "bar.health", "value": f"bar.health + {REST_COMPLETION_HEALTH}"},
            ]

        elif name == JOB_AFFORDANCE:
            affordance["interaction_type"] = "multi_tick"
            affordance["duration_ticks"] = JOB_DURATION
            affordance["costs"] = {}
            affordance["costs_per_tick"] = {}
            affordance["interactions"]["on_start"] = []
            affordance["interactions"]["per_tick"] = [
                {"modify": "bar.money", "value": f"bar.money + {JOB_PAY_PER_TICK}"},
            ]
            affordance["interactions"]["on_completion"] = [
                {"modify": "bar.money", "value": f"bar.money + {JOB_COMPLETION_PAY}"},
            ]


@pytest.fixture
def temporal_pack_dir(tmp_path) -> Path:
    """A copy of the shipped pack with multi-tick and wraparound parameters set."""
    pack = copy_config_pack(Path("configs/default_curriculum"), tmp_path, name="temporal_pack")
    mutate_affordances_yaml(pack, _apply_temporal_pack, level_name=TEMPORAL_LEVEL)
    bars_path = editable_level_document_path(pack / "levels" / TEMPORAL_LEVEL, "bars.yaml")
    bars = yaml.safe_load(bars_path.read_text())
    for bar in bars["bars"]["meters"]:
        if bar["name"] == "money":
            bar["initial"] = 50.0
        elif bar["name"] == "health":
            bar["initial"] = 0.5
    bars_path.write_text(yaml.safe_dump(bars, sort_keys=False))
    return pack


@pytest.fixture
def multitick_env(cpu_env_factory, temporal_pack_dir):
    """Single-agent env on the re-parameterized temporal pack."""
    return cpu_env_factory(config_dir=temporal_pack_dir, level_name=TEMPORAL_LEVEL, num_agents=1)


def _free_cell(env, lane) -> torch.Tensor:
    """A grid cell with no affordance on it.

    Affordance placement is not stable across resets, so a hardcoded "empty"
    cell is a coin flip: this test file previously used [3, 3] and passed or
    failed depending on where deployment happened to put things that run.
    """
    occupied = {tuple(int(v) for v in pos[lane].tolist()) for _, pos in env.affordance_layout.items()}
    for x in range(int(env.substrate.width)):
        for y in range(int(env.substrate.height)):
            if (x, y) not in occupied:
                return torch.tensor([x, y], device=env.device)
    raise AssertionError("every grid cell carries an affordance; no free cell for an idle agent")


def _park(env, step, affordance, *, hour=None):
    walk_to_affordances(env, step, (affordance,))
    if hour is not None:
        _wait_until(env, step, hour)
    return _interact_idx(env)


def test_dac_bonus_uses_the_completion_tick_of_a_multitick_interaction(temporal_pack_dir, cpu_env_factory):
    drive_path = editable_level_document_path(temporal_pack_dir / "levels" / TEMPORAL_LEVEL, "drive.yaml")
    data = yaml.safe_load(drive_path.read_text())
    data["drive"]["shaping"] = [{"id": "job_done", "kind": "step", "when": f'completed("{JOB_AFFORDANCE}")', "value": "0.5"}]
    drive_path.write_text(yaml.safe_dump(data, sort_keys=False))
    env = cpu_env_factory(config_dir=temporal_pack_dir, level_name=TEMPORAL_LEVEL, num_agents=1)
    _, step = start_manual_episode(env)
    interact = _park(env, step, JOB_AFFORDANCE, hour=JOB_OPEN_HOUR)
    payouts = []
    progress = []
    for _ in range(JOB_DURATION):
        result = step(torch.tensor([interact]))
        assert not result.dones.any()
        payouts.append(result.info["reward_components"]["shaping"].item())
        progress.append(env.interaction_progress.item())
    assert progress == [*range(1, JOB_DURATION), 0]
    assert payouts == [0.0] * (JOB_DURATION - 1) + [0.5]


def _leave_room_for_rest(env, step):
    # Observe the real depletion schedule until a full rest fits below the energy cap.
    wait = torch.tensor([env.action_ids["WAIT"]], device=env.device)
    while env.vfs_registry.agent_state()[0, _meter(env, "energy")].item() > 0.25:
        assert not step(wait).dones.any()


# =============================================================================
# TEST CLASS 1: TIME PROGRESSION
# =============================================================================


def _wait_until(env, step, hour):
    wait = torch.full((env.num_agents,), env.action_ids["WAIT"], device=env.device)
    for _ in range((hour - env.time_of_day) % env.day_length):
        assert not step(wait).dones.any()
    assert env.time_of_day == hour


class TestTimeProgression:
    """24-hour cycle and time encoding in observations."""

    def test_full_24_hour_cycle(self, temporal_env):
        """Verify 24-hour cycle completes and wraps correctly.

        Migrated from: test_temporal_integration.py::test_full_24_hour_cycle
        """
        env = temporal_env

        _, step = start_manual_episode(env)
        assert env.time_of_day == 0

        # Step through 24 hours
        for expected_time in range(24):
            assert env.time_of_day == expected_time
            step(torch.tensor([env.action_ids["WAIT"]], device=env.device))

        # Should wrap back to 0
        assert env.time_of_day == 0

    def test_time_of_day_cycles(self, temporal_env):
        """Verify time cycles through 24 ticks (alternative verification).

        Migrated from: test_vectorized_env_temporal.py::test_time_of_day_cycles
        """
        env = temporal_env

        _, step = start_manual_episode(env)

        # Step 24 times
        for i in range(24):
            assert env.time_of_day == i
            step(torch.tensor([env.action_ids["WAIT"]], device=env.device))

        # Should wrap back to 0
        assert env.time_of_day == 0


class TestAuthoredDayPhase:
    """L3 exposes one authored cyclical token: declared in variables.yaml,
    bound to a variable_element slot, sin and cos of the tick in one value block."""

    VARIABLE = "day_phase"
    PERIOD = 24

    def _lanes(self, env) -> tuple[int, int]:
        bindings = env.token_spec.get_type("variable_element").slot_bindings
        slot = [b.filler_ref for b in bindings].index(self.VARIABLE)
        layout = env.token_spec.compact_layout().get_type("variable_element")
        assert layout is not None
        start = layout.start + slot * layout.compact_row_width
        return start, start + layout.dynamic_features.index("value_0")

    def test_day_phase_is_bound_and_present(self, temporal_env):
        env = temporal_env
        obs, _ = start_manual_episode(env)
        row, v0 = self._lanes(env)
        assert obs[0, row].item() == 1.0  # presence
        assert obs[0, v0].item() == pytest.approx(0.0)  # sin(0)
        assert obs[0, v0 + 1].item() == pytest.approx(1.0)  # cos(0)

    def test_day_phase_follows_the_tick_as_sin_cos(self, temporal_env):
        env = temporal_env
        _, step = start_manual_episode(env)
        wait = env.action_ids["WAIT"]
        obs = None
        for _ in range(6):
            obs = step(torch.tensor([wait], device=env.device)).observations
        # the observation describes the instant the next action is taken in: after 6
        # steps day_phase, the registry tick and the gating hour are all 6
        assert float(env.vfs_registry.get(self.VARIABLE, reader="engine").reshape(-1)[0]) == 6.0
        assert env.time_of_day == 6
        _row, v0 = self._lanes(env)
        assert obs[0, v0].item() == pytest.approx(1.0, abs=1e-6)  # sin(2π·6/24)
        assert obs[0, v0 + 1].item() == pytest.approx(0.0, abs=1e-6)


# =============================================================================
# TEST CLASS 2: OPERATING HOURS
# =============================================================================


class TestOperatingHours:
    """Time-based affordance availability and action masking."""

    def test_operating_hours_mask_job(self, temporal_env):
        """Verify WORK is masked out outside its declared operating hours.

        Migrated from: test_temporal_integration.py::test_operating_hours_mask_job
        """
        env = temporal_env

        _, step = start_manual_episode(env)

        # Use actual WORK position (randomized on reset)
        assert "WORK" in env.affordance_slots, "WORK affordance not deployed in test config"
        walk_to_affordances(env, step, ("WORK",))

        # 10am: WORK open (L3 declares opening_hours 9-17)
        _wait_until(env, step, 10)
        masks = env.get_action_masks()
        assert masks[0, _interact_idx(env)]  # INTERACT allowed

        # 7pm: WORK closed
        _wait_until(env, step, 19)
        masks = env.get_action_masks()
        assert not masks[0, _interact_idx(env)]  # INTERACT blocked

    def test_wraparound_hours_cross_midnight(self, multitick_env):
        """An 18->28 schedule is open across midnight and closed in the morning.

        This is the only live exercise of the wrapping branch at
        `world/expression/functions.py:741` (`hour >= start | hour < end`). The
        non-wrapping branch would report CLOSED at both 20:00 and 02:00, so the
        02:00 assertion is what distinguishes the two.
        """
        env = multitick_env
        _, step = start_manual_episode(env)

        walk_to_affordances(env, step, (WRAPAROUND_AFFORDANCE,))
        interact = _interact_idx(env)

        # Inside the window, before midnight.
        _wait_until(env, step, 20)
        assert env.get_action_masks()[0, interact], "20:00 is inside an 18->28 window"

        # Inside the window, AFTER midnight — only the wrapping branch allows this.
        _wait_until(env, step, 2)
        assert env.get_action_masks()[0, interact], "02:00 is inside an 18->28 window (wraps)"

        # Outside the window: past the 04:00 close.
        _wait_until(env, step, 5)
        assert not env.get_action_masks()[0, interact], "05:00 is past the 04:00 close"

        # Outside the window: the middle of the day.
        _wait_until(env, step, 12)
        assert not env.get_action_masks()[0, interact], "12:00 is outside an 18->28 window"

    def test_24_hour_affordances(self, temporal_env):
        """Verify a 24-hour affordance (SLEEP) is available at every hour.

        SLEEP declares `opening_hours.enabled: false`, which the engine treats as
        always-open. That is asserted here rather than assumed: "no schedule" and
        "always open" are the same config and opposite behaviours if read wrong.
        """
        env = temporal_env

        _, step = start_manual_episode(env)

        # Use actual SLEEP position (randomized on reset)
        assert "SLEEP" in env.affordance_slots, "SLEEP affordance not deployed in test config"
        walk_to_affordances(env, step, ("SLEEP",))

        # Test at multiple times
        for time in [0, 6, 12, 18, 23]:
            _wait_until(env, step, time)
            masks = env.get_action_masks()
            assert masks[0, _interact_idx(env)], f"SLEEP should be available at {time}:00"


# =============================================================================
# TEST CLASS 3: MULTI-TICK INTERACTIONS
# =============================================================================


class TestMultiTickInteractions:
    """Multi-tick interaction mechanics (linear + completion bonus)."""

    def test_progressive_benefit_accumulation(self, multitick_env):
        """`per_tick` effects accrue on every tick of a multi-tick interaction."""
        env = multitick_env
        _, step = start_manual_episode(env)

        energy = _meter(env, "energy")
        interact = _park(env, step, REST_AFFORDANCE)
        _leave_room_for_rest(env, step)

        initial = env.vfs_registry.agent_state()[0, energy].item()

        for tick in range(1, 3):
            step(torch.tensor([interact], device=env.device))
            gained = env.vfs_registry.agent_state()[0, energy].item() - initial
            net = REST_ENERGY_PER_TICK - _decay_per_interacting_tick(env, "energy")
            assert gained == pytest.approx(net * tick, abs=0.02), f"after {tick} tick(s)"

        # Progress is mid-interaction, not complete: no completion effect yet.
        assert env.interaction_progress[0] == 2

    def test_completion_bonus(self, multitick_env):
        """`on_completion` effects land once the full duration is served."""
        env = multitick_env
        _, step = start_manual_episode(env)

        energy, health = _meter(env, "energy"), _meter(env, "health")
        interact = _park(env, step, REST_AFFORDANCE)
        _leave_room_for_rest(env, step)

        initial_energy = env.vfs_registry.agent_state()[0, energy].item()
        initial_health = env.vfs_registry.agent_state()[0, health].item()

        for _ in range(REST_DURATION):
            step(torch.tensor([interact], device=env.device))

        net = REST_ENERGY_PER_TICK - _decay_per_interacting_tick(env, "energy")
        expected_energy = net * REST_DURATION + REST_COMPLETION_ENERGY
        assert env.vfs_registry.agent_state()[0, energy].item() - initial_energy == pytest.approx(expected_energy, abs=0.03)

        # health has no per_tick effect at all, so its entire gain is the
        # completion bonus net of passive decay — this dies if on_completion
        # stops firing, which the energy assertion alone would not catch.
        health_decay = _decay_per_interacting_tick(env, "health")
        expected_health = REST_COMPLETION_HEALTH - health_decay * REST_DURATION
        assert env.vfs_registry.agent_state()[0, health].item() - initial_health == pytest.approx(expected_health, abs=0.01)

    def test_multi_tick_job_completion(self, multitick_env):
        """Progress advances 1..duration-1 then resets to 0 on completion."""
        env = multitick_env
        _, step = start_manual_episode(env)

        money = _meter(env, "money")
        interact = _park(env, step, JOB_AFFORDANCE, hour=JOB_OPEN_HOUR)
        initial_money = env.vfs_registry.agent_state()[0, money].item()

        for tick in range(JOB_DURATION):
            step(torch.tensor([interact], device=env.device))

            if tick < JOB_DURATION - 1:
                assert env.interaction_progress[0] == tick + 1, f"tick {tick}"
            else:
                assert env.interaction_progress[0] == 0, "progress resets on completion"

        # money has zero depletion, so this is exact rather than approximate.
        expected = JOB_PAY_PER_TICK * JOB_DURATION + JOB_COMPLETION_PAY
        assert env.vfs_registry.agent_state()[0, money].item() - initial_money == pytest.approx(expected, abs=0.001)

    def test_money_charged_per_tick(self, multitick_env):
        """`costs_per_tick` is charged every tick, not once at completion.

        Deliberately stops SHORT of the duration: if the charge were taken on
        completion instead, the balance here would still be the opening one.
        """
        env = multitick_env
        _, step = start_manual_episode(env)

        money = _meter(env, "money")
        interact = _park(env, step, REST_AFFORDANCE)

        for tick in range(1, REST_DURATION):  # never reaches completion
            step(torch.tensor([interact], device=env.device))
            expected = 50.0 - REST_MONEY_PER_TICK * tick
            assert env.vfs_registry.agent_state()[0, money].item() == pytest.approx(expected, abs=0.001), f"after {tick} tick(s)"

    def test_completion_bonus_timing(self, multitick_env):
        """The completion bonus lands on the final tick ONLY, not earlier."""
        env = multitick_env
        _, step = start_manual_episode(env)

        money = _meter(env, "money")
        interact = _park(env, step, JOB_AFFORDANCE, hour=JOB_OPEN_HOUR)

        balances = [env.vfs_registry.agent_state()[0, money].item()]
        for _ in range(JOB_DURATION):
            step(torch.tensor([interact], device=env.device))
            balances.append(env.vfs_registry.agent_state()[0, money].item())

        # Every tick before the last pays exactly the per-tick rate.
        for tick in range(1, JOB_DURATION):
            gain = balances[tick] - balances[tick - 1]
            assert gain == pytest.approx(JOB_PAY_PER_TICK, abs=0.001), f"tick {tick} should be linear only"

        # The final tick pays the per-tick rate PLUS the completion bonus.
        final_gain = balances[JOB_DURATION] - balances[JOB_DURATION - 1]
        assert final_gain == pytest.approx(JOB_PAY_PER_TICK + JOB_COMPLETION_PAY, abs=0.001)
        assert final_gain > balances[1] - balances[0], "completion tick must exceed a linear tick"


# =============================================================================
# TEST CLASS 4: EARLY EXIT MECHANICS
# =============================================================================


class TestEarlyExitMechanics:
    """Early exit from multi-tick interactions."""

    def test_early_exit_keeps_linear_benefit_without_bonus(self, multitick_env):
        """Leaving before the duration keeps per-tick gains and forfeits the bonus."""
        env = multitick_env
        _, step = start_manual_episode(env)

        energy, health = _meter(env, "energy"), _meter(env, "health")
        interact = _park(env, step, REST_AFFORDANCE)
        _leave_room_for_rest(env, step)
        initial_energy = env.vfs_registry.agent_state()[0, energy].item()
        initial_health = env.vfs_registry.agent_state()[0, health].item()

        served = 2
        for _ in range(served):  # REST_DURATION is 5, so this is an early exit
            step(torch.tensor([interact], device=env.device))
        assert env.interaction_progress[0] == served

        gained = env.vfs_registry.agent_state()[0, energy].item() - initial_energy
        net = REST_ENERGY_PER_TICK - _decay_per_interacting_tick(env, "energy")
        assert gained == pytest.approx(net * served, abs=0.02)

        # health only moves on completion, so it must be pure decay here. This is
        # the assertion that actually distinguishes early exit from completion.
        health_decay = _decay_per_interacting_tick(env, "health")
        assert env.vfs_registry.agent_state()[0, health].item() - initial_health == pytest.approx(-health_decay * served, abs=0.005)

        # Walking away does not retroactively grant the completion bonus.
        move = next(action.id for action in env.action_space.actions if action.type == "movement" and env.get_action_masks()[0, action.id])
        step(torch.tensor([move], device=env.device))
        assert env.vfs_registry.agent_state()[0, health].item() - initial_health < REST_COMPLETION_HEALTH

    def test_early_exit_progress_does_not_advance_off_affordance(self, multitick_env):
        """Progress accrues only while the agent is actually on the affordance."""
        env = multitick_env
        _, step = start_manual_episode(env)

        interact = _park(env, step, REST_AFFORDANCE)

        served = 3
        for _ in range(served):
            step(torch.tensor([interact], device=env.device))
        assert env.interaction_progress[0] == served

        walk_to_positions(env, step, _free_cell(env, 0).reshape(1, 2))
        assert not env.get_action_masks()[0, interact]
        before = int(env.interaction_progress[0])
        with pytest.raises(ValueError, match="legal in the actual predecessor"):
            step(torch.tensor([interact], device=env.device))
        assert env.interaction_progress[0] == before


# =============================================================================
# TEST CLASS 5: MULTI-AGENT TEMPORAL
# =============================================================================


class TestMultiAgentTemporal:
    """Multi-agent temporal mechanics with independent states."""

    def test_multi_agent_temporal_interactions(self, cpu_env_factory, temporal_pack_dir):
        """Three agents hold independent interaction progress in one vectorized step."""
        env = cpu_env_factory(config_dir=temporal_pack_dir, level_name=TEMPORAL_LEVEL, num_agents=3)
        _, step = start_manual_episode(env)
        targets = torch.stack([env.affordance_layout[REST_AFFORDANCE][0], env.affordance_layout[JOB_AFFORDANCE][1], _free_cell(env, 2)])
        walk_to_positions(env, step, targets)
        _wait_until(env, step, JOB_OPEN_HOUR)
        interact = _interact_idx(env)
        actions = torch.tensor([interact, interact, env.action_ids["WAIT"]], device=env.device)
        steps = 3
        for tick in range(steps):
            step(actions)

            assert env.interaction_progress[0] == tick + 1, "agent 0 progresses on rest"
            assert env.interaction_progress[1] == tick + 1, "agent 1 progresses on job"
            assert env.interaction_progress[2] == 0, "agent 2 stands on nothing"

        assert env.interaction_progress[0] == steps
        assert env.interaction_progress[1] == steps
        assert env.interaction_progress[2] == 0


# =============================================================================
# TEST CLASS 6: TEMPORAL INTEGRATIONS
# =============================================================================


class TestTemporalIntegrations:
    """Cross-system temporal mechanics integration."""

    def test_temporal_mechanics_with_curriculum(self, tmp_path):
        """Adversarial curriculum receives the survival fraction of a real temporal episode."""
        pack = copy_config_pack(Path("configs/default_curriculum"), tmp_path, name="temporal-curriculum")
        level_dir = pack / "levels" / TEMPORAL_LEVEL
        data = read_level_documents(level_dir)
        data["run"]["identity"]["worlds"] = 1
        data["curriculum"]["episode"]["time_limit"] = 100
        write_level_documents(level_dir, data)

        parent = build_authored_parent(pack, ("temporal-world",), level_name=TEMPORAL_LEVEL)
        parent.enter()
        with controlled_action_schedule(parent.runtime, parent.env, (("WAIT",),) * 100):
            for steps in range(1, 101):
                parent.population.step_population(parent.env)
                assert parent.env.time_of_day == steps % parent.env.day_length
                if parent.population.episode_completed.all():
                    break
        (event,) = parent.complete()
        assert event.world_id == "temporal-world"
        assert parent.population.curriculum.get_stage_info(0)["survival_rate"] == pytest.approx(steps / 100)
        parent.enter(batch=1)
        assert parent.env.time_of_day == 0
        with controlled_action_schedule(parent.runtime, parent.env, (("WAIT",),)):
            parent.population.step_population(parent.env)
        assert parent.env.time_of_day == 1
