"""Unit tests for VectorizedHamletEnv (environment/vectorized_env.py).

This test suite focuses on testing individual methods of VectorizedHamletEnv
with mocked dependencies to achieve 70%+ coverage.

Test Coverage Plan (Sprint 15):
- Phase 15A: Initialization & Setup (__init__, reset, _build_movement_deltas)
- Phase 15B: Core Loop (step, _execute_actions, _get_observations, get_action_masks)
- Phase 15C: Interactions & Rewards (_handle_interactions, _calculate_shaped_rewards)
- Phase 15D: Checkpointing (get/set_affordance_positions, randomize_affordance_positions)

Testing Strategy:
- Mock heavy dependencies (SubstrateFactory, AffordanceEngine, etc.)
- Use real tensors for state (positions, meters)
- Focus on logic paths, not tensor operations
- Use builders.py for test data construction
"""

from __future__ import annotations

import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule
from townlet.environment.env_factory import (
    _build_bar_index_map,
    _resolve_deployable_affordances,
)
from townlet.universe.compiled import CompiledVFSProfiles
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto import MeterInfo, MeterMetadata
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.vfs.profiles import CompiledGlobalProfile, CompiledVariable
from townlet.vfs.schema import WriteSpec
from townlet.vfs.schema_hashes import compute_expression_schema_hash, compute_transition_graph_hash, compute_vfs_hash
from townlet.vfs.transition_schedule import (
    VTCTransitionState,
    build_vtc_transition_schedule,
    serialize_vtc_transition_schedule,
    transition_rules_from_payload,
)

DEFAULT_CURRICULUM_LEVELS = (
    "L0_0_minimal",
    "L0_5_dual_resource",
    "L1_full_observability",
    "L2_partial_observability",
    "L3_temporal_mechanics",
)

# =============================================================================
# AFFORDANCE FILTERING HELPERS
# =============================================================================


def _with_runtime_action_surface(
    universe,
    level_name: str,
    action_name: str,
    *,
    costs: dict[str, float] | None = None,
    effects: dict[str, float] | None = None,
    writes: tuple[WriteSpec, ...] = (),
    disable_vfs_profiles: bool = False,
):
    """Return a compiled universe with patched runtime action effects/writes for equivalence tests."""
    level = universe.get_level(level_name)
    patched_actions = []
    found = False
    for action in level.runtime_action_space.actions:
        if action.name == action_name:
            patched_actions.append(
                replace(
                    action,
                    costs=costs if costs is not None else action.costs,
                    effects=effects if effects is not None else action.effects,
                    writes=tuple(write.model_dump(mode="json") for write in writes),
                )
            )
            found = True
        else:
            patched_actions.append(action)
    if not found:
        raise AssertionError(f"Test action '{action_name}' was not present in runtime action space")

    runtime_action_space = replace(level.runtime_action_space, actions=tuple(patched_actions))
    patched_level = replace(level, runtime_action_space=runtime_action_space)
    schedule_payload = serialize_vtc_transition_schedule(level.transition_schedule)
    transition_schedule = build_vtc_transition_schedule(
        runtime_action_space=runtime_action_space,
        level=patched_level,
        transition_rules=transition_rules_from_payload(schedule_payload, field_name="test.transition_schedule"),
        vfs_variables=level.vfs_variables,
        expression_profiles=(
            () if disable_vfs_profiles else (universe.compiled_vfs_profiles.global_profile, universe.compiled_vfs_profiles.agent_profile)
        ),
    )
    transition_graph_hash = compute_transition_graph_hash(
        transition_schedule.phase_graph,
        transition_schedule.action_write_program,
        affordance_gate_program=transition_schedule.affordance_gate_program,
        interaction_progress_program=transition_schedule.interaction_progress_program,
        terminal_condition_program=transition_schedule.terminal_condition_program,
        threshold_cascade_program=transition_schedule.threshold_cascade_program,
        modulation_program=transition_schedule.modulation_program,
        passive_depletion_program=transition_schedule.passive_depletion_program,
        transition_rule_program=transition_schedule.transition_rule_program,
        bounds_clamp_program=transition_schedule.bounds_clamp_program,
    )
    profiles = None if disable_vfs_profiles else universe.compiled_vfs_profiles
    vfs_hash = compute_vfs_hash(
        level.variable_schema_hash,
        level.observation_schema_hash,
        level.action_schema_hash,
        transition_graph_hash,
        compute_expression_schema_hash(
            global_profile=None if profiles is None else profiles.global_profile,
            agent_profile=None if profiles is None else profiles.agent_profile,
        ),
    )
    patched_level = replace(
        patched_level,
        transition_schedule=transition_schedule,
        transition_graph_hash=transition_graph_hash,
        vfs_hash=vfs_hash,
    )
    all_levels = dict(universe.all_levels)
    all_levels[level_name] = patched_level
    return replace(
        universe,
        all_levels=all_levels,
        compiled_vfs_profiles=None if disable_vfs_profiles else universe.compiled_vfs_profiles,
        vfs_evaluation_marks=None if disable_vfs_profiles else universe.vfs_evaluation_marks,
    )


def _with_runtime_action_write(universe, level_name: str, action_name: str, write: WriteSpec):
    """Return a compiled universe whose named runtime action carries one VFS write."""
    return _with_runtime_action_surface(universe, level_name, action_name, writes=(write,), disable_vfs_profiles=True)


def test_build_bar_index_map():
    """Test bar index map construction from universe metadata."""
    # Create mock metadata with 3 bars
    # MeterInfo.name is the bar ID (lowercase)
    meter_metadata = MeterMetadata(
        meters=(
            MeterInfo(name="energy", index=0, initial_value=1.0, description="energy"),
            MeterInfo(name="health", index=1, initial_value=1.0, description="health"),
            MeterInfo(name="satiation", index=2, initial_value=0.8, description="satiation"),
        )
    )

    bar_map = _build_bar_index_map(meter_metadata)

    assert bar_map == {"energy": 0, "health": 1, "satiation": 2}
    assert len(bar_map) == 3


class TestResolveDeployableAffordances:
    def test_supports_enabled_ids_and_names(self):
        all_names = ["Bed", "Doctor", "FastFood"]
        name_to_id = {"Bed": "0", "Doctor": "5", "FastFood": "4"}
        enabled = ["5", "FastFood"]

        result = _resolve_deployable_affordances(all_names, enabled, name_to_id)

        assert result == ["Doctor", "FastFood"]


# =============================================================================
# PHASE 15A: INITIALIZATION & SETUP
# =============================================================================


class TestVectorizedHamletEnvInitialization:
    """Test VectorizedHamletEnv.__init__ with various configurations."""

    def test_init_requires_stratum_declaration(self, config_pack_factory):
        """A missing pack-scope stratum declaration fails before environment construction."""
        config_pack = config_pack_factory(name="missing_stratum")
        (config_pack / "stratum.yaml").unlink()

        with pytest.raises(CompilationError) as caught:
            UniverseCompiler().compile(config_pack, primary_level="L0_test")
        assert len(caught.value.issues) == 1
        issue = caught.value.issues[0]
        assert issue.code == ErrorCode.DECLARATION_MISSING
        assert issue.location == f"{config_pack}:1"
        assert issue.message == "Missing required stratum declaration"

    def test_init_raises_if_config_pack_not_found(self, compile_universe):
        """Should raise CompilationError if config pack directory doesn't exist."""
        with pytest.raises(CompilationError, match="Config directory does not exist"):
            compile_universe(Path("/nonexistent/path"))

    def test_env_defaults_to_test_config_pack(self, cpu_env_factory, test_config_pack_path: Path):
        """Env factory defaults to configs/test pack (compiled path)."""

        env = cpu_env_factory()
        assert Path(env.config_pack_path).resolve() == test_config_pack_path.resolve()

    def test_init_creates_substrate_from_config(self, cpu_env_factory):
        """Should load substrate.yaml and create substrate via factory."""
        env = cpu_env_factory(num_agents=2)

        # Verify substrate was created
        assert env.substrate is not None
        assert hasattr(env.substrate, "position_dim")

    def test_init_loads_affordances_from_config(self, cpu_env_factory):
        """Should load affordances.yaml and create affordance engine."""
        env = cpu_env_factory()

        # Verify affordance engine was created
        assert env.affordance_engine is not None
        assert hasattr(env.affordance_engine, "affordances")

    def test_init_initializes_state_tensors(self, cpu_env_factory):
        """Should initialize positions, meters, lifetimes, and dones tensors."""
        num_agents = 3
        env = cpu_env_factory(num_agents=num_agents)
        start_manual_episode(env)

        # Verify state tensors exist with correct shapes
        assert env.positions.shape == (num_agents, env.substrate.position_dim)
        assert env.meters.shape == (num_agents, env.meter_count)
        assert env.dones.shape == (num_agents,)

        # Verify tensors are on correct device
        assert env.positions.device == env.device
        assert env.meters.device == env.device

    def test_init_sets_device_correctly(self, env_factory):
        """Should set device to CPU by default or use provided device."""
        env_cpu = env_factory(device_override="cpu")
        assert env_cpu.device == torch.device("cpu")

        env_explicit = env_factory(device_override=torch.device("cpu"))
        assert env_explicit.device == torch.device("cpu")


class TestVectorizedHamletEnvReset:
    """Test VectorizedHamletEnv.reset() method."""

    def test_reset_returns_observations(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=2)
        obs, _ = start_manual_episode(env)
        assert isinstance(obs, torch.Tensor)
        assert obs.shape == (env.num_agents, env.observation_dim)

    def test_reset_initializes_meters_from_config(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=2)
        start_manual_episode(env)
        assert torch.all(env.meters >= 0.0)
        assert torch.all(env.meters <= 1.0)
        assert torch.all(env.meters[0] == env.meters[1])

    def test_reset_clears_dones_flag(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=2)
        env.dones = torch.ones(2, dtype=torch.bool)
        start_manual_episode(env)
        assert torch.all(~env.dones)

    def test_reset_initializes_step_counts(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=2)
        env.step_counts = torch.tensor([10, 20])
        start_manual_episode(env)
        assert torch.all(env.step_counts == 0)

    def test_reset_randomizes_agent_positions(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=5)
        start_manual_episode(env)
        assert torch.all(env.positions >= 0)
        bounds = torch.tensor((env.substrate.width, env.substrate.height), device=env.device)
        assert torch.all(env.positions < bounds)

    def test_reset_temporal_mechanics_initializes_time(self, env_factory, cpu_device):
        env = env_factory(
            config_dir=Path("configs/default_curriculum"),
            level_name="L3_temporal_mechanics",
            num_agents=1,
            device_override=cpu_device,
        )
        start_manual_episode(env)
        assert env.enable_temporal_mechanics is True
        assert env.time_of_day == 0


class TestBuildMovementDeltas:
    """Test VectorizedHamletEnv._build_movement_deltas() method."""

    def test_build_movement_deltas_creates_tensor(self, cpu_env_factory):
        """Should create movement deltas tensor from substrate actions."""

        env = cpu_env_factory()

        deltas = env._build_movement_deltas()

        # Should return tensor with shape [action_dim, position_dim]
        assert isinstance(deltas, torch.Tensor)
        assert deltas.shape[0] == env.action_dim
        assert deltas.shape[1] == env.substrate.position_dim

    def test_build_movement_deltas_correct_values_grid2d(self, cpu_env_factory):
        """Should create correct deltas for Grid2D substrate (UP, DOWN, LEFT, RIGHT)."""

        env = cpu_env_factory()

        deltas = env._build_movement_deltas()

        # For Grid2D, movement actions should have non-zero deltas
        # Non-movement actions (INTERACT, WAIT, REST, MEDITATE) should have zero deltas
        # Check that at least some actions have non-zero deltas
        has_nonzero = torch.any(deltas != 0, dim=1)
        assert torch.any(has_nonzero).item(), "Should have some non-zero movement deltas"


# =============================================================================
# PLACEHOLDER: PHASE 15B, 15C, 15D tests will be added incrementally
# =============================================================================


# =============================================================================
# PHASE 15B: CORE LOOP (step, _execute_actions, _get_observations, get_action_masks)
# =============================================================================


class TestVectorizedHamletEnvStep:
    """Test VectorizedHamletEnv.step() method."""

    def test_step_returns_correct_types(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=2)
        _, step = start_manual_episode(env)

        actions = torch.full((2,), 5, device=env.device, dtype=torch.long)
        result = step(actions)
        obs, rewards, dones, info = result.observations, result.rewards, result.dones, result.info

        assert isinstance(obs, torch.Tensor)
        assert isinstance(rewards, torch.Tensor)
        assert isinstance(dones, torch.Tensor)
        assert isinstance(info, dict)

    def test_step_returns_correct_shapes(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=3)
        _, step = start_manual_episode(env)

        actions = torch.full((3,), 5, device=env.device, dtype=torch.long)
        result = step(actions)
        obs, rewards, dones = result.observations, result.rewards, result.dones

        assert obs.shape == (3, env.observation_dim)
        assert rewards.shape == (3,)
        assert dones.shape == (3,)

    def test_step_increments_step_counts(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=2)
        _, step = start_manual_episode(env)

        initial_counts = env.step_counts.clone()
        actions = torch.full((2,), 5, device=env.device, dtype=torch.long)
        step(actions)

        assert torch.all(env.step_counts == initial_counts + 1)

    def test_step_depletes_meters(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=2)
        _, step = start_manual_episode(env)

        initial_meters = env.meters.clone()
        actions = torch.full((2,), 5, device=env.device, dtype=torch.long)
        step(actions)

        assert not torch.allclose(env.meters, initial_meters)

    def test_step_executes_vtc_action_writes(self, compile_universe, test_config_pack_path, cpu_device, env_factory):
        universe = compile_universe(test_config_pack_path)
        write = WriteSpec(
            variable_id="deficit_energy",
            expression="0.25",
            condition=None,
            composition="additive_delta",
            phase="apply_action_effects",
            priority=0,
            clamp=(0.0, 1.0),
            telemetry_label="wait_deficit_energy",
        )
        universe = _with_runtime_action_write(universe, "L0_test", "WAIT", write)
        env = env_factory(universe=universe, level_name="L0_test", num_agents=2, device_override=cpu_device)
        _, step = start_manual_episode(env)

        before = env.vfs_registry.get("deficit_energy", reader="engine").clone()
        actions = torch.tensor([env.action_ids["WAIT"], env.action_ids["REST"]], device=env.device)
        step(actions)
        after = env.vfs_registry.get("deficit_energy", reader="engine")

        assert torch.allclose(after, torch.tensor([before[0] + 0.25, before[1]], device=env.device))

    def test_vtc_action_effects_apply_all_curriculum_levels(self, compile_universe, cpu_device, env_factory, tmp_path):
        write = WriteSpec(
            variable_id="bar.energy",
            expression="0.13",
            condition=None,
            composition="additive_delta",
            phase="apply_action_effects",
            priority=0,
            clamp=(0.0, 1.0),
            telemetry_label="rest_energy_gain",
        )

        pack = tmp_path / "rest-energy"
        shutil.copytree("configs/default_curriculum", pack, ignore=shutil.ignore_patterns(".compiled"))
        for level_name in DEFAULT_CURRICULUM_LEVELS:
            _set_initial_energy(pack / "levels" / level_name, 0.5)
            universe = compile_universe(pack, primary_level=level_name)
            vtc_universe = _with_runtime_action_surface(
                universe,
                level_name,
                "REST",
                writes=(write,),
            )
            control_env = env_factory(universe=universe, level_name=level_name, num_agents=3, device_override=cpu_device)
            vtc_env = env_factory(universe=vtc_universe, level_name=level_name, num_agents=3, device_override=cpu_device)

            torch.manual_seed(17)
            _, control_step = start_manual_episode(control_env)
            torch.manual_seed(17)
            _, vtc_step = start_manual_episode(vtc_env)
            assert torch.equal(vtc_env.positions, control_env.positions)
            assert torch.equal(vtc_env.meters, control_env.meters)
            assert torch.equal(vtc_env.dones, control_env.dones)
            assert torch.equal(vtc_env.step_counts, control_env.step_counts)
            assert vtc_env.global_tick == control_env.global_tick
            assert vtc_env.time_of_day == control_env.time_of_day
            energy_idx = control_env.meter_name_to_index["energy"]
            assert (control_env.meters[:, energy_idx] == 0.5).all()

            actions = torch.full((control_env.num_agents,), control_env.action_ids["REST"], dtype=torch.long, device=control_env.device)
            assert torch.equal(control_env.get_action_masks(), vtc_env.get_action_masks())

            result = control_step(actions)
            control_rewards, control_dones = result.rewards, result.dones
            result = vtc_step(actions)
            vtc_rewards, vtc_dones = result.rewards, result.dones

            energy_delta = vtc_env.meters[:, energy_idx] - control_env.meters[:, energy_idx]
            assert torch.allclose(energy_delta, torch.full_like(energy_delta, 0.13), atol=1e-6), level_name
            assert torch.all(torch.isfinite(control_rewards)).item(), level_name
            assert torch.all(torch.isfinite(vtc_rewards)).item(), level_name
            assert torch.equal(control_dones, vtc_dones), level_name
            assert torch.equal(control_env.get_action_masks(), vtc_env.get_action_masks()), level_name

    def test_step_increments_time_of_day(self, custom_env_builder):
        # Use temporal-enabled level to ensure mechanics are active
        env = custom_env_builder(
            source_pack=Path("configs/default_curriculum"),
            level_name="L3_temporal_mechanics",
            overrides=None,
        )
        _, step = start_manual_episode(env)

        wait_action_idx = env.action_ids["WAIT"]
        actions = torch.tensor([wait_action_idx], device=env.device)
        step(actions)
        assert env.time_of_day == 1

        # time_of_day is derived from global_tick (token-obs unit 2c) — there is no
        # second counter left to seed independently, so wraparound is driven by
        # stepping global_tick to a full day, not by assigning time_of_day directly.
        for _ in range(23):
            step(actions)
        assert env.global_tick == 24
        assert env.time_of_day == 0

    def test_step_retirement_bonus(self, custom_env_builder):
        env = custom_env_builder(
            overrides={"training_loop": {"max_steps_per_episode": 5}},
        )
        env.agent_lifespan = 5
        _, step = start_manual_episode(env)

        wait_action_idx = env.action_ids["WAIT"]
        actions = torch.tensor([wait_action_idx], device=env.device)
        for _ in range(4):
            dones = step(actions).dones
            assert not dones[0]

        result = step(actions)
        rewards, dones = result.rewards, result.dones
        assert dones[0]
        assert rewards[0].item() >= 1.0

    def test_step_info_contains_metadata(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=2)
        _, step = start_manual_episode(env)

        actions = torch.full((2,), 5, device=env.device, dtype=torch.long)
        info = step(actions).info

        assert set(info.keys()) >= {"step_counts", "positions", "successful_interactions"}
        assert isinstance(info["step_counts"], torch.Tensor)
        assert isinstance(info["positions"], torch.Tensor)
        assert isinstance(info["successful_interactions"], dict)

    def test_step_info_contains_reward_components(self, cpu_env_factory):
        """Test that info dict contains reward_components and intrinsic_weight."""
        env = cpu_env_factory(num_agents=2)
        _, step = start_manual_episode(env)

        actions = torch.full((2,), 5, device=env.device, dtype=torch.long)
        info = step(actions).info

        # Verify reward_components is present and is a dict
        assert "reward_components" in info
        assert isinstance(info["reward_components"], dict)

        # Verify expected component keys
        components = info["reward_components"]
        assert "extrinsic" in components
        assert "intrinsic" in components
        assert "shaping" in components

        # Verify each component is a tensor with correct shape
        assert isinstance(components["extrinsic"], torch.Tensor)
        assert isinstance(components["intrinsic"], torch.Tensor)
        assert isinstance(components["shaping"], torch.Tensor)
        assert components["extrinsic"].shape == (2,)
        assert components["intrinsic"].shape == (2,)
        assert components["shaping"].shape == (2,)

        # Verify intrinsic_weight is present and is a tensor
        assert "intrinsic_weight" in info
        assert isinstance(info["intrinsic_weight"], torch.Tensor)
        assert info["intrinsic_weight"].shape == (2,)


class TestVFSWriteBackLoudness:
    """Unknown-id VFS write-backs raise instead of silently dropping (hamlet-0ddc83e377).

    vtc.py and evaluator.py are already loud; these three sites in vectorized_env.py were
    the last silent-drop paths (global-profile write-back, agent-profile write-back,
    _commit_vtc_transition_state)."""

    def test_commit_vtc_transition_state_raises_on_unknown_id(self, cpu_env_factory):
        env = cpu_env_factory()
        start_manual_episode(env)

        state = VTCTransitionState(
            vfs_state={"__definitely_not_a_registered_variable__": torch.zeros(env.num_agents)},
            attempted_vfs_targets=frozenset({"__definitely_not_a_registered_variable__"}),
            bars_state={},
            dones=None,
        )

        with pytest.raises(KeyError, match=r"__definitely_not_a_registered_variable__"):
            env._commit_vtc_transition_state(state)

    def test_global_profile_write_back_raises_on_unknown_id(self, custom_env_builder, monkeypatch):
        env = custom_env_builder()
        _, step = start_manual_episode(env)

        profile = CompiledGlobalProfile(
            variables=[
                CompiledVariable(
                    readable_by=("engine", "agent"),
                    writable_by=("engine",),
                    name="__unknown_global_expr__",
                    lifetime="persistent",
                    type="bool",
                    exposed_to=("agent",),
                    ast=object(),  # any non-None marks it as an expression var
                )
            ],
            dependencies={"__unknown_global_expr__": tuple()},
        )
        env.universe = replace(
            env.universe,
            compiled_vfs_profiles=CompiledVFSProfiles(
                global_profile=profile,
                item_profiles={},
            ),
        )
        env.vfs_evaluation_marks = {"global": {"__unknown_global_expr__"}}

        assert env.vfs_evaluator is not None
        monkeypatch.setattr(
            env.vfs_evaluator,
            "evaluate_global_profile",
            lambda **kwargs: {"__unknown_global_expr__": torch.tensor(True)},
        )

        with pytest.raises(KeyError, match=r"__unknown_global_expr__.*Write source: global_profile expression evaluation"):
            step(torch.full((env.num_agents,), env.action_ids["WAIT"], dtype=torch.long, device=env.device))

    def test_agent_profile_write_back_raises_on_unknown_id(self, custom_env_builder, monkeypatch):
        env = custom_env_builder()
        _, step = start_manual_episode(env)

        agent_profile = CompiledGlobalProfile(
            variables=[
                CompiledVariable(
                    readable_by=("engine", "agent"),
                    writable_by=("engine",),
                    name="__unknown_agent_expr__",
                    lifetime="episode",
                    type="bool",
                    exposed_to=("agent",),
                    ast=object(),
                )
            ],
            dependencies={"__unknown_agent_expr__": tuple()},
        )
        env.universe = replace(
            env.universe,
            compiled_vfs_profiles=CompiledVFSProfiles(
                agent_profile=agent_profile,
                item_profiles={},
            ),
        )
        env.vfs_evaluation_marks = {"agent": {"__unknown_agent_expr__"}}

        assert env.vfs_evaluator is not None
        monkeypatch.setattr(
            env.vfs_evaluator,
            "evaluate_global_profile",
            lambda **kwargs: {"__unknown_agent_expr__": torch.zeros(env.num_agents, dtype=torch.bool)},
        )

        with pytest.raises(KeyError, match=r"__unknown_agent_expr__.*Write source: agent_profile expression evaluation"):
            step(torch.full((env.num_agents,), env.action_ids["WAIT"], dtype=torch.long, device=env.device))


@pytest.fixture
def reward_parent(tmp_path, test_config_pack_path):
    def build(num_agents: int, energy: float = 1.0):
        pack = tmp_path / f"reward-{num_agents}-{energy}"
        shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
        level = pack / "levels/L0_test"
        training = yaml.safe_load((level / "training.yaml").read_text())
        training["training"]["population"]["size"] = num_agents
        (level / "training.yaml").write_text(yaml.safe_dump(training, sort_keys=False))
        drive = yaml.safe_load((level / "drive.yaml").read_text())
        drive["drive"]["intrinsic"] = {"strategy": "none", "base_weight": 0.0, "apply_modifiers": []}
        (level / "drive.yaml").write_text(yaml.safe_dump(drive, sort_keys=False))
        _set_initial_energy(level, energy)
        worlds = tuple(f"reward-world-{index}" for index in range(num_agents))
        parent = build_authored_parent(pack, worlds, level_name="L0_test")
        parent.enter()
        return parent

    return build


def _set_initial_energy(level: Path, energy: float) -> None:
    path = level / "bars.yaml"
    bars = yaml.safe_load(path.read_text())
    next(meter for meter in bars["bars"]["meters"] if meter["name"] == "energy")["initial"] = energy
    path.write_text(yaml.safe_dump(bars, sort_keys=False))


def _step_wait(parent):
    schedule = [("WAIT",) * parent.env.num_agents]
    with controlled_action_schedule(parent.runtime, parent.env, schedule):
        return parent.population.step_population(parent.env)


class TestVectorizedHamletEnvGoldenTick:
    """Golden tick test: pin env.step's delegation contract (hamlet-278239308d).

    The architecture report named VectorizedHamletEnv.step as the canonical
    tick choreography. These tests assert that one step actually flows
    through the named runtime components — action executor, VTC schedule
    runner, reward calculator, and (via get_action_masks) the action mask
    builder — and produces well-shaped obs/reward/done outputs. If a future
    change inlines any of those phases back into the env without going
    through its component, these tests fail.
    """

    def test_env_owns_extracted_runtime_components(self, cpu_env_factory):
        """The env must hold every component the task scope names."""
        from townlet.environment.action_mask_builder import ActionMaskBuilder

        env = cpu_env_factory(num_agents=2)
        assert isinstance(env.action_mask_builder, ActionMaskBuilder)
        # Components already extracted before this milestone; the contract
        # below pins that nothing accidentally moves back into env body.
        assert env._action_executor is not None
        assert env._observation_encoder is not None
        assert env._reward_calculator is not None
        assert env.vtc_transition_runner is not None

    def test_golden_tick_delegates_through_components(self, reward_parent, monkeypatch):
        """A single env.step invokes the named delegation chain in order."""
        parent = reward_parent(2)
        env = parent.env

        invocation_log: list[str] = []

        real_execute = env._action_executor._execute_actions

        def spy_execute(actions):
            invocation_log.append("action_executor._execute_actions")
            return real_execute(actions)

        monkeypatch.setattr(env._action_executor, "_execute_actions", spy_execute)

        real_run_phases = env._run_vtc_transition_phases

        def spy_phases(*args, **kwargs):
            invocation_log.append("vtc_transition_runner.phases")
            return real_run_phases(*args, **kwargs)

        monkeypatch.setattr(env, "_run_vtc_transition_phases", spy_phases)

        real_rewards = env._reward_calculator._calculate_shaped_rewards

        def spy_rewards(**kwargs):
            invocation_log.append("reward_calculator._calculate_shaped_rewards")
            return real_rewards(**kwargs)

        monkeypatch.setattr(env._reward_calculator, "_calculate_shaped_rewards", spy_rewards)

        result = _step_wait(parent)
        obs, rewards, dones, info = result.observations, result.rewards, result.dones, result.info

        # Delegation contract: action executor runs first, then at least one
        # VTC phase batch, then reward calculation. Order matters for the
        # tick semantics.
        assert "action_executor._execute_actions" in invocation_log
        assert "vtc_transition_runner.phases" in invocation_log
        assert "reward_calculator._calculate_shaped_rewards" in invocation_log
        executor_idx = invocation_log.index("action_executor._execute_actions")
        rewards_idx = invocation_log.index("reward_calculator._calculate_shaped_rewards")
        assert executor_idx < rewards_idx, "action_executor must run before reward_calculator within a tick"

        # Output contract: shapes and types are stable.
        assert obs.shape == (2, env.observation_dim)
        assert rewards.shape == (2,)
        assert dones.shape == (2,)
        assert dones.dtype == torch.bool
        assert isinstance(info, dict)

    def test_get_action_masks_flows_through_builder(self, cpu_env_factory, monkeypatch):
        """env.get_action_masks must reach the extracted ActionMaskBuilder."""
        env = cpu_env_factory(num_agents=2)
        start_manual_episode(env)

        invoked = {"flag": False}
        real_build = env.action_mask_builder.build

        def spy_build(**kwargs):
            invoked["flag"] = True
            return real_build(**kwargs)

        monkeypatch.setattr(env.action_mask_builder, "build", spy_build)

        masks = env.get_action_masks()
        assert invoked["flag"], "env.get_action_masks must delegate to ActionMaskBuilder.build"
        assert masks.shape == (2, env.action_dim)
        assert masks.dtype == torch.bool


class TestExecuteActions:
    """Test VectorizedHamletEnv._execute_actions() method."""

    def test_execute_actions_movement(self, cpu_env_factory):
        """Should update agent positions for movement actions."""

        env = cpu_env_factory()
        start_manual_episode(env)

        # Place agent away from borders so the UP action can't clamp back into the
        # same cell, which previously made this test randomly fail when the
        # sampled spawn started on y=0.
        env.positions[0] = torch.tensor([3, 3], device=env.device, dtype=env.positions.dtype)

        initial_position = env.positions[0].clone()

        # Execute UP action (action 0 for Grid2D)
        up_idx = env.action_ids["UP"]
        actions = torch.tensor([up_idx], device=env.device)
        env._execute_actions(actions)

        # Position should change
        assert not torch.all(env.positions[0] == initial_position).item()

    def test_execute_actions_wait_preserves_position(self, cpu_env_factory):
        """Should not change position for WAIT action."""
        env = cpu_env_factory()
        start_manual_episode(env)

        initial_position = env.positions[0].clone()

        # Execute WAIT action using runtime index
        wait_action_idx = env.action_ids["WAIT"]
        actions = torch.tensor([wait_action_idx], device=env.device)
        env._execute_actions(actions)

        # Position should not change
        assert torch.all(env.positions[0] == initial_position).item()

    def test_execute_actions_interact_preserves_position(self, cpu_env_factory):
        """Should not change position for INTERACT action."""
        env = cpu_env_factory()
        start_manual_episode(env)

        initial_position = env.positions[0].clone()

        # Execute INTERACT action using runtime index
        interact_idx = env.action_ids.get("INTERACT")
        if interact_idx is not None:
            actions = torch.tensor([interact_idx], device=env.device)
            env._execute_actions(actions)

        # Position should not change
        assert torch.all(env.positions[0] == initial_position).item()

    def test_execute_actions_returns_interaction_dict(self, cpu_env_factory):
        """Should return dict mapping agent indices to affordance names for successful interactions."""
        env = cpu_env_factory(num_agents=2)
        start_manual_episode(env)

        actions = torch.tensor([4, 5], device=env.device)  # INTERACT, WAIT
        result = env._execute_actions(actions)

        assert isinstance(result, dict)


class TestGetActionMasks:
    """Test VectorizedHamletEnv.get_action_masks() method."""

    def test_get_action_masks_returns_tensor(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=2)
        start_manual_episode(env)
        masks = env.get_action_masks()
        assert masks.dtype == torch.bool

    def test_get_action_masks_correct_shape(self, cpu_env_factory):
        env = cpu_env_factory(num_agents=3)
        start_manual_episode(env)
        masks = env.get_action_masks()
        assert masks.shape == (3, env.action_dim)

    def test_get_action_masks_some_actions_available(self, cpu_env_factory):
        env = cpu_env_factory()
        start_manual_episode(env)
        masks = env.get_action_masks()
        assert torch.any(masks)
        assert masks.shape == (1, env.action_dim)

    def test_get_action_masks_temporal_mechanics_masks_closed_affordances(self, custom_env_builder):
        env = custom_env_builder(
            overrides={"environment": {"enable_temporal_mechanics": True}},
        )
        start_manual_episode(env)

        bar_pos = env.affordances.get("Bar")
        if bar_pos is None:
            pytest.skip("Test config missing 'Bar' affordance")

        env.positions[0] = bar_pos.clone()

        env.time_of_day = 10  # Bar closed mid-morning
        closed_masks = env.get_action_masks()
        interact_idx = env.action_ids["INTERACT"]
        assert not closed_masks[0, interact_idx]

        env.time_of_day = 20  # Bar open in evening
        open_masks = env.get_action_masks()
        assert open_masks[0, interact_idx]

    def test_get_action_masks_respect_training_enabled_actions(self, custom_env_builder):
        env = custom_env_builder(
            overrides={"enabled_actions": {"custom": ["INTERACT", "WAIT"]}},
            num_agents=2,
        )
        start_manual_episode(env)

        masks = env.get_action_masks()
        disabled_ids = [action.id for action in env.action_space.get_disabled_actions()]
        assert disabled_ids, "Expected at least one disabled action from enabled_actions override"

        for disabled_id in disabled_ids:
            assert torch.all(~masks[:, disabled_id]), f"Action {disabled_id} should be masked for all agents"


# =============================================================================
# PLACEHOLDER: PHASE 15C, 15D tests will be added incrementally
# =============================================================================


# =============================================================================
# PHASE 15C: INTERACTIONS & REWARDS
# =============================================================================


class TestHandleInteractions:
    """Test VectorizedHamletEnv._handle_interactions() and _handle_interactions_legacy()."""

    def test_handle_interactions_legacy_when_temporal_disabled(self, cpu_env_factory):
        """Should use legacy instant interactions when temporal mechanics disabled."""
        env = cpu_env_factory()
        start_manual_episode(env)

        # Create interact mask
        interact_mask = torch.tensor([True])

        # Should return dict (may be empty if no affordance at position)
        result = env._handle_interactions(interact_mask)
        assert isinstance(result, dict)

    def test_handle_interactions_multi_tick_when_temporal_enabled(self, custom_env_builder):
        """Should use multi-tick interactions when temporal mechanics enabled."""
        env = custom_env_builder(overrides={"environment": {"enable_temporal_mechanics": True}})
        start_manual_episode(env)

        # Multi-tick mode should initialize progress tracking
        assert hasattr(env, "interaction_progress")
        assert hasattr(env, "last_interaction_affordance")
        assert hasattr(env, "last_interaction_position")

    def test_handle_interactions_advances_multi_tick_progress_via_vtc(self):
        """Multi-tick progress should be advanced by the compiled VTC program."""
        from townlet.environment.action_executor import ActionExecutor
        from townlet.vfs import vtc

        calls = []

        class Substrate:
            @staticmethod
            def is_on_position(positions, affordance_pos):
                return torch.eq(positions, affordance_pos).all(dim=1)

        class AffordanceEngineStub:
            affordances = ()

            @staticmethod
            def can_afford(_affordance_name, meters, *, cost_mode):
                assert cost_mode == "per_tick"
                return torch.ones(meters.shape[0], dtype=torch.bool, device=meters.device)

            @staticmethod
            def apply_vtc_multi_tick_effects(
                *,
                meters,
                affordance_name,
                current_tick,
                agent_mask,
                completion_mask,
            ):
                assert affordance_name == "REST"
                calls.append((current_tick, agent_mask.clone(), completion_mask.clone()))
                updated = meters.clone()
                updated[agent_mask, 0] += 0.1
                updated[completion_mask, 1] += 0.2
                return updated

        class EnvStub:
            enable_temporal_mechanics = True
            num_agents = 1
            device = torch.device("cpu")
            affordance_engine = AffordanceEngineStub()
            affordances = {"REST": torch.tensor([1, 1])}
            substrate = Substrate()
            money_idx = None
            global_tick = 0
            dones = torch.tensor([False])

            def __init__(self):
                self.positions = torch.tensor([[1, 1]])
                self.meters = torch.tensor([[0.0, 0.0]])
                self.interaction_progress = torch.tensor([0])
                self.last_interaction_affordance = [None]
                self.last_interaction_position = torch.zeros((1, 2), dtype=torch.long)
                self.tracked_interactions = {}
                self.vtc_interaction_progress_program = vtc.compile_vtc_interaction_progress(
                    [{"name": "REST", "interaction_type": "multi_tick", "duration_ticks": 2}]
                )

            @staticmethod
            def _affordance_open_mask(_affordance_name):
                return torch.tensor([True])

            def _update_affordance_tracking(self, successful_interactions):
                self.tracked_interactions = dict(successful_interactions)

        env = EnvStub()
        executor = ActionExecutor(env)

        assert executor._handle_interactions(torch.tensor([True])) == {0: "REST"}
        assert torch.equal(env.interaction_progress, torch.tensor([1]))
        assert env.last_interaction_affordance == ["REST"]

        assert executor._handle_interactions(torch.tensor([True])) == {0: "REST"}
        assert env.interaction_progress[0] == 0
        assert env.last_interaction_affordance[0] is None
        assert torch.allclose(env.meters, torch.tensor([[0.2, 0.2]]))
        assert calls[0][0] == 0
        assert calls[0][2].item() is False
        assert calls[1][0] == 1
        assert calls[1][2].item() is True

    def test_handle_interactions_returns_empty_when_no_interact(self, cpu_env_factory):
        """Should return empty dict when no agents interact."""
        env = cpu_env_factory(num_agents=2)
        start_manual_episode(env)

        # No agents interacting
        interact_mask = torch.tensor([False, False])

        result = env._handle_interactions(interact_mask)
        assert result == {}


class TestCalculateShapedRewards:
    """Test VectorizedHamletEnv._calculate_shaped_rewards()."""

    def test_calculate_shaped_rewards_returns_tensor(self, reward_parent):
        rewards = _step_wait(reward_parent(2)).rewards
        assert isinstance(rewards, torch.Tensor)
        assert rewards.shape == (2,)

    def test_calculate_shaped_rewards_uses_meter_values(self, reward_parent):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            high = _step_wait(reward_parent(1, energy=1.0))
            torch.manual_seed(17)
            low = _step_wait(reward_parent(1, energy=0.1))
        assert high.rewards.item() > low.rewards.item()

    def test_calculate_shaped_rewards_returns_finite_values(self, reward_parent):
        assert torch.isfinite(_step_wait(reward_parent(3)).rewards).all()


class TestCustomActionExecution:
    """Test custom actions after VTC owns action meter effects."""

    def test_execute_actions_does_not_apply_legacy_runtime_costs_or_effects(self, compile_universe, cpu_device, env_factory):
        universe = compile_universe(Path("configs/default_curriculum"), primary_level="L0_0_minimal")
        universe = _with_runtime_action_surface(
            universe,
            "L0_0_minimal",
            "REST",
            costs={"mood": 0.1},
            effects={"energy": 0.2},
            writes=(),
        )
        env = env_factory(universe=universe, level_name="L0_0_minimal", num_agents=2, device_override=cpu_device)
        start_manual_episode(env)
        env.meters.fill_(0.5)

        before = env.meters.clone()
        actions = torch.full((env.num_agents,), env.action_ids["REST"], dtype=torch.long, device=env.device)
        env._execute_actions(actions)

        assert torch.allclose(env.meters, before)

    def test_action_id_lookup_returns_int_or_none(self, cpu_env_factory):
        """action_ids lookup returns int for valid actions, None otherwise."""
        env = cpu_env_factory()
        start_manual_episode(env)

        rest_idx = env.action_ids.get("REST")
        assert rest_idx is None or isinstance(rest_idx, int)

        invalid_idx = env.action_ids.get("NONEXISTENT_ACTION")
        assert invalid_idx is None


# =============================================================================
# PHASE 15D: CHECKPOINTING
# =============================================================================


class TestGetAffordancePositions:
    """Test VectorizedHamletEnv.get_affordance_positions()."""

    def test_get_affordance_positions_returns_dict(self, cpu_env_factory):
        """Should return dict with positions, ordering, and position_dim."""
        env = cpu_env_factory()
        start_manual_episode(env)

        positions = env.get_affordance_positions()

        assert isinstance(positions, dict)
        assert "positions" in positions
        assert "ordering" in positions
        assert "position_dim" in positions

    def test_get_affordance_positions_has_correct_position_dim(self, cpu_env_factory):
        """Should include position_dim matching substrate."""
        env = cpu_env_factory()
        start_manual_episode(env)

        checkpoint_data = env.get_affordance_positions()

        # Grid2D should have position_dim = 2
        assert checkpoint_data["position_dim"] == 2

    def test_get_affordance_positions_includes_all_affordances(self, cpu_env_factory):
        """Should include all affordances in positions dict."""
        env = cpu_env_factory()
        start_manual_episode(env)

        checkpoint_data = env.get_affordance_positions()

        # Should have same affordances
        assert set(checkpoint_data["positions"].keys()) == set(env.affordances.keys())

    def test_get_affordance_positions_converts_to_lists(self, cpu_env_factory):
        """Should convert tensor positions to lists."""
        env = cpu_env_factory()
        start_manual_episode(env)

        checkpoint_data = env.get_affordance_positions()

        # All positions should be lists
        for name, pos in checkpoint_data["positions"].items():
            assert isinstance(pos, list)

    def test_get_affordance_positions_uses_exact_deployed_subset(self, cpu_env_factory):
        env = cpu_env_factory()
        start_manual_episode(env)
        deployed_name = next(iter(env.affordances))
        env.affordances = {deployed_name: env.affordances[deployed_name]}

        checkpoint_data = env.get_affordance_positions()

        assert checkpoint_data["ordering"] == [deployed_name]
        assert set(checkpoint_data["positions"]) == {deployed_name}
        env.validate_affordance_positions(checkpoint_data)

    def test_get_affordance_positions_preserves_continuous_coordinates(self, continuous1d_env):
        start_manual_episode(continuous1d_env)
        deployed_name = next(iter(continuous1d_env.affordances))
        continuous1d_env.affordances[deployed_name] = torch.tensor([3.25], device=continuous1d_env.device)

        checkpoint_data = continuous1d_env.get_affordance_positions()

        assert checkpoint_data["positions"][deployed_name] == [3.25]
        continuous1d_env.validate_affordance_positions(checkpoint_data)


class TestSetAffordancePositions:
    """Test VectorizedHamletEnv.set_affordance_positions()."""

    def test_set_affordance_positions_updates_affordances(self, cpu_env_factory):
        """Should update affordance positions from checkpoint data."""
        env = cpu_env_factory()
        start_manual_episode(env)

        # Get current positions
        original_checkpoint = env.get_affordance_positions()

        # Randomize positions
        env.randomize_affordance_positions()

        # Restore from checkpoint
        env.set_affordance_positions(original_checkpoint)

        # Positions should match original
        restored_checkpoint = env.get_affordance_positions()
        assert restored_checkpoint["positions"] == original_checkpoint["positions"]

    def test_set_affordance_positions_validates_position_dim(self, cpu_env_factory):
        """Should validate position_dim matches substrate."""
        env = cpu_env_factory()
        start_manual_episode(env)

        # Create invalid checkpoint with wrong position_dim
        invalid_checkpoint = {
            "positions": {},
            "ordering": [],
            "position_dim": 3,  # Wrong! Should be 2 for Grid2D
        }

        with pytest.raises(ValueError, match="position_dim mismatch"):
            env.set_affordance_positions(invalid_checkpoint)

    def test_validate_affordance_positions_requires_exact_layout_keys(self, cpu_env_factory):
        env = cpu_env_factory()
        start_manual_episode(env)
        checkpoint = env.get_affordance_positions()

        missing = deepcopy(checkpoint)
        missing.pop("ordering")
        with pytest.raises(ValueError, match="exactly"):
            env.validate_affordance_positions(missing)

        unknown = deepcopy(checkpoint)
        unknown["extra"] = None
        with pytest.raises(ValueError, match="exactly"):
            env.validate_affordance_positions(unknown)

    def test_validate_affordance_positions_requires_exact_affordance_identity(self, cpu_env_factory):
        env = cpu_env_factory()
        start_manual_episode(env)
        checkpoint = env.get_affordance_positions()
        assert len(checkpoint["ordering"]) >= 2

        duplicate_ordering = deepcopy(checkpoint)
        duplicate_ordering["ordering"][-1] = duplicate_ordering["ordering"][0]
        with pytest.raises(ValueError, match="duplicates"):
            env.validate_affordance_positions(duplicate_ordering)

        reordered = deepcopy(checkpoint)
        reordered["ordering"] = list(reversed(reordered["ordering"]))
        with pytest.raises(ValueError, match="ordering"):
            env.validate_affordance_positions(reordered)

        missing_position = deepcopy(checkpoint)
        missing_position["positions"].pop(missing_position["ordering"][-1])
        with pytest.raises(ValueError, match="position names"):
            env.validate_affordance_positions(missing_position)

        unknown_position = deepcopy(checkpoint)
        unknown_position["positions"]["unknown"] = [0] * env.substrate.position_dim
        with pytest.raises(ValueError, match="position names"):
            env.validate_affordance_positions(unknown_position)

    @pytest.mark.parametrize(
        ("position", "error_match"),
        [
            ([0], "coordinate sequence"),
            (["bad", 0], "numeric"),
            ([True, 0], "numeric"),
            ([0.5, 0], "integer-compatible"),
            ([-1, 0], "bounds"),
            ([10_000, 0], "bounds"),
        ],
    )
    def test_validate_affordance_positions_rejects_malformed_coordinates(self, cpu_env_factory, position, error_match):
        env = cpu_env_factory()
        start_manual_episode(env)
        checkpoint = env.get_affordance_positions()
        checkpoint["positions"][checkpoint["ordering"][0]] = position

        with pytest.raises(ValueError, match=error_match):
            env.validate_affordance_positions(checkpoint)

    def test_bad_late_position_causes_zero_state_mutation(self, cpu_env_factory):
        env = cpu_env_factory()
        start_manual_episode(env)
        checkpoint = env.get_affordance_positions()
        ordering = checkpoint["ordering"]
        assert len(ordering) >= 2

        valid_positions = env.substrate.get_all_positions()
        first_name = ordering[0]
        last_name = ordering[-1]
        replacement = next(position for position in valid_positions if position != checkpoint["positions"][first_name])
        checkpoint["positions"][first_name] = replacement
        checkpoint["positions"][last_name] = [max(position[0] for position in valid_positions) + 1, 0]

        before_positions = {name: position.clone() for name, position in env.affordances.items()}
        before_ordering = list(env.affordance_names)
        before_count = env.num_affordance_types

        with pytest.raises(ValueError, match="bounds"):
            env.set_affordance_positions(checkpoint)

        assert env.affordance_names == before_ordering
        assert env.num_affordance_types == before_count
        assert all(torch.equal(env.affordances[name], before_positions[name]) for name in before_positions)


class TestRandomizeAffordancePositions:
    """Test VectorizedHamletEnv.randomize_affordance_positions()."""

    def test_randomize_affordance_positions_changes_positions(self, cpu_env_factory):
        """Should change affordance positions."""
        env = cpu_env_factory()
        start_manual_episode(env)

        # Get current positions
        original_positions = env.get_affordance_positions()

        # Randomize
        env.randomize_affordance_positions()

        # Get new positions
        new_positions = env.get_affordance_positions()

        # At least some positions should change
        # (with 8x8 grid, very unlikely all stay the same)
        assert original_positions["positions"] != new_positions["positions"]

    def test_randomize_affordance_positions_maintains_affordance_count(self, cpu_env_factory):
        """Should keep same number of affordances."""
        env = cpu_env_factory()
        start_manual_episode(env)

        original_count = len(env.affordances)

        env.randomize_affordance_positions()

        assert len(env.affordances) == original_count

    def test_randomize_affordance_positions_stays_in_bounds(self, cpu_env_factory):
        """Should keep all positions within grid bounds."""
        env = cpu_env_factory()
        bounds = torch.tensor((env.substrate.width, env.substrate.height), device=env.device)
        start_manual_episode(env)

        env.randomize_affordance_positions()

        # All positions should be within the substrate's per-axis bounds.
        for affordance_pos in env.affordances.values():
            assert torch.all(affordance_pos >= 0).item()
            assert torch.all(affordance_pos < bounds).item()

    def test_static_affordance_positions_respected_when_randomization_disabled(
        self,
        tmp_path,
        test_config_pack_path: Path,
        env_factory,
        cpu_device,
    ):
        target = tmp_path / "static_positions_pack"
        shutil.copytree(test_config_pack_path, target)

        level_dir = target / "levels" / "L0_test"
        training_path = level_dir / "training.yaml"
        training_data = yaml.safe_load(training_path.read_text())
        training_block = training_data.setdefault("training", {})
        training_block["randomize_affordances"] = False
        training_block["enabled_affordances"] = ["EAT", "SLEEP"]
        training_path.write_text(yaml.safe_dump(training_data, sort_keys=False))

        env = env_factory(config_dir=target, num_agents=1, device_override=cpu_device)
        start_manual_episode(env)

        assert env.randomize_affordances is False
        initial_positions = {name: pos.clone() for name, pos in env.affordances.items()}

        # Subsequent calls to randomize should no-op when disabled
        env.randomize_affordance_positions()
        for name, pos in initial_positions.items():
            assert torch.allclose(pos, env.affordances.get(name))


# =============================================================================
# END OF SPRINT 15 TESTS
# =============================================================================
