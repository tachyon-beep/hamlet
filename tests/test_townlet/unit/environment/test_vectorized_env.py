"""Unit tests for VectorizedHamletEnv (environment/vectorized_env.py).

This test suite focuses on testing individual methods of VectorizedHamletEnv
with mocked dependencies to achieve 70%+ coverage.

Test Coverage Plan (Sprint 15):
- Phase 15A: Initialization & Setup (__init__, reset, _build_movement_deltas)
- Phase 15B: Core Loop (step, _execute_actions, _get_observations, get_action_masks)
- Phase 15C: Interactions & Rewards (_handle_interactions, _calculate_shaped_rewards)
- Phase 15D: Affordance placement

Testing Strategy:
- Mock heavy dependencies (SubstrateFactory, AffordanceEngine, etc.)
- Use real tensors for state (positions, meters)
- Focus on logic paths, not tensor operations
- Use builders.py for test data construction
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_manual_episode, walk_to_positions
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule
from townlet.environment.env_factory import (
    _resolve_deployable_affordances,
)
from townlet.identity import identity
from townlet.universe.compiled import CompiledVFSProfiles
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.vfs.profiles import CompiledGlobalProfile, CompiledVariable
from townlet.vfs.schema import WriteSpec
from townlet.vfs.schema_hashes import compute_expression_schema_hash, compute_vfs_hash
from townlet.vfs.transition_schedule import (
    VTCTransitionState,
    lower_transition_schedule,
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
    writes: tuple[WriteSpec, ...] = (),
    disable_vfs_profiles: bool = False,
):
    """Return a compiled universe with patched runtime action writes for equivalence tests."""
    level = universe.get_level(level_name)
    patched_actions = []
    found = False
    for action in level.runtime_action_space.actions:
        if action.name == action_name:
            patched_actions.append(
                replace(
                    action,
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
    transition_schedule = lower_transition_schedule(
        runtime_action_space=runtime_action_space,
        level=patched_level,
        level_name=level_name,
        checked=None,
        vfs_variables=level.vfs_variables,
        expression_profiles=(
            () if disable_vfs_profiles else (universe.compiled_vfs_profiles.global_profile, universe.compiled_vfs_profiles.agent_profile)
        ),
    )
    transition_graph_hash = identity(transition_schedule)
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
            UniverseCompiler().compile(config_pack)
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
        assert env.vfs_registry.agent_state().shape == (num_agents, len(env.vfs_registry.agent_state_names))
        assert env.dones.shape == (num_agents,)

        # Verify tensors are on correct device
        assert env.positions.device == env.device
        assert env.vfs_registry.agent_state().device == env.device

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
        assert torch.all(env.vfs_registry.agent_state() >= 0.0)
        assert torch.all(env.vfs_registry.agent_state() <= 1.0)
        assert torch.all(env.vfs_registry.agent_state()[0] == env.vfs_registry.agent_state()[1])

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

        initial_meters = env.vfs_registry.agent_state().clone()
        actions = torch.full((2,), 5, device=env.device, dtype=torch.long)
        step(actions)

        assert not torch.allclose(env.vfs_registry.agent_state(), initial_meters)

    def test_step_executes_vtc_action_writes(self, compile_universe, test_config_pack_path, cpu_device, env_factory):
        universe = compile_universe(test_config_pack_path)
        write = WriteSpec(
            variable_id="deficit_energy",
            expression="0.25",
            condition=None,
            composition="additive_delta",
            phase="after_interactions",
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
        action_name = "TEST_ENERGY_GAIN"
        write = WriteSpec(
            variable_id="energy",
            expression="0.13",
            condition=None,
            composition="additive_delta",
            phase="after_interactions",
            priority=0,
            clamp=(0.0, 1.0),
            telemetry_label="test_energy_gain",
        )

        pack = tmp_path / "control"
        shutil.copytree("configs/default_curriculum", pack, ignore=shutil.ignore_patterns(".compiled"))
        for level_name in DEFAULT_CURRICULUM_LEVELS:
            level = pack / "levels" / level_name
            _set_initial_energy(level, 0.5)
            level_path = level / "level.yaml"
            level_doc = yaml.safe_load(level_path.read_text())
            level_doc["level"]["enabled_actions"]["custom"].append(action_name)
            level_path.write_text(yaml.safe_dump(level_doc, sort_keys=False))

        actions_doc = yaml.safe_load((pack / "actions.yaml").read_text())
        fixture_action = {
            "name": action_name,
            "description": "Test energy write",
            "when": "true",
            "writes": [],
            "source_affordance": None,
            "commands": [],
        }
        actions_doc["actions"]["custom_actions"].append(fixture_action)
        (pack / "actions.yaml").write_text(yaml.safe_dump(actions_doc, sort_keys=False))

        vtc_pack = tmp_path / "with-action-write"
        shutil.copytree(pack, vtc_pack)
        fixture_action["writes"] = [write.model_dump(mode="json")]
        (vtc_pack / "actions.yaml").write_text(yaml.safe_dump(actions_doc, sort_keys=False))

        for level_name in DEFAULT_CURRICULUM_LEVELS:
            universe = compile_universe(pack)
            vtc_universe = compile_universe(vtc_pack)
            control_env = env_factory(universe=universe, level_name=level_name, num_agents=3, device_override=cpu_device)
            vtc_env = env_factory(universe=vtc_universe, level_name=level_name, num_agents=3, device_override=cpu_device)

            torch.manual_seed(17)
            _, control_step = start_manual_episode(control_env)
            torch.manual_seed(17)
            _, vtc_step = start_manual_episode(vtc_env)
            assert torch.equal(vtc_env.positions, control_env.positions)
            assert torch.equal(vtc_env.vfs_registry.agent_state(), control_env.vfs_registry.agent_state())
            assert torch.equal(vtc_env.dones, control_env.dones)
            assert torch.equal(vtc_env.step_counts, control_env.step_counts)
            assert vtc_env.global_tick == control_env.global_tick
            assert vtc_env.time_of_day == control_env.time_of_day
            energy_idx = control_env.vfs_registry.agent_state_columns["energy"]
            assert (control_env.vfs_registry.agent_state()[:, energy_idx] == 0.5).all()

            action_id = control_env.action_ids[action_name]
            assert vtc_env.action_ids[action_name] == action_id
            actions = torch.full((control_env.num_agents,), action_id, dtype=torch.long, device=control_env.device)
            assert torch.equal(control_env.get_action_masks(), vtc_env.get_action_masks())

            result = control_step(actions)
            control_rewards, control_dones = result.rewards, result.dones
            result = vtc_step(actions)
            vtc_rewards, vtc_dones = result.rewards, result.dones

            energy_delta = vtc_env.vfs_registry.agent_state()[:, energy_idx] - control_env.vfs_registry.agent_state()[:, energy_idx]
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

        # time_of_day is derived from global_tick — there is no
        # second counter left to seed independently, so wraparound is driven by
        # stepping global_tick to a full day, not by assigning time_of_day directly.
        for _ in range(23):
            step(actions)
        assert env.global_tick == 24
        assert env.time_of_day == 0

    def test_step_cap_neither_ends_the_world_nor_pays(self, custom_env_builder):
        env = custom_env_builder(
            overrides={"level": {"episode": {"time_limit": 5}}},
        )
        _, step = start_manual_episode(env)

        wait_action_idx = env.action_ids["WAIT"]
        actions = torch.tensor([wait_action_idx], device=env.device)
        results = [step(actions) for _ in range(6)]
        assert not any(bool(result.dones[0]) for result in results)
        components = results[4].info["reward_components"]
        declared = sum(components[name] for name in ("extrinsic", "intrinsic", "shaping", "composition"))
        torch.testing.assert_close(results[4].rewards.double(), declared)
        # The cap tick is an ordinary tick: its reward sits between its neighbours'.
        assert abs(results[4].rewards[0].item() - results[3].rewards[0].item()) < 0.5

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
    """Unknown-id VFS write-backs raise instead of silently dropping.

    vtc.py and evaluator.py are already loud; these three sites in vectorized_env.py were
    the last silent-drop paths (global-profile write-back, agent-profile write-back,
    _commit_vtc_transition_state)."""

    def test_commit_vtc_transition_state_raises_on_unknown_id(self, cpu_env_factory):
        env = cpu_env_factory()
        start_manual_episode(env)

        state = VTCTransitionState(
            vfs_state={"__definitely_not_a_registered_variable__": torch.zeros(env.num_agents)},
            written_targets=frozenset({"__definitely_not_a_registered_variable__"}),
        )

        with pytest.raises(KeyError, match=r"__definitely_not_a_registered_variable__"):
            env._commit_vtc_transition_state(state)

    def test_global_profile_write_back_raises_on_unknown_id(self, custom_env_builder, monkeypatch):
        env = custom_env_builder()
        _, step = start_manual_episode(env)

        profile = CompiledGlobalProfile(
            variables=[
                CompiledVariable(
                    bounds=None,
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
                    bounds=None,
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
        training = yaml.safe_load((level / "run.yaml").read_text())
        training["run"]["identity"]["worlds"] = num_agents
        (level / "run.yaml").write_text(yaml.safe_dump(training, sort_keys=False))
        learner = yaml.safe_load((level / "learner.yaml").read_text())
        learner["learner"]["intrinsic"] = {"strategy": "none"}
        (level / "learner.yaml").write_text(yaml.safe_dump(learner, sort_keys=False))
        _set_initial_energy(level, energy)
        worlds = tuple(f"reward-world-{index}" for index in range(num_agents))
        parent = build_authored_parent(pack, worlds, level_name="L0_test")
        parent.enter()
        return parent

    return build


def _set_initial_energy(level: Path, energy: float) -> None:
    """Set the energy meter's initial value: its declaration, in the pack holding ``level``."""
    edit_meter_variable(level.parent.parent, "energy", initial_value=energy)


def _step_wait(parent):
    schedule = [("WAIT",) * parent.env.num_agents]
    with controlled_action_schedule(parent.runtime, parent.env, schedule):
        return parent.population.step_population(parent.env)


class TestVectorizedHamletEnvGoldenTick:
    """Golden tick test: pin env.step's delegation contract.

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

        real_move = env._action_executor.move
        real_interact = env._action_executor.interact

        def spy_move(actions, selections):
            invocation_log.append("action_executor.move")
            return real_move(actions, selections)

        def spy_interact(actions, **kwargs):
            invocation_log.append("action_executor.interact")
            return real_interact(actions, **kwargs)

        monkeypatch.setattr(env._action_executor, "move", spy_move)
        monkeypatch.setattr(env._action_executor, "interact", spy_interact)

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

        # Delegation contract: the engine steps run inside the phase schedule (the phases
        # before movement, movement, the movement phase, interactions, the interaction
        # phases), then the later phase batches, then reward calculation. Order matters
        # for the tick semantics.
        assert "reward_calculator._calculate_shaped_rewards" in invocation_log
        rewards_idx = invocation_log.index("reward_calculator._calculate_shaped_rewards")
        assert invocation_log[:5] == [
            "vtc_transition_runner.phases",
            "action_executor.move",
            "vtc_transition_runner.phases",
            "action_executor.interact",
            "vtc_transition_runner.phases",
        ]
        assert invocation_log.count("action_executor.move") == invocation_log.count("action_executor.interact") == 1
        assert "vtc_transition_runner.phases" in invocation_log[5:rewards_idx]
        assert (
            invocation_log.index("action_executor.interact") < rewards_idx
        ), "the engine steps must run before reward_calculator within a tick"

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
            source_pack=Path("configs/test/meters_fixtures/wrapping_hours"),
            level_name="L0",
            num_agents=3,
        )
        _, step = start_manual_episode(env)
        targets = torch.stack([env.affordance_layout[name][lane] for lane, name in enumerate(("NIGHT", "LATE", "DAY"))])
        walk_to_positions(env, step, targets)

        # The linked day_phase clock drives a wrapping window (22 to 6),
        # an end beyond midnight (20 to 28) and a daytime window (9 to 17).
        wait = torch.full((3,), env.action_ids["WAIT"], device=env.device)
        for tick in range(env.global_tick, env.global_tick + 31):
            hour = tick % 24
            expected = [hour >= 22 or hour < 6, hour >= 20 or hour < 4, 9 <= hour < 17]
            assert env.get_action_masks()[:, env.action_ids["INTERACT"]].tolist() == expected, tick
            assert not step(wait).dones.any()

    def test_get_action_masks_respect_training_enabled_actions(self, custom_env_builder):
        env = custom_env_builder(
            overrides={"level": {"enabled_actions": {"custom": ["UP", "DOWN", "LEFT", "RIGHT", "WAIT"]}}},
            num_agents=2,
        )
        start_manual_episode(env)

        masks = env.get_action_masks()
        disabled_ids = [action.id for action in env.action_space.get_disabled_actions()]
        assert env.action_space.get_action_by_name("INTERACT").id in disabled_ids

        for disabled_id in disabled_ids:
            assert torch.all(~masks[:, disabled_id]), f"Action {disabled_id} should be masked for all agents"

    def test_get_action_masks_level_disabled_cardinal_stays_masked_when_geometrically_possible(self, custom_env_builder):
        # The wrap-boundary pack keeps every spawn and placement cell in the spawn's two-way
        # component over the enabled moves (DOWN cycles through the rows) even with UP disabled,
        # so the compiler accepts the level although UP is not enabled.
        env = custom_env_builder(
            source_pack=Path("configs/test/substrate_variants/boundary_wrap"),
            level_name="L1_full_observability",
            overrides={"level": {"enabled_actions": {"custom": ["DOWN", "LEFT", "RIGHT", "WAIT"]}}},
        )
        start_manual_episode(env)

        up_id = env.action_ids["UP"]
        down_id = env.action_ids["DOWN"]
        disabled_ids = [action.id for action in env.action_space.get_disabled_actions()]
        assert up_id in disabled_ids
        assert down_id not in disabled_ids

        # Interior cell of the arena: the UP and DOWN targets are both free cells, so geometry
        # alone would allow either move; only the level distinguishes them.
        interior = torch.tensor([size // 2 for size in env.substrate.sizes], device=env.device, dtype=env.positions.dtype)
        env.positions[0] = interior

        free_cells = {tuple(cell) for cell in env.substrate.free_cells()}
        for action_id in (up_id, down_id):
            target = tuple((interior + env._movement_deltas[action_id]).tolist())
            assert target in free_cells

        masks = env.get_action_masks()
        assert not masks[0, up_id]
        assert masks[0, down_id]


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
        env = custom_env_builder(overrides={"level": {"active_temporal": True, "day_length": 24}})
        start_manual_episode(env)

        # Multi-tick mode should initialize progress tracking
        assert hasattr(env, "interaction_progress")
        assert hasattr(env, "last_interaction_affordance")
        assert hasattr(env, "last_interaction_position")

    def test_handle_interactions_advances_multi_tick_progress_via_vtc(self):
        """Multi-tick progress should be advanced by the compiled VTC program."""
        from townlet.environment.action_executor import ActionExecutor
        from townlet.vfs import vtc
        from townlet.world.affordance_layout import AffordanceLayout

        calls = []
        # The agent state the engine writes in place; the registry stub serves this tensor.
        state = torch.tensor([[0.0, 0.0]])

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
                affordance_name,
                current_tick,
                agent_mask,
                completion_mask,
            ):
                assert affordance_name == "REST"
                calls.append((current_tick, agent_mask.clone(), completion_mask.clone()))
                state[agent_mask, 0] += 0.1
                state[completion_mask, 1] += 0.2

        class RegistryStub:
            def agent_state(self):
                return state

        class EnvStub:
            enable_temporal_mechanics = True
            num_agents = 1
            device = torch.device("cpu")
            affordance_engine = AffordanceEngineStub()
            affordance_layout = AffordanceLayout(torch.tensor([[[1, 1]]]), {"REST": 0})
            substrate = Substrate()
            money_idx = None
            global_tick = 0
            dones = torch.tensor([False])

            def __init__(self):
                self.positions = torch.tensor([[1, 1]])
                self.vfs_registry = RegistryStub()
                self.interaction_progress = torch.tensor([0])
                self.last_interaction_affordance = [None]
                self.last_interaction_position = torch.zeros((1, 2), dtype=torch.long)
                self.vtc_interaction_progress_program = vtc.compile_vtc_interaction_progress(
                    [{"name": "REST", "interaction_type": "multi_tick", "duration_ticks": 2}]
                )

            @staticmethod
            def _affordance_open_mask(_affordance_name):
                return torch.tensor([True])

            @staticmethod
            def _affordance_requirement_mask(_affordance_name, resolving):
                return resolving  # REST declares requires: "true"

        env = EnvStub()
        executor = ActionExecutor(env)

        # The lists run on the world clock, never the interaction's progress tick.
        env.global_tick = 7
        assert executor._handle_interactions(torch.tensor([True])) == {0: "REST"}
        assert torch.equal(env.interaction_progress, torch.tensor([1]))
        assert env.last_interaction_affordance == ["REST"]

        env.global_tick = 8
        assert executor._handle_interactions(torch.tensor([True])) == {0: "REST"}
        assert env.interaction_progress[0] == 0
        assert env.last_interaction_affordance[0] is None
        assert torch.allclose(env.vfs_registry.agent_state(), torch.tensor([[0.2, 0.2]]))
        assert calls[0][0] == 7
        assert calls[0][2].item() is False
        assert calls[1][0] == 8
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


class TestAffordancePlacement:
    def test_static_affordance_positions_respected(
        self,
        tmp_path,
        test_config_pack_path: Path,
        env_factory,
        cpu_device,
    ):
        target = tmp_path / "static_positions_pack"
        shutil.copytree(test_config_pack_path, target)

        level_dir = target / "levels" / "L0_test"
        training_path = level_dir / "level.yaml"
        training_data = yaml.safe_load(training_path.read_text())
        training_block = training_data["level"]
        training_block["enabled_affordances"] = ["EAT", "SLEEP"]
        training_path.write_text(yaml.safe_dump(training_data, sort_keys=False))
        arena_path = level_dir / "arena.yaml"
        arena_doc = yaml.safe_load(arena_path.read_text())
        arena = arena_doc["arena"]
        positions = {"EAT": [2, 2], "SLEEP": [0, 0]}
        arena["placement"]["affordances"] = {name: {"type": "fixed", "at": cell} for name, cell in positions.items()}
        arena["spawn"]["avoid_affordances"] = False
        arena_path.write_text(yaml.safe_dump(arena_doc, sort_keys=False))

        env = env_factory(config_dir=target, num_agents=1, device_override=cpu_device)
        start_manual_episode(env)

        assert set(env.affordance_slots) == positions.keys()
        for name, cell in positions.items():
            assert env.affordance_layout[name].tolist() == [cell]


# =============================================================================
# END OF SPRINT 15 TESTS
# =============================================================================
