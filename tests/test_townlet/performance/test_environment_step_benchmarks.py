"""Benchmarks for environment step overhead (baseline vs VFS/items/effects).

These benchmarks parameterise across population scale so hot-path
measurements can compare vectorisation candidates across realistic agent counts.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.universe.compiler import UniverseCompiler

# Scale axes recorded in pytest-benchmark metadata so each run captures
# enough dimensions to compare optimisation work against a baseline.
_AGENT_SCALE = (1, 4, 16, 64)


@pytest.fixture(scope="session")
def _compile_universe() -> callable:
    compiler = UniverseCompiler()

    @cache
    def _compile(config_dir: Path | str, *, primary_level: str):
        return compiler.compile(Path(config_dir), primary_level=primary_level, use_cache=False)

    return _compile


def _build_env(_compile_universe, config_dir: str, primary_level: str, num_agents: int):
    universe = _compile_universe(Path(config_dir), primary_level=primary_level)
    return start_vector_action_episode(universe, level=primary_level, worlds=tuple(f"benchmark-{i}" for i in range(num_agents)))


def _record_scale_axes(benchmark, env, *, label: str) -> None:
    """Pin scale dimensions on the benchmark record so future runs compare.

    Captures num_agents, action_dim, observation_dim, position_dim,
    affordance_count, grid_size — every axis named in the
    hamlet-2b92152ac9 done_definition.
    """
    benchmark.extra_info["scenario"] = label
    benchmark.extra_info["num_agents"] = env.num_agents
    benchmark.extra_info["action_dim"] = env.action_dim
    benchmark.extra_info["observation_dim"] = env.observation_dim
    benchmark.extra_info["position_dim"] = env.substrate.position_dim
    benchmark.extra_info["affordance_count"] = len(env.affordance_slots)
    benchmark.extra_info["grid_cells"] = env.metadata.grid_cells


class TestEnvironmentStepBenchmarks:
    """Benchmark env.step across scale and feature surface."""

    @pytest.mark.benchmark(group="env-step")
    @pytest.mark.parametrize(
        ("pack", "level", "label"),
        [
            ("configs/default_curriculum", "L1_full_observability", "baseline"),
            ("configs/test/effects_smoke", "L0_effects", "vfs+effects+items"),
        ],
    )
    def test_environment_step(self, benchmark, _compile_universe, pack, level, label):
        self._measure_step(benchmark, _compile_universe, pack, level, 4, label)

    @pytest.mark.benchmark(group="env-step-scale")
    @pytest.mark.parametrize("num_agents", _AGENT_SCALE)
    def test_baseline_step_scales(self, benchmark, _compile_universe, num_agents):
        self._measure_step(
            benchmark, _compile_universe, "configs/default_curriculum", "L1_full_observability", num_agents, f"baseline_n{num_agents}"
        )

    @staticmethod
    def _measure_step(benchmark, compile_universe, pack, level, num_agents, label):
        def setup():
            env, step = _build_env(compile_universe, pack, level, num_agents)
            _record_scale_axes(benchmark, env, label=label)
            actions = torch.full((num_agents,), env.action_ids["WAIT"], device=env.device, dtype=torch.long)
            return (step, actions), {}

        # Each sample measures one admitted physical transition at the same episode age.
        benchmark.pedantic(lambda step, actions: step(actions), setup=setup, rounds=10)


class TestActionMaskBenchmarks:
    """Benchmark the extracted ActionMaskBuilder (hamlet-278239308d)."""

    @pytest.mark.benchmark(group="action-mask")
    @pytest.mark.parametrize("num_agents", _AGENT_SCALE)
    def test_action_mask_build(self, benchmark, _compile_universe, num_agents):
        env, _ = _build_env(_compile_universe, "configs/default_curriculum", "L1_full_observability", num_agents=num_agents)
        _record_scale_axes(benchmark, env, label=f"action_mask_n{num_agents}")

        def _build_mask():
            env.get_action_masks()

        benchmark(_build_mask)


class TestVTCTransitionRunnerBenchmarks:
    """Benchmark the VTC transition schedule runner across scale.

    The runner is the choreographer behind env.step; isolating its cost
    lets the hot-path report distinguish env wrapper overhead from VTC
    program work.
    """

    @pytest.mark.benchmark(group="vtc-runner")
    @pytest.mark.parametrize("num_agents", _AGENT_SCALE)
    def test_vtc_passive_depletion(self, benchmark, _compile_universe, num_agents):
        """The passive-depletion phase is per-tick on every agent; it is one
        of the candidates the architecture report flags for vectorisation."""
        env, _ = _build_env(_compile_universe, "configs/default_curriculum", "L1_full_observability", num_agents=num_agents)
        _record_scale_axes(benchmark, env, label=f"vtc_passive_depletion_n{num_agents}")

        def _depletion():
            env._apply_vtc_passive_depletion(~env.dones)

        benchmark(_depletion)

    @pytest.mark.benchmark(group="vtc-runner")
    @pytest.mark.parametrize("num_agents", _AGENT_SCALE)
    def test_vtc_threshold_cascades(self, benchmark, _compile_universe, num_agents):
        """Threshold cascades run on every tick and are a per-agent hot path."""
        env, _ = _build_env(_compile_universe, "configs/default_curriculum", "L1_full_observability", num_agents=num_agents)
        _record_scale_axes(benchmark, env, label=f"vtc_threshold_cascades_n{num_agents}")

        def _cascades():
            env._apply_vtc_threshold_cascades(~env.dones)

        benchmark(_cascades)

    @pytest.mark.benchmark(group="vtc-runner")
    @pytest.mark.parametrize("num_agents", _AGENT_SCALE)
    def test_vtc_interaction_progress_program(self, benchmark, _compile_universe, num_agents):
        """VTCInteractionProgressProgram.apply has a per-agent Python loop and
        was named in the architecture report as a vectorisation candidate.
        Measure it in isolation so the hot-path ranking is evidence-backed.
        """
        env, _ = _build_env(_compile_universe, "configs/default_curriculum", "L0_5_dual_resource", num_agents=num_agents)
        program = env.vtc_interaction_progress_program
        interaction_affordances: dict[int, str] = {}
        last_affordances: list[str | None] = [None] * num_agents
        last_positions = env.positions.clone()
        active_mask = torch.ones(num_agents, dtype=torch.bool, device=env.device)
        _record_scale_axes(benchmark, env, label=f"vtc_interaction_progress_n{num_agents}")

        def _apply():
            program.apply(
                interaction_affordances=interaction_affordances,
                positions=env.positions,
                interaction_progress=env.interaction_progress,
                last_affordances=last_affordances,
                last_positions=last_positions,
                active_mask=active_mask,
                device=env.device,
            )

        benchmark(_apply)


class TestRewardCalculatorBenchmarks:
    """Benchmark reward calculation in isolation across scale."""

    @pytest.mark.benchmark(group="reward")
    @pytest.mark.parametrize("num_agents", _AGENT_SCALE)
    def test_calculate_manual_rewards(self, benchmark, _compile_universe, num_agents):
        env, _ = _build_env(_compile_universe, "configs/default_curriculum", "L1_full_observability", num_agents=num_agents)
        _record_scale_axes(benchmark, env, label=f"reward_n{num_agents}")

        # The reward point runs inside a step that began at its entry state.
        env._reward_calculator.begin_step(~env.dones)

        def _rewards():
            env._reward_calculator._calculate_manual_rewards()

        benchmark(_rewards)
