"""WS-7 determinism regression: same seed, same trace (hamlet-834108b55a).

Two pins:

1. **Trace determinism** — `seed_all(s)` followed by env construction, reset, and 40
   steps of torch-drawn random actions produces a bit-identical observation/reward
   trace across runs. This is the by-hand experiment from the issue (verified
   2026-08-11), formalized so the differential harness can rely on it.

2. **Placement is independent of Python's global `random` state.** Perturb that
   stream between two otherwise-identical runs of 45 worlds in a crowded grid.
   Every world's affordances and spawn must remain unchanged, and each layout
   must leave its own spawn cell free.
"""

from __future__ import annotations

import hashlib
import random
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_manual_episode
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.determinism import seed_all
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

SOURCE_PACK = Path("configs/default_curriculum")
L1 = "L1_full_observability"


@pytest.fixture(scope="module")
def universe(tmp_path_factory: pytest.TempPathFactory) -> CompiledUniverse:
    # The determinism experiment needs all 40 physical steps even when none of
    # the sampled actions recharge a world. Give each lane enough starting energy.
    pack = tmp_path_factory.mktemp("forty-step-trace") / "default_curriculum"
    shutil.copytree(SOURCE_PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    bars_path = pack / "levels" / L1 / "bars.yaml"
    bars = yaml.safe_load(bars_path.read_text())
    energy = next(meter for meter in bars["bars"]["meters"] if meter["name"] == "energy")
    energy["initial"] = energy["bounds"]["max"] = 4.0
    bars_path.write_text(yaml.safe_dump(bars, sort_keys=False))
    return UniverseCompiler().compile(pack, primary_level=L1, use_cache=False)


def _worlds(universe: CompiledUniverse, count: int, device: str, seed: int):
    ids = tuple(f"trace-world-{lane}" for lane in range(count))
    return universe.create_environment(
        level_name=L1,
        num_agents=count,
        device=torch.device(device),
        world_roster=WorldRosterDeclaration(ids),
        lane_world_ids=ids,
        training_seed=seed,
    )


def _trace_hash(universe: CompiledUniverse, seed: int, steps: int = 40, device: str = "cpu") -> str:
    seed_all(seed)
    env = _worlds(universe, 4, device, seed)
    obs, step = start_manual_episode(env, training_seed=seed)
    digest = hashlib.sha256()
    digest.update(obs.cpu().numpy().tobytes())
    for _ in range(steps):
        # Draw actions from the CPU RNG so the action sequence is device-independent,
        # then move them to the env device (a CUDA env must get CUDA actions).
        legal = env.get_action_masks().cpu()
        legal[env.dones.cpu(), env.action_ids["WAIT"]] = True
        actions = torch.multinomial(legal.float(), 1).squeeze(1).to(env.device)
        result = step(actions)
        for value in (result.observations, result.rewards, result.dones):
            digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def test_same_seed_produces_identical_trace(universe: CompiledUniverse) -> None:
    assert _trace_hash(universe, 42) == _trace_hash(universe, 42)


def test_different_seed_produces_different_trace(universe: CompiledUniverse) -> None:
    assert _trace_hash(universe, 42) != _trace_hash(universe, 43)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@requires_cuda
def test_same_seed_produces_identical_trace_cuda(universe: CompiledUniverse) -> None:
    """GPU tensor-kernel determinism (WS-7 content 1, previously untested).

    The VTC kernels are unconditionally on the step path, so this trace exercises
    the eager tensor path on CUDA. Bit-identical means the differential
    harness may trust GPU traces; if this ever fails, the harness must run CPU-side
    (or the offending kernels need deterministic variants) — that is a finding, not
    test noise.
    """
    assert _trace_hash(universe, 42, device="cuda") == _trace_hash(universe, 42, device="cuda")


@requires_cuda
def test_different_seed_produces_different_trace_cuda(universe: CompiledUniverse) -> None:
    assert _trace_hash(universe, 42, device="cuda") != _trace_hash(universe, 43, device="cuda")


@pytest.fixture(scope="module")
def crowded_universe(tmp_path_factory: pytest.TempPathFactory) -> CompiledUniverse:
    """default_curriculum on a 4x4 grid: 14 affordances + one agent fit 16 cells, barely."""
    pack = tmp_path_factory.mktemp("crowded") / "default_curriculum"
    shutil.copytree(SOURCE_PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    arena = pack / "levels" / L1 / "arena.yaml"
    arena.write_text(arena.read_text().replace("size: 8", "size: 4"))
    return UniverseCompiler().compile(pack, primary_level=L1, use_cache=False)


def _crowded_placement(universe: CompiledUniverse, perturb: int) -> tuple[list, dict[str, list]]:
    seed_all(42)
    # Perturb ONLY Python's global RNG. If any placement path still consumes it,
    # the two runs of this helper diverge.
    random.seed(perturb)
    env = _worlds(universe, 45, "cpu", 42)
    start_manual_episode(env, training_seed=42)
    for lane, spawn in enumerate(env.positions):
        affordance_cells = {tuple(pos[lane].tolist()) for _, pos in env.affordance_layout.items()}
        assert len(affordance_cells) == len(env.affordance_slots), "affordances must take distinct cells"
        assert tuple(spawn.tolist()) not in affordance_cells, "an agent spawned on an affordance"
    return env.positions.tolist(), {name: pos.tolist() for name, pos in env.affordance_layout.items()}


def test_spawn_placement_ignores_global_random_state(crowded_universe: CompiledUniverse) -> None:
    assert _crowded_placement(crowded_universe, 111) == _crowded_placement(crowded_universe, 222)
