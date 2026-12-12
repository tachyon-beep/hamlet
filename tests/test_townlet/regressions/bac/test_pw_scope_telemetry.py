"""PW11: private curiosity scales and ownership reach every sink; summaries never scale reward.

An authored ``adaptive_rnd`` pack anneals only the continuing world's private weight
(its own ten survivals clear the gate; the short world's never do), so the final batch
runs with genuinely different private scales. Every sink must report each world's own
scale and the declared ownership facts; a population summary may be published but must
never reach canonical reward.
"""

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util.tensor_util import make_ndarray

from tests.test_townlet.regressions.bac.test_exploration_routing import IDS, _pack, _run
from tests.test_townlet.utils.demo_db import owned_batch
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.runtime_registry import AgentRuntimeRegistry

EPISODES = 11
FINAL = EPISODES - 1
BASE = 0.25
INITIAL = 0.8
ANNEALED = 0.2  # INITIAL * decay_rate, reached only by the continuing world
SHORT, CONTINUING = IDS
PRIVATE = {
    "curiosity_scope": "per_world",
    "service_clock_unit": "world_eligible_admission",
    "scope_guarantee": "world_id_owned_state",
    "state_initialization": "declared",
    "learning_resets": 0,
}
SHARED = {
    "curiosity_scope": "shared",
    "service_clock_unit": "vector_tick",
    "scope_guarantee": "shared_population_state",
    "state_initialization": "declared",
    "learning_resets": 0,
}


def _scoped_pack(root: Path, scope: str) -> Path:
    root.mkdir()
    pack = _pack(root, "feedforward", "adaptive_rnd", INITIAL, BASE, adaptive_pressure=True, episodes=EPISODES)
    path = pack / "levels/L0_0_minimal/drive.yaml"
    document = yaml.safe_load(path.read_text())
    intrinsic = document["drive"]["intrinsic"]
    # Max steps of three preserve a one-step vs. three-step annealing contrast.
    intrinsic["adaptive_config"].update(min_survival_fraction=0.5, decay_rate=ANNEALED / INITIAL)
    intrinsic["scope"] = scope
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return pack


class _Capture:
    """Canonical per-row reward components, grouped by the owned batch that published them."""

    def __init__(self) -> None:
        self.steps: list[dict[str, torch.Tensor]] = []
        self.episodes: dict[int, list[dict[str, torch.Tensor]]] = {}
        self.registry: dict[int, dict[str, Any]] = {}

    def run(self, pack: Path, output: Path, episodes: int) -> DemoRunner:
        step, publish, record = VectorizedHamletEnv.step, DemoRunner._publish_owned_episode, AgentRuntimeRegistry.record_owned_batch
        reset = VectorizedHamletEnv._reset_world_state
        capture = self

        def short_world(env: VectorizedHamletEnv) -> torch.Tensor:
            # Controlled mechanics input: the short world starts near death and ends after one step.
            reset(env)
            env.vfs_registry.agent_state()[env.world_ids.index(SHORT), env.vfs_registry.agent_state_columns["health"]] = 0.001
            return env._get_observations()

        def on_step(env: Any, *args: Any, **kwargs: Any) -> Any:
            result = step(env, *args, **kwargs)
            info = result[3]
            components = info["reward_components"]
            capture.steps.append(
                {
                    "active": info["active_on_entry"].detach().cpu().clone(),
                    "ended": info["newly_terminal"].detach().cpu().clone(),
                    "raw": components["provider_intrinsic_raw"].detach().cpu().clone(),
                    "scale": components["runtime_intrinsic_scale"].detach().cpu().clone(),
                    "intrinsic": components["intrinsic"].detach().cpu().clone(),
                    "total": result[1].detach().cpu().clone(),
                }
            )
            return result

        def on_publish(runner: DemoRunner, *args: Any, **kwargs: Any) -> Any:
            capture.episodes[runner.current_episode] = capture.steps
            capture.steps = []
            return publish(runner, *args, **kwargs)

        def on_record(registry: AgentRuntimeRegistry, batch: Any, **kwargs: Any) -> Any:
            output = record(registry, batch, **kwargs)
            capture.registry[batch.batch_episode] = registry.get_owned_batch(batch.batch_episode)
            return output

        with (
            patch.object(VectorizedHamletEnv, "_reset_world_state", short_world),
            patch.object(VectorizedHamletEnv, "step", on_step),
            patch.object(DemoRunner, "_publish_owned_episode", on_publish),
            patch.object(AgentRuntimeRegistry, "record_owned_batch", on_record),
        ):
            return _run(pack, output, budget=None, episodes=episodes)


@pytest.fixture(scope="module")
def private_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("pw11")
    pack = _scoped_pack(root / "private", "per_world")
    clean = _Capture()
    runner = clean.run(pack, root / "private/clean", EPISODES)
    return {"runner": runner, "clean": clean}


def _tensorboard(runner: DemoRunner) -> EventAccumulator:
    (path,) = (runner.db_path.parent / "tensorboard").glob("run-*")
    return EventAccumulator(str(path), size_guidance={"tensors": 0}).Reload()


def _owned_text(events: EventAccumulator, batch_episode: int) -> dict[str, Any]:
    (event,) = [event for event in events.Tensors("Owned/Batch/text_summary") if event.step == batch_episode]
    return json.loads(make_ndarray(event.tensor_proto).item())


def _scalar(events: EventAccumulator, tag: str, step: int) -> float:
    (event,) = [event for event in events.Tensors(tag) if event.step == step]
    return float(make_ndarray(event.tensor_proto).item())


def _sinks(runner: DemoRunner, capture: _Capture, batch_episode: int) -> tuple[dict[str, Any], ...]:
    with DemoDatabase(runner.db_path) as db:
        sql = owned_batch(db, batch_episode)
    return sql, _owned_text(_tensorboard(runner), batch_episode), capture.registry[batch_episode]


def _lanes_by_world(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {lane["world_id"]: lane for lane in payload["lanes"]}


def _row_of(runner: DemoRunner) -> dict[str, int]:
    return {world: index for index, world in enumerate(runner.world_roster.world_ids)}


def test_per_world_scales_and_state_units_reach_sinks(private_runs, tmp_path):
    runner, capture = private_runs["runner"], private_runs["clean"]
    rows = _row_of(runner)
    sql, tb, registry = _sinks(runner, capture, FINAL)
    assert sql == tb == registry, "SQL, TensorBoard and registry must agree on the owned receipt"
    for payload in (sql, tb, registry):
        lanes = _lanes_by_world(payload)
        # Each world's own runtime scale reaches the sink, not a population value.
        assert lanes[SHORT]["runtime_intrinsic_scale"] == pytest.approx(INITIAL, rel=1e-6)
        assert lanes[CONTINUING]["runtime_intrinsic_scale"] == pytest.approx(ANNEALED, rel=1e-6)
        for world, lane in lanes.items():
            own = [step["scale"][rows[world]].item() for step in capture.episodes[FINAL] if step["active"][rows[world]]]
            assert lane["runtime_intrinsic_scale"] == own[-1]
        assert payload["curiosity"] == PRIVATE
        summary = payload["intrinsic_scale_summary"]
        assert summary["statistic"] == "mean_of_private_world_scales"
        assert summary["value"] == pytest.approx((INITIAL + ANNEALED) / 2, rel=1e-6)
    # The earlier batches carried the same declared ownership with the unannealed private scales.
    with DemoDatabase(runner.db_path) as db:
        first = owned_batch(db, 0)
        effective = json.loads(db.get_system_state("effective_telemetry"))
    assert first["curiosity"] == PRIVATE
    assert [lane["runtime_intrinsic_scale"] for lane in first["lanes"]] == pytest.approx([INITIAL, INITIAL], rel=1e-6)
    # TensorBoard per-world charts carry each lane's own scale.
    events = _tensorboard(runner)
    for lane in sql["lanes"]:
        assert _scalar(events, f"{lane['agent_id']}/Exploration/Intrinsic_Weight", FINAL) == lane["runtime_intrinsic_scale"]
    # Effective identities and hparams name the selected ownership and its units.
    exploration = effective["settings"]["exploration"]
    hparams = effective["hparams"]
    for field in ("curiosity_scope", "service_clock_unit", "scope_guarantee"):
        assert hparams[field] == PRIVATE[field]
    assert exploration["authored_parameters"]["drive_intrinsic"]["scope"] == PRIVATE["curiosity_scope"]
    assert runner.curiosity_bank.descriptor.scope == "per_world"

    # Shared control: the same authored pack under shared scope reports shared ownership.
    shared_pack = _scoped_pack(tmp_path / "shared", "shared")
    shared_capture = _Capture()
    shared_runner = shared_capture.run(shared_pack, tmp_path / "shared/run", 2)
    shared_sql, shared_tb, shared_registry = _sinks(shared_runner, shared_capture, 1)
    assert shared_sql == shared_tb == shared_registry
    assert shared_sql["curiosity"] == SHARED
    scales = [lane["runtime_intrinsic_scale"] for lane in shared_sql["lanes"]]
    assert len(set(scales)) == 1
    assert shared_sql["intrinsic_scale_summary"]["statistic"] == "shared_population_scale"
    assert shared_sql["intrinsic_scale_summary"]["value"] == scales[0]


def test_scalar_summary_is_never_used_for_reward(private_runs):
    runner, clean = private_runs["runner"], private_runs["clean"]
    rows = _row_of(runner)
    steps = clean.episodes[FINAL]
    first = steps[0]
    assert first["active"].all()
    scales = {world: first["scale"][row].item() for world, row in rows.items()}
    assert scales[SHORT] == pytest.approx(INITIAL, rel=1e-6) and scales[CONTINUING] == pytest.approx(ANNEALED, rel=1e-6)
    mean = sum(scales.values()) / len(scales)
    summary = clean.registry[FINAL]["intrinsic_scale_summary"]["value"]
    assert summary == pytest.approx(mean, rel=1e-6)
    composed = 0
    for step in steps:
        for world, row in rows.items():
            if not step["active"][row]:
                continue
            raw, intrinsic = step["raw"][row].item(), step["intrinsic"][row].item()
            assert raw != 0, "the control needs nonzero novelty to discriminate scales"
            assert step["scale"][row].item() == scales[world], "a world's scale is its own for the whole batch"
            if step["ended"][row]:
                assert intrinsic == 0  # authored terminal composition, independent of scale
                continue
            # Canonical reward uses this world's own scale ...
            assert intrinsic == pytest.approx(raw * scales[world] * BASE, rel=1e-5)
            # ... and the published mean would have produced a different reward for this row.
            assert intrinsic != pytest.approx(raw * summary * BASE, rel=1e-3)
            composed += 1
    assert composed == 3
    # The sink's episode intrinsic is the sum of that world's own canonical contributions.
    lanes = _lanes_by_world(clean.registry[FINAL])
    for world, row in rows.items():
        own = math.fsum(step["intrinsic"][row].item() for step in steps if step["active"][row])
        assert lanes[world]["intrinsic_reward"] == pytest.approx(own, rel=1e-5)
