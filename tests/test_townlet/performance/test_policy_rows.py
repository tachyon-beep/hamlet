"""Measure policy work when worlds finish at different times.

Run each case in a separate process for a fresh Linux peak RSS reading.
The schedule controls selection only, after the real network and draw.
No timing thresholds are assumed.
"""

import gc
import json
from contextlib import ExitStack
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, controlled_action_schedule, copy_authored_config
from tests.test_townlet.regressions.fixtures.replay_config import with_sequences
from townlet.demo.runner import DemoRunner
from townlet.device import process_device
from townlet.population.vectorized import VectorizedPopulation

pytestmark = pytest.mark.perf

WORLD_COUNT = 32


def _pack(path, *, recurrent, learning):
    pack = copy_authored_config(path, lifespan=33, num_agents=WORLD_COUNT)
    learner_path = pack / "levels" / LEVEL_NAME / "learner.yaml"
    learner = yaml.safe_load(learner_path.read_text())
    learner["learner"]["replay"].update(min_size=8 if learning else 1025, batch_size=8 if learning else 32)
    if recurrent:
        brain_path = pack / "brain.yaml"
        brain = yaml.safe_load(brain_path.read_text())
        brain["brain"]["memory"] = {"type": "lstm", "hidden_size": 64, "num_layers": 1, "dropout": 0.0}
        brain_path.write_text(yaml.safe_dump(brain))
        with_sequences(learner["learner"], length=1, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
    learner_path.write_text(yaml.safe_dump(learner))
    return pack


def _schedule(endings):
    return [tuple("END_LANE" if step == end else "WAIT" for end in endings) for step in range(1, max(endings) + 1)]


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _repeat(pack, path, endings, *, capture):
    schedule = _schedule(endings)
    rows, elapsed, snapshots = [], [], []

    def attach():
        pop = runner.population
        step = pop.step_population

        def observe(network, args):
            rows.append(len(args[0]))
            if capture:
                snapshots.append((args[0].detach().clone(), (~runner.env.dones).clone()))

        def measured(env):
            _sync()
            start = perf_counter_ns()
            state = step(env)
            _sync()
            elapsed.append(perf_counter_ns() - start)
            return state

        stack.enter_context(controlled_action_schedule(runner.exploration, runner.env, schedule))
        stack.enter_context(pop.q_network.register_forward_pre_hook(observe))
        stack.enter_context(patch.object(pop, "step_population", measured))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    with ExitStack() as stack, DemoRunner(pack, path / "metrics.db", path / "store", max_episodes=1, level_name=LEVEL_NAME) as runner:
        runner.on_outputs_admitted = attach
        runner.run()
    clock = runner.population.clock_ledger
    assert clock.optimizer_updates == 0 and clock.eligible_transitions == sum(endings) and clock.vector_ticks == len(schedule)
    assert len(rows) == len(schedule) == len(elapsed)
    return sum(rows), sum(elapsed), _forward_cost(runner.population.q_network, snapshots) if capture else None


@torch.no_grad()
def _forward_cost(network, snapshots):
    """Replay identical policy inputs. A compact call must also return to the original lane order."""

    def forward(observations, live, compact):
        if not compact:
            return network(observations)
        selected = network(observations[live])
        ordered = selected.new_zeros(len(observations), selected.shape[1])
        ordered[live] = selected
        return ordered

    different = 0
    for obs, live in snapshots:
        baseline, candidate = forward(obs, live, False), forward(obs, live, True)
        different += int((baseline[live] != candidate[live]).any(-1).sum())
    results = {}
    for compact, name in ((False, "dense_forward_ms"), (True, "compact_forward_ms")):
        times = []
        for _ in range(11):
            _sync()
            start = perf_counter_ns()
            for obs, live in snapshots:
                forward(obs, live, compact)
            _sync()
            times.append((perf_counter_ns() - start) / 1e6)
        results[name] = median(times[2:])
    return {"changed_live_scores": different, **results}


@pytest.mark.parametrize("endings", [(1,) * 32, (32,) * 32, (1,) * 31 + (32,)], ids=["short", "dense", "mixed"])
def test_active_rows(tmp_path: Path, endings):
    pack = _pack(tmp_path / "pack", recurrent=False, learning=False)
    elapsed = []
    for index in range(4):
        gc.collect()
        rows, cost, readings = _repeat(pack, tmp_path / str(index), endings, capture=index == 0)
        if index == 0:
            inputs = readings
        else:
            elapsed.append(cost / 1e6)
    result = {
        "device": str(process_device()),
        "ticks": max(endings),
        "live": sum(endings),
        "rows": rows,
        "steps_ms": median(elapsed),
        "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        **inputs,
    }
    print("Policy rows", json.dumps(result))


@torch.no_grad()
def _reference_rollout(pop, live):
    """Original dense update and indexed preservation of inactive LSTM rows."""
    if pop.is_recurrent:
        h, c = pop.rollout_hidden
        inactive_h, inactive_c = h[:, ~live].clone(), c[:, ~live].clone()
        scores, (next_h, next_c) = pop.q_network(pop.current_obs.unsqueeze(1), (h, c))
        next_h[:, ~live], next_c[:, ~live] = inactive_h, inactive_c
        pop.rollout_hidden = next_h, next_c
        values = scores[:, 0]
    else:
        values = pop.q_network(pop.current_obs)
    pop.last_selected_q_values = values
    return values


def _trace(pack, root, reference):
    endings = (1,) * 31 + (32,)
    trace = []

    def attach():
        pop = runner.population
        select = runner.exploration.select_actions
        update = pop._update
        step = pop._rollout_q

        def selection(*args, **kwargs):
            actions = select(*args, **kwargs)
            trace.append(("selection", kwargs["draws"].clone(), actions.clone()))
            return actions

        def learn(batch):
            update(batch)
            trace.append(("update", batch.unit_ids.clone(), [p.detach().clone() for p in pop.q_network.parameters()]))

        def score(eligible):
            values = _reference_rollout(pop, eligible) if reference else step(eligible)
            hidden = [x.clone() for x in pop.rollout_hidden] if pop.is_recurrent else []
            trace.append(("Q", eligible.clone(), values.clone(), hidden))
            return values

        stack.enter_context(patch.object(pop, "_rollout_q", score))
        stack.enter_context(patch.object(pop, "_update", learn))
        stack.enter_context(patch.object(runner.exploration, "select_actions", selection))
        stack.enter_context(controlled_action_schedule(runner.exploration, runner.env, _schedule(endings)))

    with ExitStack() as stack, DemoRunner(pack, root / "db", root / "models", max_episodes=1, level_name=LEVEL_NAME) as runner:
        runner.on_outputs_admitted = attach
        runner.run()
    clocks = runner.population.clock_ledger
    assert clocks.eligible_transitions == 63 and clocks.vector_ticks == 32 and clocks.optimizer_updates > 0
    checkpoint = runner._last_native_checkpoint
    assert sum(int(event[0] == "update") for event in trace) == clocks.optimizer_updates
    return trace, {key: checkpoint[key] for key in ("population_state", "native_boundary", "vfs_random_state", "vfs_persistent_state")}


@pytest.mark.parametrize("recurrent", [False, True], ids=["feedforward", "lstm"])
def test_surviving_decisions_learning_history_and_draws(tmp_path, recurrent):
    pack = _pack(tmp_path / "pack", recurrent=recurrent, learning=True)
    reference = _trace(pack, tmp_path / "reference", True)
    actual = _trace(pack, tmp_path / "production", False)
    assert VectorizedPopulation._same_replay_state(reference, actual)
