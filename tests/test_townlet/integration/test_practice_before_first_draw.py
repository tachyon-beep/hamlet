"""Practice that changes while recurrent prioritized replay is still warming up."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, copy_counters
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation

#: Workers that reach the open counter in each batch: near moves to far, far moves back, near moves to far.
SERVED = (8, 3, 8, 3)
#: Rows a batch adds: a served worker needs 2 decisions near and 6 far, and any other worker uses all 12.
NEAR, FAR = 8 * 2 + 2 * 12, 3 * 6 + 7 * 12
#: Keep an active example and quarter the rest. Halve any example collected far.
RULE = "where(collected_stage == active_stage, priority, priority * 0.25) * where(collected_stage == 1, 0.5, 1.0)"


@pytest.fixture
def pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = copy_counters(tmp_path)

    def change(name: str, edit: Any) -> None:
        edit_yaml(pack / LEVEL_FILES / f"{name}.yaml", lambda doc: edit(doc[name]))

    replay = {
        "type": "sequential_prioritized",
        "capacity": 400,
        "batch_size": 4,
        "min_size": NEAR + FAR + 1,
        "priority_alpha": 0.6,
        "priority_beta": 0.4,
        "priority_beta_annealing": True,
        "sampling_mode": "independent_with_replacement",
        "sequence_mode": "adaptive_prefix",
        "retention_mode": "transition_tail",
        "sequence_objective": {"type": "anchor_transition"},
    }
    memory = {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0}
    edit_yaml(pack / "brain.yaml", lambda doc: doc["brain"].update(memory=memory))
    change("learner", lambda learner: (learner.update(replay=replay), learner["update"].update(sequence_length=3)))
    change("run", lambda run: run["identity"].update(worlds=10))
    change("practice", lambda plan: plan["replay"].update(priority=RULE))

    def choose(population: Any, values: torch.Tensor, state: Any, masks: Any, eligible: Any) -> torch.Tensor:
        env = population.env
        name = "RIGHT" if env.global_tick < (1, 5)[env.practice_stage] else "INTERACT"
        served = SERVED[population._accepted.batch_episode]
        return torch.tensor([env.action_ids[name if lane < served else "WAIT"] for lane in range(env.num_agents)], device=values.device)

    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", choose)
    return pack


def _run(pack: Path, root: Path, **options: Any) -> DemoRunner:
    with DemoRunner(pack, root / "metrics.db", root / "models", level_name=LEVEL, **options) as runner:
        runner.run()
    return runner


def test_the_first_draw_uses_priorities_mapped_by_every_earlier_change(pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first: list[tuple[int, dict[int, set[float]], float]] = []
    update = VectorizedPopulation._update

    def observe(population: Any, batch: Any) -> None:
        if population.training_step_counter == 0:
            state, held = population.replay_buffer._priority, {}
            (domain,) = state.domains
            for (episode, _, _), priority in zip(domain.window_keys, domain.priorities, strict=True):
                held.setdefault(episode // 10, set()).add(float(priority))
            first.append((population.clock_ledger.completed_batch_episodes, held, state.max_priority))
        update(population, batch)

    monkeypatch.setattr(VectorizedPopulation, "_update", observe)
    whole = _run(pack, tmp_path / "whole", max_episodes=4)

    # Batch 0 starts at 1. Moving to far quarters it, and the maximum, held as a far example, halves to 0.5.
    # Batch 1 starts at 0.5. Moving back to near leaves batch 0 at 0.25 and takes batch 1 to 0.5 x 0.25 x 0.5.
    # The maximum, now a near example, stays 0.5, and batch 2 starts there.
    assert first == [(2, {0: {0.25}, 1: {0.0625}, 2: {0.5}}, 0.5)]

    # The save after batch 1 has both changes and no draw. Continuing from it, and going back to it, repeat the history.
    root = tmp_path / "split"
    cut = _run(pack, root, max_episodes=2)
    assert cut.population.training_step_counter == 0
    replay = cut._last_native_checkpoint["population_state"]["replay_buffer"]["priority_state"]
    assert replay["domains"] == [] and replay["start_priorities"].tolist() == [0.25] * 10 + [0.0625] * 10
    expected = whole._last_native_checkpoint["population_state"]
    assert expected["training_step_counter"] > 0
    for options in ({}, {"rewind_to_sequence": cut.result.checkpoint["sequence"]}):
        again = _run(pack, root, max_episodes=4, **options)
        actual = again._last_native_checkpoint["population_state"]
        for name in ("replay_buffer", "q_network", "target_network", "optimizer"):
            assert_checkpoint_equal(actual[name], expected[name], name)
    assert len(first) == 3 and first[0] == first[1] == first[2]
