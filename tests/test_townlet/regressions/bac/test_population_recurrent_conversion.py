"""Real POP replay conversion before ENV binds the nine component owners."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import Any

import pytest

from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import IDS, equal, make_parent
from tests.test_townlet.regressions.fixtures.replay_config import prioritize_level
from townlet.training.sequential_replay_buffer import (
    SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
    SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
    SequentialReplayBuffer,
)
from townlet.universe.compiler import UniverseCompiler


@pytest.fixture
def recurrent_packs(tmp_path: Path) -> tuple[Any, Any]:
    source = Path("configs/test/bac_remediation/recurrent")
    destination = tmp_path / "recurrent_per"
    shutil.copytree(source, destination)  # Authored configuration data only.
    prioritize_level(
        destination / "levels" / "L0_0_minimal" / "learner.yaml",
        alpha=0.6,
        beta=0.4,
        annealing=True,
        sampling_mode="independent_with_replacement",
    )
    return (
        UniverseCompiler().compile(source, use_cache=False),
        UniverseCompiler().compile(destination, use_cache=False),
    )


def test_nonpristine_captured_uniform_to_per_preserves_rows_and_masks(recurrent_packs: tuple[Any, Any]) -> None:
    """Missing ordinary-operation lineage must not break POP's actual conversion branch."""
    uniform, prioritized = recurrent_packs
    source = make_parent(uniform, level_name="L0_0_minimal")
    source.enter()
    for _ in range(3):
        source.population.step_population(source.env)
    source.complete()
    source_replay = source.population.replay_buffer
    captured = copy.deepcopy(source_replay.serialize())
    assert captured["format_version"] == SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
    assert captured["num_transitions"] == 3 * len(IDS)
    assert all(episode["legality_recorded"].all() for episode in captured["episodes"])
    assert all(episode["next_action_masks"].shape[1] == source.population.action_dim for episode in captured["episodes"])

    target = make_parent(prioritized, level_name="L0_0_minimal")
    pop = target.population
    assert target.boundary is None
    installed = SequentialReplayBuffer.for_replay(
        source_replay.capacity,
        source_replay.device,
        options=source_replay.replay_options,
        action_dim=source_replay.action_dim,
        legality_mode=source_replay.legality_mode,
        reward_layout=source_replay.reward_layout,
    )
    prepared = installed.prepare_serialized(captured, expected_obs_dim=pop.current_obs.shape[1], lineage=None)
    installed.load_prepared(prepared, lineage=None)
    equal(installed.serialize(), captured)
    # This target has never bound ENV roles. Its ordinary replay is supplied before
    # binding; no already-bound owner or restore credential is replaced.
    pop.replay_buffer = installed
    pop._bind_training()

    converted = pop.replay_buffer
    assert converted is not installed
    assert converted.retained_transitions == 3 * len(IDS)
    after = converted.serialize()
    assert after["format_version"] == SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
    for field in ("episodes", "num_transitions", "action_dim", "legality_mode", "reward_layout"):
        equal(after[field], captured[field])
    assert after["replay_options"]["sampling_mode"] == pop.learner_config.replay.sampling_mode
    assert after["priority_state"]["initialization"] == {
        "kind": "current_uniform_owner",
    }
    equal(installed.serialize(), captured)
    equal(source_replay.serialize(), captured)
    assert converted.readiness(pop._replay_request()).ready
    # Conversion is idempotent; the converted owner is the one actually bound.
    pop._bind_training()
    assert pop.replay_buffer is converted
    target.bind()
    assert target.env.world_phase == "fresh-bound"


def test_raw_uncaptured_replay_refuses_ordinary_training_binding(recurrent_packs):
    """Unrecorded transitions cannot bind to a learner."""
    uniform, prioritized = recurrent_packs
    source = make_parent(uniform, level_name="L0_0_minimal")
    source.enter()
    for _ in range(2):
        source.population.step_population(source.env)
    source.complete()
    storage = source.population.replay_buffer
    current = storage.serialize()["episodes"][0]
    old = SequentialReplayBuffer(storage.capacity, storage.device)
    fields = (
        "observations",
        "actions",
        "rewards",
        "next_observations",
        "dones",
    )
    old.store_episode({key: current[key] for key in fields if current[key] is not None})
    before = copy.deepcopy(old.serialize())
    assert before["format_version"] == 6 and before["num_transitions"] > 0
    receiver = make_parent(prioritized, level_name="L0_0_minimal")
    receiver.population.replay_buffer = old
    with pytest.raises(ValueError):
        receiver.population._bind_training()
    assert receiver.population.replay_buffer is old
    assert receiver.boundary is None
    equal(old.serialize(), before)
