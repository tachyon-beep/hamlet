"""Offline checkpoint classification and current native recurrent priority transport."""

from __future__ import annotations

import copy
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.episode_lanes import build_compiled_parent, step_named_actions
from tests.test_townlet.regressions.fixtures.replay_config import with_priority
from townlet.training.replay_contract import (
    AnchorTransitionPriority,
    SequentialPrioritizedReplayPolicy,
    SequentialReplayRequest,
    SequentialUniformReplayPolicy,
)
from townlet.training.sequential_replay_buffer import (
    SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
    SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
    SequentialReplayBuffer,
)
from townlet.universe.compiler import UniverseCompiler

_UNIFORM = SequentialUniformReplayPolicy(
    type="sequential_uniform",
    sequence_mode="adaptive_prefix",
    retention_mode="transition_tail",
    sequence_objective="anchor_transition",
)
_PRIORITIZED = SequentialPrioritizedReplayPolicy(
    type="sequential_prioritized",
    sampling_mode="successive_without_replacement",
    sequence_mode="adaptive_prefix",
    retention_mode="transition_tail",
    sequence_objective=AnchorTransitionPriority(type="anchor_transition"),
)


def _exact(actual, expected) -> None:
    """Compare owned checkpoint trees, including type/order and tensor value bits."""
    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape and actual.device == expected.device
        assert torch.equal(
            actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
            expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        )
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
    elif isinstance(expected, Mapping):
        assert list(actual) == list(expected)
        for key in expected:
            _exact(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _exact(left, right)
    else:
        assert actual == expected


def _buffer(route: str, *, device, action_dim: int, tick: int):
    if route == "unconfigured":
        return SequentialReplayBuffer(capacity=3, device=device)
    if route == "uniform":
        return SequentialReplayBuffer.for_replay(3, device, options=_UNIFORM, action_dim=action_dim, legality_mode="captured")
    assert route == "prioritized"
    return SequentialReplayBuffer.for_prioritized_replay(
        3,
        device,
        options=_PRIORITIZED,
        action_dim=action_dim,
        legality_mode="captured",
        alpha=0.6,
        beta=0.4,
        beta_annealing=True,
        beta_episode_horizon=100,
        completed_episodes=tick,
        rng=np.random.Generator(np.random.PCG64(9182)),
        origin="T14-explicit-transport-fixture",
    )


def _transport_rows(obs_dim: int, marker: int) -> dict:
    observations = torch.arange(3 * obs_dim, dtype=torch.float32).reshape(3, obs_dim) / 100 + marker
    return {
        "observations": observations,
        "actions": torch.tensor([0, 1, 0], dtype=torch.int64),
        "rewards": torch.tensor([1.0, 3.0, 7.0]) + marker,
        "next_observations": observations + 0.5,
        "dones": torch.tensor([False, False, True]),
    }


def _request() -> SequentialReplayRequest:
    return SequentialReplayRequest(3, 1, 3, _PRIORITIZED)


def _populate_prioritized(buffer, *, obs_dim: int, action_dim: int, marker: int, tick: int) -> None:
    masks = torch.zeros((3, action_dim), dtype=torch.bool)
    masks[0, 1], masks[1, 0] = True, True
    buffer.store_captured_episode(
        _transport_rows(obs_dim, marker), next_action_masks=masks, legality_recorded=torch.ones(3, dtype=torch.bool), collected_stage=0
    )
    batch = buffer.sample_batch(_request(), lineage=None)
    errors = torch.arange(1, 10, dtype=torch.float64).reshape(3, 3)
    buffer.update_priorities(batch.unit_ids, errors, loss_mask=batch.loss_mask)
    buffer.set_completed_episodes(tick)


def test_current_priority_transport_preserves_next_sample_and_priority_updates():
    source = _buffer("prioritized", device=torch.device("cpu"), action_dim=12, tick=17)
    _populate_prioritized(source, obs_dim=118, action_dim=12, marker=17, tick=17)
    current = source.serialize()
    assert current["format_version"] == SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
    assert current["replay_options"]["sequence_objective"] == {"type": "anchor_transition"}
    restored = _buffer("prioritized", device=torch.device("cpu"), action_dim=12, tick=17)
    restored.load_from_serialized(current, lineage=None)
    _exact(restored.serialize(), current)
    original_batch = source.sample_batch(_request(), lineage=None)
    restored_batch = restored.sample_batch(_request(), lineage=None)
    for field in ("unit_ids", "observations", "actions", "next_action_masks", "lengths", "legality_recorded", "loss_mask", "weights"):
        _exact(getattr(restored_batch, field), getattr(original_batch, field))
    for owner, batch in ((source, original_batch), (restored, restored_batch)):
        owner.update_priorities(batch.unit_ids, torch.ones((3, 3), dtype=torch.float64), loss_mask=batch.loss_mask)
    _exact(restored.serialize(), source.serialize())


def _relocate(checkpoint: dict, directory: Path, label: str) -> dict:
    written, moved = directory / f"{label}-written", directory / f"{label}-relocated"
    written.mkdir()
    moved.mkdir()
    original = written / "population.pt"
    torch.save(checkpoint, original)
    destination = moved / "population.pt"
    original.rename(destination)
    assert not original.exists() and destination.is_file()
    return torch.load(destination, map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def current_transport(tmp_path_factory):
    pack = tmp_path_factory.mktemp("recurrent-priority") / "pack"
    shutil.copytree(Path("configs/test/bac_remediation/recurrent"), pack, ignore=shutil.ignore_patterns(".compiled"))
    level = "L0_0_minimal"
    level_dir = pack / "levels" / level
    documents = read_level_documents(level_dir)
    documents["run"]["identity"]["worlds"] = 2
    learner = documents["learner"]
    learner["update"].update(train_frequency=1, sequence_length=3)
    learner["replay"].update(batch_size=2, min_size=2)
    with_priority(learner, alpha=0.6, beta=0.4, annealing=True, sampling_mode="independent_with_replacement")
    write_level_documents(level_dir, documents)
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    worlds = ("left", "right")
    source = build_compiled_parent(compiled, worlds, level_name=level)
    for batch in range(2):
        source.enter(batch=batch)
        for _ in range(3):
            step_named_actions(source, ("WAIT", "WAIT"))
        source.complete()
    assert source.population.training_step_counter > 0
    transport = source.completed_transport()
    replay = transport["population_state"]["replay_buffer"]
    assert replay["num_transitions"] == 12
    assert replay["priority_state"]["domains"]
    return compiled, worlds, transport


def test_recurrent_priority_checkpoint_relocates_and_resaves(current_transport, tmp_path):
    compiled, worlds, initial = current_transport
    incoming = initial
    for label in ("first", "second"):
        transport = _relocate(incoming, tmp_path, label)
        receiver = build_compiled_parent(compiled, worlds, level_name="L0_0_minimal")
        receiver.restore_completed(transport)
        incoming = receiver.completed_transport()
        _exact(incoming["population_state"], initial["population_state"])
    receiver.enter(batch=2)
    state = step_named_actions(receiver, ("WAIT", "WAIT"))
    assert torch.isfinite(state.observations).all()
    assert receiver.population.training_step_counter > initial["population_state"]["training_step_counter"]


def _corrupt(checkpoint: dict, defect: str) -> str:
    replay = checkpoint["replay_buffer"]
    priority = replay["priority_state"]
    domain = priority["domains"][0]
    if defect == "missing_priority_key":
        priority.pop("origin")
    elif defect == "extra_priority_key":
        priority["unknown"] = 1
    elif defect == "priority_version":
        priority["priority_state_version"] = True
    elif defect == "domain_cardinality":
        domain["priorities"] = domain["priorities"][:-1].clone()
    elif defect == "duplicate_handles":
        domain["unit_ids"][1] = domain["unit_ids"][0]
    elif defect == "wrong_context":
        domain["window_keys"][0, 2] += 99
    elif defect == "nonfinite_priority":
        domain["priorities"][0] = float("nan")
    elif defect == "epsilon_floor":
        domain["priorities"][0] = 0.0
    elif defect == "beta_tick":
        priority["beta"] = 0.99
    elif defect == "rng_codec":
        priority["rng"]["state"] = {}
    elif defect == "mask_geometry":
        replay["episodes"][0]["next_action_masks"] = replay["episodes"][0]["next_action_masks"][:, :-1].clone()
        return "mask|action|shape|geometry"
    elif defect == "row_geometry":
        replay["episodes"][0]["next_observations"] = replay["episodes"][0]["next_observations"][:, :-1].clone()
        return "observation|shape|dimension"
    elif defect == "whole_schema":
        checkpoint.pop("target_network")
        return "key|target_network"
    elif defect == "wrong_kind":
        replay["replay_kind"] = "prioritized"
        return "kind|replay|format"
    else:
        raise AssertionError(defect)
    return "priority|priorit|domain|window|unit|beta|rng|codec|origin"


@pytest.mark.parametrize(
    "defect",
    [
        "missing_priority_key",
        "extra_priority_key",
        "priority_version",
        "domain_cardinality",
        "duplicate_handles",
        "wrong_context",
        "nonfinite_priority",
        "epsilon_floor",
        "beta_tick",
        "rng_codec",
        "mask_geometry",
        "row_geometry",
        "whole_schema",
        "wrong_kind",
    ],
)
def test_native_malformed_priority_refuses_before_learned_mutation(current_transport, defect):
    compiled, worlds, original = current_transport
    incoming = copy.deepcopy(original)
    diagnostic = _corrupt(incoming["population_state"], defect)
    receiver = build_compiled_parent(compiled, worlds, level_name="L0_0_minimal")
    before = copy.deepcopy(receiver.population.get_checkpoint_state())
    incoming_before = copy.deepcopy(incoming)
    with pytest.raises(ValueError, match=diagnostic):
        receiver.restore_completed(incoming)
    _exact(receiver.population.get_checkpoint_state(), before)
    _exact(incoming, incoming_before)


@pytest.mark.parametrize("change", ["old_population", "priority_alpha", "priority_origin", "uniform", "old_replay"])
def test_incompatible_native_replay_refuses_atomically(current_transport, change):
    compiled, worlds, original = current_transport
    incoming = copy.deepcopy(original)
    pop = incoming["population_state"]
    replay = pop["replay_buffer"]
    if change == "old_population":
        pop["version"] = 6
    elif change == "priority_alpha":
        replay["priority_state"]["alpha"] = 0.9
    elif change == "priority_origin":
        replay["priority_state"]["origin"] = "different-owner"
    elif change == "uniform":
        del replay["priority_state"]
        replay["format_version"] = SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
    else:
        replay["format_version"] = 7
    receiver = build_compiled_parent(compiled, worlds, level_name="L0_0_minimal")
    before = copy.deepcopy(receiver.population.get_checkpoint_state())
    incoming_before = copy.deepcopy(incoming)
    with pytest.raises(ValueError, match="version|priorit|origin|alpha|sequential|replay|capacity|dimension"):
        receiver.restore_completed(incoming)
    _exact(receiver.population.get_checkpoint_state(), before)
    _exact(incoming, incoming_before)
