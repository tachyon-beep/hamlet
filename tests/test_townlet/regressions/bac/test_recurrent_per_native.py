"""Offline checkpoint classification and current native recurrent priority transport."""

from __future__ import annotations

import copy
import hashlib
import shutil
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import build_compiled_parent, step_named_actions
from townlet.config.bac_options import ReplayOptions
from townlet.training.historical_checkpoint import (
    APPROVAL_REFERENCE,
    HistoricalAccessPolicy,
    decode_historical_envelope,
    encode_historical_envelope,
    prepare_historical_envelope,
    resolve_historical_access,
)
from townlet.training.replay_contract import ReplayRequest
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer
from townlet.universe.compiler import UniverseCompiler

_DATA = Path(__file__).resolve().parents[2] / "fixtures" / "bac_sequence_current6"
_OPTIONS = {
    "sampling_mode": "successive_without_replacement",
    "uniform_sequence_adapter": "legacy_episode_length_with_replacement",
    "sequence_mode": "adaptive_prefix",
    "retention_mode": "transition_tail",
    "sequence_objective": "anchor_transition",
    "priority_reduction": "mean_abs",
}
_BASE_KEYS = {
    "replay_kind",
    "format_version",
    "capacity",
    "num_transitions",
    "episodes",
    "action_dim",
    "legality_mode",
    "replay_options",
    "next_episode_id",
    "next_transition_id",
    "historical_archives",
}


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


def _captured6(with_archive: bool) -> dict:
    name, digest = (
        ("sequence6-captured-with-sequence5-archive.pt", "0a40c2dbba0d64f804f91f1a5600994385777a660d4a40c851e7aa3111fa239b")
        if with_archive
        else ("sequence6-captured.pt", "02e19371fc3131db51a9569fc6d5175de5a11416e2d6cea075d441ebd8bc8434")
    )
    path = _DATA / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert set(state) == _BASE_KEYS and state["format_version"] == 6
    assert state["num_transitions"] == 3 and state["capacity"] == 3 and state["action_dim"] == 12
    assert [episode["transition_ids"].tolist() for episode in state["episodes"]] == [[3], [4, 5]]
    assert [episode["dones"].tolist() for episode in state["episodes"]] == [[False], [False, True]]
    _exact(state["replay_options"], _OPTIONS)
    assert sum(archive["archived_row_count"] for archive in state["historical_archives"]) == (34 if with_archive else 0)
    return state


def _buffer(route: str, *, device, action_dim: int, tick: int):
    if route == "unconfigured":
        return SequentialReplayBuffer(capacity=3, device=device)
    options = ReplayOptions.model_validate(_OPTIONS)
    if route == "uniform":
        return SequentialReplayBuffer.for_replay(3, device, options=options, action_dim=action_dim, legality_mode="captured")
    assert route == "prioritized"
    return SequentialReplayBuffer.for_prioritized_replay(
        3,
        device,
        options=options,
        action_dim=action_dim,
        legality_mode="captured",
        alpha=0.6,
        beta=0.4,
        beta_annealing=True,
        beta_vector_tick_horizon=100,
        current_vector_tick=tick,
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
        "rewards_extrinsic": torch.tensor([1.0, 2.0, 3.0]),
        "rewards_intrinsic": None,
        "rewards_shaping": torch.tensor([0.25, 0.5, 0.75]),
    }


def _request() -> ReplayRequest:
    return ReplayRequest(
        batch_size=3,
        sequence_length=3,
        min_transitions=1,
        sampling_mode="successive_without_replacement",
        sequence_mode="adaptive_prefix",
        sequence_objective="anchor_transition",
    )


def _populate_prioritized(buffer, *, obs_dim: int, action_dim: int, marker: int, tick: int) -> None:
    masks = torch.zeros((3, action_dim), dtype=torch.bool)
    masks[0, 1], masks[1, 0] = True, True
    buffer.store_captured_episode(
        _transport_rows(obs_dim, marker), next_action_masks=masks, legality_recorded=torch.ones(3, dtype=torch.bool)
    )
    batch = buffer.sample_batch(_request(), lineage=None)
    errors = torch.arange(1, 10, dtype=torch.float64).reshape(3, 3)
    buffer.update_priorities(batch.unit_ids, errors, loss_mask=batch.loss_mask)
    buffer.set_vector_tick(tick)


def _carrier(replay: dict, *, demo: int, population: int) -> dict:
    """HC classification carrier only; never a genuine native population checkpoint."""
    return {
        "version": demo,
        "action_dim": 12,
        "episode": 4,
        "completed_live_agent_steps": 9,
        "population_state": {"version": population, "total_steps": 17, "training_step_counter": 3, "replay_buffer": replay},
        "historical_archives": copy.deepcopy(replay.get("historical_archives", [])),
    }


def _policy(formats: dict, *, requested_mode: str) -> HistoricalAccessPolicy:
    legacy = formats["demo"] == 9
    effective = "inference" if requested_mode == "inference" else ("archived_history_fresh_episode" if legacy else "recorded_full_resume")
    return HistoricalAccessPolicy(
        source_formats=formats,
        requested_mode=requested_mode,
        effective_mode=effective,
        approval_reference=APPROVAL_REFERENCE if legacy else None,
        archived_row_count=0,
        active_retained_transitions=0,
        restored_clocks={"total_steps": 17},
        guarantees=(),
        legacy_identity_recipe="T14-policy-classification-only",
    )


@pytest.mark.parametrize(
    "demo,population,kind,replay",
    [
        (9, 6, "standard", 4),
        (9, 6, "prioritized", 4),
        (9, 6, "sequential", 5),
        (10, 7, "standard", 5),
        (10, 7, "prioritized", 5),
        (10, 7, "prioritized", 6),
        (10, 7, "sequential", 6),
        (10, 7, "sequential", 7),
    ],
)
@pytest.mark.parametrize("mode", ["auto", "inference"])
def test_hc_policy_preserves_exact_format_matrix(demo, population, kind, replay, mode):
    """Catches losing a preserved family or bypassing sequential7 at the policy gateway."""
    formats = {"demo": demo, "population": population, "replay": replay, "replay_kind": kind}
    before = copy.deepcopy(formats)
    policy = _policy(formats, requested_mode=mode)
    _exact(policy.source_formats, before)
    _exact(formats, before)
    formats["replay"] = 999
    _exact(policy.source_formats, before)


@pytest.mark.parametrize(
    "demo,population,kind,replay",
    [
        (10, 6, "sequential", 7),
        (9, 7, "sequential", 7),
        (9, 6, "sequential", 7),
        (10, 7, "sequential", 5),
        (10, 7, "sequential", 8),
        (10, 7, "unknown", 7),
        (10, 7, "standard", 7),
        (10, 7, "prioritized", 7),
        (10, 7, "sequential", True),
        (10, 7, "sequential", 7.0),
        (True, 7, "sequential", 7),
        (10, 7.0, "sequential", 7),
    ],
)
def test_hc_both_gateways_refuse_wrong_wrappers_and_versions(demo, population, kind, replay):
    """Catches relaxed exact-version types, kind mixing or rawPOP6 retag assumptions."""
    formats = {"demo": demo, "population": population, "replay": replay, "replay_kind": kind}
    carrier = _carrier(
        {"replay_kind": kind, "format_version": replay, "capacity": 3, "num_transitions": 0, "episodes": []},
        demo=demo,
        population=population,
    )
    before = copy.deepcopy(carrier)
    with pytest.raises(ValueError, match="format|version"):
        resolve_historical_access(carrier, requested_mode="auto")
    with pytest.raises(ValueError, match="format|version"):
        _policy(formats, requested_mode="auto")
    _exact(carrier, before)


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("with_archive", [False, True])
@pytest.mark.parametrize("mode", ["auto", "recorded_full_resume", "inference"])
def test_hc_current_sequences_prepare_owned_complete_state(version, with_archive, mode):
    """Catches either HC gateway omitting new7, PER state, masks, clocks or archives."""
    replay = _captured6(with_archive)
    if version == 7:
        buffer = _buffer("prioritized", device=torch.device("cpu"), action_dim=12, tick=17)
        buffer.load_from_serialized(replay, lineage=None)
        _populate_prioritized(buffer, obs_dim=118, action_dim=12, marker=17, tick=17)
        replay = buffer.serialize()
        assert replay["format_version"] == 7 and set(replay) == _BASE_KEYS | {"priority_state"}
    payload = _carrier(replay, demo=10, population=7)
    before = copy.deepcopy(payload)

    def legacy_validator_must_not_run(_payload):
        raise AssertionError("HC current preparation invoked the legacy-only validator")

    policy = resolve_historical_access(payload, requested_mode=mode)
    envelope = prepare_historical_envelope(payload, requested_mode=mode, validate_legacy=legacy_validator_must_not_run)
    assert policy.effective_mode == ("inference" if mode == "inference" else "recorded_full_resume")
    assert policy.active_retained_transitions == 3 and policy.archived_row_count == (34 if with_archive else 0)
    _exact(policy.restored_clocks, {"episode": 4, "completed_live_agent_steps": 9, "total_steps": 17, "training_step_counter": 3})
    _exact(asdict(envelope.policy), asdict(policy))
    _exact(envelope.available_learned_state, before)
    encoded = encode_historical_envelope(envelope)
    decoded = decode_historical_envelope(encoded)
    _exact(encode_historical_envelope(decoded), encoded)
    # Decoder invokes the independently reachable policy gateway too.
    corrupt = copy.deepcopy(encoded)
    corrupt["policy"]["source_formats"]["replay"] = 8
    with pytest.raises(ValueError, match="format|version"):
        decode_historical_envelope(corrupt)
    with pytest.raises(ValueError, match="current|captured"):
        resolve_historical_access(payload, requested_mode="archived_history_fresh_episode")
    with pytest.raises(ValueError, match="current|captured"):
        _policy(policy.source_formats, requested_mode="archived_history_fresh_episode")
    exposed = envelope.available_learned_state
    exposed["population_state"]["replay_buffer"]["episodes"][0]["observations"].fill_(-999)
    _exact(envelope.available_learned_state, before)
    _exact(payload, before)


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
    path = pack / "brain.yaml"
    brain = yaml.safe_load(path.read_text())
    brain["replay"].update(prioritized=True, priority_alpha=0.6, priority_beta=0.4, priority_beta_annealing=True)
    path.write_text(yaml.safe_dump(brain, sort_keys=False))
    level = "L0_0_minimal"
    path = pack / "levels" / level / "training.yaml"
    config = yaml.safe_load(path.read_text())
    training = config["training"]
    training["population"]["size"] = 2
    training["training_loop"].update(sequence_length=3, train_frequency=1)
    training["replay_buffer"].update(batch_size=2, min_size=2)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    compiled = UniverseCompiler().compile(pack, primary_level=level, use_cache=False)
    worlds = ("left", "right")
    source = build_compiled_parent(compiled, worlds)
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
        receiver = build_compiled_parent(compiled, worlds)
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
    receiver = build_compiled_parent(compiled, worlds)
    before = copy.deepcopy(receiver.population.get_checkpoint_state())
    incoming_before = copy.deepcopy(incoming)
    with pytest.raises(ValueError, match=diagnostic):
        receiver.restore_completed(incoming)
    _exact(receiver.population.get_checkpoint_state(), before)
    _exact(incoming, incoming_before)


@pytest.mark.parametrize("change", ["old_population", "priority_alpha", "priority_origin", "uniform", "old_geometry", "archived_geometry"])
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
        replay["format_version"] = 6
    else:
        pop["replay_buffer"] = _captured6(change == "archived_geometry")
    receiver = build_compiled_parent(compiled, worlds)
    before = copy.deepcopy(receiver.population.get_checkpoint_state())
    incoming_before = copy.deepcopy(incoming)
    with pytest.raises(ValueError, match="version|priorit|origin|alpha|sequential|replay|capacity|dimension"):
        receiver.restore_completed(incoming)
    _exact(receiver.population.get_checkpoint_state(), before)
    _exact(incoming, incoming_before)
