"""PW05 real private-bank controls; local other-role owners are NOT parent integration.

All helper code lives here. No fixture-source imports, introspection or copied
provider algorithms. The independent prerequisite must pass before missing-bank
failures count as RED. Actual ENV acceptance and actual issuer capabilities are
required even though the non-curiosity role owners below are cooperative doubles.
"""

from __future__ import annotations

import importlib
import importlib.util
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from townlet.config.exploration_policy import IntrinsicTransitionContext, ResolvedExplorationPolicy, resolve_exploration_policy
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.manual_physical import ManualPhysicalStepResult
from townlet.environment.vectorized_env import VectorizedHamletEnv, WorldReceiptIssuer
from townlet.exploration.provider_factory import make_backend, make_policy_selector
from townlet.exploration.world_curiosity_state import OwnedWorldBackend, WorldCuriosityDescriptor, WorldRNGState
from townlet.training.episode import EpisodeCompletion, LaneOutcome, freeze_lane_outcome
from townlet.universe.compiled import COMPILED_SCHEMA_VERSION
from townlet.universe.compiler import UniverseCompiler

FAMILIES = ("count_based", "rnd", "adaptive_rnd", "icm")
TRAINABLE = ("rnd", "adaptive_rnd", "icm")
WORLD_IDS = ("world0", "world1")
BANK_MODULE = "townlet.exploration.scoped_curiosity"


def _bank_type() -> type:
    # Explicit intended RED, after fixture construction, not an import error.
    assert importlib.util.find_spec(BANK_MODULE) is not None, "PW05 missing CuriosityBank implementation"
    module = importlib.import_module(BANK_MODULE)
    assert hasattr(module, "CuriosityBank"), "PW05 missing CuriosityBank public ABI"
    return module.CuriosityBank


def _equal(left: Any, right: Any) -> None:
    """Exact values including gradients/RNG/native trees, never approximate loss."""
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert (left.shape, left.dtype, left.device) == (right.shape, right.dtype, right.device)
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _equal(a, b)
    else:
        assert left == right


def _tensors(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        return [tensor for item in value.values() for tensor in _tensors(item)]
    if isinstance(value, (list, tuple)):
        return [tensor for item in value for tensor in _tensors(item)]
    return []


def _storage(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage().data_ptr()


def _descriptor(policy: ResolvedExplorationPolicy, ids: tuple[str, ...], width: int) -> WorldCuriosityDescriptor:
    return WorldCuriosityDescriptor.from_policy(policy, world_ids=ids, observation_dim=width, action_dim=2, training_seed=421)


def _owned(policy: ResolvedExplorationPolicy, descriptor: WorldCuriosityDescriptor, world_id: str) -> OwnedWorldBackend:
    rng = WorldRNGState.create(descriptor=descriptor, world_id=world_id, cuda_devices=())
    return OwnedWorldBackend.construct(
        rng=rng,
        factory=lambda candidate: make_backend(
            policy,
            world_id=world_id,
            obs_dim=descriptor.observation_dim,
            action_dim=descriptor.action_dim,
            device="cpu",
            rng=candidate,
            descriptor=descriptor,
        ),
    )


def _context(tick: int, active: tuple[bool, ...], width: int, other: float) -> IntrinsicTransitionContext:
    rows = len(active)
    predecessor = torch.arange(rows * width, dtype=torch.float32).reshape(rows, width) / 17 + tick / 11
    if width:
        predecessor[0] += other
    return IntrinsicTransitionContext(
        predecessor=predecessor,
        actions=torch.tensor([tick % 2] * rows, dtype=torch.int64),
        successor=predecessor + 0.125,
        active_on_entry=torch.tensor(active, dtype=torch.bool),
        vector_tick=tick,
    )


def _step(bank: Any, accepted: Any, context: IntrinsicTransitionContext) -> tuple[Any, Any, Any]:
    stamp = bank.prepare_step_stamp(
        accepted=accepted,
        world_ids=accepted.world_ids,
        active_on_entry=context.active_on_entry,
        vector_tick=context.vector_tick,
    )
    reward = bank.reward(context=context, stamp=stamp, accepted=accepted, update_stats=True)
    receipts = bank.admit_and_service(context=context, stamp=stamp, accepted=accepted)
    return stamp, reward, receipts


def _native(snapshot: dict[str, Any]) -> dict[str, Any]:
    return snapshot["backend"]["backend"] if snapshot["scope"] == "per_world" else snapshot["backend"]


def _rnd_native(state: dict[str, Any], family: str) -> dict[str, Any]:
    return state["rnd_state"] if family == "adaptive_rnd" else state


def _learned(state: dict[str, Any], family: str) -> list[torch.Tensor]:
    if family == "icm":
        return _tensors({key: state[key] for key in ("encoder", "inverse_model", "forward_model")})
    return _tensors(_rnd_native(state, family)["predictor_network"])


def _optimizer(state: dict[str, Any], family: str) -> dict[str, Any]:
    return _rnd_native(state, family)["optimizer"]


def _updates(state: dict[str, Any], family: str) -> int:
    if family == "icm":
        return state["counters"]["optimizer_updates"]
    return _rnd_native(state, family)["predictor_service"]["optimizer_updates"]


def _ownership(backend: Any, family: str) -> dict[str, Any]:
    """Read actual published provider objects; return scalars/data, never live objects."""
    result: dict[str, Any] = {"backend": id(backend)}
    if family not in TRAINABLE:
        result["native"] = backend.checkpoint_state()
        if family == "count_based":
            result["counts_container"] = id(backend._counts)  # Root-published actual OrderedDict.
        return result
    actual = backend.rnd if family == "adaptive_rnd" else backend
    models = (
        (actual.encoder, actual.inverse_model, actual.forward_model)
        if family == "icm"
        else (
            actual.fixed_network,
            actual.predictor_network,
        )
    )
    parameters = [parameter for model in models for parameter in model.parameters()]
    result.update(
        models=tuple(id(model) for model in models),
        parameters=tuple(id(parameter) for parameter in parameters),
        trainable_parameters=tuple(id(parameter) for parameter in parameters if parameter.requires_grad),
        storage=tuple(_storage(parameter) for parameter in parameters),
        optimizer=id(actual.optimizer),
        optimizer_parameters=tuple(id(parameter) for group in actual.optimizer.param_groups for parameter in group["params"]),
        gradient_storage=tuple(_storage(parameter.grad) for parameter in parameters if parameter.grad is not None),
        gradients=tuple(None if parameter.grad is None else parameter.grad.detach().clone() for parameter in parameters),
        moment_storage=tuple(_storage(tensor) for tensor in _tensors(actual.optimizer.state)),
        native=backend.checkpoint_state(),
    )
    if family in ("rnd", "adaptive_rnd"):
        result["queue"] = id(actual.obs_buffer)
        result["rms"] = id(actual.reward_rms)
    if family == "adaptive_rnd":
        result["history"] = id(backend.measure_history)
    return result


def _inspect(bank: Any, world_id: str, family: str) -> dict[str, Any]:
    # Owned callback is required: accessing live model objects outside custody is
    # deliberately avoided. _owners is the bank's test-visible private ID registry.
    return bank._owners[world_id].call(lambda backend, sources: _ownership(backend, family), lineage=None)


def _outcomes(accepted: Any, ids: tuple[str, ...], steps: int) -> tuple[LaneOutcome, ...]:
    return tuple(
        LaneOutcome(
            outcome=EpisodeCompletion(
                agent_idx=accepted.world_ids.index(world_id),
                terminal=None,
                reason="cap",
                survival_time=steps,
                final_observation=torch.ones(3),
                final_state=torch.ones(2),
            ),
            progress_measure="episode_length",
            progress_better="higher",
            progress_value=float(steps),
            batch_episode=accepted.batch_episode,
            planned_horizon=20,
            reward_total=1.0,
            reward_extrinsic=0.5,
            reward_intrinsic=0.5,
            reward_shaping=0.0,
            reward_adjustment=0.0,
            reward_composition=0.0,
            policy_entropy=0.2,
            world_id=world_id,
            world_episode_seq=accepted.world_episode_seqs[accepted.world_ids.index(world_id)],
        )
        for world_id in ids
    )


def _completion(bank: Any, accepted: Any, ids: tuple[str, ...], steps: int) -> Any:
    outcomes = _outcomes(accepted, ids, steps)
    return bank.prepare_completion(
        accepted=accepted,
        boundary_key=accepted.batch_episode,
        completion_content=_content(outcomes),
        outcomes=outcomes,
        participated_world_ids=ids,
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_private_models_moments_and_queues_do_not_alias(harness_factory: Any, family: str) -> None:
    first, second = harness_factory(family), harness_factory(family)
    for harness in (first, second):
        for tick in range(1, 8):
            _step(harness.bank, harness.accepted, _context(tick, (True, True), 3, 0.7))
    views = [_inspect(h.bank, world, family) for h in (first, second) for world in WORLD_IDS]
    for index, left in enumerate(views):
        for right in views[index + 1 :]:
            assert left["backend"] != right["backend"]
            if family == "count_based":
                assert left["counts_container"] != right["counts_container"]
            if family in TRAINABLE:
                for field in ("models", "parameters", "storage", "gradient_storage", "moment_storage"):
                    assert set(left[field]).isdisjoint(right[field]), field
                assert left["optimizer"] != right["optimizer"]
                assert len(left["optimizer_parameters"]) == len(left["trainable_parameters"])
                assert set(left["optimizer_parameters"]) == set(left["trainable_parameters"])
                for field in ("queue", "rms", "history"):
                    if field in left:
                        assert left[field] != right[field]
    snapshot = first.bank.snapshot_world(world_id="world1")
    before = deepcopy(snapshot)
    for tensor in _tensors(snapshot):
        if tensor.numel():
            tensor.zero_()
    _equal(first.bank.snapshot_world(world_id="world1"), before)
    if family not in TRAINABLE:
        assert "optimizer" not in _native(before)


@pytest.mark.parametrize(
    "family,flagship", [(family, False) for family in FAMILIES] + [pytest.param("adaptive_rnd", True, id="flagship-L1")]
)
def test_world1_updates_match_when_world0_activity_changes(harness_factory: Any, family: str, flagship: bool) -> None:
    first, second = harness_factory(family, flagship=flagship), harness_factory(family, flagship=flagship)
    before = _native(first.bank.snapshot_world(world_id="world1"))
    width = first.descriptor.observation_dim
    ticks = 2 * first.policy.predictor_batch_size if flagship else 9
    for tick in range(1, ticks + 1):
        _, left, _ = _step(first.bank, first.accepted, _context(tick, (True, True), width, 100.0))
        _, right, _ = _step(second.bank, second.accepted, _context(tick, (False, True), width, -100.0))
        _equal(left.raw[1], right.raw[1])
        _equal(left.scales[1], right.scales[1])
        _equal(first.bank.snapshot_world(world_id="world1"), second.bank.snapshot_world(world_id="world1"))
        if family in TRAINABLE:
            _equal(_inspect(first.bank, "world1", family)["gradients"], _inspect(second.bank, "world1", family)["gradients"])
    after = _native(first.bank.snapshot_world(world_id="world1"))
    if family in TRAINABLE:
        assert _updates(after, family) >= 2
        assert any(not torch.equal(a, b) for a, b in zip(_learned(before, family), _learned(after, family), strict=True))
        moments = _optimizer(after, family)["state"]
        assert moments and any(bool(value["exp_avg"].ne(0).any()) for value in moments.values())
        assert all(float(value["step"]) >= 2 for value in moments.values())


def test_shared_mode_retains_coupled_control(harness_factory: Any) -> None:
    first, second = harness_factory("count_based", scope="shared"), harness_factory("count_based", scope="shared")

    # Same successor bin for both worlds: active world0 must increment the same
    # actual shared Count dictionary before world1 is evaluated.
    def context(active: tuple[bool, bool]) -> IntrinsicTransitionContext:
        return IntrinsicTransitionContext(
            predecessor=torch.zeros(2, 3),
            actions=torch.zeros(2, dtype=torch.int64),
            successor=torch.ones(2, 3),
            active_on_entry=torch.tensor(active),
            vector_tick=1,
        )

    _, both, _ = _step(first.bank, first.accepted, context((True, True)))
    _, one, _ = _step(second.bank, second.accepted, context((False, True)))
    assert both.raw[1] < one.raw[1]
    assert both.raw[1] > 0
    assert both.scope == one.scope == "shared"


@pytest.mark.parametrize("family", FAMILIES)
def test_phase_retry_inactive_and_terminal_once(harness_factory: Any, family: str) -> None:
    harness = harness_factory(family)
    bank, accepted = harness.bank, harness.accepted
    context = _context(1, (True, False), 3, 0.0)
    stamp = bank.prepare_step_stamp(accepted=accepted, world_ids=WORLD_IDS, active_on_entry=context.active_on_entry, vector_tick=1)
    before = bank.snapshot_world(world_id="world0")
    with pytest.raises(ValueError):
        bank.admit_and_service(context=context, stamp=stamp, accepted=accepted)
    _equal(before, bank.snapshot_world(world_id="world0"))
    reward = bank.reward(context=context, stamp=stamp, accepted=accepted, update_stats=True)
    after_reward = bank.snapshot_world(world_id="world0")
    again = bank.reward(context=context, stamp=stamp, accepted=accepted, update_stats=True)
    _equal(reward.raw, again.raw)
    _equal(after_reward, bank.snapshot_world(world_id="world0"))
    changed = IntrinsicTransitionContext(
        predecessor=context.predecessor,
        actions=context.actions,
        successor=context.successor + 1,
        active_on_entry=context.active_on_entry,
        vector_tick=1,
    )
    with pytest.raises(ValueError):
        bank.reward(context=changed, stamp=stamp, accepted=accepted, update_stats=True)
    _equal(after_reward, bank.snapshot_world(world_id="world0"))
    bank.admit_and_service(context=context, stamp=stamp, accepted=accepted)
    settled = bank.snapshot_world(world_id="world0")
    bank.admit_and_service(context=context, stamp=stamp, accepted=accepted)
    _equal(settled, bank.snapshot_world(world_id="world0"))
    assert settled["cursor"]["eligible_seq"] == 1
    assert settled["cursor"]["cumulative_service_position"] == 1
    idle_before = bank.snapshot_world(world_id="world0")
    _, idle_reward, _ = _step(bank, accepted, _context(2, (False, False), 3, 0.0))
    idle_after = bank.snapshot_world(world_id="world0")
    _equal(idle_before["backend"], idle_after["backend"])
    _equal(idle_before["cursor"], idle_after["cursor"])
    assert torch.count_nonzero(idle_reward.raw) == 0
    assert torch.count_nonzero(idle_reward.scales) == 0
    assert reward.raw.shape == reward.scales.shape == (2,)
    assert torch.isfinite(reward.raw).all() and torch.isfinite(reward.scales).all()


@pytest.mark.parametrize("corruption", ("action", "width", "dtype", "tick", "eligibility", "token"))
def test_complete_batch_preflight_precedes_any_world_effect(harness_factory: Any, corruption: str) -> None:
    h = harness_factory("icm")
    good = _context(1, (True, True), 3, 0.0)
    stamp = h.bank.prepare_step_stamp(accepted=h.accepted, world_ids=WORLD_IDS, active_on_entry=good.active_on_entry, vector_tick=1)
    predecessor, actions, successor, active = good.predecessor, good.actions, good.successor, good.active_on_entry
    tick, accepted = 1, h.accepted
    if corruption == "action":
        actions[1] = 2
    elif corruption == "width":
        predecessor, successor = predecessor[:, :2], successor[:, :2]
    elif corruption == "dtype":
        predecessor, successor = predecessor.double(), successor.double()
    elif corruption == "tick":
        tick = 2
    elif corruption == "eligibility":
        active[1] = False
    else:
        accepted = replace(accepted)
    context = IntrinsicTransitionContext(
        predecessor=predecessor, actions=actions, successor=successor, active_on_entry=active, vector_tick=tick
    )
    before = tuple(h.bank.snapshot_world(world_id=world) for world in WORLD_IDS)
    with pytest.raises(ValueError):
        h.bank.reward(context=context, stamp=stamp, accepted=accepted, update_stats=True)
    for world, state in zip(WORLD_IDS, before, strict=True):
        _equal(state, h.bank.snapshot_world(world_id=world))


def test_reserved_tick_order_and_expired_events_refuse(harness_factory: Any) -> None:
    h = harness_factory("rnd")
    old_context = _context(1, (True, True), 3, 0.0)
    old_stamp, _, _ = _step(h.bank, h.accepted, old_context)
    _step(h.bank, h.accepted, _context(2, (True, True), 3, 0.0))
    before = h.bank.snapshot_world(world_id="world1")
    with pytest.raises(ValueError):
        h.bank.reward(context=old_context, stamp=old_stamp, accepted=h.accepted, update_stats=True)
    _equal(before, h.bank.snapshot_world(world_id="world1"))
    with pytest.raises(ValueError):
        h.bank.prepare_step_stamp(
            accepted=h.accepted, world_ids=tuple(reversed(WORLD_IDS)), active_on_entry=torch.ones(2, dtype=torch.bool), vector_tick=3
        )
    _equal(before, h.bank.snapshot_world(world_id="world1"))


@pytest.mark.parametrize("family", TRAINABLE)
def test_all_inactive_shared_call_does_not_service_pending_tail(harness_factory: Any, family: str) -> None:
    h = harness_factory(family, scope="shared")
    _step(h.bank, h.accepted, _context(1, (True, False), 3, 0.0))
    before = h.bank.snapshot_world(world_id="world1")
    native = _native(before)
    pending = native["pending"] if family == "icm" else _rnd_native(native, family)["predictor_service"]["pending_observations"]
    assert len(pending) == 1
    _, reward, receipts = _step(h.bank, h.accepted, _context(100, (False, False), 3, 100.0))
    assert receipts == ()
    assert not reward.raw.any()
    _equal(before["backend"], h.bank.snapshot_world(world_id="world1")["backend"])


def test_completion_preserves_nonempty_gradients_and_tail(harness_factory: Any) -> None:
    h = harness_factory("adaptive_rnd")
    for tick in range(1, 8):
        _step(h.bank, h.accepted, _context(tick, (True, True), 3, 0.0))
    before = {world: _inspect(h.bank, world, "adaptive_rnd") for world in WORLD_IDS}
    for value in before.values():
        assert any(gradient is not None and bool(gradient.ne(0).any()) for gradient in value["gradients"])
        assert value["native"]["rnd_state"]["predictor_service"]["pending_observations"].shape[0] > 0
    prepared = _completion(h.bank, h.accepted, WORLD_IDS, 7)
    assert _completion(h.bank, h.accepted, WORLD_IDS, 7) is prepared
    with pytest.raises(ValueError):
        _completion(h.bank, h.accepted, WORLD_IDS, 6)
    with pytest.raises((ValueError, RuntimeError)):
        h.bank.snapshot_world(world_id="world0")
    committed = h.bank.commit_completion(prepared=prepared)
    before_retry = h.bank.checkpoint_state()["completion"]["adaptive_before"]
    assert h.bank.commit_completion(prepared=prepared) is committed
    after_retry = h.bank.checkpoint_state()["completion"]["adaptive_before"]
    assert (
        before_retry
        == after_retry
        == {world: {"measure_history": [], "current_intrinsic_weight": h.bank.policy.initial_intrinsic_weight} for world in WORLD_IDS}
    )
    WorldReceiptIssuer.validate(committed, "dispositions", h.bank)
    assert committed.payload["dispositions"] == tuple((world, "completed") for world in WORLD_IDS)
    for world in WORLD_IDS:
        after = _inspect(h.bank, world, "adaptive_rnd")
        for field in (
            "models",
            "parameters",
            "storage",
            "optimizer",
            "optimizer_parameters",
            "gradient_storage",
            "moment_storage",
            "gradients",
            "queue",
            "rms",
        ):
            _equal(before[world][field], after[field])
        _equal(before[world]["native"]["rnd_state"], after["native"]["rnd_state"])
        assert after["native"]["measure_history"] == [7]


def test_completion_malformed_last_outcome_and_wrong_destination_refuse(harness_factory: Any) -> None:
    h, foreign = harness_factory("adaptive_rnd"), harness_factory("adaptive_rnd")
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    good = _outcomes(h.accepted, WORLD_IDS, 1)
    malformed = (good[0], replace(good[1], world_episode_seq=2))
    before = tuple(h.bank.snapshot_world(world_id=world) for world in WORLD_IDS)
    with pytest.raises(ValueError):
        h.bank.prepare_completion(
            accepted=h.accepted,
            boundary_key=h.accepted.batch_episode,
            completion_content=_content(malformed),
            outcomes=malformed,
            participated_world_ids=WORLD_IDS,
        )
    for world, state in zip(WORLD_IDS, before, strict=True):
        _equal(state, h.bank.snapshot_world(world_id=world))
    prepared = _completion(h.bank, h.accepted, WORLD_IDS, 1)
    with pytest.raises(ValueError):
        foreign.bank.commit_completion(prepared=prepared)
    h.bank.commit_completion(prepared=prepared)


def test_nonparticipant_retirement_does_not_invent_adaptive_history(harness_factory: Any) -> None:
    h = harness_factory("adaptive_rnd")
    _step(h.bank, h.accepted, _context(1, (False, True), 3, 0.0))
    receipt = h.bank.commit_completion(prepared=_completion(h.bank, h.accepted, ("world1",), 1))
    assert receipt.payload["dispositions"] == (("world0", "retired_nonparticipating"), ("world1", "completed"))
    assert _native(h.bank.snapshot_world(world_id="world0"))["measure_history"] == []
    assert _native(h.bank.snapshot_world(world_id="world1"))["measure_history"] == [1]


def test_initial_snapshot_has_no_fabricated_event(harness_factory: Any) -> None:
    h = harness_factory("count_based", begin=False)
    state = h.bank.snapshot_world(world_id="world0")
    assert state["accepted_identity"] is None
    assert state["phase_cache"] == {}
    assert state["pending_step"] is None
    assert state["cursor"] == {
        "accepted_episode_seq": 0,
        "eligible_seq": 0,
        "cumulative_service_position": 0,
        "participated": False,
        "disposition": None,
    }


def test_empty_evidence_and_conservative_quarantine(harness_factory: Any) -> None:
    h = harness_factory("adaptive_rnd")
    before = tuple(h.bank.snapshot_world(world_id=world) for world in WORLD_IDS)
    for _ in range(2):
        receipt = h.bank.prepare_empty_episode_evidence(accepted=h.accepted)
        WorldReceiptIssuer.validate(receipt, "empty_episode", h.bank)
        assert set(receipt.payload) == {"accepted", "participated_world_ids", "events"}
        assert receipt.payload["accepted"] is h.accepted
        assert receipt.payload["participated_world_ids"] == receipt.payload["events"] == ()
        for world, state in zip(WORLD_IDS, before, strict=True):
            _equal(state, h.bank.snapshot_world(world_id=world))
    abandonment = h.env.abandon_episode(accepted=h.accepted, reason="empty_participation")
    assert abandonment.kind == "abandonment"
    h.bank.quarantine_episode(accepted=h.accepted, reason="empty_participation")
    h.bank.quarantine_episode(accepted=h.accepted, reason="empty_participation")
    with pytest.raises(ValueError):
        h.bank.quarantine_episode(accepted=h.accepted, reason="runtime_failure")
    with pytest.raises((ValueError, RuntimeError)):
        h.bank.snapshot_world(world_id="world0")
    with pytest.raises((ValueError, RuntimeError)):
        _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))


def test_quarantine_prevents_pending_completion_publication(harness_factory: Any) -> None:
    h = harness_factory("adaptive_rnd")
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    prepared = _completion(h.bank, h.accepted, WORLD_IDS, 1)
    h.bank.quarantine_episode(accepted=h.accepted, reason="runtime_failure")
    with pytest.raises((ValueError, RuntimeError)):
        h.bank.commit_completion(prepared=prepared)


def test_allocation_report_can_refuse_before_constructor(harness_factory: Any, monkeypatch: Any) -> None:
    cls = _bank_type()
    h = harness_factory("rnd", begin=False)
    reports: list[Any] = []

    def refuse(report: Any) -> None:
        reports.append(report)
        raise ValueError("allocation admission refused")

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("provider allocated before allocation admission")

    monkeypatch.setattr(importlib.import_module(BANK_MODULE), "make_backend", forbidden)
    with pytest.raises(ValueError, match="allocation admission refused"):
        cls(
            policy=h.policy,
            descriptor=h.descriptor,
            device="cpu",
            validate_accepted_episode=h.env.validate_accepted_episode,
            issuer_factory=lambda owner: WorldReceiptIssuer(owner=owner),
            report_allocation=refuse,
        )
    assert len(reports) == 1
    report = reports[0]
    assert report.operation == "construct" and report.scope == "per_world"
    assert report.world_count == report.instance_count == 2
    assert report.known_tensor_bytes > 0
    assert report.unknown_components and report.assumptions


def test_completion_allocation_refusal_leaves_provider_untouched(harness_factory: Any) -> None:
    reports: list[Any] = []

    def admission(report: Any) -> None:
        reports.append(report)
        if report.operation == "complete":
            raise ValueError("completion allocation refused")

    h = harness_factory("adaptive_rnd", report_allocation=admission)
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    before = tuple(h.bank.snapshot_world(world_id=world) for world in WORLD_IDS)
    with pytest.raises(ValueError, match="completion allocation refused"):
        _completion(h.bank, h.accepted, WORLD_IDS, 1)
    assert reports[-1].operation == "complete"
    for world, state in zip(WORLD_IDS, before, strict=True):
        _equal(state, h.bank.snapshot_world(world_id=world))


def _content(outcomes: tuple[LaneOutcome, ...]) -> tuple[tuple[str, str], ...]:
    frozen = tuple(freeze_lane_outcome(outcome) for outcome in outcomes)
    return tuple((item.payload.hex(), item.fingerprint) for item in frozen)


class _LocalRole:
    """Cooperative interface fixture, not a production parent/population owner."""

    def __init__(self) -> None:
        self.issuer = WorldReceiptIssuer(owner=self)
        self.accepted: Any = None
        self.participants: tuple[str, ...] = ()

    def receipt(self, kind: str, **payload: Any) -> Any:
        return self.issuer.issue(kind=kind, payload=payload)

    def activation(self, accepted: Any) -> Any:
        self.accepted, self.participants = accepted, ()
        return self.receipt("activation", accepted=accepted)

    def prepare_empty_episode_evidence(self, *, accepted: Any) -> Any:
        assert accepted is self.accepted and self.participants == ()
        return self.receipt("empty_episode", accepted=accepted, participated_world_ids=(), events=())


@pytest.fixture(scope="module")
def compiled() -> Any:
    result = UniverseCompiler().compile(Path(__file__).resolve().parents[4] / "configs/test/token_set_smoke", use_cache=False)
    assert result.to_dict()["compiled_schema_version"] == COMPILED_SCHEMA_VERSION
    assert isinstance(result.exploration_policy_for_level("L0_test"), ResolvedExplorationPolicy)
    return result


def _policy(compiled: Any, family: str, scope: str) -> ResolvedExplorationPolicy:
    level = compiled.get_level("L0_test")
    return resolve_exploration_policy(
        declare_intrinsic(family, scope=scope),
        behaviour=level.learner.behaviour,
        worlds=level.run.identity.worlds,
        progress_measure="episode_length",
        progress_better="higher",
    )


def _env(compiled: Any, ids: tuple[str, ...], *, level_name: str = "L0_test", seed: int = 421) -> Any:
    return VectorizedHamletEnv(
        universe=compiled,
        level_name=level_name,
        num_agents=len(ids),
        device="cpu",
        world_roster=WorldRosterDeclaration.from_dict({"schema": "world-roster-v1", "world_ids": list(ids)}),
        training_seed=seed,
        lane_world_ids=ids,
    )


def _bind(env: Any, curiosity: Any, population: Any, boundary: Any) -> Any:
    roles = {role: boundary for role in ("curriculum", "exploration", "network", "optimizer", "scheduler", "replay", "selection")}
    roles.update(curiosity=curiosity, population=population)
    return env.bind_boundary_authority(owner=boundary, role_owners=roles)


class _Harness:
    def __init__(
        self, compiled: Any, family: str, scope: str, begin: bool, report: Any, ids: tuple[str, ...], width: int, *, flagship: bool = False
    ):
        if flagship:
            level = compiled.get_level("L1_full_observability")
            self.policy = compiled.exploration_policy_for_level("L1_full_observability")
            assert self.policy.strategy == family and self.policy.curiosity_scope == scope
            self.env = _env(compiled, ids, level_name="L1_full_observability", seed=level.run.identity.seed)
            self.descriptor = WorldCuriosityDescriptor.from_policy(
                self.policy,
                world_ids=ids,
                observation_dim=self.env.observation_dim,
                action_dim=self.env.action_dim,
                training_seed=level.run.identity.seed,
            )
        else:
            self.env = _env(compiled, ids)
            self.policy = _policy(compiled, family, scope)
            self.descriptor = _descriptor(self.policy, ids, width)
        self.reports: list[Any] = []
        self.bank = _bank_type()(
            policy=self.policy,
            descriptor=self.descriptor,
            device="cpu",
            validate_accepted_episode=self.env.validate_accepted_episode,
            issuer_factory=lambda owner: WorldReceiptIssuer(owner=owner),
            report_allocation=self.reports.append if report is None else report,
        )
        self.population, self.boundary = _LocalRole(), _LocalRole()
        self.authority = _bind(self.env, self.bank, self.population, self.boundary)
        self.manual = self.env.bind_manual_execution(population_owner=self.population)
        self.release = self.env.install_boundary_release(self.authority.bootstrap())
        self.accepted: Any = None
        if begin:
            self.begin(0)

    def begin(self, batch: int) -> None:
        reservation = self.env.prepare_episode(batch_episode=batch, release=self.release, practice_stage=0)
        self.env.validate_episode_reservation(reservation)
        record = self.env.reset(reservation=reservation)
        self.accepted = record.accepted
        self.env.validate_accepted_episode(accepted=self.accepted)
        activation = self.bank.begin_episode(accepted=self.accepted)
        WorldReceiptIssuer.validate(activation, "activation", self.bank)
        self.env.activate_episode(
            accepted=self.accepted, population_receipt=self.population.activation(self.accepted), curiosity_receipt=activation
        )

    def physical_step(self) -> ManualPhysicalStepResult:
        actions = self.env.get_action_masks().to(torch.int64).argmax(dim=1)
        return self.manual.step(accepted=self.accepted, actions=actions)

    def close_and_begin(self, steps: int, world0_steps: int | None = None) -> None:
        participants = tuple(world for world, count in zip(self.env.world_ids, self.env.step_counts.tolist(), strict=True) if count > 0)
        self.population.participants = participants
        outcomes = _outcomes(self.accepted, participants, steps)
        if world0_steps is not None:
            outcomes = tuple(
                (
                    replace(event, outcome=replace(event.outcome, survival_time=world0_steps), progress_value=float(world0_steps))
                    if event.world_id == "world0"
                    else event
                )
                for event in outcomes
            )
        content = _content(outcomes)
        prepared = self.bank.prepare_completion(
            accepted=self.accepted,
            boundary_key=self.accepted.batch_episode,
            completion_content=content,
            outcomes=outcomes,
            participated_world_ids=participants,
        )
        closing = self.env.prepare_episode_close(
            accepted=self.accepted,
            boundary_key=self.accepted.batch_episode,
            completion_content=content,
            participated_world_ids=participants,
            dispositions=prepared.prepared_receipt,
        )
        self.env.freeze_episode_close(closing)
        committed = self.bank.commit_completion(prepared=prepared)
        closure = self.env.close_episode(closing, dispositions=committed)
        fields = dict(accepted=self.accepted, boundary_key=self.accepted.batch_episode, completion_content=content)
        children = {
            kind: (self.population if kind == "population_commit_receipt" else self.boundary).receipt(kind, **fields)
            for kind in (
                "curriculum_receipt",
                "exploration_receipt",
                "epsilon_install_receipt",
                "population_commit_receipt",
                "selection_sync_receipt",
            )
        }
        effects = self.boundary.receipt(
            "boundary_effects",
            batch_episode=self.accepted.batch_episode,
            accepted_identity=self.accepted,
            completion_content=content,
            retirement_receipt=committed,
            **children,
        )
        self.last_completion_content = content
        self.last_completion_receipt = committed
        _equal(committed.payload["completion_content"], content)
        self.release = self.env.install_boundary_release(self.authority.completed(closure=closure, effects=effects))
        self.begin(self.accepted.batch_episode + 1)


@pytest.fixture(scope="module")
def compiled_flagship() -> Any:
    return UniverseCompiler().compile(
        Path(__file__).resolve().parents[4] / "configs/default_curriculum",
        use_cache=False,
    )


@pytest.fixture
def harness_factory(compiled: Any, compiled_flagship: Any) -> Any:
    def make(
        family: str,
        *,
        scope: str = "per_world",
        begin: bool = True,
        report_allocation: Any = None,
        ids: tuple[str, ...] = WORLD_IDS,
        width: int = 3,
        flagship: bool = False,
    ) -> _Harness:
        if flagship:
            return _Harness(compiled_flagship, family, scope, begin, report_allocation, ids, width, flagship=True)
        return _Harness(compiled, family, scope, begin, report_allocation, ids, width)

    return make


@pytest.mark.parametrize("family", FAMILIES)
def test_pristine_current_producer_and_env_fixture_control(compiled: Any, family: str) -> None:
    """Independent positive: no BANK import or _bank_type lookup whatsoever."""
    policy = _policy(compiled, family, "per_world")
    descriptor = _descriptor(policy, WORLD_IDS, 3)
    owner = _owned(policy, descriptor, "world1")
    snapshot = owner.snapshot(lineage=None)
    assert snapshot["healthy"] is True and snapshot["rng"]["world_id"] == "world1"
    selector = make_policy_selector(policy)
    assert owner.call(lambda backend, sources: id(backend), lineage=None) != id(selector)
    env = _env(compiled, WORLD_IDS)
    curiosity, population, boundary = _LocalRole(), _LocalRole(), _LocalRole()
    authority = _bind(env, curiosity, population, boundary)
    manual = env.bind_manual_execution(population_owner=population)
    release = env.install_boundary_release(authority.bootstrap())
    reservation = env.prepare_episode(batch_episode=0, release=release, practice_stage=0)
    env.validate_episode_reservation(reservation)
    reset = env.reset(reservation=reservation)
    accepted = reset.accepted
    assert accepted.world_ids == WORLD_IDS and accepted.world_episode_seqs == (1, 1)
    assert env.validate_accepted_episode(accepted=accepted) is None
    with pytest.raises(ValueError):
        env.validate_accepted_episode(accepted=replace(accepted))
    activation = curiosity.activation(accepted)
    WorldReceiptIssuer.validate(activation, "activation", curiosity)
    env.activate_episode(accepted=accepted, population_receipt=population.activation(accepted), curiosity_receipt=activation)
    actions = env.get_action_masks().to(torch.int64).argmax(dim=1)
    vector = manual.step(accepted=accepted, actions=actions)
    assert vector.observations.shape[0] == vector.rewards.shape[0] == vector.dones.shape[0] == 2
    assert bool((env.step_counts > 0).all())
    assert isinstance(vector.info, dict)


@pytest.mark.parametrize("family", TRAINABLE)
def test_ordinary_episode_preserves_learning_rng_and_cumulative_clock(harness_factory: Any, family: str) -> None:
    h = harness_factory(family)
    for tick in range(1, 8):
        _step(h.bank, h.accepted, _context(tick, (True, True), 3, 0.0))
    # Real ENV participation is required for its close permission; these legal
    # actions are a lifecycle control, not a claim of synthetic context routing.
    h.physical_step()
    previous = h.accepted
    before = h.bank.snapshot_world(world_id="world1")
    h.close_and_begin(7)
    after = h.bank.snapshot_world(world_id="world1")
    assert after["cursor"]["eligible_seq"] == 0
    assert after["cursor"]["cumulative_service_position"] == before["cursor"]["cumulative_service_position"]
    _equal(before["backend"]["rng"], after["backend"]["rng"])
    _equal(_rnd_native(_native(before), family), _rnd_native(_native(after), family))
    with pytest.raises(ValueError):
        h.env.validate_accepted_episode(accepted=previous)
    _step(h.bank, h.accepted, _context(100, (False, True), 3, 0.0))
    assert h.bank.snapshot_world(world_id="world1")["cursor"]["cumulative_service_position"] == 8


@pytest.mark.parametrize("family,width", (("count_based", 3),))
def test_supported_geometry_positive(harness_factory: Any, family: str, width: int) -> None:
    h = harness_factory(family, width=width)
    _, reward, _ = _step(h.bank, h.accepted, _context(1, (True, True), width, 0.0))
    assert reward.raw.shape == (2,) and torch.isfinite(reward.raw).all()


def test_count_zero_width_refuses_before_any_provider_call(harness_factory: Any, monkeypatch: Any) -> None:
    _bank_type()
    called: list[bool] = []

    def forbidden(*args: Any, **kwargs: Any) -> None:
        called.append(True)
        pytest.fail("Count D0 reached provider allocation")

    monkeypatch.setattr(importlib.import_module(BANK_MODULE), "make_backend", forbidden)
    with pytest.raises(ValueError):
        harness_factory("count_based", width=0)
    assert called == []


@pytest.mark.parametrize("family", ("none", *FAMILIES))
def test_shared_real_family_and_aggregate_receipt(harness_factory: Any, family: str) -> None:
    h = harness_factory(family, scope="shared")
    for tick in range(1, 5):
        _, reward, receipts = _step(h.bank, h.accepted, _context(tick, (True, True), 3, 0.0))
        assert len(receipts) == 1 and receipts[0].world_id is None
        assert receipts[0].scope == reward.scope == "shared"
    state = _native(h.bank.snapshot_world(world_id="world1"))
    if family in TRAINABLE:
        assert _updates(state, family) >= 2
        assert any(bool(item["exp_avg"].ne(0).any()) for item in _optimizer(state, family)["state"].values())


@pytest.mark.parametrize("family", FAMILIES)
def test_exact_id_not_row_or_spectator_controls_private_state(harness_factory: Any, family: str) -> None:
    first = harness_factory(family)
    second = harness_factory(family, ids=("spectator", "world1", "world0"))
    third = harness_factory(family, ids=("world1", "world0"))
    for tick in range(1, 8):
        outputs = []
        for h in (first, second, third):
            rows = len(h.accepted.world_ids)
            predecessor = torch.full((rows, 3), 99.0)
            index = h.accepted.world_ids.index("world1")
            predecessor[index] = torch.tensor([0.1, 0.2, 0.3]) + tick / 11
            active = torch.zeros(rows, dtype=torch.bool)
            active[index] = True
            context = IntrinsicTransitionContext(
                predecessor=predecessor,
                actions=torch.full((rows,), tick % 2, dtype=torch.int64),
                successor=predecessor + 0.125,
                active_on_entry=active,
                vector_tick=tick,
            )
            _, reward, _ = _step(h.bank, h.accepted, context)
            outputs.append((reward.raw[index], reward.scales[index], h.bank.snapshot_world(world_id="world1")))
        for raw, scale, snapshot in outputs[1:]:
            _equal(outputs[0][0], raw)
            _equal(outputs[0][1], scale)
            _equal(_private_domain(outputs[0][2], allowed_ticks=None), _private_domain(snapshot, allowed_ticks=None))


def test_adaptive_real_history_weight_and_per_row_scale(harness_factory: Any) -> None:
    first, second = harness_factory("adaptive_rnd"), harness_factory("adaptive_rnd")
    for episode in range(10):
        for h, other_survival in ((first, 1), (second, 12)):
            _step(h.bank, h.accepted, _context(episode + 1, (True, True), 3, float(other_survival)))
            h.physical_step()
            h.close_and_begin(7, world0_steps=other_survival)
        _equal(
            _private_domain(first.bank.snapshot_world(world_id="world1"), allowed_ticks=None),
            _private_domain(second.bank.snapshot_world(world_id="world1"), allowed_ticks=None),
        )
        assert first.last_completion_content != second.last_completion_content
        _equal(first.last_completion_receipt.payload["completion_content"], first.last_completion_content)
        _equal(second.last_completion_receipt.payload["completion_content"], second.last_completion_content)
    snapshots = {world: _native(first.bank.snapshot_world(world_id=world)) for world in WORLD_IDS}
    assert snapshots["world1"]["measure_history"] == [7] * 10
    assert snapshots["world0"]["measure_history"] == [1] * 10
    assert snapshots["world1"]["current_intrinsic_weight"] < snapshots["world1"]["initial_intrinsic_weight"]
    _, reward, _ = _step(first.bank, first.accepted, _context(100, (True, True), 3, 0.0))
    assert reward.scales[1].item() == pytest.approx(snapshots["world1"]["current_intrinsic_weight"])
    assert reward.scales[0] > reward.scales[1]
    assert reward.scales.shape == (2,)


@pytest.mark.parametrize("mutation", ("payload", "fingerprint", "order"))
def test_completion_content_is_full_canonical_outcome_not_just_hash(harness_factory: Any, mutation: str) -> None:
    h = harness_factory("adaptive_rnd")
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    outcomes = _outcomes(h.accepted, WORLD_IDS, 1)
    content = list(_content(outcomes))
    if mutation == "payload":
        event = outcomes[-1]
        altered = replace(event, reward_total=event.reward_total + 8.0, reward_extrinsic=event.reward_extrinsic + 8.0)
        content[-1] = (_content((altered,))[0][0], content[-1][1])
    elif mutation == "fingerprint":
        content[-1] = (content[-1][0], "0" * 64)
    else:
        content.reverse()
    before = tuple(h.bank.snapshot_world(world_id=world) for world in WORLD_IDS)
    with pytest.raises(ValueError):
        h.bank.prepare_completion(
            accepted=h.accepted,
            boundary_key=h.accepted.batch_episode,
            completion_content=tuple(content),
            outcomes=outcomes,
            participated_world_ids=WORLD_IDS,
        )
    for world, state in zip(WORLD_IDS, before, strict=True):
        _equal(state, h.bank.snapshot_world(world_id=world))


def _private_domain(snapshot: dict[str, Any], *, allowed_ticks: set[int] | None) -> dict[str, Any]:
    """Compare EVERY world-local field; check separate roster/binding provenance.

    Snapshot caches are explicitly world-local. Whole-bank completion correlation
    is asserted on actual receipts, never hidden in a local learned-state cache.
    Only reserved global ticks in cache/pending metadata may be normalized, and
    only for the deliberately different-tick differential.
    """
    result = deepcopy(snapshot)
    descriptor = WorldCuriosityDescriptor.from_dict(result.pop("descriptor"))
    world = result["world_id"]
    assert world in descriptor.world_ids
    result["stable_descriptor"] = {
        key: value
        for key, value in descriptor.to_dict().items()
        if key not in ("world_ids", "canonical_world_ids", "world_binding_hash", "seeds")
    }
    result["world_seeds"] = dict(descriptor.seeds[world])
    binding = result.pop("accepted_identity")
    if binding is None:
        result["accepted_world_identity"] = None
    else:
        assert len(binding["world_ids"]) == len(binding["world_episode_seqs"])
        assert len(set(binding["world_ids"])) == len(binding["world_ids"])
        index = binding["world_ids"].index(world)
        assert binding["world_episode_seqs"][index] == result["cursor"]["accepted_episode_seq"]
        result["accepted_world_identity"] = (binding["batch_episode"], world, binding["world_episode_seqs"][index])

    def provenance(value: Any) -> Any:
        if isinstance(value, dict):
            owned = {}
            for key, item in value.items():
                if key == "vector_tick" and allowed_ticks is not None:
                    assert type(item) is int and item in allowed_ticks
                    owned[key] = "explicit-global-provenance"
                else:
                    owned[key] = provenance(item)
            return owned
        if isinstance(value, tuple):
            return tuple(provenance(item) for item in value)
        if isinstance(value, list):
            return [provenance(item) for item in value]
        return value

    # Do not omit absent, pending, completion or retry data: all keys remain.
    result["phase_cache"] = provenance(result["phase_cache"])
    result["pending_step"] = provenance(result["pending_step"])
    return result


def test_private_count_same_bin_and_owned_container_mutation(harness_factory: Any) -> None:
    first, second = harness_factory("count_based"), harness_factory("count_based")
    context = IntrinsicTransitionContext(
        predecessor=torch.zeros(2, 3),
        actions=torch.zeros(2, dtype=torch.int64),
        successor=torch.ones(2, 3),
        active_on_entry=torch.ones(2, dtype=torch.bool),
        vector_tick=1,
    )
    _, reward, _ = _step(first.bank, first.accepted, context)
    assert reward.raw.tolist() == [1.0, 1.0]  # Same bins, distinct real dictionaries.
    untouched = second.bank.snapshot_world(world_id="world1")
    before = {world: first.bank.snapshot_world(world_id=world) for world in WORLD_IDS}
    modified = first.bank.snapshot_world(world_id="world0")
    native = _native(modified)
    assert native["counts"] and native["lru"]
    native["counts"].clear()
    native["lru"].clear()
    for world in WORLD_IDS:
        _equal(before[world], first.bank.snapshot_world(world_id=world))
    _equal(untouched, second.bank.snapshot_world(world_id="world1"))
    _, next_reward, _ = _step(
        first.bank,
        first.accepted,
        IntrinsicTransitionContext(
            predecessor=context.predecessor,
            actions=context.actions,
            successor=context.successor,
            active_on_entry=torch.tensor([False, True]),
            vector_tick=2,
        ),
    )
    assert next_reward.raw[1].item() == pytest.approx(2**-0.5)
    _equal(before["world0"]["backend"], first.bank.snapshot_world(world_id="world0")["backend"])


@pytest.mark.parametrize("family", FAMILIES)
def test_private_idle_ticks_do_not_change_local_updates_or_retry_cache(harness_factory: Any, family: str) -> None:
    first, second = harness_factory(family), harness_factory(family)
    initial = _native(first.bank.snapshot_world(world_id="world1"))
    for local in range(1, 10):
        for offset, active in ((-2, (True, False)), (-1, (False, False))):
            _step(second.bank, second.accepted, _context(local * 10 + offset, active, 3, 99.0))
        results = []
        for h, tick in ((first, local), (second, local * 10)):
            predecessor = torch.full((2, 3), local / 13, dtype=torch.float32)
            context = IntrinsicTransitionContext(
                predecessor=predecessor,
                actions=torch.full((2,), local % 2, dtype=torch.int64),
                successor=predecessor + 0.2,
                active_on_entry=torch.tensor([False, True]),
                vector_tick=tick,
            )
            stamp, reward, _ = _step(h.bank, h.accepted, context)
            before_retry = h.bank.snapshot_world(world_id="world1")
            replay = h.bank.reward(context=context, stamp=stamp, accepted=h.accepted, update_stats=True)
            h.bank.admit_and_service(context=context, stamp=stamp, accepted=h.accepted)
            _equal(reward.raw, replay.raw)
            _equal(before_retry, h.bank.snapshot_world(world_id="world1"))
            results.append((reward, _private_domain(before_retry, allowed_ticks={tick})))
        _equal(results[0][0].raw[1], results[1][0].raw[1])
        _equal(results[0][0].scales[1], results[1][0].scales[1])
        _equal(results[0][1], results[1][1])
    final = _native(first.bank.snapshot_world(world_id="world1"))
    if family in TRAINABLE:
        assert _updates(final, family) >= 2
        assert any(not torch.equal(a, b) for a, b in zip(_learned(initial, family), _learned(final, family), strict=True))
        assert any(bool(item["exp_avg"].ne(0).any()) for item in _optimizer(final, family)["state"].values())


def _seed_numeric_prefix(backend: Any, sources: Any) -> None:
    # Synthetic VALID learned prefix via real algorithm; not nine ENV episodes.
    for _ in range(9):
        backend.update_on_episode_end(1e200)


def test_pristine_adaptive_numeric_refusal_control(compiled: Any) -> None:
    policy = _policy(compiled, "adaptive_rnd", "per_world")
    owner = _owned(policy, _descriptor(policy, WORLD_IDS, 3), "world1")
    owner.call(_seed_numeric_prefix, lineage=None)
    state = owner.snapshot(lineage=None)
    owner.call(lambda backend, sources: backend.validate_state(state["backend"]), lineage=None)

    def candidate(backend: Any, sources: Any) -> bool:
        from copy import copy

        other = copy(backend)
        other.measure_history = list(backend.measure_history)
        with pytest.raises(ValueError):
            other.update_on_episode_end(1)
        return True

    assert owner.call(candidate, lineage=None) is True
    _equal(state, owner.snapshot(lineage=None))


def test_expected_numeric_completion_refusal_only_advances_observation_revision(harness_factory: Any) -> None:
    h = harness_factory("adaptive_rnd")
    h.bank._owners["world1"].call(_seed_numeric_prefix, lineage=None)
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    before = {world: h.bank.snapshot_world(world_id=world) for world in WORLD_IDS}
    revision = h.bank.mutation_revision
    with pytest.raises(ValueError):
        _completion(h.bank, h.accepted, WORLD_IDS, 1)
    assert h.bank.mutation_revision == revision + 1
    for world in WORLD_IDS:
        _equal(before[world], h.bank.snapshot_world(world_id=world))
    # A genuine subsequent local operation proves neither owner nor bank was
    # falsely quarantined by expected off-side arithmetic refusal.
    _step(h.bank, h.accepted, _context(2, (True, True), 3, 0.0))


def test_unexpected_callback_failure_quarantines_earlier_success_and_replay(harness_factory: Any) -> None:
    h = harness_factory("rnd")
    old_context = _context(1, (True, True), 3, 0.0)
    old_stamp, _, _ = _step(h.bank, h.accepted, old_context)
    calls: list[str] = []

    def inject(backend: Any, sources: Any) -> None:
        def fail(*args: Any, **kwargs: Any) -> None:
            calls.append("world1")
            raise RuntimeError("injected real owned reward operation failure")

        backend.compute_intrinsic_rewards = fail

    h.bank._owners["world1"].call(inject, lineage=None)
    before = h.bank.snapshot_world(world_id="world0")
    context = _context(2, (True, True), 3, 0.0)
    stamp = h.bank.prepare_step_stamp(accepted=h.accepted, world_ids=WORLD_IDS, active_on_entry=context.active_on_entry, vector_tick=2)
    with pytest.raises(RuntimeError, match="injected real owned"):
        h.bank.reward(context=context, stamp=stamp, accepted=h.accepted, update_stats=True)
    assert calls == ["world1"]
    # Direct WS diagnostic of the earlier healthy owner proves a real preceding
    # effect occurred; no attempt to roll that effect back is permitted.
    state = h.bank._owners["world0"].snapshot(lineage=None)["backend"]
    assert state["reward_rms_count"] > _native(before)["reward_rms_count"]
    for operation in (
        lambda: h.bank.reward(context=old_context, stamp=old_stamp, accepted=h.accepted, update_stats=True),
        lambda: h.bank.admit_and_service(context=old_context, stamp=old_stamp, accepted=h.accepted),
        lambda: h.bank.snapshot_world(world_id="world0"),
    ):
        with pytest.raises((RuntimeError, ValueError)):
            operation()


@pytest.mark.parametrize("pending", ("step", "completion"))
def test_conservative_quarantine_after_actual_env_abandon_refusal(harness_factory: Any, pending: str) -> None:
    h = harness_factory("adaptive_rnd")
    h.physical_step()
    context = _context(1, (True, True), 3, 0.0)
    if pending == "completion":
        _step(h.bank, h.accepted, context)
        prepared = _completion(h.bank, h.accepted, WORLD_IDS, 1)
    else:
        stamp = h.bank.prepare_step_stamp(accepted=h.accepted, world_ids=WORLD_IDS, active_on_entry=context.active_on_entry, vector_tick=1)
    with pytest.raises(ValueError):
        h.env.abandon_episode(accepted=h.accepted, reason="empty_participation")
    h.bank.quarantine_episode(accepted=h.accepted, reason="runtime_failure")
    h.bank.quarantine_episode(accepted=h.accepted, reason="runtime_failure")
    with pytest.raises((RuntimeError, ValueError)):
        if pending == "completion":
            h.bank.commit_completion(prepared=prepared)
        else:
            h.bank.reward(context=context, stamp=stamp, accepted=h.accepted, update_stats=True)


def test_exact_whitespace_world_id_survives_real_completion(harness_factory: Any) -> None:
    h = harness_factory("adaptive_rnd", ids=(" ", "world1"))
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    prepared = _completion(h.bank, h.accepted, h.accepted.world_ids, 1)
    receipt = h.bank.commit_completion(prepared=prepared)
    assert receipt.payload["dispositions"][0] == (" ", "completed")
    state = h.bank.snapshot_world(world_id=" ")
    assert state["world_id"] == " " and _native(state)["measure_history"] == [1]


def test_quarantine_refuses_cached_completion_success(harness_factory: Any) -> None:
    h = harness_factory("adaptive_rnd")
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    prepared = _completion(h.bank, h.accepted, WORLD_IDS, 1)
    receipt = h.bank.commit_completion(prepared=prepared)
    assert h.bank.commit_completion(prepared=prepared) is receipt
    h.bank.quarantine_episode(accepted=h.accepted, reason="runtime_failure")
    with pytest.raises((RuntimeError, ValueError)):
        h.bank.commit_completion(prepared=prepared)


@pytest.mark.parametrize("phase", ("reward", "service"))
def test_post_provider_publication_failure_quarantines_real_effect(harness_factory: Any, monkeypatch: Any, phase: str) -> None:
    h = harness_factory("rnd")
    prefix = (1, 2, 3) if phase == "service" else (1, 2)
    for tick in prefix:
        _step(h.bank, h.accepted, _context(tick, (True, True), 3, 0.0))
    next_tick = len(prefix) + 1
    context = _context(next_tick, (True, True), 3, 0.0)
    stamp = h.bank.prepare_step_stamp(
        accepted=h.accepted, world_ids=WORLD_IDS, active_on_entry=context.active_on_entry, vector_tick=next_tick
    )
    if phase == "service":
        h.bank.reward(context=context, stamp=stamp, accepted=h.accepted, update_stats=True)
    before = h.bank._owners["world0"].snapshot(lineage=None)["backend"]
    if phase == "service":
        # Actual B2 cadence: admissions1/2 already produced update1; admission3
        # leaves one row. Admission4 must consume that tail in update2.
        service = before["predictor_service"]
        assert service["optimizer_updates"] == 1
        assert service["pending_observations"].shape[0] == 1
        assert h.policy.predictor_batch_size == 2
    calls: list[str] = []

    def publication_fault(*args: Any, **kwargs: Any) -> None:
        calls.append(phase)
        raise RuntimeError("injected post-provider publication allocation failure")

    module = importlib.import_module(BANK_MODULE)
    target = "CuriosityReward" if phase == "reward" else "WorldServiceReceipt"
    with monkeypatch.context() as patch:
        patch.setattr(module, target, publication_fault)
        with pytest.raises(RuntimeError, match="injected post-provider"):
            if phase == "reward":
                h.bank.reward(context=context, stamp=stamp, accepted=h.accepted, update_stats=True)
            else:
                h.bank.admit_and_service(context=context, stamp=stamp, accepted=h.accepted)
    assert calls == [phase]
    after = h.bank._owners["world0"].snapshot(lineage=None)["backend"]
    if phase == "reward":
        assert after["reward_rms_count"] > before["reward_rms_count"]
    else:
        assert after["predictor_service"]["optimizer_updates"] > before["predictor_service"]["optimizer_updates"]
        assert any(not torch.equal(a, b) for a, b in zip(_learned(before, "rnd"), _learned(after, "rnd"), strict=True))
        old_moments, new_moments = before["optimizer"]["state"], after["optimizer"]["state"]
        assert any(not torch.equal(old_moments[key]["exp_avg"], value["exp_avg"]) for key, value in new_moments.items())
        assert any(bool(value["exp_avg"].ne(0).any()) for value in new_moments.values())
    for retry in (
        lambda: h.bank.reward(context=context, stamp=stamp, accepted=h.accepted, update_stats=True),
        lambda: h.bank.admit_and_service(context=context, stamp=stamp, accepted=h.accepted),
    ):
        with pytest.raises((ValueError, RuntimeError), match="quarantin"):
            retry()


def test_completion_receipt_failure_after_observation_tracks_revision(harness_factory: Any, monkeypatch: Any) -> None:
    h = harness_factory("adaptive_rnd")
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    before = {world: h.bank._owners[world].snapshot(lineage=None) for world in WORLD_IDS}
    revision = h.bank.mutation_revision

    def fail_issue(*, kind: str, payload: Any) -> Any:
        assert kind == "prepared_dispositions"
        raise RuntimeError("injected completion receipt allocation failure")

    with monkeypatch.context() as patch:
        patch.setattr(h.bank._issuer, "issue", fail_issue)
        with pytest.raises(RuntimeError, match="injected completion receipt"):
            _completion(h.bank, h.accepted, WORLD_IDS, 1)
    assert h.bank.mutation_revision == revision + 1
    for world in WORLD_IDS:
        _equal(before[world], h.bank._owners[world].snapshot(lineage=None))
    assert h.bank._prepared is None


@pytest.mark.parametrize("retry", ("equal", "changed_content", "changed_outcome", "changed_tensor", "changed_sample"))
def test_pending_completion_refuses_or_replays_before_codec_allocation(harness_factory: Any, monkeypatch: Any, retry: str) -> None:
    h = harness_factory("adaptive_rnd")
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    outcomes = _outcomes(h.accepted, WORLD_IDS, 1)
    content = _content(outcomes)
    prepared = h.bank.prepare_completion(
        accepted=h.accepted,
        boundary_key=h.accepted.batch_episode,
        completion_content=content,
        outcomes=outcomes,
        participated_world_ids=WORLD_IDS,
    )
    assert prepared.completion_content == content
    assert all(bytes.fromhex(payload).hex() == payload and len(fingerprint) == 64 for payload, fingerprint in content)
    if retry == "changed_content":
        content = ((content[0][0], "0" * 64), content[1])
    elif retry == "changed_outcome":
        event = outcomes[1]
        outcomes = (outcomes[0], replace(event, reward_total=event.reward_total + 8.0, reward_extrinsic=event.reward_extrinsic + 8.0))
    elif retry == "changed_tensor":
        outcomes[1].outcome.final_observation.add_(1)
    elif retry == "changed_sample":
        outcomes = (outcomes[0], replace(outcomes[1], progress_value=12.0))
    revision = h.bank.mutation_revision
    effects: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        effects.append("unexpected allocation/owner observation")
        raise RuntimeError("pending preparation performed new codec/report/owner work")

    with monkeypatch.context() as patch:
        patch.setattr(importlib.import_module(BANK_MODULE), "freeze_lane_outcome", forbidden)
        patch.setattr(importlib.import_module(BANK_MODULE), "lane_outcome_state", forbidden)
        patch.setattr(h.bank, "_report", forbidden)
        for world in WORLD_IDS:
            patch.setattr(h.bank._owners[world], "call", forbidden)
        if retry == "equal":
            assert (
                h.bank.prepare_completion(
                    accepted=h.accepted,
                    boundary_key=h.accepted.batch_episode,
                    completion_content=content,
                    outcomes=outcomes,
                    participated_world_ids=WORLD_IDS,
                )
                is prepared
            )
        else:
            with pytest.raises(ValueError):
                h.bank.prepare_completion(
                    accepted=h.accepted,
                    boundary_key=h.accepted.batch_episode,
                    completion_content=content,
                    outcomes=outcomes,
                    participated_world_ids=WORLD_IDS,
                )
    assert effects == []
    assert h.bank.mutation_revision == revision
    h.bank.commit_completion(prepared=prepared)


def _spectator_variant(context: IntrinsicTransitionContext, *, own: bool, tick: int) -> IntrinsicTransitionContext:
    predecessor, successor, actions = context.predecessor, context.successor, context.actions
    row = 1 if own else 0
    predecessor[row] += 100
    successor[row] -= 50
    actions[row] = 1 - actions[row]
    return IntrinsicTransitionContext(
        predecessor=predecessor, actions=actions, successor=successor, active_on_entry=context.active_on_entry, vector_tick=tick
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_private_last_local_replay_survives_inactive_source_and_other_world_activity(
    harness_factory: Any, monkeypatch: Any, family: str
) -> None:
    h = harness_factory(family)
    original = _context(1, (False, True), 3, 0.0)
    stamp = h.bank.prepare_step_stamp(accepted=h.accepted, world_ids=WORLD_IDS, active_on_entry=original.active_on_entry, vector_tick=1)
    reward = h.bank.reward(context=original, stamp=stamp, accepted=h.accepted, update_stats=True)
    changed_spectator = _spectator_variant(original, own=False, tick=1)
    before = {world: h.bank.snapshot_world(world_id=world) for world in WORLD_IDS}
    revision = h.bank.mutation_revision
    replay = h.bank.reward(context=changed_spectator, stamp=stamp, accepted=h.accepted, update_stats=True)
    _equal(reward.raw, replay.raw)
    assert h.bank.mutation_revision == revision
    for world in WORLD_IDS:
        _equal(before[world], h.bank.snapshot_world(world_id=world))
    h.bank.admit_and_service(context=changed_spectator, stamp=stamp, accepted=h.accepted)
    _step(h.bank, h.accepted, _context(2, (True, False), 3, 10.0))
    before = {world: h.bank.snapshot_world(world_id=world) for world in WORLD_IDS}
    revision = h.bank.mutation_revision
    effects: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        effects.append("provider call")
        raise RuntimeError("cached local replay invoked a provider")

    with monkeypatch.context() as patch:
        for world in WORLD_IDS:
            patch.setattr(h.bank._owners[world], "call", forbidden)
        replay = h.bank.reward(context=original, stamp=stamp, accepted=h.accepted, update_stats=True)
        receipts = h.bank.admit_and_service(context=original, stamp=stamp, accepted=h.accepted)
        _equal(reward.raw, replay.raw)
        assert replay.raw[0] == 0 and not receipts[0].eligible
        assert receipts[0].admitted_rows == receipts[0].optimizer_updates == 0
        for bad, mode in (
            (_spectator_variant(original, own=True, tick=1), True),
            (original, False),
            (_spectator_variant(original, own=False, tick=2), True),
        ):
            with pytest.raises(ValueError):
                h.bank.reward(context=bad, stamp=stamp, accepted=h.accepted, update_stats=mode)
    assert effects == [] and h.bank.mutation_revision == revision
    for world in WORLD_IDS:
        _equal(before[world], h.bank.snapshot_world(world_id=world))
    _step(h.bank, h.accepted, _context(3, (False, True), 3, 0.0))
    before = h.bank.snapshot_world(world_id="world1")
    with pytest.raises(ValueError):
        h.bank.reward(context=original, stamp=stamp, accepted=h.accepted, update_stats=True)
    _equal(before, h.bank.snapshot_world(world_id="world1"))


@pytest.mark.parametrize("change", [{"progress_measure": "other"}, {"progress_better": "lower"}])
def test_adaptive_policy_refuses_foreign_measure_before_observing_provider(harness_factory, change):
    h = harness_factory("adaptive_rnd")
    _step(h.bank, h.accepted, _context(1, (True, True), 3, 0.0))
    first, last = _outcomes(h.accepted, WORLD_IDS, 1)
    outcomes = (first, replace(last, **change))
    revision = h.bank.mutation_revision
    with pytest.raises(ValueError, match="progress measure"):
        h.bank.prepare_completion(
            accepted=h.accepted,
            boundary_key=h.accepted.batch_episode,
            completion_content=_content(outcomes),
            outcomes=outcomes,
            participated_world_ids=WORLD_IDS,
        )
    assert h.bank.mutation_revision == revision
