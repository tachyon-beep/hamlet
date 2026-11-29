"""Original T18d runtime consumers; cooperative parent seams are not POP integration.

Only the documented PW07 fixture API is reused. Runtime lookup is deliberately
inside _make: prerequisite controls collect/run before the missing entry RED.
"""

import hashlib
import json
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tests.test_townlet.regressions.bac import test_pw_scope_conversion as fx
from tests.test_townlet.regressions.bac.test_pw_scope_conversion import compiled as compiled
from townlet.config import exploration_policy as rp
from townlet.exploration.epsilon_greedy import EpsilonGreedyExploration
from townlet.training import checkpoint_utils as checkpoint_io
from townlet.training import historical_checkpoint as hc
from townlet.training.episode import freeze_lane_outcome
from townlet.training.state import BatchedAgentState

FAMILIES = ("none", "count_based", "rnd", "adaptive_rnd", "icm")
SCOPES = ("shared", "per_world")
TRAINABLE = ("rnd", "adaptive_rnd", "icm")
CLASSES = {
    "none": "NoneExploration",
    "count_based": "CountExploration",
    "rnd": "RNDExploration",
    "adaptive_rnd": "AdaptiveIntrinsicExploration",
    "icm": "ICMExploration",
}
REFUSAL = (ValueError, RuntimeError, TypeError)


def _content(outcomes):
    return tuple((value.payload.hex(), value.fingerprint) for value in map(freeze_lane_outcome, outcomes))


class CooperativeParent:
    """Explicit component authenticator; no claim of actual POP commit authority."""

    def __init__(self):
        self.committed = {}
        self.calls = []
        self.restore_calls = []
        self.cadence = {"schema": "parent-global-epsilon-cadence-v1", "last_committed": None}
        self.commit_action = None
        self.restore_action = None
        self.reject = False
        self.restore_return = None
        self.mutate_restore = False

    def record(self, batch_episode, outcomes):
        assert type(batch_episode) is int and all(event.batch_episode == batch_episode for event in outcomes)
        self.committed[batch_episode] = _content(outcomes)

    def validate_committed_batch(self, *, batch_episode, outcomes):
        self.calls.append(batch_episode)
        if self.commit_action is not None:
            self.commit_action()
        if self.reject:
            raise ValueError("cooperative parent has not committed")
        assert batch_episode in self.committed
        fx.equal(_content(outcomes), self.committed[batch_episode])
        return None

    def validate_parent_cadence(self, *, cadence, mode, accepted, parent_restore):
        self.restore_calls.append((mode, accepted, parent_restore))
        if self.restore_action is not None:
            self.restore_action()
        fx.equal(cadence, self.cadence)
        if self.mutate_restore:
            cadence["schema"] = "callback changed owned view"
        return self.restore_return


class AcceptedGate:
    """Always invokes the genuine ENV validator; hook only exercises reentry."""

    def __init__(self, authenticate):
        self.authenticate = authenticate
        self.action = None
        self.catch = False
        self.refusals = 0

    def __call__(self, *, accepted):
        self.authenticate(accepted=accepted)
        if self.action is not None:
            if self.catch:
                try:
                    self.action()
                except REFUSAL:
                    self.refusals += 1
                else:
                    pytest.fail("reentrant public operation was allowed")
            else:
                self.action()
        return None


class RuntimeRig:
    def __init__(self, rig, runtime, parent, gate, selected):
        self.rig, self.runtime, self.parent, self.gate, self.selected = rig, runtime, parent, gate, selected
        self.completions = []


def _make(compiled, monkeypatch, family, scope, mode):
    selected = fx.policy(compiled, family, scope, mode)
    parent = CooperativeParent()
    captured = {}

    def construct(*, policy, descriptor, device, validate_accepted_episode, issuer_factory, report_allocation):
        owners = []
        gate = AcceptedGate(validate_accepted_episode)

        def issue(owner):
            owners.append(owner)
            return issuer_factory(owner)

        # This is the intended causal missing-operation failure, not collection.
        runtime = rp.build_exploration(
            policy=policy,
            descriptor=descriptor,
            device=device,
            validate_accepted_episode=gate,
            issuer_factory=issue,
            report_allocation=report_allocation,
            validate_committed_batch=parent.validate_committed_batch,
            validate_parent_cadence=parent.validate_parent_cadence,
        )
        assert isinstance(runtime, rp.ExplorationRuntime)
        assert len(owners) == 1
        captured.update(runtime=runtime, owner=owners[0], gate=gate)
        return owners[0]

    with monkeypatch.context() as patch:
        patch.setattr(fx, "CuriosityBank", construct)
        rig = fx.Rig(compiled, selected)
    assert captured["owner"] is rig.bank
    return RuntimeRig(rig, captured["runtime"], parent, captured["gate"], selected)


def _begin(case, batch):
    case.rig.begin(batch, initial_active=(True, False))
    # Rig supplied actual reset/activation. Exercise the facade's accepted retry.
    receipt = case.runtime.begin_episode(accepted=case.rig.accepted)
    assert receipt is case.runtime.begin_episode(accepted=case.rig.accepted)


def _step(case, monkeypatch, tick, active):
    service = fx.service

    def through_runtime(bank, accepted, tick, active):
        assert bank is case.rig.bank and accepted is case.rig.accepted
        # Existing helper calls precisely the three approved runtime public APIs.
        return service(case.runtime, accepted, tick, active)

    with monkeypatch.context() as patch:
        patch.setattr(fx, "service", through_runtime)
        return case.rig.step(tick, active)


@contextmanager
def _completion_route(case, monkeypatch):
    bank = case.rig.bank
    prepare, commit = bank.prepare_completion, bank.commit_completion

    def routed_prepare(*, accepted, boundary_key, completion_content, outcomes, participated_world_ids):
        arguments = dict(
            accepted=accepted,
            boundary_key=boundary_key,
            completion_content=completion_content,
            outcomes=outcomes,
            participated_world_ids=participated_world_ids,
        )
        with monkeypatch.context() as inner:
            inner.setattr(bank, "prepare_completion", prepare)
            token = case.runtime.prepare_completion(**arguments)
            assert case.runtime.prepare_completion(**arguments) is token
        case.completions.append((deepcopy(outcomes), token))
        return token

    def routed_commit(*, prepared):
        with monkeypatch.context() as inner:
            inner.setattr(bank, "commit_completion", commit)
            receipt = case.runtime.commit_completion(prepared=prepared)
            before = fx.live(bank)
            assert case.runtime.commit_completion(prepared=prepared) is receipt
            fx.equal(fx.live(bank), before)
        return receipt

    with monkeypatch.context() as patch:
        patch.setattr(bank, "prepare_completion", routed_prepare)
        patch.setattr(bank, "commit_completion", routed_commit)
        yield


def _close(case, monkeypatch):
    epsilon = case.runtime.epsilon
    with _completion_route(case, monkeypatch):
        case.rig.close()
    assert case.runtime.epsilon == epsilon
    return case.completions[-1][0]


def _parent_outcomes(case, parent_batch):
    # Plain owned outcome data in a deliberately distinct cooperative parent
    # domain. It is not an ENV token and is never passed to BANK completion.
    return tuple(replace(event, batch_episode=parent_batch) for event in case.completions[-1][0])


def _commit_parent(case, parent_batch):
    outcomes = _parent_outcomes(case, parent_batch)
    case.parent.record(parent_batch, outcomes)
    case.runtime.commit_batch_episode(batch_episode=parent_batch, outcomes=outcomes)
    return outcomes


def _state(rows):
    return BatchedAgentState(
        observations=torch.ones(rows, 3),
        actions=torch.zeros(rows, dtype=torch.int64),
        rewards=torch.zeros(rows),
        dones=torch.zeros(rows, dtype=torch.bool),
        epsilons=torch.full((rows,), 0.123),
        intrinsic_rewards=torch.zeros(rows),
        survival_times=torch.zeros(rows),
        device=torch.device("cpu"),
        info={"owned_by": "parent"},
    )


def _live_prepare(target, saved):
    target.parent.cadence = deepcopy(saved["cadence"])
    return target.runtime.prepare_restore(
        state=saved,
        mode="live_episode",
        accepted=target.rig.accepted,
        parent_restore=None,
        validate_parent_restore=None,
    )


def _completed_prepare(target, source, saved):
    parent, validate = target.rig.prepare_parent(source.rig)
    target.parent.cadence = deepcopy(saved["cadence"])
    return target.runtime.prepare_restore(
        state=saved,
        mode="completed_boundary",
        accepted=None,
        parent_restore=parent,
        validate_parent_restore=validate,
    )


def _initial_prepare(target, saved):
    target.parent.cadence = deepcopy(saved["cadence"])
    return target.runtime.prepare_restore(state=saved, mode="initial", accepted=None, parent_restore=None, validate_parent_restore=None)


def _train(case, monkeypatch, episodes):
    for episode in range(episodes):
        _begin(case, episode)
        for tick in range(5):
            _step(case, monkeypatch, episode * 5 + tick, (True, False))
        _close(case, monkeypatch)
    fx.set_gradients(case.rig.bank)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("scope", SCOPES)
def test_runtime_fixture_prerequisite(compiled, family, scope):
    """Genuine controls do not look up any new RP name."""
    rig = fx.Rig(compiled, fx.policy(compiled, family, scope, "paced_fifo"))
    rig.begin(0, initial_active=(True, False))
    for tick in range(3):
        context, stamp, reward, receipts = rig.step(tick, (True, False))
    assert rig.accepted is not None and receipts
    fx.equal(reward.raw, rig.bank.reward(context=context, stamp=stamp, accepted=rig.accepted, update_stats=True).raw)
    rig.close()
    state = rig.bank.checkpoint_state()
    assert state["bank_phase"] == "completed_boundary"
    assert state["policy"]["strategy"] == family
    witness = fx.live(rig.bank)
    if family in TRAINABLE:
        counters, pending = fx.native_ledger(witness["native"], family)
        assert counters["optimizer_updates"] >= 1
        assert len(pending) == 1
    if family == "none":
        assert torch.count_nonzero(reward.raw) == torch.count_nonzero(reward.scales) == 0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("scope", SCOPES)
def test_factory_constructs_selected_provider(compiled, monkeypatch, family, scope):
    case = _make(compiled, monkeypatch, family, scope, "paced_fifo")
    assert fx.on_backend(case.rig.bank, lambda provider: type(provider).__name__) == CLASSES[family]
    saved = case.runtime.checkpoint_state()
    assert set(saved) == {"schema", "policy", "bank", "selector", "cadence"}
    assert saved["schema"] == "exploration-runtime-state-v1"
    fx.equal(saved["policy"], case.selected.to_dict())
    fx.equal(saved["bank"]["policy"], saved["policy"])
    assert saved["policy"]["initial_intrinsic_weight"] == 0.4
    assert saved["policy"]["curiosity_scope"] == scope
    assert saved["selector"] == dict(
        epsilon=case.selected.epsilon_start, epsilon_decay=case.selected.epsilon_decay, epsilon_min=case.selected.epsilon_end
    )
    assert saved["cadence"] == {"schema": "parent-global-epsilon-cadence-v1", "last_committed": None}
    if family in ("rnd", "adaptive_rnd"):
        assert saved["policy"]["rnd_feature_dim"] == 4
        assert saved["policy"]["rnd_learning_rate"] == 0.001
    if family in TRAINABLE:
        assert saved["policy"]["predictor_batch_size"] == 2
        assert saved["policy"]["max_pending_rows"] == 4
        assert saved["policy"]["max_updates_per_tick"] == 1
    if family == "icm":
        parameters = saved["policy"]["provider_parameters"]
        assert (parameters["feature_dim"], parameters["hidden_dim"]) == (4, 8)
        assert (parameters["inverse_weight"], parameters["forward_weight"]) == (0.8, 0.2)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("scope", SCOPES)
def test_provider_state_kind_and_scale(compiled, monkeypatch, family, scope):
    case = _make(compiled, monkeypatch, family, scope, "paced_fifo")
    _begin(case, 0)
    untouched = fx.live(case.rig.bank, "B") if scope == "per_world" else None
    context, stamp, reward, receipts = _step(case, monkeypatch, 0, (True, False))
    epsilon = case.runtime.epsilon
    assert reward.raw.shape == reward.scales.shape == (2,)
    assert reward.eligible.tolist() == [True, False]
    assert reward.raw[1] == reward.scales[1] == 0
    expected = 0.0 if family == "none" else 0.4
    if family == "adaptive_rnd":
        expected = fx.on_backend(case.rig.bank, lambda provider: provider.get_intrinsic_weight())
    assert float(reward.scales[0]) == pytest.approx(expected)
    if family == "none":
        assert reward.raw.tolist() == reward.scales.tolist() == [0.0, 0.0]
    before = fx.live(case.rig.bank)
    retried = case.runtime.reward(context=context, stamp=stamp, accepted=case.rig.accepted, update_stats=True)
    fx.equal(retried.raw, reward.raw)
    fx.equal(retried.scales, reward.scales)
    fx.equal(case.runtime.admit_and_service(context=context, stamp=stamp, accepted=case.rig.accepted), receipts)
    fx.equal(fx.live(case.rig.bank), before)
    assert case.runtime.epsilon == epsilon
    if scope == "per_world":
        fx.equal(fx.live(case.rig.bank, "B"), untouched)
    reward.scales.zero_()
    fx.equal(case.runtime.reward(context=context, stamp=stamp, accepted=case.rig.accepted, update_stats=True).scales, retried.scales)
    with pytest.raises(REFUSAL):
        case.runtime.reward(context=context, stamp=stamp, accepted=case.rig.accepted, update_stats=False)


@pytest.mark.parametrize("scope", SCOPES)
def test_selection_uses_owned_training_tensor_and_real_masks(compiled, monkeypatch, scope):
    case = _make(compiled, monkeypatch, "none", scope, "paced_fifo")
    real_select = EpsilonGreedyExploration.select_actions
    observed = []

    def capture(selector, q_values, agent_states, action_masks):
        observed.append((agent_states, agent_states.epsilons.clone()))
        return real_select(selector, q_values, agent_states, action_masks)

    monkeypatch.setattr(EpsilonGreedyExploration, "select_actions", capture)
    state = _state(2)
    original = state.epsilons
    q_values = torch.tensor([[100.0, -100.0], [-100.0, 100.0]])
    masks = torch.tensor([[False, True], [True, False]])
    actions = case.runtime.select_actions(q_values, state, action_masks=masks)
    assert actions.dtype == torch.int64 and actions.tolist() == [1, 0]
    assert len(observed) == 1 and observed[0][0] is not state
    fx.equal(observed[0][1], torch.full((2,), case.selected.epsilon_start, dtype=torch.float32))
    assert state.epsilons is original and state.epsilons.tolist() == pytest.approx([0.123, 0.123])
    tensor = case.runtime.epsilon_tensor(batch_size=2, device=torch.device("cpu"))
    tensor.zero_()
    assert case.runtime.epsilon == case.selected.epsilon_start
    assert torch.all(case.runtime.epsilon_tensor(batch_size=2, device="cpu") == case.runtime.epsilon)
    case.runtime.select_actions(q_values, state, action_masks=None)
    rng = torch.get_rng_state().clone()
    empty = case.runtime.select_actions(torch.empty(0, 2), _state(0), action_masks=None)
    assert empty.shape == (0,) and empty.dtype == torch.int64
    fx.equal(torch.get_rng_state(), rng)
    with pytest.raises(TypeError):
        case.runtime.select_actions(q_values, state)

    _train(case, monkeypatch, 1)
    _commit_parent(case, 100)
    current = max(case.selected.epsilon_end, case.selected.epsilon_start * case.selected.epsilon_decay)
    assert current != case.selected.epsilon_start and case.runtime.epsilon == current
    count = len(observed)
    assert case.runtime.select_actions(q_values, state, action_masks=masks).tolist() == [1, 0]
    assert len(observed) == count + 1
    fx.equal(observed[-1][1], torch.full((2,), current, dtype=torch.float32))
    assert state.epsilons is original and state.epsilons.tolist() == pytest.approx([0.123, 0.123])

    saved = case.runtime.checkpoint_state()
    receiver = _make(compiled, monkeypatch, "none", scope, "paced_fifo")
    receiver.runtime.install_restore(prepared=_completed_prepare(receiver, case, saved))
    receiver.rig.install_parent()
    count = len(observed)
    assert receiver.runtime.select_actions(q_values, state, action_masks=masks).tolist() == [1, 0]
    assert len(observed) == count + 1 and observed[-1][0] is not state
    fx.equal(observed[-1][1], torch.full((2,), current, dtype=torch.float32))
    assert receiver.runtime.epsilon == current
    assert state.epsilons is original and state.epsilons.tolist() == pytest.approx([0.123, 0.123])


@pytest.mark.parametrize("damage", ("mask_shape", "mask_dtype", "empty_mask", "q_nan", "q_width", "state_rows"))
def test_selection_validation_precedes_rng(compiled, monkeypatch, damage):
    case = _make(compiled, monkeypatch, "rnd", "per_world", "paced_fifo")
    q_values, state, masks = torch.ones(2, 2), _state(2), torch.ones(2, 2, dtype=torch.bool)
    if damage == "mask_shape":
        masks = torch.ones(2, 1, dtype=torch.bool)
    elif damage == "mask_dtype":
        masks = masks.float()
    elif damage == "empty_mask":
        masks[0] = False
    elif damage == "q_nan":
        q_values[0, 0] = float("nan")
    elif damage == "q_width":
        q_values = torch.ones(2, 3)
    else:
        state = _state(3)
    rng = torch.get_rng_state().clone()
    with pytest.raises(REFUSAL):
        case.runtime.select_actions(q_values, state, action_masks=masks)
    fx.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("scope", SCOPES)
def test_parent_cadence_is_independent_of_bank_completion(compiled, monkeypatch, scope):
    case = _make(compiled, monkeypatch, "adaptive_rnd", scope, "paced_fifo")
    start = case.runtime.epsilon
    _train(case, monkeypatch, 2)
    assert case.runtime.epsilon == start and not case.parent.calls
    _begin(case, 2)
    _step(case, monkeypatch, 10, (True, False))
    before = fx.live(case.rig.bank)
    outcomes = _commit_parent(case, 100)
    after = max(case.selected.epsilon_end, start * case.selected.epsilon_decay)
    assert case.runtime.epsilon == after
    fx.equal(fx.live(case.rig.bank), before)
    case.runtime.commit_batch_episode(batch_episode=100, outcomes=deepcopy(outcomes))
    assert case.runtime.epsilon == after
    assert case.parent.calls == [100, 100]
    saved = case.runtime.checkpoint_state()
    assert saved["bank"]["bank_phase"] == "live_episode"
    record = saved["cadence"]["last_committed"]
    assert record["batch_episode"] == 100
    fx.equal(record["completion_content"], _content(outcomes))
    assert record["epsilon_before"] == start and record["epsilon_after"] == after
    bad = (replace(outcomes[0], reward_total=outcomes[0].reward_total + 1), *outcomes[1:])
    case.parent.record(100, bad)
    with pytest.raises(REFUSAL):
        case.runtime.commit_batch_episode(batch_episode=100, outcomes=bad)
    case.parent.record(100, outcomes)
    older = tuple(replace(event, batch_episode=99) for event in outcomes)
    case.parent.record(99, older)
    with pytest.raises(REFUSAL):
        case.runtime.commit_batch_episode(batch_episode=99, outcomes=older)
    assert case.runtime.epsilon == after
    _step(case, monkeypatch, 11, (True, False))
    _close(case, monkeypatch)
    _begin(case, 3)  # No invented parent-global completion gate.
    _step(case, monkeypatch, 12, (True, False))
    assert case.runtime.epsilon == after
    _commit_parent(case, 102)
    assert case.runtime.epsilon == max(case.selected.epsilon_end, after * case.selected.epsilon_decay)


@pytest.mark.parametrize("scope", SCOPES)
def test_parent_refusal_and_owned_completion_retry(compiled, monkeypatch, scope):
    case = _make(compiled, monkeypatch, "none", scope, "paced_fifo")
    _train(case, monkeypatch, 1)
    outcomes = _parent_outcomes(case, 50)
    case.parent.record(50, outcomes)
    case.parent.reject = True
    before = case.runtime.checkpoint_state()
    with pytest.raises(REFUSAL):
        case.runtime.commit_batch_episode(batch_episode=50, outcomes=outcomes)
    fx.equal(case.runtime.checkpoint_state(), before)
    case.parent.reject = False
    case.runtime.commit_batch_episode(batch_episode=50, outcomes=outcomes)
    saved = case.runtime.checkpoint_state()
    outcomes[0].outcome.final_observation.add_(9)
    fx.equal(case.runtime.checkpoint_state(), saved)
    case.parent.record(50, outcomes)
    with pytest.raises(REFUSAL):
        case.runtime.commit_batch_episode(batch_episode=50, outcomes=outcomes)
    fx.equal(case.runtime.checkpoint_state(), saved)


@pytest.mark.parametrize("interruption", ("before_publication", "before_parent_ack"))
def test_parent_cadence_publication_retries_once(compiled, monkeypatch, interruption):
    class CadenceInterruptedError(RuntimeError):
        pass

    producer = _make(compiled, monkeypatch, "none", "shared", "paced_fifo")
    _train(producer, monkeypatch, 1)
    outcomes = _parent_outcomes(producer, 50)
    case = _make(compiled, monkeypatch, "none", "shared", "paced_fifo")
    case.parent.record(50, outcomes)
    before = case.runtime.checkpoint_state()
    prepared = _initial_prepare(case, before)
    epsilon = before["selector"]["epsilon"]
    after = max(case.selected.epsilon_end, epsilon * case.selected.epsilon_decay)
    assert max(case.selected.epsilon_end, after * case.selected.epsilon_decay) < after < epsilon

    if interruption == "before_publication":
        runtime_type = type(case.runtime)
        original_setattr = runtime_type.__setattr__

        def interrupt_publication(runtime, name, value):
            if runtime is case.runtime and name == "_state":
                raise CadenceInterruptedError
            original_setattr(runtime, name, value)

        with monkeypatch.context() as patch:
            patch.setattr(runtime_type, "__setattr__", interrupt_publication)
            with pytest.raises(CadenceInterruptedError):
                case.runtime.commit_batch_episode(batch_episode=50, outcomes=outcomes)
        assert case.runtime.epsilon == epsilon
    else:
        with pytest.raises(CadenceInterruptedError):
            case.runtime.commit_batch_episode(batch_episode=50, outcomes=outcomes)
            raise CadenceInterruptedError
        assert case.runtime.epsilon == after

    with pytest.raises(ValueError, match="foreign or consumed runtime restore"):
        case.runtime.install_restore(prepared=prepared)
    case.runtime.commit_batch_episode(batch_episode=50, outcomes=deepcopy(outcomes))
    saved = case.runtime.checkpoint_state()
    assert saved["selector"]["epsilon"] == after
    assert saved["cadence"]["last_committed"] == dict(
        batch_episode=50, completion_content=_content(outcomes), epsilon_before=epsilon, epsilon_after=after
    )
    fx.equal(saved["bank"], before["bank"])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("scope", SCOPES)
def test_current_runtime_completed_continuation(compiled, monkeypatch, family, scope):
    source = _make(compiled, monkeypatch, family, scope, "paced_fifo")
    _train(source, monkeypatch, 5 if family == "adaptive_rnd" else 1)
    _commit_parent(source, 100)
    source_live = fx.live(source.rig.bank)
    saved = source.runtime.checkpoint_state()
    target = _make(compiled, monkeypatch, family, scope, "paced_fifo")
    initial = target.runtime.checkpoint_state()
    prepared = _completed_prepare(target, source, saved)
    # Mutation of callback-retained views cannot rewrite privately prepared data.
    for view in target.rig.views:
        view["policy_identity"] = "changed external view"
    with pytest.raises(ValueError, match="retained parent callback changed curiosity state"):
        target.runtime.install_restore(prepared=prepared)
    fx.equal(target.runtime.checkpoint_state(), initial)
    caller_state = deepcopy(saved)
    prepared = _completed_prepare(target, source, caller_state)
    caller_state["bank"]["policy_identity"] = "changed caller checkpoint"
    target.runtime.install_restore(prepared=prepared)
    target.rig.install_parent()
    restored = fx.live(target.rig.bank)
    fx.equal(restored["native"], source_live["native"])
    fx.equal(restored["gradients"], source_live["gradients"])
    assert restored["provider_id"] != source_live["provider_id"]
    assert not set(restored["storage_ids"]) & set(source_live["storage_ids"])
    fx.equal(target.runtime.checkpoint_state()["selector"], saved["selector"])
    fx.equal(target.runtime.checkpoint_state()["cadence"], saved["cadence"])
    assert target.parent.restore_calls
    _begin(target, source.rig.accepted.batch_episode + 1)
    before = fx.live(target.rig.bank)
    with fx.observe_training(target.rig.bank, family) if family in TRAINABLE else nullcontext([]) as observed:
        _step(target, monkeypatch, 100, (True, False))
    after = fx.live(target.rig.bank)
    if family in TRAINABLE:
        old_counters, tail = fx.native_ledger(before["native"], family)
        new_counters, pending = fx.native_ledger(after["native"], family)
        assert len(tail) == 1 and len(pending) == 0
        assert new_counters["optimizer_updates"] == old_counters["optimizer_updates"] + 1
        assert observed
        with pytest.raises(AssertionError):
            fx.equal(fx.learned(after["native"], family), fx.learned(before["native"], family))
    elif family == "count_based":
        with pytest.raises(AssertionError):
            fx.equal(after["native"], before["native"])
    else:
        fx.equal(after["native"], before["native"])
    fx.equal(fx.live(source.rig.bank), source_live)
    fx.equal(source.runtime.checkpoint_state(), saved)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("scope", SCOPES)
def test_current_runtime_live_restore_and_owned_state(compiled, monkeypatch, family, scope):
    source = _make(compiled, monkeypatch, family, scope, "paced_fifo")
    target = _make(compiled, monkeypatch, family, scope, "paced_fifo")
    _begin(source, 0)
    _begin(target, 0)
    for tick in range(3):
        _step(source, monkeypatch, tick, (True, False))
    fx.set_gradients(source.rig.bank)
    before = fx.live(source.rig.bank)
    saved = source.runtime.checkpoint_state()
    prepared = _live_prepare(target, saved)
    expected = deepcopy(saved)
    saved["selector"]["epsilon"] = -9
    saved["bank"]["policy_identity"] = "caller changed after preparation"
    target.runtime.install_restore(prepared=prepared)
    after = fx.live(target.rig.bank)
    fx.equal(after["native"], before["native"])
    fx.equal(after["gradients"], before["gradients"])
    fx.equal(target.runtime.checkpoint_state(), expected)
    assert not set(before["storage_ids"]) & set(after["storage_ids"])
    _step(target, monkeypatch, 3, (True, False))
    fx.equal(fx.live(source.rig.bank), before)
    fx.equal(source.runtime.checkpoint_state(), expected)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("choice", ("fresh_private", "clone_learned_archive_pending"))
def test_explicit_runtime_private_initialization_preserves_global_cadence(compiled, monkeypatch, family, choice):
    source = _make(compiled, monkeypatch, family, "shared", "paced_fifo")
    source.rig.original = fx.live(source.rig.bank)
    _train(source, monkeypatch, 5 if family == "adaptive_rnd" else 1)
    _commit_parent(source, 70)
    source_live = fx.live(source.rig.bank)
    state = source.runtime.checkpoint_state()
    source.rig.saved = deepcopy(state["bank"])
    target = _make(compiled, monkeypatch, family, "per_world", "paced_fifo")
    parent, validate = target.rig.prepare_parent(source.rig)
    target.parent.cadence = deepcopy(state["cadence"])
    prepared = target.runtime.prepare_private_initialization(
        state=state, initialization=choice, parent_restore=parent, validate_parent_restore=validate
    )
    target.runtime.install_restore(prepared=prepared)
    target.rig.install_parent()
    saved = target.runtime.checkpoint_state()
    assert saved["bank"]["bank_phase"] == "private_initialized"
    assert saved["bank"]["curiosity_epoch"] == state["bank"]["curiosity_epoch"] + 1
    origin = saved["bank"]["initialization_origin"]
    assert origin["initialization"] == choice
    fx.equal(origin["source_checkpoint"], state["bank"])
    fx.equal(saved["selector"], state["selector"])
    fx.equal(saved["cadence"], state["cadence"])
    for world in fx.IDS:
        snapshot = target.runtime.snapshot_world(world_id=world)
        fx.assert_future(snapshot, family, 0, 0)
        fx.assert_baseline(target.rig.bank, state["bank"], choice, world, 0, 0)
    first, second = fx.live(target.rig.bank, "A"), fx.live(target.rig.bank, "B")
    assert first["provider_id"] != second["provider_id"]
    assert not set(first["storage_ids"]) & set(second["storage_ids"])
    assert not set(first["storage_ids"]) & set(source_live["storage_ids"])
    if choice == "clone_learned_archive_pending":
        fx.equal(fx.learned(first["native"], family), fx.learned(source_live["native"], family))
    _begin(target, source.rig.accepted.batch_episode + 1)
    for tick in range(2):
        _step(target, monkeypatch, 100 + tick, (True, False))
    fx.assert_future(target.runtime.snapshot_world(world_id="A"), family, 2, int(family in TRAINABLE))
    fx.equal(fx.live(target.rig.bank, "B"), second)
    fx.equal(fx.live(source.rig.bank), source_live)
    fx.equal(source.runtime.checkpoint_state(), state)
    assert target.runtime.epsilon == source.runtime.epsilon


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize(
    "damage", ("family", "policy", "epsilon", "decay", "extra_selector", "cadence", "schema", "extra", "old_policy", "native_tensor")
)
def test_wrong_current_envelope_refuses_without_mutation_then_retries(compiled, monkeypatch, scope, damage):
    source = _make(compiled, monkeypatch, "rnd", scope, "paced_fifo")
    target = _make(compiled, monkeypatch, "rnd", scope, "paced_fifo")
    saved = source.runtime.checkpoint_state()
    corrupted = deepcopy(saved)
    if damage == "family":
        other = _make(compiled, monkeypatch, "count_based", scope, "paced_fifo")
        corrupted = other.runtime.checkpoint_state()
    elif damage == "policy":
        # Full inactive authoring must match too, not only policy_identity.
        corrupted["policy"]["raw_provider_parameters"]["unselected_test_marker"] = {"value": 3}
        assert rp.ResolvedExplorationPolicy.from_dict(corrupted["policy"]).policy_identity == source.selected.policy_identity
    elif damage == "epsilon":
        corrupted["selector"]["epsilon"] = float("nan")
    elif damage == "decay":
        corrupted["selector"]["epsilon_decay"] = 0.5
    elif damage == "extra_selector":
        corrupted["selector"]["hidden"] = 1
    elif damage == "cadence":
        corrupted["cadence"]["schema"] = "unknown"
    elif damage == "schema":
        corrupted["schema"] = "exploration-runtime-state-v0"
    elif damage == "extra":
        corrupted["fallback"] = True
    elif damage == "native_tensor":
        bank = corrupted["bank"]
        native = bank["shared_backend"]["native"] if scope == "shared" else bank["worlds"][0]["backend"]["backend"]
        key = next(iter(native["fixed_network"]))
        native["fixed_network"][key] = native["fixed_network"][key].to(torch.float64)
    else:
        for key in rp.SCOPE_FIELDS:
            corrupted["policy"].pop(key)
    before = target.runtime.checkpoint_state()
    live = fx.live(target.rig.bank)
    rng = torch.get_rng_state().clone()
    with pytest.raises(REFUSAL):
        _initial_prepare(target, corrupted)
    fx.equal(target.runtime.checkpoint_state(), before)
    fx.equal(fx.live(target.rig.bank), live)
    fx.equal(torch.get_rng_state(), rng)
    target.runtime.install_restore(prepared=_initial_prepare(target, saved))
    fx.equal(target.runtime.checkpoint_state(), saved)


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("damage", ("selector_vs_after", "after_vs_recurrence", "no_record_nonstart"))
def test_committed_cadence_local_correlation_refusal(compiled, monkeypatch, scope, damage):
    source = _make(compiled, monkeypatch, "rnd", scope, "paced_fifo")
    target = _make(compiled, monkeypatch, "rnd", scope, "paced_fifo")
    _train(source, monkeypatch, 1)
    _commit_parent(source, 100)
    saved = source.runtime.checkpoint_state()
    corrupt = deepcopy(saved)
    record = corrupt["cadence"]["last_committed"]
    start, end, decay = source.selected.epsilon_start, source.selected.epsilon_end, source.selected.epsilon_decay
    correct = max(end, record["epsilon_before"] * decay)
    assert correct == record["epsilon_after"] == saved["selector"]["epsilon"] and correct < start
    different = (correct + start) / 2
    assert end <= different <= start and different != correct
    if damage == "selector_vs_after":
        corrupt["selector"]["epsilon"] = different
    elif damage == "after_vs_recurrence":
        record["epsilon_after"] = corrupt["selector"]["epsilon"] = different
    else:
        corrupt["cadence"]["last_committed"] = None
        assert corrupt["selector"]["epsilon"] != start

    parent, validate = target.rig.prepare_parent(source.rig)
    target.parent.cadence = deepcopy(corrupt["cadence"])
    # Prove the independent cooperative parent approves this exact candidate;
    # rejection must come from local selector/cadence validation, not its equality.
    target.parent.validate_parent_cadence(
        cadence=deepcopy(corrupt["cadence"]), mode="completed_boundary", accepted=None, parent_restore=parent
    )
    before = target.runtime.checkpoint_state()
    live = fx.live(target.rig.bank)
    rng = torch.get_rng_state().clone()
    with pytest.raises(REFUSAL):
        target.runtime.prepare_restore(
            state=corrupt,
            mode="completed_boundary",
            accepted=None,
            parent_restore=parent,
            validate_parent_restore=validate,
        )
    fx.equal(target.runtime.checkpoint_state(), before)
    fx.equal(fx.live(target.rig.bank), live)
    fx.equal(torch.get_rng_state(), rng)
    target.parent.cadence = deepcopy(saved["cadence"])
    prepared = target.runtime.prepare_restore(
        state=saved, mode="completed_boundary", accepted=None, parent_restore=parent, validate_parent_restore=validate
    )
    target.runtime.install_restore(prepared=prepared)
    target.rig.install_parent()
    fx.equal(target.runtime.checkpoint_state(), saved)


@pytest.mark.parametrize("kind", ("foreign", "copied", "snapshot_stale", "export_stale", "cadence_stale", "consumed"))
def test_runtime_restore_handle_custody(compiled, monkeypatch, kind):
    source = _make(compiled, monkeypatch, "none", "per_world", "paced_fifo")
    target = _make(compiled, monkeypatch, "none", "per_world", "paced_fifo")
    saved = source.runtime.checkpoint_state()
    before = target.runtime.checkpoint_state()
    token = _initial_prepare(target, saved)
    receiver = target
    bad = token
    if kind == "foreign":
        receiver = _make(compiled, monkeypatch, "none", "per_world", "paced_fifo")
        before = receiver.runtime.checkpoint_state()
    elif kind == "copied":
        bad = copy(token)
        assert bad is not token
    elif kind == "snapshot_stale":
        target.runtime.snapshot_world(world_id="A")
    elif kind == "export_stale":
        target.runtime.checkpoint_state()
    elif kind == "cadence_stale":
        _train(target, monkeypatch, 1)
        _commit_parent(target, 80)
        before = target.runtime.checkpoint_state()
    else:
        target.runtime.install_restore(prepared=token)
        before = saved
    # No extra observer stales copied/foreign tokens and obscures their cause.
    with pytest.raises(REFUSAL):
        receiver.runtime.install_restore(prepared=bad)
    fx.equal(receiver.runtime.checkpoint_state(), before)
    healthy = _initial_prepare(receiver, saved)
    receiver.runtime.install_restore(prepared=healthy)
    fx.equal(receiver.runtime.checkpoint_state(), saved)


@pytest.mark.parametrize("catch", (False, True))
def test_live_install_retained_validator_rejects_runtime_cadence_reentry(compiled, monkeypatch, catch):
    source = _make(compiled, monkeypatch, "rnd", "per_world", "paced_fifo")
    target = _make(compiled, monkeypatch, "rnd", "per_world", "paced_fifo")
    _train(source, monkeypatch, 1)
    _commit_parent(source, 100)
    _begin(source, 1)
    _step(source, monkeypatch, 10, (True, False))
    _train(target, monkeypatch, 1)
    _begin(target, 1)
    outcomes = _parent_outcomes(source, 200)
    target.parent.record(200, outcomes)
    saved = source.runtime.checkpoint_state()
    before = target.runtime.checkpoint_state()
    live = fx.live(target.rig.bank)
    revision = target.rig.bank.mutation_revision
    token = _live_prepare(target, saved)
    rng = torch.get_rng_state().clone()
    parent_calls = len(target.parent.calls)
    target.gate.action = lambda: target.runtime.commit_batch_episode(batch_episode=200, outcomes=outcomes)
    target.gate.catch = catch
    if catch:
        target.runtime.install_restore(prepared=token)
        # BANK authenticates the accepted token and then correlates its retained live checkpoint.
        assert target.gate.refusals == 2
    else:
        with pytest.raises(REFUSAL):
            target.runtime.install_restore(prepared=token)
        assert target.rig.bank.mutation_revision == revision
        fx.equal(fx.live(target.rig.bank), live)
        fx.equal(target.runtime.checkpoint_state(), before)
    assert len(target.parent.calls) == parent_calls
    fx.equal(torch.get_rng_state(), rng)
    target.gate.action = None
    if not catch:
        token = _live_prepare(target, saved)  # observations stale the prior handle
        target.runtime.install_restore(prepared=token)
    fx.equal(target.runtime.checkpoint_state(), saved)
    assert target.runtime.epsilon == source.runtime.epsilon


@pytest.mark.parametrize("operation", ("cadence", "selection", "snapshot", "export", "epsilon_tensor"))
@pytest.mark.parametrize("callback", ("commit", "restore"))
def test_explicit_callbacks_refuse_reentry_before_work(compiled, monkeypatch, operation, callback):
    case = _make(compiled, monkeypatch, "none", "per_world", "paced_fifo")
    _train(case, monkeypatch, 1)
    outcomes = _parent_outcomes(case, 100)
    case.parent.record(100, outcomes)
    actions = {
        "cadence": lambda: case.runtime.commit_batch_episode(batch_episode=100, outcomes=outcomes),
        "selection": lambda: case.runtime.select_actions(torch.ones(2, 2), _state(2), action_masks=None),
        "snapshot": lambda: case.runtime.snapshot_world(world_id="A"),
        "export": case.runtime.checkpoint_state,
        "epsilon_tensor": lambda: case.runtime.epsilon_tensor(batch_size=2, device="cpu"),
    }
    initial = _make(compiled, monkeypatch, "none", "per_world", "paced_fifo")
    initial_saved = initial.runtime.checkpoint_state()
    before = case.runtime.checkpoint_state()
    live = fx.live(case.rig.bank)
    revision = case.rig.bank.mutation_revision
    rng = torch.get_rng_state().clone()
    if callback == "commit":
        case.parent.commit_action = actions[operation]

        def invoke():
            return case.runtime.commit_batch_episode(batch_episode=100, outcomes=outcomes)

    else:
        # Use an INITIAL source and target for a real allowed no-parent restore;
        # the cadence callback remains explicitly cooperative, not a fake ENV token.
        case.parent.restore_action = actions[operation]

        def invoke():
            return _initial_prepare(case, initial_saved)

    with pytest.raises(REFUSAL):
        invoke()
    assert case.rig.bank.mutation_revision == revision
    fx.equal(torch.get_rng_state(), rng)
    fx.equal(fx.live(case.rig.bank), live)
    fx.equal(case.runtime.checkpoint_state(), before)
    case.parent.commit_action = case.parent.restore_action = None
    case.runtime.commit_batch_episode(batch_episode=100, outcomes=outcomes)
    assert case.runtime.epsilon == max(case.selected.epsilon_end, case.selected.epsilon_start * case.selected.epsilon_decay)


@pytest.mark.parametrize("damage", ("return_value", "mutated_view"))
def test_parent_cadence_callbacks_cannot_approve_by_truthiness_or_rewrite(compiled, monkeypatch, damage):
    case = _make(compiled, monkeypatch, "none", "shared", "paced_fifo")
    source = _make(compiled, monkeypatch, "none", "shared", "paced_fifo")
    saved = source.runtime.checkpoint_state()
    before = case.runtime.checkpoint_state()
    case.parent.restore_return = True if damage == "return_value" else None
    case.parent.mutate_restore = damage == "mutated_view"
    with pytest.raises(REFUSAL):
        _initial_prepare(case, saved)
    fx.equal(case.runtime.checkpoint_state(), before)
    case.parent.restore_return = None
    case.parent.mutate_restore = False
    case.runtime.install_restore(prepared=_initial_prepare(case, saved))


@pytest.mark.parametrize("scope", SCOPES)
def test_adaptive_completion_changes_only_owned_history_once(compiled, monkeypatch, scope):
    case = _make(compiled, monkeypatch, "adaptive_rnd", scope, "paced_fifo")
    original_epsilon = case.runtime.epsilon
    assert case.selected.survival_window == 10
    assert case.selected.variance_threshold == 100.0
    assert int(case.selected.min_survival_fraction * case.selected.max_episode_length) == 0
    assert case.selected.decay_rate == 0.9 and case.selected.min_intrinsic_weight == 0.01
    real_survivals = []
    if scope == "per_world":
        untouched = fx.live(case.rig.bank, "B")
        untouched_backend = case.runtime.snapshot_world(world_id="B")["backend"]
    for episode in range(10):
        _begin(case, episode)
        _step(case, monkeypatch, episode, (True, False))
        actual_survival = int(case.rig.env.step_counts[0].item())
        assert actual_survival > 0  # Actual ENV evidence, never a supplied override.
        real_survivals.append(float(actual_survival))
        before = fx.live(case.rig.bank)
        if episode == 9:
            assert len(before["native"]["survival_history"]) == 9
            assert before["native"]["current_intrinsic_weight"] == 0.4
            evidence = torch.tensor(real_survivals, dtype=torch.float32)
            assert torch.var(evidence).item() < case.selected.variance_threshold
            assert torch.mean(evidence).item() > 0
        _close(case, monkeypatch)
        after = fx.live(case.rig.bank)
        fx.equal(after["native"]["rnd_state"], before["native"]["rnd_state"])
        fx.equal(after["gradients"], before["gradients"])
        fx.equal(after["refs"], before["refs"])
        assert after["provider_id"] == before["provider_id"]
        assert after["native"]["survival_history"] == real_survivals
        if episode < 9:
            assert after["native"]["current_intrinsic_weight"] == 0.4
    weight = fx.on_backend(case.rig.bank, lambda provider: provider.get_intrinsic_weight())
    assert weight == after["native"]["current_intrinsic_weight"] < 0.4
    assert weight == pytest.approx(max(0.4 * case.selected.decay_rate, case.selected.min_intrinsic_weight))
    counters, pending = fx.native_ledger(after["native"], "adaptive_rnd")
    assert counters["optimizer_updates"] == 5 and len(pending) == 0
    assert counters["admitted_rows"] == counters["consumed_rows"] == 10 and counters["dropped_rows"] == 0
    assert case.runtime.epsilon == original_epsilon
    _begin(case, 10)
    with fx.observe_training(case.rig.bank, "adaptive_rnd") as observed:
        _, _, reward, _ = _step(case, monkeypatch, 10, (True, False))
        assert float(reward.scales[0]) == pytest.approx(weight)
        _, tail = fx.native_ledger(fx.live(case.rig.bank)["native"], "adaptive_rnd")
        assert len(tail) == 1
        _step(case, monkeypatch, 11, (True, False))
    continued = fx.live(case.rig.bank)
    next_counters, pending = fx.native_ledger(continued["native"], "adaptive_rnd")
    assert observed and next_counters["optimizer_updates"] == counters["optimizer_updates"] + 1 and len(pending) == 0
    assert next_counters["admitted_rows"] == next_counters["consumed_rows"] == 12 and next_counters["dropped_rows"] == 0
    assert case.runtime.epsilon == original_epsilon
    with pytest.raises(AssertionError):
        fx.equal(fx.learned(continued["native"], "adaptive_rnd"), fx.learned(after["native"], "adaptive_rnd"))
    if scope == "per_world":
        fx.equal(fx.live(case.rig.bank, "B"), untouched)
        fx.equal(case.runtime.snapshot_world(world_id="B")["backend"], untouched_backend)


@pytest.mark.parametrize("family", FAMILIES)
def test_public_runtime_initial_restore_and_current_policy_only(compiled, monkeypatch, family):
    case = _make(compiled, monkeypatch, family, "shared", "paced_fifo")
    saved = case.runtime.checkpoint_state()
    assert not hasattr(rp, "is_legacy_policy_payload")
    assert not hasattr(rp.ResolvedExplorationPolicy, "legacy_shared_payload")
    current = rp.ResolvedExplorationPolicy.from_dict(saved["policy"])
    fx.equal(current.to_dict(), saved["policy"])
    assert current.seed_policy == "legacy_shared_v1"
    assert current.curiosity_scope == "shared"
    for key in rp.SCOPE_FIELDS:
        missing = deepcopy(saved["policy"])
        missing.pop(key)
        with pytest.raises(REFUSAL):
            rp.ResolvedExplorationPolicy.from_dict(missing)
    destination = _make(compiled, monkeypatch, family, "shared", "paced_fifo")
    destination.runtime.install_restore(prepared=_initial_prepare(destination, saved))
    fx.equal(destination.runtime.checkpoint_state(), saved)


@pytest.mark.parametrize("scope", SCOPES)
def test_private_initialization_is_never_ordinary_restore_fallback(compiled, monkeypatch, scope):
    source = _make(compiled, monkeypatch, "none", "shared", "paced_fifo")
    target = _make(compiled, monkeypatch, "none", scope, "paced_fifo")
    saved = source.runtime.checkpoint_state()
    if scope == "per_world":
        before = target.runtime.checkpoint_state()
        with pytest.raises(REFUSAL):
            _initial_prepare(target, saved)
        fx.equal(target.runtime.checkpoint_state(), before)
        target.parent.cadence = deepcopy(saved["cadence"])
        prepared = target.runtime.prepare_private_initialization(
            state=saved, initialization="fresh_private", parent_restore=None, validate_parent_restore=None
        )
        target.runtime.install_restore(prepared=prepared)
        assert target.runtime.checkpoint_state()["bank"]["bank_phase"] == "initial"
    else:
        with pytest.raises(REFUSAL):
            target.runtime.prepare_private_initialization(
                state=saved, initialization="fresh_private", parent_restore=None, validate_parent_restore=None
            )


class GuardPreworkReachedError(AssertionError):
    """Outside REFUSAL: an ordinary child/preflight rejection cannot hide this."""


class UnreadGuardState(dict):
    """Require operation-entry refusal before even owning/inspecting input."""

    def _reject(self, *args, **kwargs):
        raise GuardPreworkReachedError("runtime inspected state before rejecting reentry")

    __getitem__ = _reject
    __iter__ = _reject
    __len__ = _reject
    __deepcopy__ = _reject
    keys = _reject
    items = _reject
    values = _reject
    get = _reject


@pytest.mark.parametrize(
    "operation",
    (
        "begin",
        "stamp",
        "reward",
        "service",
        "prepare_completion",
        "commit_completion",
        "empty",
        "quarantine",
        "prepare_restore",
        "install",
        "initialize",
    ),
)
def test_guard_covers_all_bank_forwarding_entries(compiled, monkeypatch, operation):
    case = _make(compiled, monkeypatch, "none", "per_world", "paced_fifo")
    _begin(case, 0)
    context, stamp, _, _ = _step(case, monkeypatch, 0, (True, False))
    _close(case, monkeypatch)
    outcomes = _parent_outcomes(case, 100)
    case.parent.record(100, outcomes)
    bank_outcomes, bank_token = case.completions[-1]
    arguments = dict(context=context, stamp=stamp, accepted=case.rig.accepted)
    saved = case.runtime.checkpoint_state()
    unread = UnreadGuardState(saved)
    # Some arguments are intentionally inapplicable after completion. Neither
    # ordinary preflight refusal nor a child refusal is accepted as guard proof:
    # require the distinct guard error and fail outside REFUSAL on any prework.
    actions = {
        "begin": lambda: case.runtime.begin_episode(accepted=case.rig.accepted),
        "stamp": lambda: case.runtime.prepare_step_stamp(
            accepted=case.rig.accepted,
            world_ids=case.rig.accepted.world_ids,
            active_on_entry=context.active_on_entry,
            vector_tick=context.vector_tick,
        ),
        "reward": lambda: case.runtime.reward(**arguments, update_stats=True),
        "service": lambda: case.runtime.admit_and_service(**arguments),
        "prepare_completion": lambda: case.runtime.prepare_completion(
            accepted=case.rig.accepted,
            boundary_key=case.rig.accepted.batch_episode,
            completion_content=_content(bank_outcomes),
            outcomes=bank_outcomes,
            participated_world_ids=tuple(event.world_id for event in bank_outcomes),
        ),
        "commit_completion": lambda: case.runtime.commit_completion(prepared=bank_token),
        "empty": lambda: case.runtime.prepare_empty_episode_evidence(accepted=case.rig.accepted),
        "quarantine": lambda: case.runtime.quarantine_episode(accepted=case.rig.accepted, reason="runtime_failure"),
        "prepare_restore": lambda: case.runtime.prepare_restore(
            state=unread, mode="initial", accepted=None, parent_restore=None, validate_parent_restore=None
        ),
        "install": lambda: case.runtime.install_restore(prepared=object()),
        "initialize": lambda: case.runtime.prepare_private_initialization(
            state=unread, initialization="fresh_private", parent_restore=None, validate_parent_restore=None
        ),
    }
    revision = case.rig.bank.mutation_revision
    reports = len(case.rig.reports)
    rng = torch.get_rng_state().clone()
    restores = len(case.parent.restore_calls)
    reached = []

    def child_prework(*args, **kwargs):
        reached.append(operation)
        raise GuardPreworkReachedError("runtime dispatched to BANK before rejecting reentry")

    boundary = {
        "begin": "begin_episode",
        "stamp": "prepare_step_stamp",
        "reward": "reward",
        "service": "admit_and_service",
        "prepare_completion": "prepare_completion",
        "commit_completion": "commit_completion",
        "empty": "prepare_empty_episode_evidence",
        "quarantine": "quarantine_episode",
        "prepare_restore": "prepare_restore",
        "install": "install_restore",
        "initialize": "prepare_private_initialization",
    }
    nested_attempts = []

    def nested_attempt():
        nested_attempts.append(operation)
        nested_reports = len(case.rig.reports)
        try:
            actions[operation]()
        finally:
            assert len(case.rig.reports) == nested_reports

    case.parent.commit_action = nested_attempt
    with monkeypatch.context() as patch:
        patch.setattr(case.rig.bank, boundary[operation], child_prework)
        with pytest.raises(RuntimeError, match="reentrant runtime operation"):
            case.runtime.commit_batch_episode(batch_episode=100, outcomes=outcomes)
    assert not reached
    assert nested_attempts == [operation]
    assert case.rig.bank.mutation_revision == revision
    assert len(case.rig.reports) == reports + 1
    assert case.rig.reports[-1].operation == "runtime_parent_commit"
    owned_bytes = 2 * sum(
        value.numel() * value.element_size()
        for event in outcomes
        for value in (event.outcome.final_observation, event.outcome.final_meters)
    )
    assert case.rig.reports[-1].known_tensor_bytes == owned_bytes
    assert case.rig.reports[-1].components == (("runtime_owned_input_and_callback_views", owned_bytes),)
    assert len(case.parent.restore_calls) == restores
    fx.equal(torch.get_rng_state(), rng)
    fx.equal(case.runtime.checkpoint_state(), saved)
    case.parent.commit_action = None
    case.runtime.commit_batch_episode(batch_episode=100, outcomes=outcomes)


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def _load_protected(path, expected_sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha
    return checkpoint_io.safe_torch_load(path, map_location="cpu", allow_unsafe_pickle=True)


def _historical(label):
    directory = FIXTURES / "bac_historical"
    manifest = json.loads((directory / "portable-manifest.json").read_text())
    record = next(item for item in manifest["canonical_artifacts"] if item["label"] == label)
    path = directory / record["artifact"]
    payload = _load_protected(path, record["sha256"])
    assert payload["version"] == record["demo_version"] == 9
    assert payload["population_state"]["version"] == record["population_version"] == 6
    assert list(payload) == record["outer_keys"]
    assert list(payload["population_state"]) == record["population_keys"]
    return payload, path, record["sha256"]


@pytest.mark.parametrize("label", ("uniform", "per", "sequence-trained"))
def test_protected_historical_artifact_archive_query_export(label, tmp_path):
    """Actual read-only history, not full native admission via a fake validator."""
    payload, path, digest = _historical(label)
    original = deepcopy(payload)
    policy = hc.resolve_historical_access(payload, requested_mode="auto")
    assert policy.effective_mode == "archived_history_fresh_episode"
    assert policy.active_retained_transitions == 0
    assert policy.approval_reference == "BAC-HISTORY-A-2026-11-01"
    assert "source provider was AdaptiveIntrinsicExploration" in policy.guarantees
    with pytest.raises(hc.HistoricalLegalityUnavailable):
        hc.resolve_historical_access(payload, requested_mode="recorded_full_resume")
    replay = payload["population_state"]["replay_buffer"]
    archive = hc.archive_standalone_replay(replay)
    assert archive.archived_row_count == policy.archived_row_count > 0
    assert archive.reward_semantics == "historical_recorded_pre_fix"
    assert archive.source_formats["scope"] == "standalone_replay"
    fx.equal(archive.original_state, replay)
    rows = archive.query_rows(offset=0, limit=archive.archived_row_count)
    episodes = replay["episodes"] if replay["replay_kind"] == "sequential" else [replay]
    for field in ("observations", "actions", "rewards", "next_observations", "dones"):
        fx.equal(rows[field], torch.cat([episode[field] for episode in episodes]))
    for field in ("rewards_extrinsic", "rewards_intrinsic", "rewards_shaping"):
        present = torch.cat([torch.full_like(episode["dones"], episode[field] is not None, dtype=torch.bool) for episode in episodes])
        fx.equal(rows[f"{field}_present"], present)
        if present.any():
            values = torch.cat([torch.zeros_like(episode["rewards"]) if episode[field] is None else episode[field] for episode in episodes])
            fx.equal(rows[field][present], values[present])
        else:
            assert field not in rows
    assert "next_action_masks" not in rows and "legality_recorded" not in rows
    rows["rewards"].add_(123)
    fx.equal(archive.original_state, replay)
    destination = tmp_path / f"{label}-archive.pt"
    receipt = archive.export(destination)
    assert receipt.row_count == archive.archived_row_count
    assert receipt.source_digest == archive.source_digest
    assert receipt.output_digest == "artifact-sha256:" + hashlib.sha256(destination.read_bytes()).hexdigest()
    exported = checkpoint_io.safe_torch_load(destination, map_location="cpu", allow_unsafe_pickle=True)
    fx.equal(exported, replay)
    with pytest.raises(FileExistsError):
        archive.export(destination)
    fx.equal(payload, original)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("family", FAMILIES)
def test_historical_provider_provenance_does_not_select_current_runtime(compiled, monkeypatch, family):
    payload, path, digest = _historical("uniform")
    historical_provider = deepcopy(payload["population_state"]["exploration_state"])
    assert "rnd_state" in historical_provider
    assert {"fixed_network", "predictor_network", "optimizer"} <= set(historical_provider["rnd_state"])
    case = _make(compiled, monkeypatch, family, "per_world", "paced_fifo")
    assert case.runtime.checkpoint_state()["policy"]["strategy"] == family
    assert fx.on_backend(case.rig.bank, lambda provider: type(provider).__name__) == CLASSES[family]
    fx.equal(payload["population_state"]["exploration_state"], historical_provider)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    # No matching-subtree installation is claimed: actual parent projector and
    # native historical validator remain missing required integration owners.


@pytest.mark.parametrize(
    "directory,filename,manifest_key",
    (
        ("bac_per_current5", "per5-captured.pt", "files"),
        ("bac_per_current5", "per5-captured-with-per4-archive.pt", "files"),
        ("bac_sequence_current6", "sequence6-captured.pt", "artifacts"),
        ("bac_sequence_current6", "sequence6-captured-with-sequence5-archive.pt", "artifacts"),
    ),
)
def test_actual_current_replay_preserved_in_explicit_hc_component_wrapper(directory, filename, manifest_key):
    folder = FIXTURES / directory
    manifest = json.loads((folder / "portable-manifest.json").read_text())
    digest = manifest[manifest_key][filename]["sha256"]
    path = folder / filename
    replay = _load_protected(path, digest)
    original = deepcopy(replay)
    episodes = replay["episodes"] if replay["replay_kind"] == "sequential" else [replay]
    masks = episodes[0]["next_action_masks"]
    # Explicit HC component transport around genuine replay capture. These
    # metadata are NOT represented as a genuine native demo/population artifact.
    component = {
        "version": 10,
        "action_dim": masks.shape[1],
        "population_state": {"version": 7, "replay_buffer": replay},
        "historical_archives": deepcopy(replay["historical_archives"]),
    }

    def must_not_be_called(owned):
        pytest.fail("current captured replay dispatched to historical native validator")

    envelope = hc.prepare_historical_envelope(component, requested_mode="auto", validate_legacy=must_not_be_called)
    assert envelope.policy.effective_mode == "recorded_full_resume"
    assert envelope.policy.active_retained_transitions == 3
    assert len(envelope.archives) == len(replay["historical_archives"])
    fx.equal(envelope.available_learned_state["population_state"]["replay_buffer"], original)
    encoded = hc.encode_historical_envelope(envelope)
    decoded = hc.decode_historical_envelope(encoded)
    fx.equal(decoded.available_learned_state, envelope.available_learned_state)
    assert decoded.policy.archived_row_count == sum(item.archived_row_count for item in envelope.archives)
    with pytest.raises(ValueError):
        hc.resolve_historical_access(component, requested_mode="archived_history_fresh_episode")
    encoded["available_learned_state"]["population_state"]["replay_buffer"]["capacity"] = 999
    fx.equal(decoded.available_learned_state["population_state"]["replay_buffer"], original)
    fx.equal(replay, original)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
