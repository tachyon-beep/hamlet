"""Actual POP/ENV handoff tests; the local boundary driver does not certify T26/native restore."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import pytest
import torch

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.regressions.fixtures.curiosity import compiled as compiled
from tests.test_townlet.regressions.fixtures.curiosity import equal, policy
from tests.test_townlet.regressions.fixtures.training_parent import ParentFixture, make_configured_parent
from townlet.config import exploration_policy as policy_types
from townlet.config.exploration_policy import EXPLORATION_RUNTIME_DIAGNOSTIC_SCHEMA, EXPLORATION_RUNTIME_SCHEMA
from townlet.environment.vectorized_env import WorldReceiptIssuer
from townlet.exploration.curiosity_checkpoint import CURIOSITY_DIAGNOSTIC_SCHEMA
from townlet.population.vectorized import POPULATION_CHECKPOINT_FORMAT_VERSION, VectorizedPopulation
from townlet.training import clock_ledger as clock_types
from townlet.training.replay_contract import FlatReplayRequest, UniformReplayPolicy

IDS = ("parent-A", "parent-B", "parent-C", "parent-D", "parent-E", "parent-F", "parent-G", "parent-H")
FAMILIES = ("none", "count_based", "rnd", "adaptive_rnd", "icm")
UNITS = {
    "vector_ticks",
    "eligible_transitions",
    "optimizer_updates",
    "completed_batch_episodes",
    "predictor_admitted_rows",
    "predictor_consumed_minibatches",
    "predictor_dropped_rows",
}


def make_parent(
    compiled: Any, family: str = "none", scope: str = "shared", *, selected_policy: Any = None, level_name: str = "L0_test"
) -> ParentFixture:
    selected = compiled.get_level(level_name)
    if selected_policy is None:
        if level_name == "L0_test":
            selected_policy = policy(compiled, family, scope)
        else:
            drive = declare_intrinsic(family, scope=scope)
            selected_policy = policy_types.resolve_exploration_policy(
                drive,
                behaviour=selected.learner.behaviour,
                worlds=selected.run.identity.worlds,
                progress_measure="episode_length",
                progress_better="higher",
            )
    return make_configured_parent(
        compiled,
        IDS,
        selected_policy,
        train_frequency=1,
        batch_size=2,
        sequence_length=8,
        max_grad_norm=10.0,
        max_episodes=2,
        horizon=20,
        min_transitions=2,
        level_name=level_name,
    )


def identity(accepted: Any) -> dict[str, Any]:
    return {
        "batch_episode": accepted.batch_episode,
        "world_ids": list(accepted.world_ids),
        "world_episode_seqs": list(accepted.world_episode_seqs),
    }


def progress(pop: VectorizedPopulation) -> dict[str, Any]:
    reading = pop.vector_step_progress
    assert set(reading) == {"vector_tick", "status", "last_reached_stage", "accepted_identity"}
    return reading


def assert_failed(rig: ParentFixture, stage: str, tick: int) -> None:
    reading = progress(rig.population)
    assert reading == {
        "vector_tick": 1,
        "status": "failed",
        "last_reached_stage": stage,
        "accepted_identity": identity(rig.record.accepted),
    }
    assert rig.population.total_steps == rig.population.clock_ledger.vector_ticks == tick


def observe_runtime(monkeypatch: Any, rig: ParentFixture) -> dict[str, list[Any]]:
    calls: dict[str, list[Any]] = {"reward": [], "service": []}
    reward, service = rig.runtime.reward, rig.runtime.admit_and_service

    def reward_call(**kwargs: Any) -> Any:
        result = reward(**kwargs)
        calls["reward"].append((kwargs, result))
        return result

    def service_call(**kwargs: Any) -> Any:
        result = service(**kwargs)
        calls["service"].append((kwargs, result))
        return result

    monkeypatch.setattr(rig.runtime, "reward", reward_call)
    monkeypatch.setattr(rig.runtime, "admit_and_service", service_call)
    return calls


def test_current_runtime_constructor_and_telemetry(compiled: Any) -> None:
    """First focused RED must reach actual POP's current-runtime telemetry seam."""
    rig = make_parent(compiled)
    assert rig.population.exploration is rig.runtime
    assert rig.population.token_spec.total_dims == rig.population.current_obs.shape[1]
    rig.population.sync_exploration_metrics()
    equal(rig.population.current_epsilons, rig.runtime.epsilon_tensor(batch_size=len(IDS), device="cpu"))
    assert rig.population.clock_ledger == clock_types.ClockLedger()


def test_reservation_reset_returns_actual_world_record_and_pop_receipt(compiled: Any) -> None:
    rig = make_parent(compiled)
    rig.enter()
    assert rig.record.accepted.world_ids == IDS
    assert rig.record.accepted.world_episode_seqs == (1,) * len(IDS)
    assert rig.population.total_steps == 0
    assert rig.population.clock_ledger == clock_types.ClockLedger()
    assert rig.env.world_phase == "active"
    assert rig.population.vector_step_progress is None


def test_equal_preparation_is_owned_pure_and_identity_only(compiled: Any) -> None:
    rig = make_parent(compiled)
    rig.enter()
    candidate = rig.candidate()
    before = rig.runtime.checkpoint_state()
    rng = torch.get_rng_state().clone()
    world_tick = rig.env.global_tick
    prepared = rig.population.prepare_vector_step(**candidate)
    assert type(prepared) is clock_types.PreparedVectorStep
    assert rig.population.prepare_vector_step(**candidate) is prepared
    equal(rig.runtime.checkpoint_state(), before)
    equal(torch.get_rng_state(), rng)
    assert rig.env.global_tick == world_tick
    assert rig.population.total_steps == 0
    original = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in candidate.items()}
    candidate["predecessor"].add_(10)
    with pytest.raises((ValueError, RuntimeError)):
        rig.population.prepare_vector_step(**candidate)
    assert rig.population.prepare_vector_step(**original) is prepared
    for foreign in (clock_types.PreparedVectorStep(), copy.copy(prepared)):
        with pytest.raises((ValueError, RuntimeError)):
            rig.population.claim_vector_step(prepared=foreign, **original)
    assert rig.population.claim_vector_step(prepared=prepared, **original) == 1
    with pytest.raises((ValueError, RuntimeError)):
        rig.population.claim_vector_step(prepared=prepared, **original)
    assert rig.env.global_tick == world_tick  # A direct claim is not physics or service.
    equal(rig.runtime.checkpoint_state(), before)


@pytest.mark.parametrize("changed", ("accepted", "world_ids", "predecessor", "actions", "active_on_entry"))
def test_changed_pending_content_refuses_without_new_claim(compiled: Any, changed: str) -> None:
    rig = make_parent(compiled)
    rig.enter()
    original = rig.candidate()
    prepared = rig.population.prepare_vector_step(**original)
    candidate = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in original.items()}
    if changed == "accepted":
        candidate[changed] = copy.copy(original[changed])
    elif changed == "world_ids":
        candidate[changed] = IDS[::-1]
    elif changed == "predecessor":
        candidate[changed][0, 0] += 1
    elif changed == "actions":
        candidate[changed][0] = (candidate[changed][0] + 1) % rig.population.action_dim
    else:
        candidate[changed][0] = ~candidate[changed][0]
    before = rig.runtime.checkpoint_state()
    with pytest.raises((ValueError, RuntimeError)):
        rig.population.prepare_vector_step(**candidate)
    with pytest.raises((ValueError, RuntimeError)):
        rig.population.claim_vector_step(prepared=prepared, **candidate)
    equal(rig.runtime.checkpoint_state(), before)
    assert rig.population.total_steps == rig.env.global_tick == 0
    assert rig.population.claim_vector_step(prepared=prepared, **original) == 1


@pytest.mark.parametrize(
    "field,kind",
    (("predecessor", "shape"), ("predecessor", "nan"), ("actions", "dtype"), ("actions", "bounds"), ("active_on_entry", "dtype")),
)
def test_prepare_rejects_whole_input_geometry(compiled: Any, field: str, kind: str) -> None:
    rig = make_parent(compiled)
    rig.enter()
    candidate = rig.candidate()
    if kind == "shape":
        candidate[field] = candidate[field][:-1]
    elif kind == "nan":
        candidate[field][0, 0] = float("nan")
    elif kind == "bounds":
        candidate[field][0] = rig.population.action_dim
    else:
        candidate[field] = candidate[field].float()
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        rig.population.prepare_vector_step(**candidate)
    assert rig.population.total_steps == rig.env.global_tick == 0
    assert rig.population.claim_vector_step(prepared=rig.population.prepare_vector_step(**rig.candidate()), **rig.candidate()) == 1


def test_foreign_destination_cannot_claim_actual_issued_handle(compiled: Any) -> None:
    source, target = make_parent(compiled), make_parent(compiled)
    source.enter()
    target.enter()
    prepared = source.population.prepare_vector_step(**source.candidate())
    with pytest.raises((ValueError, RuntimeError)):
        target.population.claim_vector_step(prepared=prepared, **target.candidate())
    assert target.population.total_steps == target.env.global_tick == 0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("scope", ("shared", "per_world"))
def test_actual_parent_handoff_single_reward_service_and_replay(compiled: Any, monkeypatch: Any, family: str, scope: str) -> None:
    """Actual ENV/composer/replay; requires the separately implemented ENV handoff consumer."""
    rig = make_parent(compiled, family, scope)
    rig.enter()
    before = rig.population.current_obs.clone()
    calls = observe_runtime(monkeypatch, rig)
    inserted: list[dict[str, Any]] = []
    original_push = rig.population.replay_buffer.push_recorded

    def push(**kwargs: Any) -> None:
        original_push(**kwargs)
        inserted.append(copy.deepcopy(kwargs))

    monkeypatch.setattr(rig.population.replay_buffer, "push_recorded", push)
    state = rig.population.step_population(rig.env)
    handoff = state.info["intrinsic_transition"]
    assert type(handoff) is policy_types.IntrinsicStepHandoff
    assert len(calls["reward"]) == len(calls["service"]) == 1
    reward_args, reward = calls["reward"][0]
    service_args, receipts = calls["service"][0]
    assert reward_args["update_stats"] is True
    for args in (reward_args, service_args):
        assert args["context"] is handoff.context
        assert args["stamp"] is handoff.stamp
        assert args["accepted"] is handoff.accepted is rig.record.accepted
    equal(handoff.context.predecessor, before)
    equal(handoff.context.actions, state.actions)
    equal(handoff.context.successor, state.observations)
    equal(handoff.context.active_on_entry, state.info["active_on_entry"])
    assert handoff.context.vector_tick == rig.population.total_steps == 1
    assert handoff.stamp.world_ids == IDS
    assert inserted and rig.population.replay_buffer.retained_transitions == int(state.info["active_on_entry"].sum())
    actual = inserted[0]
    equal(actual["observations"], before)
    equal(actual["next_observations"], state.observations)
    equal(actual["rewards"], state.rewards)
    equal(actual["next_action_masks"], state.info["successor_action_masks"])
    equal(state.intrinsic_rewards, reward.raw)
    ledger = rig.population.clock_ledger
    assert ledger.vector_ticks == 1
    assert ledger.eligible_transitions == len(IDS)
    assert ledger.predictor_admitted_rows == sum(receipt.admitted_rows for receipt in receipts)
    assert ledger.predictor_consumed_minibatches == sum(receipt.optimizer_updates for receipt in receipts)
    assert ledger.predictor_dropped_rows == sum(receipt.dropped_rows for receipt in receipts)
    assert ledger.optimizer_updates == rig.population.training_step_counter == 1
    request = FlatReplayRequest(len(IDS), 2, UniformReplayPolicy(type="uniform"))
    assert rig.population.replay_buffer.readiness(request).ready
    batch = rig.population.replay_buffer.sample_batch(request, lineage=None)
    equal(batch.rewards, state.rewards[batch.unit_ids])
    equal(batch.next_observations, state.observations[batch.unit_ids])
    equal(batch.next_action_masks, state.info["successor_action_masks"][batch.unit_ids])
    assert progress(rig.population) == {
        "vector_tick": 1,
        "status": "completed",
        "last_reached_stage": "completed",
        "accepted_identity": identity(rig.record.accepted),
    }
    # Cached component retry is genuine; it never invokes another POP/ENV step.
    saved = rig.runtime.checkpoint_state()
    equal(rig.runtime.reward(**reward_args).raw, reward.raw)
    equal(rig.runtime.admit_and_service(**service_args), receipts)
    equal(rig.runtime.checkpoint_state(), saved)
    assert rig.population.total_steps == rig.env.global_tick == 1


def test_step_nonreentry_refuses_before_second_env_execution(compiled: Any, monkeypatch: Any) -> None:
    rig = make_parent(compiled)
    rig.enter()
    select = rig.runtime.select_actions
    env_step = rig.env.step
    executions: list[None] = []

    def recursive_select(*args: Any, **kwargs: Any) -> Any:
        with pytest.raises(RuntimeError, match="(?i)reentran"):
            rig.population.step_population(rig.env)
        return select(*args, **kwargs)

    def physical_step(*args: Any, **kwargs: Any) -> Any:
        executions.append(None)
        return env_step(*args, **kwargs)

    monkeypatch.setattr(rig.runtime, "select_actions", recursive_select)
    monkeypatch.setattr(rig.env, "step", physical_step)
    rig.population.step_population(rig.env)
    assert len(executions) == 1
    assert rig.population.total_steps == 1


@pytest.mark.parametrize(
    "seam,stage,advanced",
    (("env", "executing", 0), ("replay", "env_returned", 0), ("service", "replay_admitted", 0), ("pace", "advanced", 1)),
)
def test_partial_failure_records_reached_cut_and_refuses_reexecution(
    compiled: Any, monkeypatch: Any, seam: str, stage: str, advanced: int
) -> None:
    rig = make_parent(compiled, "rnd")
    rig.enter()
    physical_calls: list[None] = []
    env_step = rig.env.step

    def physical_step(*args: Any, **kwargs: Any) -> Any:
        physical_calls.append(None)
        result = env_step(*args, **kwargs)
        if seam == "env":
            raise RuntimeError("injected after actual physics")
        return result

    monkeypatch.setattr(rig.env, "step", physical_step)
    if seam == "replay":
        push = rig.population.replay_buffer.push_recorded

        def after_push(**kwargs: Any) -> None:
            push(**kwargs)
            raise RuntimeError("injected after actual replay")

        monkeypatch.setattr(rig.population.replay_buffer, "push_recorded", after_push)
    elif seam == "service":
        service = rig.runtime.admit_and_service

        def after_service(**kwargs: Any) -> Any:
            service(**kwargs)
            raise RuntimeError("injected after actual service")

        monkeypatch.setattr(rig.runtime, "admit_and_service", after_service)
    elif seam == "pace":
        pace = rig.population._pace_replay

        def after_pace() -> None:
            pace()
            raise RuntimeError("injected after actual pacing")

        monkeypatch.setattr(rig.population, "_pace_replay", after_pace)
    with pytest.raises(RuntimeError, match="injected"):
        rig.population.step_population(rig.env)
    assert_failed(rig, stage, advanced)
    assert rig.env.global_tick == 1
    if seam != "env":
        assert rig.population.replay_buffer.retained_transitions == len(IDS)
    with pytest.raises(RuntimeError):
        rig.population.step_population(rig.env)
    assert len(physical_calls) == 1
    assert_failed(rig, stage, advanced)
    if seam == "pace":
        pop = rig.population
        captured: list[dict[str, Any]] = []
        capture = rig.runtime.diagnostic_state

        def observe_diagnostic() -> dict[str, Any]:
            result = capture()
            captured.append(copy.deepcopy(result))
            return result

        monkeypatch.setattr(rig.runtime, "diagnostic_state", observe_diagnostic)
        diagnostic = copy.deepcopy(rig.population.get_checkpoint_state())
        assert len(captured) == 1
        equal(diagnostic["exploration_state"], captured[0])
        assert set(diagnostic) == set(
            "version clock_ledger vector_step_progress q_network optimizer optimizer_parameter_updates optimizer_update_origin scheduler "
            "total_steps exploration_state universe_metadata target_network training_step_counter replay_buffer reward_transform".split()
        )
        assert diagnostic["version"] == POPULATION_CHECKPOINT_FORMAT_VERSION and diagnostic["scheduler"] is pop.scheduler is None
        assert diagnostic["total_steps"] == pop.total_steps == 1
        assert diagnostic["training_step_counter"] == pop.training_step_counter == 0
        equal(diagnostic["clock_ledger"], {name: getattr(pop.clock_ledger, name) for name in UNITS})
        for name, value in (
            ("q_network", pop.q_network.state_dict()),
            ("target_network", pop.target_network.state_dict()),
            ("optimizer", pop.optimizer.state_dict()),
            ("replay_buffer", pop.replay_buffer.serialize()),
        ):
            equal(diagnostic[name], value)
        exploration = diagnostic["exploration_state"]
        assert exploration["schema"] == EXPLORATION_RUNTIME_DIAGNOSTIC_SCHEMA
        assert exploration["bank"]["schema"] == CURIOSITY_DIAGNOSTIC_SCHEMA
        assert exploration["failure_reason"] == exploration["bank"]["failure_reason"] == "runtime_failure"
        equal(diagnostic["vector_step_progress"], rig.population.vector_step_progress)
        assert diagnostic["vector_step_progress"]["status"] == "failed"
        receiver = make_parent(compiled, "rnd")
        equal(diagnostic["universe_metadata"], receiver.population.get_checkpoint_state()["universe_metadata"])
        with pytest.raises(ValueError, match="Failed or in-progress"):
            receiver.population.validate_native_checkpoint_data(diagnostic, mode="completed_boundary")
        fault = RuntimeError("actual diagnostic capture refused")

        def refuse_diagnostic() -> dict[str, Any]:
            raise fault

        monkeypatch.setattr(rig.runtime, "diagnostic_state", refuse_diagnostic)
        with pytest.raises(RuntimeError) as refused:
            pop.get_checkpoint_state()
        assert refused.value is fault


@pytest.mark.parametrize("after_physics", (False, True), ids=("prepared", "cleanup-before-quarantine"))
def test_failed_step_diagnostic_preserves_available_bank(compiled: Any, monkeypatch: Any, after_physics: bool) -> None:
    """A genuine failed POP record must not require fabricating local BANK failure."""
    rig = make_parent(compiled, "rnd")
    rig.enter()
    pop = rig.population
    expected = copy.deepcopy(pop.get_checkpoint_state())
    primary = RuntimeError("actual ENV boundary refusal")
    secondary = RuntimeError("runtime quarantine refused before applying")
    entries: list[None] = []
    physical: list[None] = []
    cleanup: list[tuple[Any, str]] = []
    env_step = rig.env.step

    def refuse_step(*args: Any, **kwargs: Any) -> Any:
        entries.append(None)
        if after_physics:
            env_step(*args, **kwargs)
            physical.append(None)
        raise primary

    def refuse_quarantine(*, accepted: Any, reason: str) -> None:
        cleanup.append((accepted, reason))
        raise secondary

    monkeypatch.setattr(rig.env, "step", refuse_step)
    monkeypatch.setattr(rig.runtime, "quarantine_episode", refuse_quarantine)
    with pytest.raises(RuntimeError) as raised:
        pop.step_population(rig.env)
    assert raised.value is primary
    assert len(entries) == 1 and len(physical) == rig.env.global_tick == int(after_physics)
    assert_failed(rig, "executing" if after_physics else "prepared", 0)
    assert pop.replay_buffer.retained_transitions == pop.training_step_counter == 0
    if after_physics:
        assert len(cleanup) == 1 and cleanup[0][0] is rig.record.accepted and cleanup[0][1] == "runtime_failure"
        assert len(primary.__notes__) == 1 and repr(secondary) in primary.__notes__[0]
        assert rig.env.world_phase == "quarantined"
    else:
        assert not cleanup and not getattr(primary, "__notes__", [])
        assert rig.env.world_phase == "active"
    with pytest.raises(RuntimeError):
        pop.step_population(rig.env)
    assert len(entries) == 1 and len(physical) == int(after_physics)
    healthy = copy.deepcopy(rig.runtime.checkpoint_state())
    diagnostic = copy.deepcopy(pop.get_checkpoint_state())
    assert set(diagnostic) == set(
        "version clock_ledger vector_step_progress q_network optimizer optimizer_parameter_updates optimizer_update_origin scheduler "
        "total_steps exploration_state universe_metadata target_network training_step_counter replay_buffer reward_transform".split()
    )
    exploration = copy.deepcopy(diagnostic["exploration_state"])
    for payload, reference, schema in (
        (exploration, healthy, policy_types.EXPLORATION_RUNTIME_DIAGNOSTIC_SCHEMA),
        (exploration["bank"], healthy["bank"], CURIOSITY_DIAGNOSTIC_SCHEMA),
    ):
        assert payload["schema"] == schema and payload.pop("failure_reason") is None
        payload["schema"] = reference["schema"]
    equal(exploration, healthy)
    expected["exploration_state"] = diagnostic["exploration_state"]  # Full current producer payload checked above.
    expected["vector_step_progress"] = pop.vector_step_progress
    equal(diagnostic, expected)
    assert diagnostic["vector_step_progress"]["status"] == "failed"
    receiver = make_parent(compiled, "rnd")
    with pytest.raises(ValueError, match="Failed or in-progress"):
        receiver.population.validate_native_checkpoint_data(diagnostic, mode="completed_boundary")


def test_current_initial_transport_has_complete_exact_ledger(compiled: Any) -> None:
    rig = make_parent(compiled)
    checkpoint = rig.population.get_checkpoint_state()
    assert checkpoint["version"] == POPULATION_CHECKPOINT_FORMAT_VERSION
    assert set(checkpoint) == {
        "version",
        "q_network",
        "optimizer",
        "optimizer_parameter_updates",
        "optimizer_update_origin",
        "reward_transform",
        "scheduler",
        "total_steps",
        "exploration_state",
        "universe_metadata",
        "target_network",
        "training_step_counter",
        "replay_buffer",
        "clock_ledger",
        "vector_step_progress",
    }
    assert checkpoint["optimizer_parameter_updates"] == [0 for group in rig.population.optimizer.param_groups for _ in group["params"]]
    assert checkpoint["optimizer_update_origin"] is None
    assert checkpoint["reward_transform"] == {"policy": {"type": "none"}, "scale": None}
    assert checkpoint["vector_step_progress"] is None
    assert set(checkpoint["clock_ledger"]) == UNITS
    assert all(type(value) is int and value == 0 for value in checkpoint["clock_ledger"].values())
    assert checkpoint["exploration_state"]["schema"] == EXPLORATION_RUNTIME_SCHEMA
    rig.population.validate_native_checkpoint_data(checkpoint, mode="initial")


@pytest.mark.parametrize("corrupt", ("bool", "float", "int_subclass", "negative", "extra", "missing", "tick", "old_version"))
def test_bad_current_ledger_refuses_before_population_mutation(compiled: Any, corrupt: str) -> None:
    source, target = make_parent(compiled), make_parent(compiled)
    incoming = copy.deepcopy(source.population.get_checkpoint_state())
    before = copy.deepcopy(target.population.get_checkpoint_state())
    ledger = incoming["clock_ledger"]
    if corrupt == "extra":
        ledger["invented_clock"] = 0
    elif corrupt == "missing":
        del ledger["eligible_transitions"]
    elif corrupt == "tick":
        ledger["vector_ticks"] = 1
    elif corrupt == "old_version":
        incoming["version"] = 7
    elif corrupt == "int_subclass":

        class IntegerAlias(int):
            pass

        ledger["eligible_transitions"] = IntegerAlias(0)
    else:
        ledger["eligible_transitions"] = {"bool": True, "float": 0.0, "negative": -1}[corrupt]
    with pytest.raises(ValueError):
        target.population.validate_native_checkpoint_data(incoming, mode="initial")
    equal(target.population.get_checkpoint_state(), before)


def test_completed_progress_snapshot_is_owned_portable_data(compiled: Any) -> None:
    rig = make_parent(compiled)
    rig.enter()
    rig.population.step_population(rig.env)
    reading = progress(rig.population)
    assert reading["accepted_identity"] == identity(rig.record.accepted)
    reading["accepted_identity"]["world_ids"].reverse()
    assert progress(rig.population)["accepted_identity"] == identity(rig.record.accepted)
    saved = rig.population.get_checkpoint_state()
    assert saved["clock_ledger"]["vector_ticks"] == saved["total_steps"] == 1
    equal(saved["vector_step_progress"], progress(rig.population))


def test_preclaim_refusal_does_not_enter_env_or_advance_vector_clock(compiled: Any, monkeypatch: Any) -> None:
    rig = make_parent(compiled)
    rig.enter()
    executions: list[None] = []
    env_step = rig.env.step

    def observe_env(*args: Any, **kwargs: Any) -> Any:
        executions.append(None)
        return env_step(*args, **kwargs)

    def refuse_selection(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("injected preclaim selection refusal")

    monkeypatch.setattr(rig.env, "step", observe_env)
    monkeypatch.setattr(rig.population, "_select_eligible", refuse_selection)
    with pytest.raises(ValueError, match="preclaim"):
        rig.population.step_population(rig.env)
    assert not executions
    assert rig.population.total_steps == rig.population.clock_ledger.vector_ticks == 0
    assert rig.env.global_tick == 0


@pytest.mark.parametrize("after_child", (False, True))
def test_batch_commit_failure_retains_exact_retry_custody(compiled: Any, monkeypatch: Any, after_child: bool) -> None:
    rig = make_parent(compiled)
    rig.enter()
    rig.population.step_population(rig.env)
    for lane in range(len(IDS)):
        rig.population.flush_episode(lane, reason="budget")
    events = rig.population.completed_outcomes
    before = rig.runtime.epsilon
    selected = policy(compiled, "none", "shared")
    expected = max(selected.epsilon_end, before * selected.epsilon_decay)
    commit = rig.runtime.commit_batch_episode
    attempts: list[None] = []

    selection = rig.population.current_epsilons.clone()
    precommit = rig.population.clock_ledger
    wrong_content = (replace(events[0], policy_entropy=events[0].policy_entropy + 1.0), *events[1:])
    with pytest.raises(ValueError):
        rig.population.commit_episode_outcomes(wrong_content)
    assert rig.population.clock_ledger == precommit and rig.runtime.epsilon == before
    assert rig.population.batch_commit_progress is None

    def fail_once(**kwargs: Any) -> None:
        attempts.append(None)
        if len(attempts) == 1:
            assert rig.population.clock_ledger == precommit.advance(completed_batch_episodes=1)
            assert rig.runtime.epsilon == before and events[0].batch_episode in rig.population._committed_batches
            with pytest.raises(RuntimeError, match="Reentrant"):
                rig.population.commit_episode_outcomes(events)
            for batch, content in ((1, tuple(events)), (events[0].batch_episode, wrong_content)):
                with pytest.raises(ValueError, match="retained complete batch"):
                    rig.population.validate_committed_batch(batch_episode=batch, outcomes=content)
            if after_child:
                commit(**kwargs)
            raise RuntimeError("delegated batch commitment failure")
        commit(**kwargs)

    monkeypatch.setattr(rig.runtime, "commit_batch_episode", fail_once)
    with pytest.raises(RuntimeError, match="delegated batch"):
        rig.population.commit_episode_outcomes(events)
    assert rig.population.clock_ledger == precommit.advance(completed_batch_episodes=1)
    assert rig.runtime.epsilon == (expected if after_child else before)
    assert rig.population.batch_commit_progress["status"] == "pending"

    def pending_state() -> Any:
        return (
            rig.population.clock_ledger,
            rig.runtime.epsilon,
            rig.population.current_epsilons.clone(),
            rig.population.batch_commit_progress,
            rig.population._checkpoint_revision,
            copy.deepcopy(rig.population._parent_cadence),
            frozenset(rig.population._committed_batches),
            rig.record.accepted,
        )

    pending = pending_state()
    for bad in (
        wrong_content,
        (replace(events[0], batch_episode=1), *events[1:]),
        events[:-1],
        (*events, events[0]),
        tuple(reversed(events)),
    ):
        with pytest.raises((RuntimeError, ValueError)):
            rig.population.commit_episode_outcomes(bad)
        equal(pending_state(), pending)
    with pytest.raises(ValueError, match="retained complete batch"):
        commit(batch_episode=events[0].batch_episode, outcomes=tuple(events))
    with pytest.raises(RuntimeError):
        rig.population.begin_batch_episode(1, 3)
    with pytest.raises(RuntimeError):
        rig.population.step_population(rig.env)
    with pytest.raises(RuntimeError):
        rig.population.sync_exploration_metrics()
    with pytest.raises((ValueError, RuntimeError)):
        rig.population.capture_native_checkpoint_data(mode="completed_boundary")
    with pytest.raises(RuntimeError):
        rig.population.get_checkpoint_state()
    equal(pending_state(), pending)
    equal(rig.population.current_epsilons, selection)
    rig.population.commit_episode_outcomes(copy.deepcopy(events))
    assert rig.population.clock_ledger.completed_batch_episodes == 1
    assert rig.runtime.epsilon == expected
    saved = rig.runtime.checkpoint_state()
    rig.population.validate_parent_cadence(cadence=saved["cadence"], mode="live_episode", accepted=rig.record.accepted, parent_restore=None)
    rig.population.commit_episode_outcomes(events)
    equal(rig.runtime.checkpoint_state(), saved)
    assert rig.population.clock_ledger.completed_batch_episodes == 1
    assert len(attempts) == 2


def test_post_env_reset_failure_never_issues_reusable_activation(compiled: Any, monkeypatch: Any) -> None:
    rig = make_parent(compiled)
    reset, issue = rig.env.reset, WorldReceiptIssuer.issue
    resets: list[Any] = []
    activations: list[Any] = []

    def observe_reset(**kwargs: Any) -> Any:
        record = reset(**kwargs)
        resets.append((kwargs["reservation"], record))
        return record

    def observe_issue(issuer: Any, *, kind: str, payload: Any) -> Any:
        receipt = issue(issuer, kind=kind, payload=payload)
        if issuer.owner is rig.population and kind == "activation":
            activations.append(receipt)
        return receipt

    def refuse_telemetry() -> None:
        raise RuntimeError("post-ENV-reset telemetry failure")

    monkeypatch.setattr(rig.env, "reset", observe_reset)
    monkeypatch.setattr(WorldReceiptIssuer, "issue", observe_issue)
    monkeypatch.setattr(rig.population, "_publish_exploration_metrics", refuse_telemetry)
    with pytest.raises(RuntimeError, match="post-ENV-reset"):
        rig.enter()
    assert len(resets) == 1
    assert resets[0][1].accepted.world_episode_seqs == (1,) * len(IDS)
    assert not activations
    assert rig.env.world_phase == "quarantined"
    with pytest.raises(RuntimeError):
        rig.population.reset(reservation=resets[0][0], retired_world_ids=())
    assert len(resets) == 1
    assert rig.population.total_steps == rig.population.clock_ledger.vector_ticks == 0


@pytest.mark.parametrize("after_child", (False, True))
def test_identical_commit_request_retries_pending_child(compiled: Any, monkeypatch: Any, after_child: bool) -> None:
    rig = make_parent(compiled)
    rig.enter()
    rig.population.step_population(rig.env)
    settled = rig.complete()
    rig.enter(batch=1)
    assert rig.record.accepted.world_episode_seqs == (2,) * len(IDS)
    assert rig.env.global_tick == 0 and rig.population.total_steps == 1
    rig.population.step_population(rig.env)
    for lane in range(len(IDS)):
        rig.population.flush_episode(lane, reason="budget")
    # Receipts cover the latest committed batch only, so the retried request names the open batch alone.
    request = rig.population.completed_outcomes
    before, commit, attempts = rig.runtime.epsilon, rig.runtime.commit_batch_episode, []
    selected = policy(compiled, "none", "shared")
    expected = max(selected.epsilon_end, before * selected.epsilon_decay)

    def fail_once(**kwargs: Any) -> None:
        attempts.append(kwargs["batch_episode"])
        if len(attempts) == 1:
            if after_child:
                commit(**kwargs)
            raise RuntimeError("delegated second-batch failure")
        commit(**kwargs)

    monkeypatch.setattr(rig.runtime, "commit_batch_episode", fail_once)
    with pytest.raises(RuntimeError, match="second-batch"):
        rig.population.commit_episode_outcomes(request)
    assert rig.population.clock_ledger.completed_batch_episodes == 2
    assert rig.runtime.epsilon == (expected if after_child else before)
    with pytest.raises(RuntimeError):
        rig.population.commit_episode_outcomes(settled)
    rig.population.commit_episode_outcomes(request)
    assert rig.population.clock_ledger.completed_batch_episodes == 2 and rig.runtime.epsilon == expected
    with pytest.raises(ValueError, match="not published"):
        rig.population.commit_episode_outcomes(settled)
    saved = rig.runtime.checkpoint_state()
    rig.population.commit_episode_outcomes(request)
    equal(rig.runtime.checkpoint_state(), saved)
    assert attempts == [1, 1]


@pytest.mark.parametrize("scope", ["shared", "per_world"])
@pytest.mark.parametrize("family", FAMILIES)
def test_completed_learning_reset_transport_retains_original_receipts(compiled, family, scope):
    """Exercise the checkpoint codec with actual reset providers and pre-transfer completion evidence."""
    from functools import partial

    from townlet.exploration import curiosity_checkpoint as checkpoint

    rig = make_parent(compiled, family, scope)
    rig.enter()
    rig.population.step_population(rig.env)
    rig.complete()
    bank = rig.bank
    transport = rig.completed_transport()
    saved = bank.checkpoint_state()

    def prepare_native(candidate, fresh):
        candidate.install_state(candidate.prepare_learning_reset(fresh=fresh))

    for epoch in (1, 2):
        origin = checkpoint.make_learning_reset_origin(saved, policy=bank.policy)
        owners = (
            [(bank._shared, partial(bank._factory, None, None))]
            if bank.scope == "shared"
            else [(bank._owners[world], partial(bank._factory, world)) for world in bank.world_ids]
        )
        for owner, factory in owners:
            prepared = owner.prepare_learning_reset(factory=factory, prepare_native=prepare_native, lineage=None)
            owner.install(prepared, lineage=None)
        candidate = bank.checkpoint_state()
        candidate.update(curiosity_epoch=epoch, learning_reset_origin=origin)
        bank.validate_restore_data(state=candidate, mode="completed_boundary")
        runtime = checkpoint.runtime_data(candidate, descriptor=bank.descriptor, device=bank.device)
        assert runtime["historical_step"] is not None and runtime["pending"] is None
        for cache in runtime["cache"].values():
            assert cache["service"]["event_id"].curiosity_epoch == 0
        assert checkpoint.same(candidate["completion"], saved["completion"])
        assert checkpoint.same(candidate["step"], saved["step"])
        assert origin["count"] == epoch and origin["receipt_epoch"] == 0
        saved = candidate

    damaged = copy.deepcopy(saved)
    damaged["learning_reset_origin"]["receipt_epoch"] = 1
    with pytest.raises(ValueError, match="event epoch mismatch"):
        bank.validate_restore_data(state=damaged, mode="completed_boundary")

    damaged = copy.deepcopy(saved)
    damaged["learning_reset_origin"]["service_positions"][bank.world_ids[0]] += 1
    with pytest.raises(ValueError, match="reset service position exceeds lifetime"):
        bank.validate_restore_data(state=damaged, mode="completed_boundary")
    if origin["optimizer_origins"]:
        damaged = copy.deepcopy(saved)
        owner_key = next(iter(origin["optimizer_origins"]))
        damaged["learning_reset_origin"]["optimizer_origins"][owner_key] += 1
        with pytest.raises(ValueError, match="native reset optimizer origin"):
            bank.validate_restore_data(state=damaged, mode="completed_boundary")

    transport["population_state"]["exploration_state"]["bank"] = saved
    receiver = make_parent(compiled, family, scope)
    receiver.restore_completed(transport)
    restored = receiver.bank.checkpoint_state()
    assert checkpoint.same(saved, restored)
    receiver.enter(batch=1)
    receiver.population.step_population(receiver.env)
    receiver.complete()
    continued = receiver.completed_transport()["population_state"]["exploration_state"]["bank"]
    assert continued["curiosity_epoch"] == 2
    for world in continued["worlds"]:
        assert world["cursor"]["accepted_episode_seq"] == 2
        assert world["phase_cache"]["service"]["event_id"]["curiosity_epoch"] == 2
    assert checkpoint.same(continued["learning_reset_origin"], origin)
