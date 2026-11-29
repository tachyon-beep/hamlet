"""C07 owned envelopes: real authored lanes, explicit identity, event-owned clocks."""

import importlib
import importlib.util
from dataclasses import FrozenInstanceError, replace

import pytest
import torch
import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import (
    UNEQUAL_ENDINGS,
    build_authored_parent,
    controlled_action_schedule,
    copy_authored_config,
    observe_environment_steps,
)
from townlet.exploration.adaptive_intrinsic import AdaptiveIntrinsicExploration
from townlet.training.replay_contract import ReplayRequest

CLOCKS = (
    "vector_ticks",
    "eligible_transitions",
    "optimizer_updates",
    "completed_batch_episodes",
    "predictor_admitted_rows",
    "predictor_consumed_minibatches",
    "predictor_dropped_rows",
)
WORLDS = ("world-cedar", "world-elm")  # Explicit caller-owned world-instance names.


def _population(tmp_path, *, worlds=WORLDS, overflow=None, predictor_batch=None, warmup=True):
    config = copy_authored_config(tmp_path / "pack", lifespan=10, num_agents=len(worlds))
    path = config / "levels/L0_test/training.yaml"
    drive_path = path.with_name("drive.yaml")
    data, drive = yaml.safe_load(path.read_text()), yaml.safe_load(drive_path.read_text())
    training = data["training"]
    if predictor_batch is None:
        drive["drive"]["intrinsic"]["strategy"] = "none"
    else:
        training["bac_options"] = {"provider_parameter_source": "drive"}
        drive["drive"]["intrinsic"]["rnd_config"] = {"predictor_batch_size": predictor_batch}
    if overflow is not None:
        training["bac_options"]["rnd"] = {
            "service_mode": "paced_fifo",
            "max_updates_per_tick": 1,
            "max_pending_rows": 1,
            "overflow_policy": overflow,
        }
        training["replay_buffer"].update(batch_size=2, min_size=10)
        training["training_loop"]["train_frequency"] = 2
        training["q_learning"]["target_update_frequency"] = 2
        brain_path = config / "brain.yaml"
        brain = yaml.safe_load(brain_path.read_text())
        brain["optimizer"]["schedule"] = {"type": "step_decay", "step_size": 1, "gamma": 0.5}
        brain_path.write_text(yaml.safe_dump(brain, sort_keys=False))
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    parent = build_authored_parent(config, worlds)
    parent.enter(batch=6)
    pop = parent.population
    if not warmup:
        return parent
    # Run real fixture/physics/replay prerequisites BEFORE any missing-feature assertion.
    with controlled_action_schedule(pop.exploration, pop.env, UNEQUAL_ENDINGS):
        states = [pop.step_population(pop.env) for _ in UNEQUAL_ENDINGS]
    assert pop.episode_step_counts.tolist() == [2, 5]
    assert sum(len(state.info["episode_completions"]) for state in states) == 2
    assert [item.reason for item in pop.episode_completions] == ["authored_terminal"] * 2
    assert pop.replay_buffer.retained_transitions == 7
    parent.complete()
    return parent


def _owned_api(pop):
    episode = importlib.import_module("townlet.training.episode")
    assert hasattr(episode, "LaneOutcome"), "C07 owned LaneOutcome interface missing"
    assert importlib.util.find_spec("townlet.training.clock_ledger") is not None, "C07 ClockLedger module missing"
    ledger = importlib.import_module("townlet.training.clock_ledger")
    assert hasattr(ledger, "ClockLedger"), "C07 ClockLedger type missing"
    for name in ("bind_episode_worlds", "begin_batch_episode", "commit_episode_outcomes"):
        assert callable(getattr(pop, name, None)), f"C07 population {name} interface missing"
    assert isinstance(getattr(pop, "clock_ledger", None), ledger.ClockLedger), "C07 population-owned ledger missing"
    assert isinstance(getattr(pop, "completed_outcomes", None), tuple), "C07 immutable outcome tuple missing"
    return episode.LaneOutcome


def _clocks(pop):
    return tuple(getattr(pop.clock_ledger, name) for name in CLOCKS)


def _entropy(values):
    probabilities = torch.softmax(values, dim=-1)
    return -(probabilities * torch.log(probabilities + 1e-10)).sum(dim=-1) / torch.log(
        torch.tensor(values.shape[-1], dtype=torch.float32, device=values.device)
    )


def _snapshot(event):
    return (
        event.world_id,
        event.world_episode_seq,
        event.batch_episode,
        event.planned_horizon,
        event.reward_total,
        event.reward_extrinsic,
        event.reward_intrinsic,
        event.reward_shaping,
        event.policy_entropy,
        event.outcome.agent_idx,
        event.outcome.reason,
        event.outcome.survival_time,
        event.outcome.final_observation.clone(),
        event.outcome.final_meters.clone(),
    )


def _unchanged(event, expected):
    actual = _snapshot(event)
    assert actual[:-2] == expected[:-2]
    assert torch.equal(actual[-2], expected[-2])
    assert torch.equal(actual[-1], expected[-1])


@pytest.mark.parametrize("reverse", [False, True])
def test_lengths2_5_owned_events_and_clock_units(tmp_path, reverse):
    worlds = tuple(reversed(WORLDS)) if reverse else WORLDS
    parent = _population(tmp_path, worlds=worlds)
    pop = parent.population
    outcome_type = _owned_api(pop)
    schedule = tuple(tuple(reversed(row)) if reverse else row for row in UNEQUAL_ENDINGS)
    retained = []
    for batch in (7, 8):
        before = _clocks(pop)
        parent.enter(batch)
        declared = dict(zip(worlds, parent.record.accepted.world_episode_seqs, strict=True))
        assert set(declared.values()) == {batch - 5}
        for event, frozen in retained:
            _unchanged(event, frozen)
        totals = torch.zeros((2, 4), dtype=torch.float64)
        last_entropy = torch.empty(2)
        published = []
        with observe_environment_steps(pop.env) as ticks, controlled_action_schedule(pop.exploration, pop.env, schedule):
            for row in schedule:
                state = pop.step_population(pop.env)
                tick = ticks[-1]
                active = tick.active_before
                parts = tick.info["reward_components"]
                values = torch.stack((tick.rewards, parts["extrinsic"], parts["intrinsic"], parts["shaping"]), dim=1)
                totals[active] += values[active].double()
                last_entropy[active] = _entropy(pop.last_selected_q_values)[active].cpu()
                events = pop.completed_outcomes
                assert len(events) == len(published) + len(state.info["episode_completions"])
                for event in events[len(published) :]:
                    assert isinstance(event, outcome_type)
                    lane = event.outcome.agent_idx
                    assert (event.world_id, event.world_episode_seq) == (worlds[lane], declared[worlds[lane]])
                    assert (event.batch_episode, event.planned_horizon) == (batch, 10)
                    assert event.outcome.reason == "authored_terminal"
                    assert event.outcome.survival_time == (2 if event.world_id == WORLDS[0] else 5)
                    assert (event.reward_total, event.reward_extrinsic, event.reward_intrinsic, event.reward_shaping) == pytest.approx(
                        totals[lane].tolist()
                    )
                    assert event.policy_entropy == pytest.approx(last_entropy[lane].item())
                    assert torch.equal(event.outcome.final_observation, state.observations[lane].cpu())
                    assert torch.equal(event.outcome.final_meters, pop.env.meters[lane].cpu())
                    assert event.outcome.final_observation.data_ptr() != pop.current_obs[lane].data_ptr()
                    retained.append((event, _snapshot(event)))
                    published.append(event)
                for event, frozen in retained:
                    _unchanged(event, frozen)
        assert len(published) == 2
        assert pop.total_steps == pop.clock_ledger.vector_ticks
        assert tuple(now - old for now, old in zip(_clocks(pop), before)) == (5, 7, 0, 0, 0, 0, 0)
        assert all(pop.flush_episode(lane, "checkpoint") is None for lane in range(2))
        parent.complete()
        committed = _clocks(pop)
        assert committed[3] == before[3] + 1  # Batch commitment is distinct from two lane events.
        pop.commit_episode_outcomes(tuple(reversed(published)))
        assert _clocks(pop) == committed
        with pytest.raises(FrozenInstanceError):
            published[0].reward_total = -999.0
        with pytest.raises(FrozenInstanceError):
            published[0].outcome.reason = "shutdown"


@pytest.mark.parametrize("reason", ["cap", "budget", "shutdown", "checkpoint"])
def test_external_cuts_keep_owned_reason_and_nonterminal_successor(tmp_path, reason):
    parent = _population(tmp_path)
    pop = parent.population
    _owned_api(pop)
    parent.enter(7)
    with controlled_action_schedule(pop.exploration, pop.env, (("WAIT", "WAIT"),) * 2):
        pop.step_population(pop.env)
        state = pop.step_population(pop.env)
    assert not state.dones.any()
    assert state.info["successor_action_masks"].any(dim=1).all()
    for lane in range(2):
        completion = pop.flush_episode(lane, reason)
        assert completion.reason == reason
        assert completion.survival_time == 2
        assert pop.flush_episode(lane, reason) is None
    assert len(pop.completed_outcomes) == 2
    assert all(event.outcome.reason == reason for event in pop.completed_outcomes)
    # Sampling all real rows independently checks that flush did not forge done=True.
    batch = pop.replay_buffer.sample_batch(
        ReplayRequest(pop.replay_buffer.retained_transitions, 1, 0, "uniform_without_replacement", "feedforward", "transition"),
        lineage=None,
    )
    assert batch.dones.sum().item() == 2  # Only the two prerequisite authored deaths.
    for lane in range(2):
        matching = (batch.next_observations == state.observations[lane]).all(dim=-1) & ~batch.dones
        assert matching.any()
        assert (batch.next_action_masks[matching] == state.info["successor_action_masks"][lane]).all()
    frozen = [(event, _snapshot(event)) for event in pop.completed_outcomes]
    parent.complete()
    parent.enter(8)
    for event, expected in frozen:
        _unchanged(event, expected)


def test_owned_binding_requires_concrete_fresh_caller_identity(tmp_path):
    parent = _population(tmp_path)
    pop = parent.population
    outcome_type = _owned_api(pop)
    before = _clocks(pop)
    with pytest.raises((ValueError, RuntimeError)):
        pop.begin_batch_episode(index=3, planned_horizon=10)
    for ids, sequences in (
        (WORLDS, (None, 8)),
        ((None, WORLDS[1]), (7, 8)),
        (("", WORLDS[1]), (7, 8)),
        ((WORLDS[0], WORLDS[0]), (7, 8)),
        (WORLDS, (True, 8)),
        (WORLDS, (-1, 8)),
        (WORLDS[:1], (7,)),
    ):
        with pytest.raises((TypeError, ValueError)):
            pop.bind_episode_worlds(world_ids=ids, world_episode_seqs=sequences)
        assert _clocks(pop) == before
    parent.enter(7)
    with controlled_action_schedule(pop.exploration, pop.env, (("WAIT", "WAIT"),)):
        pop.step_population(pop.env)
    for lane in range(2):
        pop.flush_episode(lane, "cap")
    event = pop.completed_outcomes[0]
    assert isinstance(event, outcome_type)
    for changes in ({"world_id": None}, {"world_id": ""}, {"world_episode_seq": None}, {"world_episode_seq": True}):
        with pytest.raises((TypeError, ValueError)):
            replace(event, **changes)
    parent.complete()
    with pytest.raises((ValueError, RuntimeError)):
        pop.begin_batch_episode(index=4, planned_horizon=10)  # No implicit world sequence from batch/tick/row.


@pytest.mark.parametrize("damage", ("roster_order", "cursor"))
def test_bound_identity_must_match_the_physical_reservation(tmp_path, damage):
    parent = _population(tmp_path)
    pop = parent.population
    reservation = parent.env.prepare_episode(batch_episode=7, release=parent.release)
    worlds, sequences = reservation.world_ids, reservation.world_episode_seqs
    if damage == "roster_order":
        worlds = tuple(reversed(worlds))
    else:
        sequences = (sequences[0] + 1, *sequences[1:])
    before = _clocks(pop)
    pop.bind_episode_worlds(world_ids=worlds, world_episode_seqs=sequences)
    pop.begin_batch_episode(index=7, planned_horizon=10)
    with pytest.raises(ValueError, match="reservation must match"):
        pop.reset(reservation=reservation, retired_world_ids=())
    assert _clocks(pop) == before
    assert parent.env.world_phase == "released-completed"


@pytest.mark.parametrize("overflow", ["service_before_admit", "drop_newest"])
def test_receipts_and_unequal_train_target_lr_clocks(tmp_path, monkeypatch, overflow):
    parent = _population(tmp_path, overflow=overflow, predictor_batch=1)
    pop = parent.population
    _owned_api(pop)
    initial_lr = pop.optimizer.param_groups[0]["lr"]
    initial = _shared_native(parent)
    initial_predictor = initial["rnd_state"]["predictor_network"]
    receipts, attempts, updates, targets = [], [], [], []
    service, learn = parent.runtime.admit_and_service, pop._learn
    target_load = pop.target_network.load_state_dict

    def service_spy(*, context, stamp, accepted):
        result = service(context=context, stamp=stamp, accepted=accepted)
        assert len(result) == 1
        receipts.append((context.predecessor[context.active_on_entry], context.vector_tick, result[0]))
        return result

    def learn_spy():
        attempts.append(pop.total_steps)
        return learn()

    def optimizer_spy(_optimizer, _args, _kwargs):
        updates.append(pop.total_steps)

    def target_spy(*args, **kwargs):
        result = target_load(*args, **kwargs)
        targets.append(pop.total_steps)
        return result

    monkeypatch.setattr(parent.runtime, "admit_and_service", service_spy)
    monkeypatch.setattr(pop, "_learn", learn_spy)
    optimizer_hook = pop.optimizer.register_step_post_hook(optimizer_spy)
    monkeypatch.setattr(pop.target_network, "load_state_dict", target_spy)
    before = _clocks(pop)
    parent.enter(7)
    predecessors = []
    with controlled_action_schedule(pop.exploration, pop.env, UNEQUAL_ENDINGS):
        for row in UNEQUAL_ENDINGS:
            predecessors.append(pop.current_obs[~pop.env.dones].clone())
            pop.step_population(pop.env)
    optimizer_hook.remove()
    assert len(receipts) == 5, "POP must consume the real configured row-service receipt on each vector tick"
    assert all(torch.equal(rows, expected) for (rows, _, _), expected in zip(receipts, predecessors))
    assert [tick for _, tick, _ in receipts] == list(range(6, 11))  # Accepted step's vector tick.
    actual = [receipt for _, _, receipt in receipts]
    delta = tuple(now - old for now, old in zip(_clocks(pop), before))
    assert delta[:4] == (5, 7, 2, 0)
    assert delta[4:] == (
        sum(r.admitted_rows for r in actual),
        sum(r.optimizer_updates for r in actual),
        sum(r.dropped_rows for r in actual),
    )
    assert delta[4] == 7
    starting_pending = len(initial["rnd_state"]["predictor_service"]["pending_observations"])
    assert sum(r.consumed_rows for r in actual) + delta[6] + actual[-1].pending_rows == starting_pending + 7
    if overflow == "service_before_admit":
        assert sum(r.mandatory_service_updates for r in actual) > 0
    else:
        assert delta[6] > 0
    current = _shared_native(parent)
    assert any(not torch.equal(value, initial_predictor[key]) for key, value in current["rnd_state"]["predictor_network"].items())
    assert attempts == [6, 8, 10] and updates == [8, 10] and targets == [10]
    assert pop.training_step_counter == 2
    assert pop.scheduler.last_epoch == 2
    assert pop.optimizer.param_groups[0]["lr"] == pytest.approx(initial_lr * 0.25)
    assert sorted(event.outcome.survival_time for event in pop.completed_outcomes) == [2, 5]
    parent.complete()
    pop.commit_episode_outcomes(pop.completed_outcomes)
    assert pop.clock_ledger.completed_batch_episodes == before[3] + 1
    assert _shared_native(parent)["survival_history"] == initial["survival_history"] + [2, 5]


def test_direct_predictor_services_one_minibatch(tmp_path):
    parent = _population(tmp_path)
    pop = parent.population
    adaptive = AdaptiveIntrinsicExploration(
        obs_dim=pop.env.observation_dim, rnd_training_batch_size=1, device=pop.device, rng=None, service_clock_unit="vector_tick"
    )
    rnd = adaptive.rnd
    rnd.obs_buffer.extend(row.detach().cpu().clone() for row in pop.current_obs)
    rnd.update_predictor()
    assert len(rnd.obs_buffer) == 1
    assert torch.equal(rnd.obs_buffer[0], pop.current_obs[1].cpu())


def _cut_owned(parent):
    pop = parent.population
    parent.enter(7)
    with controlled_action_schedule(pop.exploration, pop.env, (("WAIT", "WAIT"),) * 2):
        pop.step_population(pop.env)
        pop.step_population(pop.env)
    for lane in range(2):
        assert pop.flush_episode(lane, "checkpoint") is not None
    assert len(pop.completed_outcomes) == 2
    return pop.completed_outcomes


@pytest.mark.parametrize("field", ["final_observation", "final_meters", "reward_total"])
@pytest.mark.parametrize("already_committed", [False, True])
def test_exposed_event_mutation_cannot_rewrite_publication_authority(tmp_path, field, already_committed):
    parent = _population(tmp_path)
    pop = parent.population
    _owned_api(pop)
    returned = _cut_owned(parent)
    originals = tuple(replace(event) for event in returned)
    expected = _snapshot(originals[0])
    before = _clocks(pop)
    if already_committed:
        pop.commit_episode_outcomes(originals)
    committed = _clocks(pop)
    if field == "reward_total":
        changed = replace(returned[0], reward_total=returned[0].reward_total + 0.25)
    else:
        getattr(returned[0].outcome, field).add_(0.25)
        changed = returned[0]
    _unchanged(pop.completed_outcomes[0], expected)  # Another sink must see publication-time bytes.
    _unchanged(originals[0], expected)
    with pytest.raises(ValueError, match="content"):
        pop.commit_episode_outcomes((changed,))
    assert _clocks(pop) == committed
    pop.commit_episode_outcomes(originals)
    pop.commit_episode_outcomes(tuple(reversed(originals)))
    assert pop.clock_ledger.completed_batch_episodes == before[3] + 1
    _unchanged(pop.completed_outcomes[0], expected)


@pytest.mark.parametrize("partial", [False, True])
def test_partial_commit_then_closed_boundary_and_reordered_replay(tmp_path, partial):
    parent = _population(tmp_path, predictor_batch=128)
    pop = parent.population
    originals = tuple(replace(event) for event in _cut_owned(parent))
    before = _clocks(pop)
    if partial:
        pop.commit_episode_outcomes(originals[:1])
    assert pop.clock_ledger.completed_batch_episodes == before[3]
    assert _shared_native(parent)["survival_history"] == [2, 5]
    # A fresh physical reset needs the completed BANK and parent release.
    with pytest.raises((RuntimeError, ValueError)):
        parent.env.prepare_episode(batch_episode=8, release=parent.release)
    parent.complete()
    assert _shared_native(parent)["survival_history"] == [2, 5, 2, 2]
    parent.enter(8)
    assert pop.completed_outcomes == ()
    pop.commit_episode_outcomes(tuple(reversed(originals)))
    assert pop.clock_ledger.completed_batch_episodes == before[3] + 1
    changed_old = replace(originals[0], reward_total=originals[0].reward_total + 1.0)
    unchanged = _clocks(pop)
    with pytest.raises(ValueError, match="content"):
        pop.commit_episode_outcomes((changed_old,))
    assert _clocks(pop) == unchanged
    with controlled_action_schedule(pop.exploration, pop.env, (("WAIT", "WAIT"),)):
        pop.step_population(pop.env)
    for lane in range(2):
        pop.flush_episode(lane, "cap")
    parent.complete()
    assert pop.clock_ledger.completed_batch_episodes == before[3] + 2
    assert _shared_native(parent)["survival_history"] == [2, 5, 2, 2, 1, 1]


def test_duplicate_begin_owned_reset_and_held_ledger_reading(tmp_path):
    parent = _population(tmp_path)
    pop = parent.population
    originals = tuple(replace(event) for event in _cut_owned(parent))
    parent.complete()
    old_reading = pop.clock_ledger
    parent.enter(8)
    with controlled_action_schedule(pop.exploration, pop.env, (("WAIT", "WAIT"),)):
        pop.step_population(pop.env)
    for lane in range(2):
        assert pop.flush_episode(lane, "cap").survival_time == 1
    assert len(pop.completed_outcomes) == 2
    assert pop.clock_ledger.vector_ticks == old_reading.vector_ticks + 1
    assert old_reading.vector_ticks == 7
    parent.complete()
    reservation = pop.env.prepare_episode(batch_episode=9, release=parent.release)
    pop.bind_episode_worlds(world_ids=reservation.world_ids, world_episode_seqs=reservation.world_episode_seqs)
    before = _clocks(pop)
    with pytest.raises(ValueError, match="reused"):
        pop.begin_batch_episode(index=7, planned_horizon=10)
    pop.commit_episode_outcomes(tuple(reversed(originals)))
    assert _clocks(pop) == before


def _shared_native(parent):
    return parent.runtime.diagnostic_state()["bank"]["shared_backend"]["native"]


def test_population_occupancy_service_counts_short_tail_and_real_updates(tmp_path, monkeypatch):
    parent = _population(tmp_path, predictor_batch=3, warmup=False)
    pop = parent.population
    initial = _shared_native(parent)["rnd_state"]["predictor_network"]
    before = _clocks(pop)
    receipts = []
    service = parent.runtime.admit_and_service

    def observe(**kwargs):
        result = service(**kwargs)
        receipts.append(result)
        return result

    monkeypatch.setattr(parent.runtime, "admit_and_service", observe)
    expected = ((1, 2, 0, 0, 2, 0, 0), (2, 4, 0, 0, 4, 1, 0), (3, 6, 0, 0, 6, 2, 0))
    with controlled_action_schedule(pop.exploration, pop.env, (("WAIT", "WAIT"),) * 3):
        for index, clocks in enumerate(expected):
            pop.step_population(pop.env)
            assert tuple(now - old for now, old in zip(_clocks(pop), before)) == clocks
            (receipt,) = receipts[index]
            assert receipt.pending_rows == (2, 1, 0)[index]
            assert receipt.consumed_rows == (0, 3, 3)[index]
    trained = _shared_native(parent)["rnd_state"]["predictor_network"]
    assert any(not torch.equal(value, initial[key]) for key, value in trained.items())
    for lane in range(2):
        pop.flush_episode(lane, "cap")
    parent.complete()
    assert _shared_native(parent)["survival_history"] == [3, 3]


def _singleton_population(tmp_path):
    # Supplier-authored candidate DATA; actual compilation/geometry is a prerequisite, never an entropy RED.
    config = copy_authored_config(tmp_path / "singleton", lifespan=10, num_agents=1)
    (config / "actions.yaml").write_text(
        "actions:\n"
        "  version: '1.0'\n"
        "  substrate_actions:\n"
        "    inherit: false\n"
        "  custom_actions:\n"
        "  - name: WAIT\n"
        "    description: Do nothing (pass turn)\n"
        "    enabled_by_default: true\n"
        "  labels:\n"
        "    preset: gaming\n"
    )
    path = config / "levels/L0_test/training.yaml"
    data = yaml.safe_load(path.read_text())
    data["training"]["enabled_actions"]["custom"] = []
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    parent = build_authored_parent(config, ("world-singleton-orchid",))
    parent.enter(29)
    pop = parent.population
    assert pop.action_dim == pop.env.action_dim == 1, "Singleton fixture prerequisite: actual emitted action width must be1"
    assert set(pop.env.action_ids) == {"WAIT"}, "Singleton fixture prerequisite: actual vocabulary must contain only WAIT"
    masks = pop.env.get_action_masks()
    assert masks.shape == (1, 1) and masks.all(), "Singleton fixture prerequisite: actual WAIT successor geometry must be legal"
    _owned_api(pop)
    return pop


def test_actual_singleton_tick_and_owned_entropy_are_finite_zero(tmp_path):
    pop = _singleton_population(tmp_path)
    before = _clocks(pop)
    with observe_environment_steps(pop.env) as ticks, controlled_action_schedule(pop.exploration, pop.env, (("WAIT",),)):
        state = pop.step_population(pop.env)
    assert len(ticks) == 1
    assert pop.last_selected_q_values.shape == (1, 1)
    assert torch.isfinite(pop.last_selected_q_values).all()
    assert pop.episode_step_counts.tolist() == [1]
    assert not state.dones.any()
    assert state.info["successor_action_masks"].shape == (1, 1)
    pop.flush_episode(0, "checkpoint")
    assert len(pop.completed_outcomes) == 1
    event = pop.completed_outcomes[0]
    assert torch.isfinite(torch.tensor(event.policy_entropy))
    assert event.policy_entropy == 0.0
    assert tuple(now - old for now, old in zip(_clocks(pop), before))[:4] == (1, 1, 0, 0)


@pytest.mark.parametrize("invalid_q", [float("nan"), float("inf"), -float("inf")])
def test_singleton_nonfinite_q_refuses_before_physics(tmp_path, monkeypatch, invalid_q):
    pop = _singleton_population(tmp_path)
    before = _clocks(pop)
    called = []
    step = pop.env.step

    def physics_spy(*args, **kwargs):
        called.append(True)
        return step(*args, **kwargs)

    def invalid_rollout(eligible):
        return torch.full((pop.num_agents, pop.action_dim), invalid_q, device=pop.device)

    monkeypatch.setattr(pop.env, "step", physics_spy)
    monkeypatch.setattr(pop, "_rollout_q", invalid_rollout)
    with pytest.raises(ValueError, match="finite"):
        pop.step_population(pop.env)
    assert called == []
    assert _clocks(pop) == before
    assert pop.episode_step_counts.tolist() == [0]
    assert pop.completed_outcomes == ()
