"""Bounded FIFO service, real predictor updates and transactional continuation."""

import copy

import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import copy_episode_publication, episode_publication
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from townlet.exploration.rnd import RND_SERVICE_VERSION, RND_STATE_SCHEMA, RNDExploration


def provider(batch, capacity):
    cardinality = max(1, capacity // 2)
    return RNDExploration(
        rng=None,
        service_clock_unit="vector_tick",
        obs_dim=2,
        embed_dim=3,
        training_batch_size=batch,
        cardinality=cardinality,
    )


def rows(count):
    return torch.arange(count * 2, dtype=torch.float32).reshape(count, 2) / 10


def equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            equal(a, b)
    else:
        assert left == right


def test_oversized_admission_services_full_fifo_without_dropping_input():
    rnd = provider(128, 128)
    before = copy.deepcopy(rnd.predictor_network.state_dict())
    target = copy.deepcopy(rnd.fixed_network.state_dict())
    receipt = rnd.admit_and_service(rows(512), vector_tick=0)
    assert (receipt.admitted_rows, receipt.consumed_rows, receipt.pending_rows, receipt.optimizer_updates) == (512, 384, 128, 3)
    assert receipt.dropped_rows == 0
    assert receipt.last_loss > 0
    assert any(not torch.equal(before[key], value) for key, value in rnd.predictor_network.state_dict().items())
    equal(target, rnd.fixed_network.state_dict())
    assert all(not parameter.requires_grad for parameter in rnd.fixed_network.parameters())


def test_seven_rows_fifo_tail_and_normalizer_are_distinct():
    rnd = provider(3, 3)
    seen = []
    handle = rnd.predictor_network.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    values = rows(7)
    receipt = rnd.admit_and_service(values, vector_tick=10)
    handle.remove()
    equal(torch.cat(seen), values[:6])
    equal(torch.stack(rnd.obs_buffer), values[6:])
    assert (receipt.admitted_rows, receipt.consumed_rows, receipt.pending_rows) == (7, 6, 1)
    assert rnd.reward_rms.count == 0
    novelty = rnd.compute_intrinsic_rewards(values[:2], update_stats=True)
    assert rnd.reward_rms.count == 2
    assert torch.count_nonzero(novelty * 0.0) == 0
    assert torch.all(novelty > 0)
    values.fill_(99)
    equal(torch.stack(rnd.obs_buffer), rows(7)[6:])


def test_paced_retention_is_bounded():
    rnd = provider(128, 256)
    for tick in range(3):
        result = rnd.admit_and_service(rows(512), vector_tick=tick)
        assert result.pending_rows <= 256
        assert result.paced_optimizer_updates == 1
        assert result.optimizer_updates == result.paced_optimizer_updates + result.overflow_optimizer_updates
        assert result.dropped_rows == 0
        assert result.overflow_optimizer_updates > 0
        state = rnd.checkpoint_state()["predictor_service"]
        assert state["admitted_rows"] == state["consumed_rows"] + result.pending_rows


def test_same_tick_does_not_reset_paced_budget():
    rnd = provider(3, 9)
    assert rnd.admit_and_service(rows(3), vector_tick=4).optimizer_updates == 1
    assert rnd.admit_and_service(rows(3), vector_tick=4).optimizer_updates == 0
    assert rnd.admit_and_service(rows(0), vector_tick=5).optimizer_updates == 1
    before = rnd.checkpoint_state()
    with pytest.raises(ValueError):
        rnd.admit_and_service(rows(1), vector_tick=3)
    equal(before, rnd.checkpoint_state())


def test_two_of_three_tail_resume():
    uninterrupted = provider(3, 6)
    uninterrupted.compute_intrinsic_rewards(rows(2), update_stats=True)
    uninterrupted.admit_and_service(rows(2), vector_tick=2)
    state = uninterrupted.checkpoint_state()
    resumed = provider(3, 6)
    resumed.load_state(state)
    equal(state, resumed.checkpoint_state())
    a = uninterrupted.admit_and_service(rows(3)[2:], vector_tick=3)
    b = resumed.admit_and_service(rows(3)[2:], vector_tick=3)
    assert a == b
    assert a.optimizer_updates == 1
    equal(uninterrupted.checkpoint_state(), resumed.checkpoint_state())
    # Checkpoints own their tensors; a later optimizer step cannot rewrite a saved state.
    assert state["predictor_service"]["pending_observations"].shape == (2, 2)
    assert any(not torch.equal(state["predictor_network"][k], v) for k, v in resumed.predictor_network.state_dict().items())


@pytest.mark.parametrize("damage", ["tail_shape", "tail_nan", "capacity", "policy", "count", "clock", "normalizer", "network", "optimizer"])
def test_malformed_state_is_atomic(damage):
    rnd = provider(3, 6)
    rnd.admit_and_service(rows(5), vector_tick=2)
    before = rnd.checkpoint_state()
    bad = copy.deepcopy(before)
    service = bad["predictor_service"]
    if damage == "tail_shape":
        service["pending_observations"] = torch.ones(2, 3)
    elif damage == "tail_nan":
        service["pending_observations"][0, 0] = float("nan")
    elif damage == "capacity":
        service["pending_capacity"] = 2
    elif damage == "policy":
        service["options"] = {"overflow_policy": "drop_oldest"}
    elif damage == "count":
        service["admitted_rows"] += 1
    elif damage == "clock":
        service["ordinary_updates_at_position"] = 2
    elif damage == "normalizer":
        bad["reward_rms_var"] = -1
    elif damage == "network":
        next(iter(bad["predictor_network"].values())).fill_(float("inf"))
    else:
        next(iter(bad["optimizer"]["state"].values()))["exp_avg"] = torch.ones(1)
    with pytest.raises((ValueError, RuntimeError)):
        rnd.load_state(bad)
    equal(before, rnd.checkpoint_state())


def test_buffer_admission_validates_every_row():
    rnd = provider(3, 3)
    for bad in (torch.ones(2, 3), torch.full((1, 2), float("nan")), torch.ones(1, 2, dtype=torch.int64)):
        before = rnd.checkpoint_state()
        with pytest.raises(ValueError):
            rnd.admit_and_service(bad, vector_tick=0)
        equal(before, rnd.checkpoint_state())


def test_direct_minibatch_and_current_native_state_refuse_diagnostic_import():
    rnd = RNDExploration(cardinality=5, rng=None, service_clock_unit="vector_tick", obs_dim=2, embed_dim=3, training_batch_size=3)
    rnd.update({"observations": rows(7)})
    assert len(rnd.obs_buffer) == 4  # Preserve current one-minibatch direct update API.
    assert rnd.update_predictor() > 0
    assert len(rnd.obs_buffer) == 1
    assert hasattr(rnd, "available_state"), "explicit available-state export missing"
    diagnostic = rnd.available_state()
    assert "predictor_service" not in diagnostic
    restored = RNDExploration(cardinality=5, rng=None, service_clock_unit="vector_tick", obs_dim=2, embed_dim=3, training_batch_size=3)
    assert not hasattr(restored, "load_available_state")
    for current in (rnd, restored):
        before = current.checkpoint_state()
        for operation in (current.validate_state, current.prepare_state, current.load_state):
            with pytest.raises(ValueError):
                operation(diagnostic)
            equal(before, current.checkpoint_state())
    native = rnd.checkpoint_state()
    assert native["schema"] == RND_STATE_SCHEMA
    assert native["predictor_service"]["version"] == RND_SERVICE_VERSION
    assert native["predictor_service"]["optimizer_epoch_origin"] == 0
    assert native["predictor_service"]["service_clock_unit"] == "vector_tick"
    restored.load_state(native)
    equal(native, restored.checkpoint_state())
    equal(diagnostic, restored.available_state())
    equal(torch.stack(restored.obs_buffer), rows(7)[6:])
    for current in (rnd, restored):
        current.update({"observations": rows(2)})
    equal(rnd.checkpoint_state(), restored.checkpoint_state())
    with pytest.raises(ValueError):
        restored.load_state({**native, "misspelled_service": {}})


def test_invalid_minibatch_refuses_before_allocation():
    for batch in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            RNDExploration(cardinality=5, rng=None, service_clock_unit="vector_tick", obs_dim=2, embed_dim=3, training_batch_size=batch)


@pytest.mark.parametrize("damage", ["negative_moment", "orphan_moment", "fractional_batch", "false_clock_count"])
def test_corrupt_optimizer_and_service_metadata_are_atomic(damage):
    rnd = provider(3, 6)
    rnd.admit_and_service(rows(5), vector_tick=2)
    before = rnd.checkpoint_state()
    bad = copy.deepcopy(before)
    if damage == "negative_moment":
        next(iter(bad["optimizer"]["state"].values()))["exp_avg_sq"].fill_(-1)
    elif damage == "orphan_moment":
        bad["optimizer"]["state"][999] = copy.deepcopy(next(iter(bad["optimizer"]["state"].values())))
    elif damage == "fractional_batch":
        bad["predictor_service"]["training_batch_size"] = 3.0
    else:
        bad["predictor_service"]["ordinary_updates_at_position"] = 1
        bad["predictor_service"]["optimizer_updates"] = 0
        bad["predictor_service"]["consumed_rows"] = 0
        bad["predictor_service"]["admitted_rows"] = 2
        bad["predictor_service"]["service_position"] = 2
    with pytest.raises(ValueError):
        rnd.load_state(bad)
    equal(before, rnd.checkpoint_state())


def test_paced_budget_survives_resume_and_service_instances_are_private():
    first = provider(3, 6)
    first.admit_and_service(rows(6), vector_tick=4)
    second = provider(3, 6)
    rng = torch.get_rng_state().clone()
    second.load_state(first.checkpoint_state())
    equal(rng, torch.get_rng_state())
    assert second.admit_and_service(rows(0), vector_tick=4).optimizer_updates == 0
    before = first.checkpoint_state()
    assert second.admit_and_service(rows(0), vector_tick=5).optimizer_updates == 1
    equal(before, first.checkpoint_state())


def test_checkpoint_validation_does_not_install_valid_foreign_state():
    source = provider(3, 6)
    source.admit_and_service(rows(5), vector_tick=2)
    destination = provider(3, 6)
    assert hasattr(destination, "validate_state"), "consumer checkpoint validation interface missing"
    before = destination.checkpoint_state()
    destination.validate_state(source.checkpoint_state())
    equal(before, destination.checkpoint_state())


def test_configured_direct_operation_is_one_batch_and_update_adapter_advances_clock():
    rnd = provider(3, 9)
    rnd.admit_and_service(rows(9), vector_tick=4)
    assert len(rnd.obs_buffer) == 6
    assert rnd.update_predictor() > 0
    assert len(rnd.obs_buffer) == 3
    rnd.update({"observations": rows(0)})
    assert len(rnd.obs_buffer) == 0


@pytest.mark.parametrize(
    "corruption_group",
    ["rnd", "pop_missing", "pop_empty", "pop_reset_steps", "pop_shifted_steps", "pop_negative_square", "scheduler_rewind"],
)
def test_native_runner_checkpoint_retains_tail_and_rejects_corruption(tmp_path, corruption_group):
    import hashlib
    import random
    import shutil
    from pathlib import Path

    import numpy as np
    import yaml

    from tests.test_townlet.regressions.bac.test_pw_local_service import _equal
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.runner import DemoRunner
    from townlet.training.checkpoint_utils import persist_checkpoint_digest, safe_torch_load

    root = Path(__file__).resolve().parents[4]
    pack = tmp_path / "pack"
    shutil.copytree(root / "configs/test/bac_remediation/feedforward", pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels/L0_0_minimal"
    doc = read_level_documents(level_dir)
    doc["learner"]["optimizer"]["schedule"] = {"type": "step_decay", "step_size": 1000, "gamma": 0.5}
    doc["run"]["identity"]["worlds"] = 2
    doc["learner"]["replay"].update(capacity=64, batch_size=5, min_size=5)
    doc["run"]["identity"]["episodes"] = 3
    doc["curriculum"]["episode"]["time_limit"] = 3
    doc["learner"]["update"]["train_frequency"] = 1
    doc["run"]["envelope"]["checkpoint_interval"] = 1
    write_level_documents(level_dir, doc)
    drive_path = level_dir / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"]["rnd_config"]["predictor_batch_size"] = 5
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    world_roster = WorldRosterDeclaration(("native-world-A", "native-world-B"))

    def runner_kwargs(directory, episodes):
        return dict(
            config_dir=pack,
            db_path=directory / "run.db",
            checkpoint_dir=directory / "checkpoints",
            max_episodes=episodes,
            world_roster=world_roster,
            level_name="L0_0_minimal",
        )

    def read_checkpoint(directory, episode):
        artifact = episode_publication(directory, episode)
        digest = artifact.with_suffix(".pt.sha256")
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == digest.read_text().strip()
        payload = safe_torch_load(artifact, allow_unsafe_pickle=True)
        assert payload["episode"] == episode
        return payload

    def rnd_state(payload):
        return payload["population_state"]["exploration_state"]["bank"]["shared_backend"]["native"]["rnd_state"]

    uninterrupted = tmp_path / "uninterrupted"
    with DemoRunner(**runner_kwargs(uninterrupted, 3)) as runner:
        runner.run()
        saved = read_checkpoint(uninterrupted, 2)
        expected = read_checkpoint(uninterrupted, 3)
    trained_optimizer = saved["population_state"]["optimizer"]
    assert trained_optimizer["state"]
    assert all(float(moment["step"].item()) > 0 for moment in trained_optimizer["state"].values())
    scheduler_state = saved["population_state"]["scheduler"]
    assert 0 < scheduler_state["last_epoch"] < scheduler_state["step_size"]
    assert scheduler_state["_step_count"] == scheduler_state["last_epoch"] + 1
    state, next_state = rnd_state(saved), rnd_state(expected)
    service = state["predictor_service"]
    assert (service["admitted_rows"], service["consumed_rows"], service["optimizer_updates"]) == (12, 10, 2)
    assert service["pending_observations"].shape == (2, state["obs_dim"])
    assert next_state["predictor_service"]["optimizer_updates"] > service["optimizer_updates"]
    assert any(not torch.equal(value, next_state["predictor_network"][key]) for key, value in state["predictor_network"].items())
    assert {int(moment["step"].item()) for moment in next_state["optimizer"]["state"].values()} == {3}

    def copy_artifact(directory):
        return copy_episode_publication(uninterrupted, directory, 2)

    def receiver_state(receiver):
        population, env = receiver.population, receiver.env
        assert population is not None and env is not None and receiver.curriculum is not None
        return dict(
            population=copy.deepcopy(population.get_checkpoint_state()),
            curriculum=receiver.curriculum.checkpoint_state(),
            layout=env.affordance_positions.clone(),
            persistent=env.vfs_registry.persistent_state(),
            vfs=env.vfs_random_state(),
            phase=env.world_phase,
            release=receiver.boundary_release,
            bindings=tuple(id(owner) for owner in env._env_custody.binding()),
            target_owner=id(population.target_network),
            parameters=tuple(
                id(parameter) for network in (population.q_network, population.target_network) for parameter in network.parameters()
            ),
            optimizer_parameters=tuple(id(parameter) for group in population.optimizer.param_groups for parameter in group["params"]),
            torch_rng=torch.get_rng_state().clone(),
            numpy_rng=copy.deepcopy(np.random.get_state()),
            python_rng=random.getstate(),
        )

    class ObservedRunner(DemoRunner):
        """Observe the real load cut without replacing construction or restore."""

        def load_checkpoint(self):
            before = receiver_state(self)
            assert before["phase"] == "fresh-bound" and before["release"] is None
            assert before["population"]["total_steps"] == 0 < saved["population_state"]["total_steps"]
            try:
                return super().load_checkpoint()
            except ValueError:
                _equal(before, receiver_state(self))
                self.refusal_observed = True
                raise

    damages = (
        ("tail_nan", "missing", "empty", "reset_steps", "capturable", "clock_position", "clock_unit")
        if corruption_group == "rnd"
        else (corruption_group,)
    )
    for damage in damages:
        bad = copy.deepcopy(saved)
        next(iter(bad["population_state"]["q_network"].values())).fill_(99)
        damaged_rnd = rnd_state(bad)
        if damage.startswith("pop_"):
            optimizer_state = bad["population_state"]["optimizer"]["state"]
            if damage == "pop_missing":
                del optimizer_state[next(iter(optimizer_state))]
            elif damage == "pop_empty":
                optimizer_state.clear()
            elif damage == "pop_negative_square":
                next(iter(optimizer_state.values()))["exp_avg_sq"].view(-1)[0] = -1
            elif damage == "pop_reset_steps":
                for moment in optimizer_state.values():
                    moment["step"].zero_()
            else:
                for moment in optimizer_state.values():
                    moment["step"].add_(1)
            reason = "exp_avg_sq" if damage == "pop_negative_square" else "optimizer|Optimizer|Adam|adam|update|step"
        elif damage == "scheduler_rewind":
            scheduler = bad["population_state"]["scheduler"]
            scheduler["last_epoch"] -= 1
            scheduler["_step_count"] -= 1
            reason = "scheduler|Scheduler|update|step|epoch"
        elif damage == "tail_nan":
            damaged_rnd["predictor_service"]["pending_observations"][0, 0] = float("nan")
            reason = "finite|NaN|nan"
        elif damage == "clock_position":
            damaged_rnd["predictor_service"]["service_position"] = -1
            reason = "clock|service|position"
        elif damage == "clock_unit":
            damaged_rnd["predictor_service"]["service_clock_unit"] = "world_eligible_admission"
            reason = "clock|service|position"
        else:
            corrupt_optimizer(damaged_rnd, damage)
            reason = "optimizer|Optimizer|Adam|adam"
        directory = tmp_path / damage
        artifact = copy_artifact(directory)
        torch.save(bad, artifact)
        persist_checkpoint_digest(artifact)
        original_bytes = artifact.read_bytes()
        with ObservedRunner(**runner_kwargs(directory, 2)) as refused:
            refused.refusal_observed = False
            with pytest.raises(ValueError, match=reason):
                refused.run()
            assert refused.refusal_observed
        assert artifact.read_bytes() == original_bytes

    # The unchanged artifact must restore exactly, and the next real runner
    # episode must reproduce the uninterrupted learner/provider update.
    for episodes, oracle in ((2, saved), (3, expected)):
        directory = tmp_path / f"fresh-{episodes}"
        copy_artifact(directory)
        with DemoRunner(**runner_kwargs(directory, episodes)) as fresh:
            fresh.run()
            actual = read_checkpoint(directory, episodes)
        for key in (
            "population_state",
            "curriculum_state",
            "vfs_persistent_state",
            "vfs_random_state",
            "native_boundary",
            "agent_ids",
            "epsilon",
            "completed_live_agent_steps",
        ):
            _equal(oracle[key], actual[key])
        _equal(rnd_state(oracle), rnd_state(actual))


@pytest.mark.parametrize("count", [5, 8])
def test_configured_direct_buffer_api_retains_checkpointable_counters(count):
    rnd = provider(3, 9)
    rnd.obs_buffer.extend(rows(count).unbind())
    assert rnd.update_predictor() > 0
    assert len(rnd.obs_buffer) == count - 3
    saved = rnd.checkpoint_state()
    assert saved["predictor_service"]["admitted_rows"] == count
    restored = provider(3, 9)
    restored.load_state(saved)
    equal(saved, restored.checkpoint_state())


def corrupt_optimizer(state, damage):
    optimizer = state["optimizer"]
    if damage == "missing":
        del optimizer["state"][next(iter(optimizer["state"]))]
    elif damage == "empty":
        optimizer["state"].clear()
    elif damage == "reset_steps":
        for moments in optimizer["state"].values():
            moments["step"].zero_()
    elif damage == "unknown_group_key":
        optimizer["param_groups"][0]["unknown_execution_flag"] = False
    elif damage == "wrong_flag_type":
        optimizer["param_groups"][0]["maximize"] = 1
    else:
        optimizer["param_groups"][0][damage] = True


@pytest.mark.parametrize("damage", ["missing", "empty", "reset_steps", "capturable", "unknown_group_key", "wrong_flag_type"])
def test_optimizer_continuation_refuses_corruption_before_install(damage):
    rnd = provider(3, 6)
    rnd.admit_and_service(rows(7), vector_tick=2)
    before = rnd.checkpoint_state()
    bad = copy.deepcopy(before)
    corrupt_optimizer(bad, damage)
    for operation in (rnd.validate_state, rnd.load_state):
        with pytest.raises(ValueError):
            operation(bad)
        equal(before, rnd.checkpoint_state())


@pytest.mark.parametrize("historical_updates", [0, 3])
def test_current_native_manual_optimizer_history_replaces_existing_service_counts(historical_updates):
    source = provider(3, 9)
    for _ in range(historical_updates):
        loss = (source.predictor_network(rows(3)) - source.fixed_network(rows(3))).square().mean()
        source.optimizer.zero_grad()
        loss.backward()
        source.optimizer.step()
    source.obs_buffer.extend(rows(2).unbind())
    assert source.update_predictor() == 0.0
    destination = provider(3, 9)
    destination.admit_and_service(rows(4), vector_tick=2)
    destination.admit_and_service(rows(4), vector_tick=3)
    before = destination.checkpoint_state()
    for operation in (destination.validate_state, destination.prepare_state, destination.load_state):
        with pytest.raises(ValueError):
            operation(source.available_state())
        equal(before, destination.checkpoint_state())
    destination.load_state(source.checkpoint_state())
    state = destination.checkpoint_state()
    equal(source.checkpoint_state(), state)
    assert before["predictor_service"]["optimizer_updates"] == 2
    assert state["predictor_service"]["optimizer_updates"] == 0
    assert state["predictor_service"]["optimizer_step_offset"] == historical_updates
    restored = provider(3, 9)
    restored.load_state(state)
    equal(state, restored.checkpoint_state())
    for current in (destination, restored):
        current.obs_buffer.extend(rows(1).unbind())
        assert current.update_predictor() > 0
    equal(destination.checkpoint_state(), restored.checkpoint_state())
    assert {int(moment["step"].item()) for moment in destination.optimizer.state.values()} == {historical_updates + 1}


def test_supported_optimizer_execution_options_survive_restore():
    source = provider(3, 6)
    source.optimizer = torch.optim.Adam(source.predictor_network.parameters(), lr=0.0002, amsgrad=True, maximize=True, foreach=True)
    source.admit_and_service(rows(5), vector_tick=0)
    restored = provider(3, 6)
    restored.load_state(source.checkpoint_state())
    for current in (source, restored):
        current.admit_and_service(rows(1), vector_tick=1)
    equal(source.checkpoint_state(), restored.checkpoint_state())


@pytest.mark.parametrize("steps", [1, 5])
def test_public_manual_optimizer_steps_capture_their_live_clock(steps):
    source = provider(3, 6)
    for _ in range(steps):
        loss = (source.predictor_network(rows(3)) - source.fixed_network(rows(3))).square().mean()
        source.optimizer.zero_grad()
        loss.backward()
        source.optimizer.step()
    state = source.checkpoint_state()
    assert state["predictor_service"]["optimizer_updates"] == 0
    assert state["predictor_service"]["optimizer_step_offset"] == steps
    restored = provider(3, 6)
    restored.load_state(state)
    for current in (source, restored):
        current.admit_and_service(rows(3), vector_tick=0)
    equal(source.checkpoint_state(), restored.checkpoint_state())


def service_counter_values(snapshot):
    return (
        snapshot.admitted_rows,
        snapshot.consumed_rows,
        snapshot.dropped_rows,
        snapshot.pending_rows,
        snapshot.optimizer_updates,
    )


def test_public_predictor_counters_follow_genuine_legacy_optimizer_work():
    rnd = RNDExploration(cardinality=5, rng=None, service_clock_unit="vector_tick", obs_dim=2, embed_dim=3, training_batch_size=3)
    before = copy.deepcopy(rnd.predictor_network.state_dict())
    steps = []
    handle = rnd.optimizer.register_step_post_hook(lambda *_: steps.append(1))
    try:
        rnd.update({"observations": rows(7)})
    finally:
        handle.remove()
    assert steps == [1]
    assert {int(moment["step"].item()) for moment in rnd.optimizer.state.values()} == {1}
    assert any(not torch.equal(before[key], value) for key, value in rnd.predictor_network.state_dict().items())
    # The first intended RED is here, after genuine existing one-minibatch work.
    assert callable(getattr(rnd, "predictor_service_counters", None)), "cheap public predictor accounting view missing"
    assert service_counter_values(rnd.predictor_service_counters()) == (7, 3, 0, 4, 1)


def test_public_predictor_counters_bracket_legacy_partial_and_full_direct_updates():
    rnd = RNDExploration(cardinality=5, rng=None, service_clock_unit="vector_tick", obs_dim=2, embed_dim=3, training_batch_size=3)
    rnd.obs_buffer.extend(rows(2).unbind())
    assert rnd.update_predictor() == 0.0
    assert rnd.optimizer.state == {}
    before = rnd.predictor_service_counters()
    assert service_counter_values(before) == (2, 0, 0, 2, 0)
    rnd.obs_buffer.extend(rows(5).unbind())
    # An unserviced public-buffer append changes occupancy, not recorded admissions.
    unserviced = rnd.predictor_service_counters()
    assert service_counter_values(unserviced) == (2, 0, 0, 7, 0)
    loss = rnd.update_predictor()
    assert type(loss) is float
    after = rnd.predictor_service_counters()
    assert service_counter_values(after) == (7, 3, 0, 4, 1)
    assert after.admitted_rows - before.admitted_rows == 5
    assert after.consumed_rows - before.consumed_rows == 3
    assert after.optimizer_updates - before.optimizer_updates == 1
    assert type(rnd.update_predictor()) is float
    assert service_counter_values(rnd.predictor_service_counters()) == (7, 6, 0, 1, 2)
    assert rnd.update_predictor() == 0.0
    assert service_counter_values(rnd.predictor_service_counters()) == (7, 6, 0, 1, 2)
    assert {int(moment["step"].item()) for moment in rnd.optimizer.state.values()} == {2}
    assert service_counter_values(before) == (2, 0, 0, 2, 0)


@pytest.mark.parametrize("configured", [False, True])
def test_public_predictor_counters_count_real_zero_loss_steps(configured):
    rnd = (
        provider(3, 9)
        if configured
        else RNDExploration(cardinality=5, rng=None, service_clock_unit="vector_tick", obs_dim=2, embed_dim=3, training_batch_size=3)
    )
    rnd.predictor_network.load_state_dict(rnd.fixed_network.state_dict())
    steps = []
    handle = rnd.optimizer.register_step_post_hook(lambda *_: steps.append(1))
    try:
        if configured:
            receipt = rnd.admit_and_service(rows(7), vector_tick=0)
            assert receipt.last_loss == 0.0
            assert receipt.optimizer_updates == 1
        else:
            rnd.obs_buffer.extend(rows(7).unbind())
            assert rnd.update_predictor() == 0.0
        assert steps == [1]
        assert {int(moment["step"].item()) for moment in rnd.optimizer.state.values()} == {1}
        assert service_counter_values(rnd.predictor_service_counters()) == (7, 3, 0, 4, 1)
        assert rnd.update_predictor() == 0.0
        assert steps == [1, 1]
        assert {int(moment["step"].item()) for moment in rnd.optimizer.state.values()} == {2}
        assert service_counter_values(rnd.predictor_service_counters()) == (7, 6, 0, 1, 2)
        assert rnd.update_predictor() == 0.0
        assert steps == [1, 1]
    finally:
        handle.remove()


def test_public_predictor_counters_agree_with_fifo_receipts():
    rnd = provider(3, 3)
    steps = []
    handle = rnd.optimizer.register_step_post_hook(lambda *_: steps.append(1))
    totals = [0, 0, 0, 0]
    try:
        assert service_counter_values(rnd.predictor_service_counters()) == (0, 0, 0, 0, 0)
        for count, tick in ((7, 4), (2, 4), (0, 5), (4, 6)):
            receipt = rnd.admit_and_service(rows(count), vector_tick=tick)
            totals = [
                a + b
                for a, b in zip(
                    totals, (receipt.admitted_rows, receipt.consumed_rows, receipt.dropped_rows, receipt.optimizer_updates), strict=True
                )
            ]
            snapshot = rnd.predictor_service_counters()
            assert service_counter_values(snapshot) == (*totals[:3], receipt.pending_rows, totals[3])
            assert snapshot.admitted_rows == snapshot.consumed_rows + snapshot.dropped_rows + snapshot.pending_rows
            assert snapshot.optimizer_updates == len(steps)
            assert snapshot.consumed_rows == 3 * len(steps)
            assert {int(moment["step"].item()) for moment in rnd.optimizer.state.values()} == {len(steps)}
        assert len(steps) > 0
    finally:
        handle.remove()


@pytest.mark.parametrize("configured", [False, True])
def test_public_predictor_counters_are_frozen_owned_primitives_and_observationally_pure(monkeypatch, configured):
    import random
    from dataclasses import FrozenInstanceError, fields, is_dataclass

    import numpy as np

    rnd = (
        provider(3, 9)
        if configured
        else RNDExploration(cardinality=5, rng=None, service_clock_unit="vector_tick", obs_dim=2, embed_dim=3, training_batch_size=3)
    )
    rnd.update({"observations": rows(5)})
    before = rnd.checkpoint_state()  # One test oracle, never the per-step accounting path.
    queue = rnd.obs_buffer
    queued_rows = tuple(queue)
    networks = (rnd.fixed_network, rnd.predictor_network)
    optimizer = rnd.optimizer
    gradients = [None if parameter.grad is None else parameter.grad.clone() for parameter in rnd.predictor_network.parameters()]
    torch_rng = torch.get_rng_state().clone()
    numpy_rng = np.random.get_state()
    python_rng = random.getstate()

    def forbidden(*_args, **_kwargs):
        pytest.fail("counter observation performed clone/model/optimizer/admission/service work")

    with monkeypatch.context() as guarded:
        for name in ("checkpoint_state", "available_state", "update", "update_predictor", "admit_and_service"):
            guarded.setattr(rnd, name, forbidden)
        for network in networks:
            guarded.setattr(network, "forward", forbidden)
            guarded.setattr(network, "state_dict", forbidden)
        for name in ("step", "zero_grad", "state_dict"):
            guarded.setattr(optimizer, name, forbidden)
        guarded.setattr("townlet.exploration.rnd.deepcopy", forbidden)
        guarded.setattr(torch.Tensor, "clone", forbidden)
        guarded.setattr(torch, "stack", forbidden)
        snapshots = [rnd.predictor_service_counters() for _ in range(3)]

    snapshot = snapshots[0]
    assert type(snapshot).__name__ == "PredictorServiceCounters"
    assert is_dataclass(snapshot)
    assert tuple(field.name for field in fields(snapshot)) == (
        "admitted_rows",
        "consumed_rows",
        "dropped_rows",
        "pending_rows",
        "optimizer_updates",
    )
    assert all(type(value) is int for value in service_counter_values(snapshot))
    assert all(service_counter_values(item) == (5, 3, 0, 2, 1) for item in snapshots)
    for field in fields(snapshot):
        with pytest.raises(FrozenInstanceError):
            setattr(snapshot, field.name, 999)
    assert rnd.obs_buffer is queue
    assert len(queue) == len(queued_rows)
    assert all(current is original for current, original in zip(queue, queued_rows, strict=True))
    assert rnd.fixed_network is networks[0] and rnd.predictor_network is networks[1]
    assert rnd.optimizer is optimizer
    equal(before, rnd.checkpoint_state())
    for parameter, gradient in zip(rnd.predictor_network.parameters(), gradients, strict=True):
        if gradient is None:
            assert parameter.grad is None
        else:
            equal(gradient, parameter.grad)
    equal(torch_rng, torch.get_rng_state())
    current_numpy_rng = np.random.get_state()
    assert numpy_rng[0] == current_numpy_rng[0]
    assert np.array_equal(numpy_rng[1], current_numpy_rng[1])
    assert numpy_rng[2:] == current_numpy_rng[2:]
    assert python_rng == random.getstate()
    rnd.update({"observations": rows(1)})
    assert service_counter_values(rnd.predictor_service_counters()) == (6, 6, 0, 0, 2)
    assert service_counter_values(snapshot) == (5, 3, 0, 2, 1)
