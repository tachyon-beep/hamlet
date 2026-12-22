"""T25 terminal population checkpoints bind learning clocks to actual recorded work."""

import copy
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.vectorized import VectorizedPopulation


@pytest.fixture
def pack(tmp_path):
    target = tmp_path / "pack"
    shutil.copytree(Path("configs/test/bac_remediation/feedforward"), target, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = target / "levels/L0_0_minimal"
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 2
    config["run"]["identity"]["episodes"] = 3
    config["level"]["episode"]["time_limit"] = 5
    config["learner"]["update"]["train_frequency"] = 1
    config["learner"]["replay"].update(capacity=128, min_size=4, batch_size=4)
    config["run"]["envelope"]["checkpoint_interval"] = 1
    write_level_documents(level_dir, config)
    learner_path = level_dir / "learner.yaml"
    learner_doc = yaml.safe_load(learner_path.read_text())
    learner_doc["learner"]["intrinsic"]["rnd_config"]["predictor_batch_size"] = 4
    learner_path.write_text(yaml.safe_dump(learner_doc, sort_keys=False))
    return target


def runner(pack, root, episodes):
    return DemoRunner(
        config_dir=pack,
        db_path=root / "run.db",
        checkpoint_dir=root / "checkpoints",
        level_name="L0_0_minimal",
        max_episodes=episodes,
    )


def assert_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right)
        for a, b in zip(left, right, strict=True):
            assert_equal(a, b)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    else:
        assert left == right


@pytest.mark.parametrize("field", ("predictor_admitted_rows", "predictor_consumed_minibatches", "predictor_dropped_rows"))
def test_impossible_predictor_history_refuses_before_mutation(pack, tmp_path, field):
    with runner(pack, tmp_path / "donor", 1) as donor, runner(pack, tmp_path / "target", 2) as target:
        donor.run()
        target.run()
        population = target.population
        before = population.capture_native_checkpoint_data(mode="completed_boundary")
        source = donor.population.capture_native_checkpoint_data(mode="completed_boundary")
        assert before["optimizer"]["state"] and before["replay_buffer"]["size"] > source["replay_buffer"]["size"] > 0
        damaged = copy.deepcopy(source)
        ledger = damaged["clock_ledger"]
        ledger[field] = ledger["eligible_transitions"] + 1
        inputs = copy.deepcopy(damaged)
        with pytest.raises(ValueError, match="predictor"):
            population.validate_native_checkpoint_data(damaged, mode="completed_boundary")
        assert_equal(inputs, damaged)
        assert_equal(before, population.capture_native_checkpoint_data(mode="completed_boundary"))
        population.validate_native_checkpoint_data(source, mode="completed_boundary")


def test_seven_eligible_rows_once(pack, tmp_path, monkeypatch):
    # Exercise real physics with a two-tick health budget for the first world.
    reset = VectorizedHamletEnv._reset_world_state

    def start(env):
        reset(env)
        env.vfs_registry.agent_state()[0, env.vfs_registry.agent_state_columns["health"]] = 0.006
        return env._get_observations()

    monkeypatch.setattr(VectorizedHamletEnv, "_reset_world_state", start)
    steps = []
    actual_step = VectorizedPopulation.step_population

    def observe(population, env):
        result = actual_step(population, env)
        steps.append((result.info["active_on_entry"].tolist(), population.clock_ledger.predictor_admitted_rows))
        return result

    monkeypatch.setattr(VectorizedPopulation, "step_population", observe)
    with runner(pack, tmp_path / "run", 1) as training:
        training.run()
        assert steps == [([True, True], 2), ([True, True], 4), ([False, True], 5), ([False, True], 6), ([False, True], 7)]
        snapshot = training.population.capture_native_checkpoint_data(mode="completed_boundary")
        assert snapshot["replay_buffer"]["size"] == snapshot["clock_ledger"]["eligible_transitions"] == 7
        ledger = snapshot["clock_ledger"]
        assert ledger["completed_batch_episodes"] == 1 and ledger["predictor_admitted_rows"] == 7


def test_population_restores_tail_and_historical_masks(pack, tmp_path):
    root = tmp_path / "run"
    with runner(pack, root, 1) as source:
        source.run()
        saved = source.population.capture_native_checkpoint_data(mode="completed_boundary")
        replay = saved["replay_buffer"]
        assert replay["size"] > 0 and bool(replay["legality_recorded"].all())
        native = saved["exploration_state"]["bank"]["shared_backend"]["native"]["rnd_state"]
        assert len(native["predictor_service"]["pending_observations"]) > 0
    with runner(pack, root, 1) as resumed:
        resumed.run()
        current = resumed.population.capture_native_checkpoint_data(mode="completed_boundary")
        assert_equal(current, saved)
        assert resumed.current_episode == saved["clock_ledger"]["completed_batch_episodes"]


def _populate_receiving_children(population, trained):
    """Load this receiver's existing owners from a distinct genuine trained snapshot."""
    population.q_network.load_state_dict(trained["q_network"])
    population.target_network.load_state_dict(trained["target_network"])
    population.optimizer.load_state_dict(copy.deepcopy(trained["optimizer"]))
    if population.scheduler is not None:
        population.scheduler.load_state_dict(trained["scheduler"])
    replay = population.replay_buffer
    handle = replay.prepare_serialized(trained["replay_buffer"], expected_obs_dim=population.env.observation_dim, lineage=None)
    replay.load_prepared(handle, lineage=None)


def _receiving_state(destination):
    population = destination.population
    env = destination.env
    return copy.deepcopy(
        {
            "population": population.get_checkpoint_state(),
            "owners": tuple(id(owner) for owner in population._native_owner_identities()),
            "rng": destination.native_rng.capture(),
            "curriculum": destination.curriculum.checkpoint_state(),
            "phase": env.world_phase,
            "worlds": env.world_ids,
            "persistent": env.vfs_registry.persistent_state(),
            "layout": env.affordance_positions.clone(),
            "plans": tuple(id(plan) for plan in population._native_population_data),
        }
    )


def test_populated_receiving_children_survive_late_refusal_and_retry(pack, tmp_path, monkeypatch):
    import hashlib

    root = tmp_path / "continuing"
    with runner(pack, root, 2) as source:
        source.run()
        incoming = source.population.capture_native_checkpoint_data(mode="completed_boundary")
        # A completed, live ENV still owns its world. Replacing its bound components
        # outside the genuine fresh-bound operation must refuse before any mutation.
        with pytest.raises(ValueError, match="genuine fresh-bound"):
            source.population.prepare_native_checkpoint_data(incoming, mode="completed_boundary")
        assert_equal(source.population.capture_native_checkpoint_data(mode="completed_boundary"), incoming)
    with runner(pack, tmp_path / "other", 1) as other:
        other.run()
        learned = other.population.capture_native_checkpoint_data(mode="completed_boundary")
    assert 0 < learned["replay_buffer"]["size"] < incoming["replay_buffer"]["size"]
    assert learned["optimizer"]["state"] and incoming["optimizer"]["state"]
    files = {p: hashlib.sha256(p.read_bytes()).digest() for p in (root / "checkpoints").rglob("*.pt")}
    assert files
    actual_load = DemoRunner.load_checkpoint
    observed = []

    def exercise(destination):
        population = destination.population
        assert destination.env.world_phase == "fresh-bound"
        _populate_receiving_children(population, learned)
        before = _receiving_state(destination)
        assert_equal(before["population"]["replay_buffer"], learned["replay_buffer"])
        assert_equal(before["population"]["optimizer"], learned["optimizer"])
        assert_equal(before["population"]["q_network"], learned["q_network"])
        with monkeypatch.context() as patch:
            original_stage = population.replay_buffer.stage_native_restore

            def stage(*args, **kwargs):
                result = original_stage(*args, **kwargs)
                observed.append("replay staged")
                return result

            def refuse(*args, **kwargs):
                assert observed == ["replay staged"]
                raise ValueError("late receiving world refusal")

            patch.setattr(population.replay_buffer, "stage_native_restore", stage)
            patch.setattr(destination.env, "prepare_world_restore", refuse)
            with pytest.raises(ValueError, match="late receiving world refusal"):
                actual_load(destination)
        assert_equal(before, _receiving_state(destination))
        assert all(hashlib.sha256(path.read_bytes()).digest() == digest for path, digest in files.items())
        result = actual_load(destination)
        after = population.capture_native_checkpoint_data(mode="completed_boundary")
        assert_equal(after, incoming)
        assert before["owners"] == tuple(id(owner) for owner in population._native_owner_identities())
        observed.append("corrected install")
        return result

    monkeypatch.setattr(DemoRunner, "load_checkpoint", exercise)
    with runner(pack, root, 3) as resumed:
        resumed.run()
        assert resumed.population.training_step_counter > incoming["training_step_counter"]
    assert observed == ["replay staged", "corrected install"]
    assert all(hashlib.sha256(path.read_bytes()).digest() == digest for path, digest in files.items())


@pytest.mark.parametrize("curiosity_consumed", (True, False), ids=("source_snapshot", "fresh"))
@pytest.mark.parametrize("field", ("predictor_admitted_rows", "predictor_consumed_minibatches", "predictor_dropped_rows"))
def test_observer_rejects_plausible_but_unearned_predictor_counters(pack, tmp_path, field, curiosity_consumed):
    """The ledger correlates with world history whether or not the viewer consumes the saved curiosity."""
    with runner(pack, tmp_path / "trained", 2) as owner:
        owner.run()
        population = owner.population
        snapshot = population.capture_native_checkpoint_data(mode="completed_boundary")
        world = owner._last_native_checkpoint["native_boundary"]["world_state"]
        damaged = copy.deepcopy(snapshot)
        ledger = damaged["clock_ledger"]
        if field == "predictor_dropped_rows":
            ledger[field] += 1
        else:
            ledger[field] -= 1
        assert 0 <= ledger[field] < ledger["eligible_transitions"]
        before = _receiving_state(owner)
        with pytest.raises(ValueError, match="predictor"):
            population.validate_observer_checkpoint(damaged, world=world, curiosity_consumed=curiosity_consumed)
        assert_equal(before, _receiving_state(owner))
        population.validate_observer_checkpoint(snapshot, world=world, curiosity_consumed=curiosity_consumed)
        if not curiosity_consumed:
            # A fresh viewer still reads the BANK's world cursors to correlate service with history.
            unserved = copy.deepcopy(snapshot)
            unserved["exploration_state"]["bank"]["worlds"][0]["cursor"]["cumulative_service_position"] += 1
            with pytest.raises(ValueError, match="eligible transitions"):
                population.validate_observer_checkpoint(unserved, world=world, curiosity_consumed=False)


def _fail_after_native_publication(pack, root):
    import hashlib

    with runner(pack, root, 2) as donor:
        donor.run()
        source = donor.population.capture_native_checkpoint_data(mode="completed_boundary")
    files = {p: hashlib.sha256(p.read_bytes()).digest() for p in (root / "checkpoints").rglob("*.pt")}
    actual_load = DemoRunner.load_checkpoint
    failed = []

    def exercise(destination):
        population = destination.population
        before = copy.deepcopy(population.q_network.state_dict())
        assert any(not torch.equal(value, source["q_network"][key]) for key, value in before.items())

        def fail(**kwargs):
            # The parent has already copied the learned network and installed Adam.
            assert_equal(population.q_network.state_dict(), source["q_network"])
            assert population.optimizer.state
            raise RuntimeError("fault after model publication")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(population.runtime_registry, "set_epsilon", fail)
            with pytest.raises(RuntimeError, match="fault after model publication"):
                actual_load(destination)
        assert population._failed_step
        with pytest.raises(RuntimeError, match="poisoned"):
            _ = destination.env.world_phase
        with pytest.raises((ValueError, RuntimeError)):
            population.capture_native_checkpoint_data(mode="completed_boundary")
        with pytest.raises((ValueError, RuntimeError)):
            actual_load(destination)
        assert all(hashlib.sha256(path.read_bytes()).digest() == digest for path, digest in files.items())
        failed.append(True)
        raise RuntimeError("verified quarantine")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(DemoRunner, "load_checkpoint", exercise)
        with runner(pack, root, 2) as resumed:
            with pytest.raises(RuntimeError, match="verified quarantine"):
                resumed.run()
    assert failed == [True]


def test_uncertain_native_publication_quarantines_receiver(pack, tmp_path):
    import multiprocessing

    # A real device-domain publication fault poisons the owning process domain.
    process = multiprocessing.get_context("spawn").Process(target=_fail_after_native_publication, args=(pack, tmp_path / "run"))
    process.start()
    process.join(120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("Native publication fault child exceeded 120 seconds")
    assert process.exitcode == 0


def test_current_boundary_warmup_count_17_tick_50(pack, tmp_path, monkeypatch):
    level = pack / "levels/L0_0_minimal"
    documents = read_level_documents(level)
    learner = documents["learner"]
    learner["optimizer"]["schedule"] = {"type": "step_decay", "step_size": 18, "gamma": 0.5}
    learner["algorithm"]["target_sync_updates"] = 18
    learner["replay"].update(capacity=1600, min_size=1000, batch_size=4)
    learner["update"]["train_frequency"] = 1
    documents["run"]["identity"].update(worlds=30, episodes=17)
    documents["run"]["envelope"]["checkpoint_interval"] = 10
    documents["level"]["episode"]["time_limit"] = 5
    write_level_documents(level, documents)
    root = tmp_path / "ordinary"
    initial, observed = {}, []
    step = VectorizedPopulation.step_population

    def remember_initial(pop, env):
        if not initial:
            initial["flat"] = copy.deepcopy(pop.replay_buffer.serialize())
        return step(pop, env)

    capture = DemoRunner._capture_native_boundary
    learned = {}

    def record_current_data(source):
        pop = source.population
        if pop is not None and pop.total_steps == 50 and not learned:
            learned.update(pop.capture_native_checkpoint_data(mode="completed_boundary"))
            assert learned["clock_ledger"]["vector_ticks"] == 50
            assert learned["clock_ledger"]["optimizer_updates"] == learned["training_step_counter"] == 17
            assert learned["replay_buffer"]["size"] == 1500 and learned["scheduler"]["last_epoch"] == 17
            assert learned["optimizer"]["state"]
            # Explicitly install the genuine empty CURRENT flat replay snapshot, preserving learned owners.
            pop.replay_buffer.load_from_serialized(initial["flat"], lineage=None)
        capture(source)

    with monkeypatch.context() as patch:
        patch.setattr(VectorizedPopulation, "step_population", remember_initial)
        patch.setattr(DemoRunner, "_capture_native_boundary", record_current_data)
        with runner(pack, root, 10) as source:
            source.run()
            saved = source.population.capture_native_checkpoint_data(mode="completed_boundary")
            assert saved["replay_buffer"]["size"] == 0
            assert_equal(
                {k: v for k, v in saved.items() if k != "replay_buffer"}, {k: v for k, v in learned.items() if k != "replay_buffer"}
            )
    with runner(pack, root, 10) as reopened:
        reopened.run()
        assert_equal(reopened.population.capture_native_checkpoint_data(mode="completed_boundary"), saved)

    # Five one-tick worlds in the first resumed episode remove 20 rows, so tick 84 admits exactly row 1,000.
    reset = VectorizedHamletEnv._reset_world_state
    resumed_resets = []

    def first_short(env):
        obs = reset(env)
        resumed_resets.append(True)
        if len(resumed_resets) == 1:
            env.vfs_registry.agent_state()[:5, env.vfs_registry.agent_state_columns["health"]] = 0.001
            obs = env._get_observations()
        return obs

    def observe(pop, env):
        buf = pop.replay_buffer
        if not observed:
            original_push = buf.push_recorded

            def first_push(
                *, observations, actions, rewards, reward_evidence, next_observations, dones, next_action_masks, collected_stage
            ):
                def push(sl):
                    r = rewards[sl]
                    original_push(
                        observations=observations[sl],
                        actions=actions[sl],
                        rewards=r,
                        reward_evidence=reward_evidence[sl],
                        next_observations=next_observations[sl],
                        dones=dones[sl],
                        next_action_masks=next_action_masks[sl],
                        collected_stage=collected_stage,
                    )

                push(slice(0, 2))
                assert buf.retained_transitions == 2 and not buf.readiness(pop._replay_request()).ready
                pop._learn()  # Ask the actual learner to update immediately with those two newly accepted rows.
                assert pop.training_step_counter == pop.scheduler.last_epoch == 17
                assert_equal(pop.optimizer.state_dict(), saved["optimizer"])
                assert_equal(pop.q_network.state_dict(), saved["q_network"])
                assert_equal(pop.target_network.state_dict(), saved["target_network"])
                push(slice(2, None))

            with monkeypatch.context() as patch:
                patch.setattr(buf, "push_recorded", first_push)
                result = step(pop, env)
        else:
            result = step(pop, env)
        n = buf.retained_transitions
        observed.append((n, pop.training_step_counter, pop.scheduler.last_epoch, pop.optimizer.param_groups[0]["lr"]))
        if n < 1000:
            assert pop.training_step_counter == pop.scheduler.last_epoch == 17
            assert_equal(pop.target_network.state_dict(), saved["target_network"])
            assert_equal(pop.optimizer.state_dict(), saved["optimizer"])
        elif n == 1000:
            assert pop.training_step_counter == pop.clock_ledger.optimizer_updates == pop.scheduler.last_epoch == 18
            assert_equal(pop.q_network.state_dict(), pop.target_network.state_dict())
            assert any(not torch.equal(v, saved["q_network"][k]) for k, v in pop.q_network.state_dict().items())
            assert pop.optimizer.param_groups[0]["lr"] == saved["optimizer"]["param_groups"][0]["lr"] * 0.5
        return result

    with monkeypatch.context() as patch:
        patch.setattr(VectorizedHamletEnv, "_reset_world_state", first_short)
        patch.setattr(VectorizedPopulation, "step_population", observe)
        with runner(pack, root, 17) as resumed:
            resumed.run()
    assert [row[:3] for row in observed if row[0] in (970, 1000)] == [(970, 17, 17), (1000, 18, 18)]


def test_native_reopen_rejects_corrupt_component_before_mutation(pack, tmp_path, monkeypatch):
    from townlet.demo import runner as runner_module

    root = tmp_path / "run"
    with runner(pack, root, 1) as source:
        source.run()
        incoming = source.population.capture_native_checkpoint_data(mode="completed_boundary")
    with runner(pack, tmp_path / "different", 2) as other:
        other.run()
        prior = other.population.capture_native_checkpoint_data(mode="completed_boundary")
    actual_read = runner_module.load_checkpoint_publication
    actual_load = DemoRunner.load_checkpoint
    checked = []

    def exercise(destination):
        _populate_receiving_children(destination.population, prior)
        before = _receiving_state(destination)
        for defect, expected in (
            ("optimizer", "finite|nonfinite"),
            ("mask", "legal|mask"),
            ("action", "action"),
            ("tail", "finite|nonfinite"),
            ("clock", "clock|count"),
            ("roster", "binding|identity|world|roster"),
        ):

            def corrupt(*args, **kwargs):
                reference, payload = actual_read(*args, **kwargs)
                state = payload["population_state"]
                if defect == "optimizer":
                    first = next(iter(state["optimizer"]["state"].values()))
                    first["exp_avg"].view(-1)[-1] = float("nan")
                elif defect == "mask":
                    rows = torch.where(~state["replay_buffer"]["dones"])[0]
                    assert len(rows)
                    state["replay_buffer"]["next_action_masks"][rows[-1]].zero_()
                elif defect == "action":
                    state["replay_buffer"]["actions"][-1] = payload["action_dim"]
                elif defect == "tail":
                    native = state["exploration_state"]["bank"]["shared_backend"]["native"]["rnd_state"]
                    tail = native["predictor_service"]["pending_observations"]
                    assert len(tail)
                    tail[-1, -1] = float("nan")
                elif defect == "clock":
                    state["clock_ledger"]["optimizer_updates"] += 1
                else:
                    identity = state["vector_step_progress"]["accepted_identity"]
                    identity["world_ids"][1] = identity["world_ids"][0]
                return reference, payload

            with monkeypatch.context() as patch:
                patch.setattr(runner_module, "load_checkpoint_publication", corrupt)
                with pytest.raises(ValueError, match=expected):
                    actual_load(destination)
            assert_equal(before, _receiving_state(destination))
            checked.append(defect)
        result = actual_load(destination)
        assert_equal(destination.population.capture_native_checkpoint_data(mode="completed_boundary"), incoming)
        return result

    monkeypatch.setattr(DemoRunner, "load_checkpoint", exercise)
    with runner(pack, root, 2) as receiver:
        receiver.run()
    assert len(checked) == 6


@pytest.mark.parametrize(
    "family,scope",
    [("none", "shared")]
    + [(family, scope) for family in ("count_based", "rnd", "adaptive_rnd", "icm") for scope in ("shared", "per_world")],
)
def test_actual_service_ledger_matches_selected_provider(pack, tmp_path, family, scope):
    learner_path = pack / "levels/L0_0_minimal/learner.yaml"
    learner_doc = yaml.safe_load(learner_path.read_text())
    learner_doc["learner"]["intrinsic"] = declare_intrinsic(family, scope=scope).model_dump()
    learner_path.write_text(yaml.safe_dump(learner_doc, sort_keys=False))
    root = tmp_path / "run"
    with runner(pack, root, 2) as source:
        source.run()
        expected = source.population.capture_native_checkpoint_data(mode="completed_boundary")
    with runner(pack, root, 2) as target:
        target.run()
        population = target.population
        state = population.capture_native_checkpoint_data(mode="completed_boundary")
        assert_equal(state, expected)
        assert state["exploration_state"]["bank"]["policy"]["authored_parameters"]["learner_intrinsic"]["strategy"] == family
        ledger = state["clock_ledger"]
        if family in ("none", "count_based"):
            assert ledger["predictor_admitted_rows"] == ledger["predictor_consumed_minibatches"] == 0
        else:
            assert ledger["predictor_admitted_rows"] == 20 and ledger["predictor_consumed_minibatches"] > 0
        edited = copy.deepcopy(state)
        edited["clock_ledger"]["predictor_dropped_rows"] += 1
        with pytest.raises(ValueError, match="predictor"):
            population.validate_observer_checkpoint(
                edited, world=target._last_native_checkpoint["native_boundary"]["world_state"], curiosity_consumed=True
            )
        assert_equal(population.capture_native_checkpoint_data(mode="completed_boundary"), expected)
