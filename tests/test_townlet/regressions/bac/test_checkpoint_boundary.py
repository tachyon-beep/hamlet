"""Ordinary DemoRunner checkpoint publication, resumption and interrupted completion."""

import copy
import hashlib
import shutil
import signal
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import replace

import pytest
import torch
import yaml

from tests.test_townlet.regressions.bac import test_population_restore as native_fixtures
from tests.test_townlet.regressions.bac.test_population_restore import assert_equal, runner
from tests.test_townlet.regressions.fixtures.replay_config import with_priority
from townlet.config.exploration_policy import ExplorationRuntime
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.checkpoint_utils import load_checkpoint_for_mode, persist_checkpoint_digest, stamp_checkpoint_boundary
from townlet.training.load_modes import CheckpointBoundary, checkpoint_path, run_directory, select_latest_checkpoint
from townlet.training.prioritized_replay_buffer import PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
from townlet.training.replay_buffer import REPLAY_BUFFER_FORMAT_VERSION
from townlet.training.sequential_replay_buffer import (
    SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
    SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
)

pack = native_fixtures.pack


def configure(pack, *, interval=1, steps=5, private=False):
    level = pack / "levels/L0_0_minimal"
    path = level / "learner.yaml"
    learner = yaml.safe_load(path.read_text())
    learner["learner"]["behaviour"].update(start=0.8, decay=0.5)
    path.write_text(yaml.safe_dump(learner, sort_keys=False))
    path = level / "curriculum.yaml"
    curriculum = yaml.safe_load(path.read_text())
    curriculum["curriculum"]["episode"]["time_limit"] = steps
    path.write_text(yaml.safe_dump(curriculum, sort_keys=False))
    path = level / "run.yaml"
    run = yaml.safe_load(path.read_text())
    run["run"]["envelope"]["checkpoint_interval"] = interval
    path.write_text(yaml.safe_dump(run, sort_keys=False))
    if private:
        drive_path = level / "drive.yaml"
        drive = yaml.safe_load(drive_path.read_text())
        drive["drive"]["intrinsic"]["scope"] = "per_world"
        drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))


def published(target):
    run_id = target.training_run.run_id
    result = []
    for path in sorted(run_directory(target.checkpoint_dir, run_id).glob("checkpoint_ep*.pt")):
        assert path.with_suffix(".pt.sha256").read_text().strip() == hashlib.sha256(path.read_bytes()).hexdigest()
        payload = load_checkpoint_for_mode(path, source_run_id=run_id, requested_mode="learned_fresh_episode")
        result.append((CheckpointBoundary.validate(payload), path, payload))
    return result


class BoundaryCutError(Exception):
    pass


@pytest.mark.parametrize("after_runtime", (False, True))
def test_post_ledger_pre_epsilon_reentry_finishes_boundary_once(pack, tmp_path, monkeypatch, after_runtime):
    configure(pack)
    commit_runtime = ExplorationRuntime.commit_batch_episode
    complete = DemoRunner._complete_training_episode
    selected = ExplorationRuntime.select_actions
    calls = Counter()
    observed_inputs = []
    cut = False

    def select(runtime, values, state, masks, *, draws):
        observed_inputs.append((target.current_episode, state.epsilons.tolist()))
        return selected(runtime, values, state, masks, draws=draws)

    def interrupt(runtime, **kwargs):
        nonlocal cut
        if not cut:
            cut = True
            assert kwargs["batch_episode"] == 0
            assert target.population.clock_ledger.completed_batch_episodes == 1
            if after_runtime:
                commit_runtime(runtime, **kwargs)
            raise BoundaryCutError("runtime acknowledgement")
        return commit_runtime(runtime, **kwargs)

    def count_call(patch, owner, name):
        original = getattr(owner, name)

        def count(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        patch.setattr(owner, name, count)

    def exercise(target):
        if target.current_episode != 0:
            return complete(target)
        pop = target.population
        with monkeypatch.context() as traced:
            for owner, name in (
                (target.curriculum, "commit_prepared_episode_outcomes"),
                (target.exploration, "commit_completion"),
                (target.env, "close_episode"),
                (pop, "sync_exploration_metrics"),
            ):
                count_call(traced, owner, name)
            with pytest.raises(BoundaryCutError):
                complete(target)
            assert pop.batch_commit_progress["status"] == "pending"
            assert target.boundary_work["stage"] == "population_in_progress"
            assert target.exploration.epsilon == (0.4 if after_runtime else 0.8)
            assert pop.current_epsilons.tolist() == pytest.approx([0.8, 0.8])
            accepted = target.accepted_episode
            ledger = pop.clock_ledger
            before = calls.copy()
            with pytest.raises(RuntimeError, match="pending"):
                target.save_checkpoint()
            with pytest.raises(RuntimeError, match="pending"):
                target.run()
            with pytest.raises((ValueError, RuntimeError)):
                target.env.prepare_episode(batch_episode=1, release=target.boundary_release)
            assert published(target) == []
            with monkeypatch.context() as changed:
                changed.setattr(target, "accepted_episode", copy.copy(accepted))
                with pytest.raises(ValueError, match="Changed"):
                    complete(target)
            events = pop.completed_outcomes
            wrong = (replace(events[0], policy_entropy=events[0].policy_entropy + 1), *events[1:])
            with monkeypatch.context() as changed:
                changed.setattr(VectorizedPopulation, "completed_outcomes", property(lambda self: wrong))
                with pytest.raises(ValueError, match="Changed"):
                    complete(target)
            assert calls == before and target.accepted_episode is accepted and pop.clock_ledger is ledger
            complete(target)
            complete(target)
            assert target.exploration.epsilon == 0.4
            assert pop.current_epsilons.tolist() == pytest.approx([0.4, 0.4])
            assert [pop.runtime_registry.get_epsilon(i) for i in range(2)] == pytest.approx([0.4, 0.4])
            assert pop.clock_ledger is ledger
            assert target.boundary_release.next_batch_episode == 1
            assert target.boundary_work["stage"] == "completed"
            assert calls == dict(commit_prepared_episode_outcomes=1, commit_completion=1, close_episode=1, sync_exploration_metrics=1)

    monkeypatch.setattr(ExplorationRuntime, "select_actions", select)
    monkeypatch.setattr(ExplorationRuntime, "commit_batch_episode", interrupt)
    monkeypatch.setattr(DemoRunner, "_complete_training_episode", exercise)
    with runner(pack, tmp_path / "run", 2) as target:
        target.run()
    assert {index for index, _ in observed_inputs} == {0, 1}
    for index, values in observed_inputs:
        assert len(values) > 0
        assert values == pytest.approx([0.8 if index == 0 else 0.4] * len(values))


def test_pending_second_batch_preserves_only_first_publication(pack, tmp_path, monkeypatch):
    real = ExplorationRuntime.commit_batch_episode

    def interrupt(runtime, **kwargs):
        if kwargs["batch_episode"] == 1:
            raise BoundaryCutError("second batch")
        return real(runtime, **kwargs)

    monkeypatch.setattr(ExplorationRuntime, "commit_batch_episode", interrupt)
    with runner(pack, tmp_path / "run", 2) as target:
        with pytest.raises(BoundaryCutError, match="second batch"):
            target.run()
        with pytest.raises(RuntimeError, match="pending"):
            target.save_checkpoint()
        assert [(b.checkpoint_sequence, b.save_reason, b.next_episode) for b, _, _ in published(target)] == [(1, "periodic", 1)]
        assert target.population.clock_ledger.completed_batch_episodes == 2


def test_checkpoint_publishes_at_clean_stop_and_not_bootstrap(pack, tmp_path):
    configure(pack, interval=5000)
    with runner(pack, tmp_path / "run", 1) as target:
        target.run()
        actual = [(b.save_reason, b.next_episode) for b, _, _ in published(target)]
        assert actual == [("final", 1)]


def test_periodic_epsilon_matches_uninterrupted(pack, tmp_path, monkeypatch):
    configure(pack, private=True)
    uninterrupted = []
    select = ExplorationRuntime.select_actions
    root = tmp_path / "selected"

    def observe(runtime, values, state, masks, *, draws):
        if target.current_episode == 1:
            uninterrupted.append(state.epsilons.tolist())
        return select(runtime, values, state, masks, draws=draws)

    with runner(pack, root, 2) as target:
        with monkeypatch.context() as traced:
            traced.setattr(ExplorationRuntime, "select_actions", observe)
            target.run()
        first, second, final = published(target)
        assert (final[0].save_reason, final[0].next_episode) == ("final", 2)
        boundary, path, learned = first
        assert boundary.save_reason == "periodic" and boundary.next_episode == 1
        state = learned["population_state"]
        bank = state["exploration_state"]["bank"]
        assert bank["descriptor"]["scope"] == "per_world"
        assert len(bank["worlds"]) == 2
        for world in bank["worlds"]:
            assert world["cursor"]["cumulative_service_position"] > 0
            service = world["backend"]["backend"]["rnd_state"]["predictor_service"]
            assert len(service["pending_observations"]) > 0
        assert state["replay_buffer"]["size"] > 0 and state["replay_buffer"]["legality_recorded"].all()
        assert state["clock_ledger"]["vector_ticks"] < state["clock_ledger"]["eligible_transitions"]
        assert learned["epsilon"] == 0.4 and uninterrupted
        for lanes in uninterrupted:
            assert lanes == pytest.approx([0.4] * len(lanes))
        assert any(
            not torch.equal(learned["population_state"]["q_network"][key], value)
            for key, value in second[2]["population_state"]["q_network"].items()
        )

    restored_inputs = []
    actual_load = DemoRunner.load_checkpoint

    def load(target):
        episode = actual_load(target)
        assert episode == boundary.next_episode == target.current_episode == 1
        assert target.exploration.epsilon == 0.4
        assert_equal(target.population.capture_native_checkpoint_data(mode="completed_boundary"), learned["population_state"])
        assert_equal(target.curriculum.checkpoint_state(), learned["curriculum_state"])
        return episode

    def record(runtime, values, state, masks, *, draws):
        restored_inputs.append(state.epsilons.tolist())
        return select(runtime, values, state, masks, draws=draws)

    monkeypatch.setattr(ExplorationRuntime, "select_actions", record)
    monkeypatch.setattr(DemoRunner, "load_checkpoint", load)
    with runner(pack, root, 2) as resumed:
        resumed.rewind_to_sequence = boundary.checkpoint_sequence
        resumed.run()
        assert restored_inputs and restored_inputs[0] == uninterrupted[0]
        assert all(lanes == pytest.approx([0.4] * len(lanes)) for lanes in restored_inputs)


def test_periodic_final_next_episode_agree(pack, tmp_path, monkeypatch):
    configure(pack, interval=102, steps=1)
    root = tmp_path / "selected"
    # Exercise all preceding real batches so states at indices 100 and 101
    # retain actual world and learning history when next_episode reaches 102.
    with runner(pack, root, 102) as source:
        source.run()
        periodic, final = published(source)[-2:]
        owner = source.population.capture_native_checkpoint_data(mode="completed_boundary")
        assert owner["clock_ledger"]["completed_batch_episodes"] == 102
        assert owner["optimizer"]["state"] and owner["replay_buffer"]["size"] > 0
        for (boundary, _, saved), reason in zip((periodic, final), ("periodic", "final"), strict=True):
            assert (boundary.last_completed_episode, boundary.next_episode, boundary.save_reason) == (101, 102, reason)
            assert_equal(saved["population_state"], owner)
            assert_equal(saved["curriculum_state"], source.curriculum.checkpoint_state())
        assert_equal(periodic[2]["native_boundary"], final[2]["native_boundary"])

    actual_load = DemoRunner.load_checkpoint
    restored = []

    def observe(target):
        episode = actual_load(target)
        restored.append(episode)
        assert episode == 102 and target.boundary_release.next_batch_episode == 102
        assert_equal(target.population.capture_native_checkpoint_data(mode="completed_boundary"), owner)
        assert_equal(target.curriculum.checkpoint_state(), final[2]["curriculum_state"])
        assert target.exploration.epsilon == final[2]["epsilon"]
        assert target.population.current_epsilons.tolist() == pytest.approx([target.exploration.epsilon] * 2)
        target.should_shutdown = True
        return episode

    monkeypatch.setattr(DemoRunner, "load_checkpoint", observe)
    for boundary, _, _ in (final, periodic):
        with runner(pack, root, 102) as target:
            target.rewind_to_sequence = boundary.checkpoint_sequence
            target.run()
    assert restored == [102, 102]


def test_authored_interval_and_empty_run(pack, tmp_path):
    from townlet.demo.runner import periodic_checkpoint_due

    configure(pack, interval=5000)
    with runner(pack, tmp_path / "empty", 0) as target:
        with pytest.raises(RuntimeError, match="No genuine"):
            target.save_checkpoint()
        target.run()
        [(boundary, _, _)] = published(target)
        assert boundary.save_reason == "final" and boundary.next_episode == 0
        assert target.population.clock_ledger.completed_batch_episodes == 0
        interval = target.level.run.envelope.checkpoint_interval
        assert interval == 5000
        assert [n for n in range(5001) if periodic_checkpoint_due(completed=n, interval=interval)] == [5000]
    configure(pack, interval=5000)
    with runner(pack, tmp_path / "initial", 0) as target:
        target.run()
        [(boundary, _, saved)] = published(target)
        assert (boundary.save_reason, saved["native_boundary"]["kind"], boundary.next_episode) == ("final", "INITIAL", 0)
        initial_run = target.training_run.run_id
    with runner(pack, tmp_path / "initial", 1) as resumed:
        resumed.run()
        assert resumed.training_run.run_id == initial_run
        assert [(b.save_reason, b.next_episode) for b, _, _ in published(resumed)] == [("final", 0), ("final", 1)]
        assert resumed.population.clock_ledger.completed_batch_episodes == 1


def test_failure_before_first_completion(pack, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise BoundaryCutError("failed before any step")

    monkeypatch.setattr(VectorizedPopulation, "step_population", refuse)
    with runner(pack, tmp_path / "early", 1) as target:
        with pytest.raises(BoundaryCutError, match="failed before any step"):
            target.run()
        assert published(target) == []
        assert target.population.clock_ledger.completed_batch_episodes == 0


@pytest.mark.parametrize("during_output_open", [True, False], ids=["outputs-open", "before-loop"])
def test_shutdown_before_episode_zero_publishes_a_resumable_initial_boundary(pack, tmp_path, monkeypatch, during_output_open):
    configure(pack, interval=5000)
    root = tmp_path / "run"

    def run_interrupted(target):
        open_outputs = target._open_training_outputs

        def request_shutdown():
            signal.raise_signal(signal.SIGTERM)

        def open_then_signal():
            open_outputs()
            if during_output_open:
                request_shutdown()
            else:
                set_state = target.db.set_system_state

                def mark_then_signal(key, value):
                    set_state(key, value)
                    if key == "training_status" and value == "running":
                        request_shutdown()

                monkeypatch.setattr(target.db, "set_system_state", mark_then_signal)

        monkeypatch.setattr(target, "_open_training_outputs", open_then_signal)
        target.run()
        assert target.should_shutdown
        [(boundary, path, saved)] = published(target)
        assert (boundary.save_reason, saved["native_boundary"]["kind"], boundary.next_episode) == ("final", "INITIAL", 0)
        assert boundary.last_completed_episode is None
        assert target.completed_live_agent_steps == target.population.clock_ledger.optimizer_updates == 0
        return target.training_run.run_id, path, hashlib.sha256(path.read_bytes()).digest()

    with runner(pack, root, 1) as first:
        initial = run_interrupted(first)
    with runner(pack, root, 1) as second:
        assert run_interrupted(second) == initial

    with runner(pack, root, 1) as resumed:
        resumed.run()
        assert resumed.training_run.run_id == initial[0]
        assert [(b.next_episode, state["native_boundary"]["kind"]) for b, _, state in published(resumed)] == [
            (0, "INITIAL"),
            (1, "COMPLETED"),
        ]

    def files():
        return {
            path.relative_to(root): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).digest())
            for path in root.rglob("*")
            if path.is_file() and path.suffix != ".lock"
        }

    before = files()
    with runner(pack, root, 1) as reopened:
        reopened.run()
    assert files() == before


def test_numeric_selected_run_load_and_failed_publication_retry(pack, tmp_path, monkeypatch):
    configure(pack)
    published_root = tmp_path / "checkpoints"
    with runner(pack, tmp_path / "unrelated", 2) as other:
        other.checkpoint_dir = published_root
        other.run()
        other_ref = select_latest_checkpoint(published_root, run_id=other.training_run.run_id)
    root = tmp_path / "selected"
    real_publish = DemoRunner._publish_checkpoint

    def publish(target, *, save_reason):
        real_publish(target, save_reason=save_reason)
        run_id = target.training_run.run_id
        if save_reason == "final" and target.current_episode == 0:
            # Pin an authenticated INITIAL at the large numeric sequence, then
            # let the ordinary publisher allocate its real trained successor.
            _, _, payload = published(target)[0]
            stamp_checkpoint_boundary(
                payload,
                run_id=run_id,
                checkpoint_sequence=99999,
                save_reason="final",
            )
            path = checkpoint_path(published_root, run_id=run_id, sequence=99999)
            torch.save(payload, path)
            persist_checkpoint_digest(path)
        elif save_reason == "periodic":
            reference = select_latest_checkpoint(published_root, run_id=run_id)
            assert reference.sequence == 100000 and reference.next_episode == 1
            sidecar = reference.path.with_suffix(".pt.sha256")
            original = sidecar.read_bytes()
            sidecar.write_bytes(b"0" * 64 + b"\n")
            before = target.population.capture_native_checkpoint_data(mode="completed_boundary")
            with pytest.raises(ValueError, match="digest|integrity|SHA256"):
                target.save_checkpoint()
            assert not checkpoint_path(published_root, run_id=run_id, sequence=100001).exists()
            assert_equal(target.population.capture_native_checkpoint_data(mode="completed_boundary"), before)
            sidecar.write_bytes(original)
            assert target.save_checkpoint() is None

    with monkeypatch.context() as patched:
        patched.setattr(DemoRunner, "_publish_checkpoint", publish)
        with runner(pack, root, 0) as bootstrap:
            bootstrap.checkpoint_dir = published_root
            bootstrap.run()
        with runner(pack, root, 1) as selected:
            selected.checkpoint_dir = published_root
            selected.run()
            run_id = selected.training_run.run_id
            ref = select_latest_checkpoint(published_root, run_id=run_id)
            assert ref.sequence == 100002 and ref.next_episode == 1
            before = load_checkpoint_for_mode(
                checkpoint_path(published_root, run_id=run_id, sequence=99999), source_run_id=run_id, requested_mode="learned_fresh_episode"
            )
            learned = load_checkpoint_for_mode(ref.path, source_run_id=run_id, requested_mode="learned_fresh_episode")
            assert any(
                not torch.equal(value, before["population_state"]["q_network"][name])
                for name, value in learned["population_state"]["q_network"].items()
            )
    assert other.training_run.run_id != run_id
    assert other_ref == select_latest_checkpoint(published_root, run_id=other.training_run.run_id)
    with runner(pack, root, 1) as target:
        target.checkpoint_dir = published_root
        target.run()
        assert target.current_episode == 1
        assert_equal(target.population.capture_native_checkpoint_data(mode="completed_boundary"), learned["population_state"])


def test_empty_accepted_attempt_preserves_prior_publication(pack, tmp_path, monkeypatch):
    activate = ExplorationRuntime.begin_episode

    def stop(runtime, *, accepted):
        receipt = activate(runtime, accepted=accepted)
        if accepted.batch_episode == 1:
            target.should_shutdown = True
        return receipt

    monkeypatch.setattr(ExplorationRuntime, "begin_episode", stop)
    with runner(pack, tmp_path / "run", 2) as target:
        target.run()
        assert target.population.clock_ledger.completed_batch_episodes == 1
        # The abandoned episode publishes nothing of its own: the final save is the retained boundary.
        assert [(b.save_reason, b.next_episode) for b, _, _ in published(target)] == [("periodic", 1), ("final", 1)]


def test_final_publication_failure_reports_failed_and_closes(pack, tmp_path, monkeypatch):
    configure(pack, interval=5000)
    with runner(pack, tmp_path / "run", 1) as target:
        closed = []
        close = target._cleanup

        def persisted_status():
            with closing(sqlite3.connect(target.db_path.as_uri() + "?mode=ro", uri=True)) as reader:
                return reader.execute("SELECT value FROM system_state WHERE key='training_status'").fetchone()

        def observe_close():
            close()
            closed.append(True)

        def fail(*, save_reason):
            assert save_reason == "final"
            assert persisted_status() == ("running",)
            raise OSError("final writer unavailable")

        monkeypatch.setattr(target, "_cleanup", observe_close)
        monkeypatch.setattr(target, "_publish_checkpoint", fail)
        with pytest.raises(OSError, match="final writer unavailable"):
            target.run()
        assert persisted_status() == ("failed",)
        assert closed == [True]
        assert published(target) == []


def test_budget_below_first_step_keeps_genuine_initial_donor(pack, tmp_path):
    configure(pack, interval=5000)
    with DemoRunner(
        config_dir=pack,
        db_path=tmp_path / "run.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=1,
        max_environment_steps=1,
        world_roster=WorldRosterDeclaration(("left", "right")),
        level_name="L0_0_minimal",
    ) as target:
        target.run()
        selected = published(target)
        assert target.environment_step_budget_reached
        assert target.completed_live_agent_steps == 0
        [(boundary, _, saved)] = selected
        assert boundary.save_reason == "final" and saved["native_boundary"]["kind"] == "INITIAL"
        assert boundary.last_completed_episode is None and boundary.next_episode == boundary.completed_batch_episodes == 0


REPLAY_DECLARED_EPISODES = 120


def _replay_pack(tmp_path, family, prioritized):
    from pathlib import Path

    pack = tmp_path / family
    shutil.copytree(Path("configs/test/bac_remediation") / family, pack, ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels/L0_0_minimal"
    path = level / "run.yaml"
    run = yaml.safe_load(path.read_text())
    run["run"]["identity"].update(worlds=2, episodes=REPLAY_DECLARED_EPISODES)
    path.write_text(yaml.safe_dump(run, sort_keys=False))
    if prioritized:
        path = level / "learner.yaml"
        learner = yaml.safe_load(path.read_text())
        law = "independent_with_replacement" if family == "recurrent" else "successive_without_replacement"
        with_priority(learner["learner"], alpha=0.6, beta=0.4, annealing=True, sampling_mode=law)
        path.write_text(yaml.safe_dump(learner, sort_keys=False))
    return pack


@pytest.mark.parametrize(
    "family,prioritized,version",
    [
        ("feedforward", False, REPLAY_BUFFER_FORMAT_VERSION),
        ("feedforward", True, PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION),
        ("recurrent", False, SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION),
        ("recurrent", True, SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION),
    ],
)
def test_learned_continuation_keeps_replay_policy_and_initial_donor(tmp_path, family, prioritized, version):
    pack = _replay_pack(tmp_path, family, prioritized)
    configure(pack, steps=5, interval=5000)
    root = tmp_path / "run"
    with runner(pack, root, 0) as bootstrap:
        bootstrap.run()
    with runner(pack, root, 1) as source:
        source.run()
        initial, donor = published(source)
        assert (initial[0].save_reason, initial[0].next_episode) == ("final", 0)
        assert (donor[0].save_reason, donor[0].next_episode) == ("final", 1)
        digests = [hashlib.sha256(row[1].read_bytes()).digest() for row in (initial, donor)]
        run_id = source.training_run.run_id

    with runner(pack, root, 2) as resumed:
        resumed.run()
        assert resumed.training_run.run_id == run_id
        first, second, successor = published(resumed)
        assert [row[1] for row in (first, second)] == [initial[1], donor[1]]
        assert [hashlib.sha256(row[1].read_bytes()).digest() for row in (first, second)] == digests
        assert (successor[0].save_reason, successor[0].next_episode) == ("final", 2)

    # Beta follows completed episodes over the declaration, whatever stop limit each launch used.
    for row, episodes in ((initial, 0), (donor, 1), (successor, 2)):
        population = row[2]["population_state"]
        replay = population["replay_buffer"]
        assert replay["format_version"] == version
        if family == "recurrent":
            declared = source.level.learner.replay.model_dump()
            policy_fields = {"type", "sequence_mode", "retention_mode", "sequence_objective"}
            if prioritized:
                policy_fields.add("sampling_mode")
            assert replay["replay_options"] == {field: declared[field] for field in policy_fields}
        if family == "feedforward" and prioritized:
            assert replay["beta"] == pytest.approx(0.4 + 0.6 * episodes / REPLAY_DECLARED_EPISODES)
        if family == "recurrent" and prioritized:
            priority = replay["priority_state"]
            assert priority["beta_episode_horizon"] == REPLAY_DECLARED_EPISODES and priority["completed_episodes"] == episodes
            assert priority["origin"] == "authored"
            assert priority["beta"] == pytest.approx(0.4 + 0.6 * episodes / REPLAY_DECLARED_EPISODES)


def test_recurrent_per_reopen_keeps_declared_horizon(tmp_path):
    pack = _replay_pack(tmp_path, "recurrent", True)
    configure(pack, steps=5, interval=5000)
    root = tmp_path / "run"
    with runner(pack, root, 1) as source:
        source.run()
        [(initial_boundary, _, learned)] = published(source)
        assert initial_boundary.next_episode == 1
        before = learned["population_state"]["replay_buffer"]["priority_state"]
        assert before["beta_episode_horizon"] == REPLAY_DECLARED_EPISODES

    with runner(pack, root, 2) as resumed:
        resumed.run()
        final_boundary, _, saved = published(resumed)[-1]
        after = saved["population_state"]["replay_buffer"]["priority_state"]
        assert before["origin"] == after["origin"]
        assert after["beta_episode_horizon"] == REPLAY_DECLARED_EPISODES
        assert after["completed_episodes"] > before["completed_episodes"]
        assert final_boundary.next_episode == 2


def test_recurrent_per_refuses_malformed_saved_pacing_before_opening_outputs(tmp_path):
    pack = _replay_pack(tmp_path, "recurrent", True)
    configure(pack, steps=5, interval=5000)
    root = tmp_path / "run"
    with runner(pack, root, 1) as source:
        source.run()
        [(_, path, learned)] = published(source)
    population = learned["population_state"]
    healthy = population["replay_buffer"]
    priority = healthy["priority_state"]
    for malformed in (
        None,
        dict(healthy, priority_state=None),
        dict(healthy, priority_state={key: value for key, value in priority.items() if key != "beta_episode_horizon"}),
        *(dict(healthy, priority_state=dict(priority, beta_episode_horizon=value)) for value in (True, 0, -3, 2.5)),
    ):
        population["replay_buffer"] = malformed
        torch.save(learned, path)
        persist_checkpoint_digest(path)
        with runner(pack, root, 2) as target:
            with pytest.raises(ValueError, match=r"(?i)priority|replay|horizon"):
                target.run()
            assert not hasattr(target, "db")
