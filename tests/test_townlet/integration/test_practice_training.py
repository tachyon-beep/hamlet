"""A run that moves between two counters, keeps its best model and gives the same answers after an interruption."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, copy_counters
from tests.test_townlet.integration.test_interaction_reporting import OWNED_BATCHES
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.replay_buffer import ReplayBuffer

LIMIT = 12
LEARNED = (
    "population_state",
    "curriculum_state",
    "practice_state",
    "candidate_state",
    "vfs_persistent_state",
    "vfs_random_state",
    "native_boundary",
    "declared_horizon_verdict",
)


def _set(pack: Path, name: str, change: Any) -> None:
    edit_yaml(pack / LEVEL_FILES / f"{name}.yaml", lambda doc: change(doc[name]))


@pytest.fixture
def pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Ten worlds, saved every fourth batch, with ordinary training."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = copy_counters(tmp_path)
    _set(pack, "run", lambda run: (run["identity"].update(worlds=10, episodes=60), run["envelope"].update(checkpoint_interval=4)))
    return pack


def _runner(pack: Path, root: Path, **options: Any) -> DemoRunner:
    return DemoRunner(pack, root / "metrics.db", root / "models", level_name=LEVEL, **options)


def _run(pack: Path, root: Path, **options: Any) -> DemoRunner:
    with _runner(pack, root, **options) as runner:
        runner.run()
    return runner


def _learned(runner: DemoRunner) -> dict[str, Any]:
    checkpoint = runner._last_native_checkpoint
    assert checkpoint is not None
    return {name: checkpoint[name] for name in LEARNED}


def _batches(root: Path) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(root / "metrics.db")) as connection:
        batches = [json.loads(row[0]) for row in connection.execute(OWNED_BATCHES)]
    return sorted(batches, key=lambda batch: batch["batch_episode"])


def _play(monkeypatch: pytest.MonkeyPatch, *successes: int) -> list[tuple[int, str | None]]:
    """In batch ``n`` the first ``successes[n]`` workers walk to the open counter and use it. The others wait."""
    used: list[tuple[int, str | None]] = []
    step = VectorizedPopulation.step_population

    def choose(population: Any, values: torch.Tensor, state: Any, masks: Any, eligible: Any) -> torch.Tensor:
        env = population.env
        steps = (1, 5)[env.practice_stage]
        name = "RIGHT" if env.global_tick < steps else "INTERACT"
        served = successes[population._accepted.batch_episode]
        return torch.tensor([env.action_ids[name if lane < served else "WAIT"] for lane in range(env.num_agents)], device=values.device)

    def observe(population: Any, env: Any) -> Any:
        result = step(population, env)
        slot = int(result.info["interaction"]["resolved_slot"][0])
        if slot >= 0:
            names = {index: name for name, index in env.affordance_slots.items()}
            used.append((population._accepted.batch_episode, names[slot]))
        return result

    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", choose)
    monkeypatch.setattr(VectorizedPopulation, "step_population", observe)
    return used


#: Batch 0 takes 8 x 2 + 2 x 12 decisions. Three more ticks of ten workers open batch 1.
CUT = 8 * 2 + 2 * LIMIT + 3 * 10


def test_one_boundary_selects_a_model_for_near_and_moves_practice_to_far(
    pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    used = _play(monkeypatch, 8, 0, 3, 5)
    root = tmp_path / "run"
    held = {}
    select = DemoRunner._select_candidate

    def keep(runner: DemoRunner, work: dict[str, Any]) -> None:
        held[work["batch_episode"]] = {name: value.clone() for name, value in runner.population.q_network.state_dict().items()}
        select(runner, work)

    monkeypatch.setattr(DemoRunner, "_select_candidate", keep)
    cut = _run(pack, root, max_environment_steps=CUT)
    first, second = _batches(root)
    assert first["practice"] == {
        "learner": LEVEL,
        "stage": "near",
        "next_stage": "far",
        "outcome": "changed",
        "rule": {
            "order": 1,
            "when": "window_count == 10 and window_sum >= 8.0",
            "location": first["practice"]["rule"]["location"],
        },
        "measure": "goal_rate",
        "samples_added": 10,
        "window_count": 10,
        "window_sum": 8.0,
        "batches_at_stage": 1,
        "samples_at_stage": 10,
    }
    assert "practice.yaml:" in first["practice"]["rule"]["location"]
    (chosen,) = first["candidate"]["held"]
    assert (first["candidate"]["stage"], first["candidate"]["score"], first["candidate"]["outcome"]) == ("near", 0.8, "selected")
    assert first["candidate"]["evidence"] == "in_sample"
    assert (chosen["batch_episode"], chosen["stage"], chosen["samples"], chosen["reason"]) == (0, "near", 10, "first_score")

    # The cut closes batch 1 with no eligible sample. Practice holds and the model for near stays.
    assert {lane["completion_reason"] for lane in second["lanes"]} == {"budget"}
    assert (second["practice"]["stage"], second["practice"]["outcome"], second["practice"]["rule"]) == ("far", "no_samples", None)
    assert (second["practice"]["window_count"], second["practice"]["samples_at_stage"]) == (0, 0)
    assert (second["candidate"]["score"], second["candidate"]["samples"], second["candidate"]["outcome"]) == (None, 0, "no_score")
    assert second["candidate"]["held"] == [chosen]
    saved = _learned(cut)
    assert (saved["practice_state"]["stage"], saved["practice_state"]["window"]) == (1, [])
    assert_checkpoint_equal(saved["candidate_state"]["held"][0]["weights"], held[0])
    # Training went on after the choice, so the saved learner is another model.
    assert any(not torch.equal(saved["population_state"]["q_network"][name], value) for name, value in held[0].items())

    resumed = _run(pack, root, max_episodes=4)
    _, _, third, fourth = _batches(root)
    assert (third["practice"]["stage"], third["practice"]["next_stage"], third["practice"]["window_sum"]) == ("far", "near", 3.0)
    assert third["practice"]["rule"]["when"] == "window_count == 10 and window_sum <= 3.0"
    assert (third["candidate"]["stage"], third["candidate"]["score"], third["candidate"]["outcome"]) == ("far", 0.3, "kept")
    assert fourth["practice"]["stage"] == "near" and fourth["practice"]["outcome"] == "hold"
    assert third["candidate"]["held"] == fourth["candidate"]["held"] == [chosen]
    # The counters that answered are the ones each stage opens.
    assert used == [(0, "NEAR_COUNTER"), (2, "FAR_COUNTER"), (3, "NEAR_COUNTER")]
    with closing(sqlite3.connect(root / "metrics.db")) as connection:
        stages = connection.execute("SELECT curriculum_stage FROM episodes ORDER BY episode_id").fetchall()
    assert stages == [(0,), (1,), (1,), (0,)]
    final = _learned(resumed)
    assert_checkpoint_equal(final["candidate_state"], saved["candidate_state"])

    # Going back to the save on far and playing the same batches again gives the same history.
    again = _run(pack, root, max_episodes=4, rewind_to_sequence=cut.result.checkpoint["sequence"])
    assert_checkpoint_equal(_learned(again), final)
    assert _batches(root)[2:] == [
        {**batch, "committed_checkpoint_sequence": new["committed_checkpoint_sequence"], "curiosity": new["curiosity"]}
        for batch, new in zip([third, fourth], _batches(root)[2:], strict=True)
    ]


def test_a_cut_through_a_batch_counts_only_the_worlds_that_finished(pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Eight workers are served on tick 2. The budget then stops the other two on tick 7."""
    _play(monkeypatch, 8)
    _run(pack, tmp_path / "run", max_environment_steps=8 * 2 + 2 * 7)
    (batch,) = _batches(tmp_path / "run")
    assert [lane["completion_reason"] for lane in batch["lanes"]] == ["authored_terminal"] * 8 + ["budget"] * 2
    practice, candidate = batch["practice"], batch["candidate"]
    assert (practice["samples_added"], practice["window_count"], practice["window_sum"], practice["outcome"]) == (8, 8, 8.0, "hold")
    assert (candidate["samples"], candidate["score"], candidate["outcome"]) == (8, 1.0, "selected")


def test_examples_seen_with_a_permission_that_is_gone_are_not_continued(pack: Path, tmp_path: Path) -> None:
    """The plan admits every example. The worker may no longer read what those examples hold."""
    _run(pack, tmp_path / "run", max_episodes=2)

    def withdraw(document: Any) -> None:
        served = document["groups"]["groups"][0]["members"][0]
        served.update(readable_by=["engine"], exposed_to=[])
        del served["semantic_type"], served["normalization"]

    edit_yaml(pack / "groups.yaml", withdraw)
    before = _batches(tmp_path / "run")
    with pytest.raises(ValueError, match="vfs_hash mismatch"):
        _run(pack, tmp_path / "run", max_episodes=3)
    assert _batches(tmp_path / "run") == before


def _uniform_active_only(pack: Path) -> None:
    _set(pack, "practice", lambda plan: plan["replay"].update(eligible="collected_stage == active_stage"))


def _prioritized(pack: Path) -> None:
    replay = {"type": "prioritized", "priority_alpha": 0.6, "priority_beta": 0.4, "priority_beta_annealing": True}
    _set(pack, "learner", lambda learner: learner["replay"].update(replay, sampling_mode="successive_without_replacement"))
    _set(pack, "learner", lambda learner: learner.update(reward_transform={"type": "running_scale", "min_scale": 1e-8}))
    rules = {"priority": "where(collected_stage == active_stage, max_priority, priority)", "keep_reward_scale": "active_stage == 0"}
    _set(pack, "practice", lambda plan: plan["replay"].update(rules))


def _recurrent(pack: Path) -> None:
    memory = {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0}
    edit_yaml(pack / "brain.yaml", lambda doc: doc["brain"].update(memory=memory))
    replay = {
        "type": "sequential_uniform",
        "sequence_mode": "adaptive_prefix",
        "retention_mode": "transition_tail",
        "sequence_objective": "anchor_transition",
        "capacity": 200,
        "batch_size": 4,
        "min_size": 8,
    }
    _set(pack, "learner", lambda learner: (learner.update(replay=replay), learner["update"].update(sequence_length=3)))
    _set(pack, "practice", lambda plan: plan["replay"].update(eligible="collected_stage == active_stage"))


REPLAYS = {"shared": lambda pack: None, "active-only": _uniform_active_only, "prioritized": _prioritized, "recurrent": _recurrent}
EPISODES = 18


def _changes(root: Path) -> list[tuple[int, str]]:
    return [(b["batch_episode"], b["practice"]["next_stage"]) for b in _batches(root) if b["practice"]["outcome"] == "changed"]


class LostError(RuntimeError):
    pass


def _quick(pack: Path) -> None:
    """Easy to advance and easy to fall back, so that ordinary play moves both ways."""
    rules = ["window_count >= 5 and window_sum >= 2.0", "batches_at_stage >= 2"]
    _set(pack, "practice", lambda plan: [entry.update(when=rule) for entry, rule in zip(plan["transitions"], rules, strict=True)])


def _retreat(root: Path) -> int:
    """A batch that moves practice back, some batches after a save that already holds a change."""
    changes = _changes(root)
    assert {stage for _, stage in changes} == {"near", "far"}
    assert changes[0][0] < 4
    return next(batch for batch, stage in changes if stage == "near" and batch > 4 and batch % 4 != 3)


def _continue(pack: Path, root: Path, monkeypatch: pytest.MonkeyPatch) -> DemoRunner:
    """Relaunch after a loss. It must go on from a save."""
    load, starts = DemoRunner.load_checkpoint, []

    def observe(runner: DemoRunner) -> int | None:
        starts.append(load(runner))
        return starts[-1]

    with monkeypatch.context() as patch:
        patch.setattr(DemoRunner, "load_checkpoint", observe)
        runner = _run(pack, root, max_episodes=EPISODES)
    (start,) = starts
    assert start is not None and start >= 4
    return runner


def _lose(pack: Path, root: Path, monkeypatch: pytest.MonkeyPatch, owner: Any, method: str, side: str, *, batch: int) -> None:
    """Fail once, before or after ``method`` runs in ``batch``."""
    real, hits = getattr(owner, method), []

    def fail(self: Any, *args: Any, **options: Any) -> Any:
        due = runner.current_episode == batch and not hits
        result = None if due and side == "before" else real(self, *args, **options)
        if due:
            hits.append(method)
            raise LostError
        return result

    with _runner(pack, root, max_episodes=EPISODES) as runner, monkeypatch.context() as patch:
        patch.setattr(owner, method, fail)
        with pytest.raises(LostError):
            runner.run()
    assert hits == [method]


@pytest.mark.parametrize("replay", REPLAYS)
def test_an_interruption_anywhere_gives_the_uninterrupted_history(
    pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replay: str
) -> None:
    _quick(pack)
    REPLAYS[replay](pack)
    whole = _run(pack, tmp_path / "whole", max_episodes=EPISODES)
    history = _batches(tmp_path / "whole")
    assert whole.population.clock_ledger.optimizer_updates > 0
    batch = _retreat(tmp_path / "whole")
    sites = [
        (VectorizedPopulation, "step_population", "after"),
        (DemoRunner, "_select_candidate", "after"),
        (DemoRunner, "_advance_practice", "before"),
        (VectorizedPopulation, "apply_practice_change", "after"),
        (DemoRunner, "_capture_native_boundary", "before"),
        (DemoRunner, "_capture_native_boundary", "after"),
        (DemoRunner, "_publish_owned_episode", "after"),
    ]
    if replay != "shared":
        # The stage of the acceptance does not depend on the replay. What the replay holds does.
        sites = [sites[0], sites[3], sites[5]]
    for index, (owner, method, side) in enumerate(sites):
        root = tmp_path / f"cut{index}"
        _lose(pack, root, monkeypatch, owner, method, side, batch=batch)
        resumed = _continue(pack, root, monkeypatch)
        assert_checkpoint_equal(_learned(resumed), _learned(whole))
        decisions = [(batch["practice"], batch["candidate"], batch["lanes"]) for batch in _batches(root)]
        assert decisions == [(batch["practice"], batch["candidate"], batch["lanes"]) for batch in history], (method, side)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("replay", REPLAYS)
def test_a_cuda_run_changes_lessons_and_resumes_the_same(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replay: str) -> None:
    pack = copy_counters(tmp_path)
    _set(pack, "run", lambda run: (run["identity"].update(worlds=10, episodes=60), run["envelope"].update(checkpoint_interval=4)))
    _quick(pack)
    REPLAYS[replay](pack)
    whole = _run(pack, tmp_path / "whole", max_episodes=EPISODES)
    assert whole.population.device.type == "cuda" and whole.population.clock_ledger.optimizer_updates > 0
    _lose(pack, tmp_path / "cut", monkeypatch, DemoRunner, "_capture_native_boundary", "after", batch=_retreat(tmp_path / "whole"))
    resumed = _continue(pack, tmp_path / "cut", monkeypatch)
    assert_checkpoint_equal(_learned(resumed), _learned(whole))
    state = _learned(whole)["candidate_state"]
    assert {weight.device.type for held in state["held"] for weight in held["weights"].values()} == {"cpu"}


@pytest.mark.parametrize(
    ("owner", "method", "side"),
    [
        (DemoRunner, "_select_candidate", "before"),
        (DemoRunner, "_select_candidate", "after"),
        (DemoRunner, "_advance_practice", "before"),
        (VectorizedPopulation, "apply_practice_change", "before"),
        (VectorizedPopulation, "apply_practice_change", "after"),
        (DemoRunner, "_advance_practice", "after"),
        (DemoRunner, "_capture_native_boundary", "before"),
    ],
)
def test_repeating_the_acknowledgement_repeats_no_decision(
    pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner: type, method: str, side: str
) -> None:
    """The same runner finishes the completion after a failure inside it, then acknowledges it once more."""
    _prioritized(pack)
    _play(monkeypatch, 8, 8)
    whole = _run(pack, tmp_path / "whole", max_episodes=2)
    native, real = DemoRunner._complete_training_episode, getattr(owner, method)
    evidence = []

    def complete(runner: DemoRunner) -> None:
        def interrupt(self: Any, *args: Any, **options: Any) -> None:
            if side == "after":
                real(self, *args, **options)
            raise RuntimeError("interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(owner, method, interrupt)
            if runner.current_episode == 0:
                with pytest.raises(RuntimeError, match="interrupted"):
                    native(runner)
        native(runner)
        state = _learned(runner)
        native(runner)
        assert _learned(runner)["practice_state"] is state["practice_state"]
        evidence.append((runner._practice.stage, runner._practice.samples_at_stage, runner._practice.changes))

    monkeypatch.setattr(DemoRunner, "_complete_training_episode", complete)
    repeated = _run(pack, tmp_path / "again", max_episodes=2)
    assert evidence == [(1, 0, 1), (1, 10, 1)]
    assert_checkpoint_equal(_learned(repeated), _learned(whole))
    recorded, expected = ([(b["practice"], b["candidate"]) for b in _batches(tmp_path / name)] for name in ("again", "whole"))
    assert recorded == expected and recorded[0][1]["outcome"] == "selected"


def test_each_change_installs_the_rules_of_the_stage_it_enters(pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only examples of the active stage may be sampled. The reward scale restarts on the way to far and survives the way back."""
    _prioritized(pack)
    _set(pack, "learner", lambda learner: learner["replay"].update(capacity=1000))
    _set(pack, "practice", lambda plan: plan["replay"].update(eligible="collected_stage == active_stage"))
    _play(monkeypatch, 8, 3)
    advance, seen, eligible = DemoRunner._advance_practice, [], []

    def observe(runner: DemoRunner, work: dict[str, Any]) -> None:
        scale = runner.population._learner.reward_scale
        before = scale.count
        advance(runner, work)
        kept = runner.population._learner.reward_scale.count == before
        seen.append((runner.population.practice_stage, runner.population.replay_buffer.eligible_stages, before > 0, kept))

    publish = DemoRunner._publish_episode_telemetry

    def read(runner: DemoRunner, *args: Any, **options: Any) -> None:
        publish(runner, *args, **options)
        reading = runner._last_episode_scalars.by_episode
        eligible.append((reading["Replay/Size"], reading["Replay/Eligible"]))

    monkeypatch.setattr(DemoRunner, "_publish_episode_telemetry", read)
    monkeypatch.setattr(DemoRunner, "_advance_practice", observe)
    _run(pack, tmp_path / "run", max_episodes=2)
    assert seen == [(1, (False, True), True, False), (0, (True, False), True, True)]
    # During far, only the examples collected in that batch count.
    (first, admitted), (second, fresh) = eligible
    assert admitted == first < second and fresh == second - first


def test_a_change_of_stage_moves_neither_curiosity_nor_epsilon_nor_an_old_payment(
    pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pay doubles on far. Curiosity annealed on near stays annealed, and replay holds both payments."""
    adaptive = declare_intrinsic("adaptive_rnd", scope="shared", initial_weight=1.0, decay_rate=0.5, target=-1.0, measure_window=2)
    _set(pack, "learner", lambda learner: learner.update(intrinsic=adaptive.model_dump()))
    _set(pack, "learner", lambda learner: learner["replay"].update(capacity=1000))
    _set(pack, "drive", lambda drive: drive.update(delivery="extrinsic"))
    _set(pack, "drive", lambda drive: drive["extrinsic"][0].update(weight="where(open_counter == 1, 2.0, 1.0)"))
    _play(monkeypatch, 8, 5)
    advance, seen, drawn = DemoRunner._advance_practice, [], []

    def reading(runner: DemoRunner) -> tuple[Any, ...]:
        def read(backend: Any) -> tuple[Any, ...]:
            predictor = [value.tolist() for value in backend.rnd.predictor_network.state_dict().values()]
            return list(backend.measure_history), backend.current_intrinsic_weight, predictor

        history, weight, predictor = runner.curiosity_bank._call("w0", read)
        replay = runner.population.replay_buffer
        payments = {
            stage: set(replay.rewards[: replay.size][replay.collected_stage[: replay.size] == stage].tolist())
            for stage in range(runner.population.practice_stage + 1)
        }
        return runner.population.exploration.epsilon, history, weight, payments, predictor

    def observe(runner: DemoRunner, work: dict[str, Any]) -> None:
        before = reading(runner)
        advance(runner, work)
        seen.append((runner.population.practice_stage, before, reading(runner)))

    sample = ReplayBuffer.sample_batch

    def draw(buffer: ReplayBuffer, *args: Any, **options: Any) -> Any:
        batch = sample(buffer, *args, **options)
        drawn.append(set(batch.rewards.reshape(-1).tolist()))
        return batch

    monkeypatch.setattr(DemoRunner, "_advance_practice", observe)
    monkeypatch.setattr(ReplayBuffer, "sample_batch", draw)
    _run(pack, tmp_path / "run", max_episodes=2)
    (first, before, after), (second, later, _) = seen
    assert first == second == 1
    # The change itself moves nothing here.
    assert after[:3] == before[:3] and after[3][0] == before[3][0] and after[4] == before[4]
    # Ten samples of near took the weight down. The samples of far join the same window and cannot raise it.
    assert before[2] == max(0.5**9, 0.01) and later[2] <= before[2]
    assert before[1] == [0.0, 0.0] and len(later[1]) == 2
    assert before[0] == pytest.approx(0.95) and later[0] == pytest.approx(0.95**2)
    single, double = torch.tensor([-0.05, -0.1]).tolist()
    near, far = later[3][0], later[3][1]
    assert near == before[3][0] == {single, 1.0} and far == {double, 1.0}
    assert any({single, double} <= batch for batch in drawn)


def test_a_learner_without_its_restored_stage_refuses_to_step(pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DemoRunner, "_install_practice", lambda runner: None)
    with pytest.raises(RuntimeError, match="no practice stage"):
        _run(pack, tmp_path / "fresh", max_episodes=1)
    monkeypatch.undo()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _run(pack, tmp_path / "run", max_episodes=1)
    monkeypatch.setattr(DemoRunner, "_install_practice", lambda runner: None)
    with pytest.raises(RuntimeError, match="no practice stage"):
        _run(pack, tmp_path / "run", max_episodes=2)


def test_worlds_on_another_stage_than_the_learner_are_refused(pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from townlet.environment.vectorized_env import VectorizedHamletEnv

    prepare = VectorizedHamletEnv.prepare_episode
    monkeypatch.setattr(VectorizedHamletEnv, "prepare_episode", lambda env, **given: prepare(env, **(given | {"practice_stage": 1})))
    with pytest.raises(RuntimeError, match="not the one its worlds play"):
        _run(pack, tmp_path / "run", max_episodes=1)


def test_a_selection_rule_that_fails_does_not_touch_the_training(
    pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _play(monkeypatch, 0, 5, 5)
    plain = _learned(_run(pack, tmp_path / "plain", max_episodes=3))
    _set(pack, "candidate", lambda rule: rule.update(replace="score / best_score > 1.05"))
    failing = _learned(_run(pack, tmp_path / "failing", max_episodes=3))
    for name in set(LEARNED) - {"candidate_state"}:
        assert_checkpoint_equal(failing[name], plain[name])
    records = [batch["candidate"] for batch in _batches(tmp_path / "failing")]
    assert [record["outcome"] for record in records] == ["selected", "rule_failed", "rule_failed"]
    assert records[0]["failure"] is None and records[1]["failure"] in caplog.text


@pytest.mark.parametrize("change", ["rule", "measure"])
def test_a_new_selection_rule_continues_the_learner_and_closes_the_old_choice(pack: Path, tmp_path: Path, change: str) -> None:
    root = tmp_path / "run"
    # Practice reads goal_rate, which cannot change within a run. The selection reads a measure of its own.
    _set(pack, "measures", lambda measures: measures.update(chosen=dict(measures["goal_rate"])))
    _set(pack, "candidate", lambda rule: rule.update(measure="chosen"))
    before = _learned(_run(pack, root, max_episodes=2))["candidate_state"]
    if change == "rule":
        _set(pack, "candidate", lambda rule: rule.update(replace="score >= best_score"))
    else:
        _set(pack, "measures", lambda measures: measures["chosen"].update(empty=0.0))
    after = _learned(_run(pack, root, max_episodes=3))["candidate_state"]
    assert after["rule_hash"] != before["rule_hash"]
    assert_checkpoint_equal(after["closed"], before["held"])
    (chosen,) = after["held"]
    assert (chosen["batch_episode"], chosen["reason"]) == (2, "first_score")


def test_a_changed_plan_cannot_continue_the_run(pack: Path, tmp_path: Path) -> None:
    root = tmp_path / "run"
    _run(pack, root, max_episodes=1)
    _set(pack, "practice", lambda plan: plan["transitions"][0].update(when="window_count == 10 and window_sum >= 9.0"))
    with pytest.raises(ValueError, match="practice"):
        _run(pack, root, max_episodes=2)


def test_a_level_without_either_declaration_records_neither(pack: Path, tmp_path: Path) -> None:
    for name in ("practice", "candidate"):
        (pack / LEVEL_FILES / f"{name}.yaml").unlink()
    learned = _learned(_run(pack, tmp_path / "run", max_episodes=1))
    assert learned["practice_state"] is None
    assert learned["candidate_state"] == {"rule_hash": None, "held": [], "closed": []}
    (batch,) = _batches(tmp_path / "run")
    assert batch["practice"] is None and batch["candidate"] is None
