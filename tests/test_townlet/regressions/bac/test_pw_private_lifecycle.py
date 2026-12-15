"""PW14: private curiosity across reset, resume, conversion and refused restores, through the real runner."""

import copy
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.fixtures.bac_curiosity import world_snapshot as snapshots
from tests.test_townlet.helpers.checkpoint_publication import copy_episode_publication, episode_publication
from tests.test_townlet.regressions.bac import test_pw_population_scope as private_rig
from tests.test_townlet.regressions.bac.test_pw_local_service import _equal as equal
from townlet.config.exploration_policy import ExplorationRuntime
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import read_training_run, run_identity_path
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.vectorized import VectorizedPopulation
from townlet.training import checkpoint_utils
from townlet.training.load_modes import select_latest_checkpoint

IDS = private_rig.IDS
SHORT, SURVIVOR = IDS  # SURVIVOR sorts last: it is the BANK's last private world.
PUBLISHED = ("native_boundary", "population_state", "curriculum_state", "vfs_persistent_state", "vfs_random_state")


def private_pack(pack, root):
    target_pack = root / "private-pack"
    shutil.copytree(pack, target_pack, ignore=shutil.ignore_patterns(".compiled"))
    path = target_pack / "levels/L0_0_minimal/drive.yaml"
    drive = yaml.safe_load(path.read_text())
    drive["drive"]["intrinsic"]["scope"] = "per_world"
    path.write_text(yaml.safe_dump(drive, sort_keys=False))
    return target_pack


def _private(directory: Path, items: bool) -> Path:
    """Predictor batch three: the one-step world holds exactly two pending rows after two episodes.

    The flagship level has no item arena; the item variant adds one so the trace also covers a real item owner.
    """
    pack = private_rig._pack(directory, 3)
    level = pack / "levels/L0_0_minimal"
    if items:
        _add_marker_item(pack, level)
    path = level / "learner.yaml"
    document = yaml.safe_load(path.read_text())
    document["learner"]["replay"].update(batch_size=3, min_size=3)
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    drive_path = path.with_name("drive.yaml")
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"]["rnd_config"]["predictor_batch_size"] = 3
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    return pack


def _add_marker_item(pack: Path, level: Path) -> None:
    (pack / "items.yaml").write_text(
        "items:\n"
        "  version: '1.0'\n"
        "  max_items_per_agent: 1\n"
        "  max_items_in_world: 1\n"
        "  item_types:\n"
        "  - id: marker\n"
        "    name: Marker\n"
        "    icon: M\n"
        "    tags: [marker]\n"
        "    exclusive: true\n"
        "    vfs_profile: default_item\n"
        "    duration: null\n"
        "    cooldown: null\n"
        "    interactions: {on_pickup: [], on_use: [], on_drop: []}\n"
    )
    (level / "items.yaml").write_text(
        "items_appearance:\n"
        "  version: '1.0'\n"
        "  items:\n"
        "  - item_type: marker\n"
        "    spawn_count: 1\n"
        "    placement: {mode: fixed, fixed_positions: [[0, 0]]}\n"
        "    schedule: null\n"
    )


def _published(directory: Path, episode: int) -> dict[str, Any]:
    return checkpoint_utils.load_verified_demo_checkpoint(episode_publication(directory, episode))


def _worlds(checkpoint: dict[str, Any]) -> dict[str, Any]:
    return {world["world_id"]: world for world in checkpoint["population_state"]["exploration_state"]["bank"]["worlds"]}


def _rnd(world: dict[str, Any]) -> dict[str, Any]:
    native = world["backend"]["backend"]  # adaptive RND nests its RND native state
    return native.get("rnd_state", native)


def _service(world: dict[str, Any]) -> dict[str, Any]:
    return _rnd(world)["predictor_service"]


def _probe_duplicates(monkeypatch: pytest.MonkeyPatch, record: dict[str, Any]) -> None:
    """Replay each genuine reset/completion once more; equal duplicates are no-ops and conflicting ones refuse."""
    begin, prepare, commit = ExplorationRuntime.begin_episode, ExplorationRuntime.prepare_completion, ExplorationRuntime.commit_completion

    def duplicate_begin(runtime: Any, *, accepted: Any) -> Any:
        receipt = begin(runtime, accepted=accepted)
        before = runtime.checkpoint_state()
        assert begin(runtime, accepted=accepted) is receipt
        if record["previous"] is not None:
            with pytest.raises(ValueError, match="current token"):
                begin(runtime, accepted=record["previous"])
        equal(runtime.checkpoint_state(), before)
        record["previous"] = accepted
        record["resets"] += 1
        return receipt

    def duplicate_prepare(runtime: Any, **request: Any) -> Any:
        record["completion"] = request
        return prepare(runtime, **request)

    def duplicate_commit(runtime: Any, *, prepared: Any) -> Any:
        receipt = commit(runtime, prepared=prepared)
        before = runtime.checkpoint_state()
        assert commit(runtime, prepared=prepared) is receipt
        with pytest.raises(ValueError, match="already disposed"):
            prepare(runtime, **record["completion"])
        equal(runtime.checkpoint_state(), before)
        record["completions"] += 1
        return receipt

    monkeypatch.setattr(ExplorationRuntime, "begin_episode", duplicate_begin)
    monkeypatch.setattr(ExplorationRuntime, "prepare_completion", duplicate_prepare)
    monkeypatch.setattr(ExplorationRuntime, "commit_completion", duplicate_commit)


def _trace_third_episode(monkeypatch: pytest.MonkeyPatch, sink: list[Any], items: bool) -> None:
    """Record actions, rewards and the PW12 owned world snapshot of every row on each step of batch episode 2."""
    env_step, population_step = VectorizedHamletEnv.step, VectorizedPopulation.step_population
    readings: dict[int, Any] = {}
    inventory = snapshots.SnapshotInventory(items=items, effects=True, history=False, curiosity_scope="per_world", ema_keys=frozenset())

    def observe_env(env: VectorizedHamletEnv, *args: Any, **kwargs: Any) -> Any:
        produced = env_step(env, *args, **kwargs)
        readings[id(env)] = snapshots.StepReading.capture(env, produced)
        return produced

    def observe_population(population: VectorizedPopulation, env: VectorizedHamletEnv) -> Any:
        state = population_step(population, env)
        reading = readings.pop(id(env))
        if env._world_accepted.batch_episode == 2:
            rows = tuple(
                snapshots.capture_world_snapshot(env, row=row, step_result=reading, world_ids=env.world_ids, inventory=inventory)
                for row in range(len(env.world_ids))
            )
            sink.append((state.actions.clone(), state.rewards.clone(), state.intrinsic_rewards.clone(), rows))
        return state

    monkeypatch.setattr(VectorizedHamletEnv, "step", observe_env)
    monkeypatch.setattr(VectorizedPopulation, "step_population", observe_population)


@pytest.fixture(scope="module", params=[False, True], ids=["no-items", "items"])
def uninterrupted(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Three real private episodes, every reset/completion duplicated, checkpoint after each episode."""
    root = tmp_path_factory.mktemp("pw14-private")
    record: dict[str, Any] = {"previous": None, "resets": 0, "completions": 0, "trace": []}
    with pytest.MonkeyPatch.context() as patch:
        private_rig._mixed_survival(patch)
        _probe_duplicates(patch, record)
        _trace_third_episode(patch, record["trace"], request.param)
        pack = _private(root, request.param)
        private_rig._run(pack, root / "uninterrupted", 3)
    record.update(pack=pack, directory=root / "uninterrupted", items=request.param)
    return record


def test_private_two_episode_and_tail_resume(uninterrupted: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert uninterrupted["resets"] == uninterrupted["completions"] == 3
    original = uninterrupted["directory"]
    first, second, third = (_published(original, episode) for episode in (1, 2, 3))
    # Terminal admission counts once per episode: the short world admits one row, the survivor three.
    for episode, checkpoint in enumerate((first, second, third), start=1):
        for world, steps in ((SHORT, 1), (SURVIVOR, 3)):
            cursor = _worlds(checkpoint)[world]["cursor"]
            assert (cursor["accepted_episode_seq"], cursor["cumulative_service_position"]) == (episode, episode * steps)
            assert cursor["disposition"] == "completed"
    # Pending 2-of-3 at the completed episode-2 boundary; the third own-world admission is the first update.
    saved, tail_before = _worlds(second)[SHORT], _service(_worlds(first)[SHORT])["pending_observations"]
    service = _service(saved)
    assert (service["admitted_rows"], service["consumed_rows"], service["optimizer_updates"]) == (2, 0, 0)
    assert service["pending_observations"].shape[0] == 2 and not _rnd(saved)["optimizer"]["state"]
    equal(service["pending_observations"][:1], tail_before)
    after = _service(_worlds(third)[SHORT])
    assert (after["admitted_rows"], after["consumed_rows"], after["optimizer_updates"]) == (3, 3, 1)
    assert after["pending_observations"].shape[0] == 0 and _rnd(_worlds(third)[SHORT])["optimizer"]["state"]
    weights = _rnd(saved)["predictor_network"], _rnd(_worlds(third)[SHORT])["predictor_network"]
    assert any(not torch.equal(value, weights[1][name]) for name, value in weights[0].items())
    assert _service(_worlds(third)[SURVIVOR])["optimizer_updates"] == 3
    assert third["population_state"]["training_step_counter"] > second["population_state"]["training_step_counter"] > 0
    q = second["population_state"]["q_network"], third["population_state"]["q_network"]
    assert any(not torch.equal(value, q[1][name]) for name, value in q[0].items())

    # Restore the episode-2 publication into a fresh receiver and continue the same trace without duplicate probes.
    resumed, trace = tmp_path / "resumed", []
    copy_episode_publication(original, resumed, 2)
    private_rig._mixed_survival(monkeypatch)
    _trace_third_episode(monkeypatch, trace, uninterrupted["items"])
    private_rig._run(uninterrupted["pack"], resumed, 3)
    continued = _published(resumed, 3)
    for key in (*PUBLISHED, "completed_live_agent_steps"):
        equal(continued[key], third[key])
    expected = uninterrupted["trace"]
    assert len(trace) == len(expected) == 3
    for (actions, rewards, intrinsic, rows), (actions0, rewards0, intrinsic0, rows0) in zip(trace, expected, strict=True):
        equal((actions, rewards, intrinsic), (actions0, rewards0, intrinsic0))
        assert rows == rows0
    assert bool(expected[0][2][IDS.index(SHORT)] != 0) and bool(expected[0][2][IDS.index(SURVIVOR)] != 0)
    # Old access is retained: the source publication is unchanged and still loads for inference.
    equal(checkpoint_utils.load_verified_demo_checkpoint(episode_publication(original, 2)), second)


def _load(path: Path, run_id: str) -> dict[str, Any]:
    return checkpoint_utils.load_checkpoint_for_mode(path, source_run_id=run_id, requested_mode="learned_fresh_episode")


def _receiver(runner: DemoRunner) -> dict[str, Any]:
    population, env = runner.population, runner.env
    return {
        "q": {name: value.clone() for name, value in population.q_network.state_dict().items()},
        "target": {name: value.clone() for name, value in population.target_network.state_dict().items()},
        "optimizer": population.optimizer.state_dict()["state"],
        "replay": population.replay_buffer.serialize(),
        "curiosity": runner.exploration.checkpoint_state(),
        "world": {"meters": env.vfs_registry.agent_state().clone(), "positions": env.positions.clone(), "phase": env.world_phase},
        "rng": torch.get_rng_state(),
    }


def _republish(path: Path, checkpoint: dict[str, Any]) -> None:
    torch.save(checkpoint, path)
    checkpoint_utils.persist_checkpoint_digest(path)


def test_malformed_world_state_refuses_without_partial_mutation(
    uninterrupted: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original, pack = uninterrupted["directory"], uninterrupted["pack"]
    receiver = tmp_path / "receiver"
    published = copy_episode_publication(original, receiver, 2)
    valid = checkpoint_utils.load_verified_demo_checkpoint(published)
    identity = run_identity_path(receiver / "run.db").read_bytes()
    private_rig._mixed_survival(monkeypatch)
    load, refusals, installs = DemoRunner.load_checkpoint, [], []

    def observed_load(runner: DemoRunner) -> Any:
        before = _receiver(runner)
        try:
            result = load(runner)
        except BaseException as error:
            refusals.append((error, before, _receiver(runner)))
            raise
        installs.append((before, _receiver(runner)))
        return result

    monkeypatch.setattr(DemoRunner, "load_checkpoint", observed_load)

    def adam(world: dict[str, Any]) -> None:
        next(iter(_rnd(world)["optimizer"]["state"].values()))["exp_avg"].view(-1)[0] = float("nan")

    def rng(world: dict[str, Any]) -> None:
        components = world["backend"]["rng"]["components"]
        components["model_init"]["torch_cpu"] = components["model_init"]["torch_cpu"][:-1]

    for corrupt, reason in ((adam, "nonfinite transported tensor"), (rng, "Malformed private RNG continuation")):
        broken = copy.deepcopy(valid)
        last = broken["population_state"]["exploration_state"]["bank"]["worlds"][-1]
        assert last["world_id"] == SURVIVOR
        corrupt(last)
        _republish(published, broken)
        with pytest.raises(ValueError, match=reason):
            private_rig._run(pack, receiver, 3)
        error, before, after = refusals[-1]
        equal(after, before)
        assert before["curiosity"]["bank"]["worlds"][0]["world_id"] == SHORT
        assert select_latest_checkpoint(receiver / "checkpoints", run_id=valid["run_id"]).path == published
    assert len(refusals) == 2

    # Roster selection: a wrong world identity refuses at the runner and viewer owners before any receiver exists.
    # (PW10's source_snapshot world selector is not on this base; that clause stays with PW10.)
    intruder = WorldRosterDeclaration((SHORT, "intruder-world"))
    rejected = DemoRunner(
        config_dir=pack,
        db_path=receiver / "run.db",
        checkpoint_dir=receiver / "checkpoints",
        level_name="L0_0_minimal",
        max_episodes=3,
    )
    manifest = run_identity_path(receiver / "run.db")
    wrong_run = replace(read_training_run(receiver / "run.db"), world_roster=intruder)
    manifest.write_bytes(wrong_run.encode())
    try:
        with rejected, pytest.raises(ValueError, match="training run world roster differs"):
            rejected.run()
        assert manifest.read_bytes() == wrong_run.encode()
    finally:
        manifest.write_bytes(identity)
    assert rejected.env is None and rejected.population is None
    with pytest.raises(ValueError, match="disagrees with the requested run or roster"):
        LiveInferenceServer(
            checkpoint_dir=receiver / "checkpoints",
            level_name="L0_0_minimal",
            config_dir=pack,
            world_roster=intruder,
            source_run_id=valid["run_id"],
            source_db_path=receiver / "run.db",
        )
    assert (
        run_identity_path(receiver / "run.db").read_bytes() == identity
        and read_training_run(receiver / "run.db").world_roster.world_ids == IDS
    )

    # The corrected same-destination retry, republished through the same mechanics, continues the uninterrupted trace.
    _republish(published, valid)
    private_rig._run(pack, receiver, 3)
    continued, expected = _published(receiver, 3), _published(original, 3)
    for key in (*PUBLISHED, "completed_live_agent_steps"):
        equal(continued[key], expected[key])
    assert len(refusals) == 2
    # Sensitivity control: the same snapshot does see a real install move Q, replay and every private world.
    ((before, after),) = installs
    assert any(not torch.equal(value, after["q"][name]) for name, value in before["q"].items())
    assert before["replay"]["size"] == 0 < after["replay"]["size"]
    for old, new in zip(before["curiosity"]["bank"]["worlds"], after["curiosity"]["bank"]["worlds"], strict=True):
        assert old["cursor"] != new["cursor"]
