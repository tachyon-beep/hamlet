"""A launch may override the run seed and its episode bound without editing the pack (#89).

The seed override is a launch view of the compiled level: the level's run identity and
``run_hash`` become what a pack declaring that seed compiles to, and nothing else moves. So a
run on ``--run-seed S`` is the run of a pack copy that declares ``S``, a resume has to select the
same seed again, and the pack keeps its ``config_hash``. ``--episodes`` stays a per-launch stop
bound. Every launch records both settings as declared, overridden (or not) and effective.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.integration.test_live_inference_checkpoint_identity import _copy_pack
from tests.test_townlet.regressions.bac.test_pw_local_service import _equal
from townlet.config.resolved_launch import resolve_launch
from townlet.config.run_config import RunIdentityConfig
from townlet.demo import inference_worker, unified_server
from townlet.demo.effective_telemetry import LAUNCH_OVERRIDES_KEY, encode_launch_overrides, recorded_episode_limit
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.demo.unified_server import UnifiedServer
from townlet.training.load_modes import select_latest_checkpoint
from townlet.universe.compiler import UniverseCompiler

LEVEL = "L0_test"
DECLARED_SEED = 42  # configs/test/model_config/levels/L0_test/run.yaml
EVALUATION_SEED = 1042  # configs/test/model_config/levels/L0_test/evaluation.yaml
DECLARED_EPISODES = 10
SEED = 7
SHORT, LONG = 5, 8
# Set by the writer, not by the experiment: the wall clock and the run's random ID.
WRITER_FIELDS = {"timestamp", "run_id"}
LEARNED_FIELDS = ("population_state", "native_boundary", "curriculum_state", "vfs_random_state", "vfs_persistent_state")


def _pack(root: Path, name: str, *, seed: int | None) -> Path:
    """The small test pack with a ten-episode horizon; ``seed`` edits its run.yaml like a pack copy."""
    pack = _copy_pack(root, name)
    level = pack / "levels" / LEVEL
    document = read_level_documents(level)
    document["run"]["identity"]["episodes"] = DECLARED_EPISODES
    if seed is not None:
        document["run"]["identity"]["seed"] = seed
    write_level_documents(level, document)
    return pack


def _runner(pack: Path, out: Path, *, episodes: int | None, seed: int | None) -> DemoRunner:
    runner = DemoRunner(
        config_dir=pack, db_path=out / "run.db", checkpoint_dir=out / "checkpoints", max_episodes=episodes, level_name=LEVEL
    )
    if seed is not None:
        runner.select_run_seed(seed)
    return runner


def _train(pack: Path, out: Path, *, episodes: int | None, seed: int | None) -> dict[str, Any]:
    """Run to the episode bound, or to the declared horizon, and return the final published checkpoint."""
    with _runner(pack, out, episodes=episodes, seed=seed) as runner:
        runner.run()
        published = select_latest_checkpoint(out / "checkpoints", run_id=runner.training_run.run_id)
        assert published is not None and published.next_episode == runner.max_episodes
    return torch.load(published.path, weights_only=False)


def _tree(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _record(out: Path) -> dict[str, Any]:
    return _system_state(out, LAUNCH_OVERRIDES_KEY)


def _system_state(out: Path, key: str) -> Any:
    with closing(sqlite3.connect(out / "run.db")) as connection:
        (value,) = connection.execute("SELECT value FROM system_state WHERE key=?", (key,)).fetchone()
    return json.loads(value)


def _event_texts(out: Path, tag: str) -> list[str]:
    return [
        value.tensor.string_val[0].decode()
        for file in sorted((out / "tensorboard").rglob("events.out.tfevents.*"))
        for event in EventFileLoader(str(file)).Load()
        for value in event.summary.value
        if value.tag == tag
    ]


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> SimpleNamespace:
    """Four short real runs: the override twice, a pack copy declaring the seed, and the declared seed."""
    root = tmp_path_factory.mktemp("launch-overrides")
    pack = _pack(root, "pack", seed=None)
    seeded_pack = _pack(root, "pack-declaring-seed", seed=SEED)
    before = _tree(pack)
    checkpoints = {
        "override": _train(pack, root / "override", episodes=SHORT, seed=SEED),
        "repeat": _train(pack, root / "repeat", episodes=SHORT, seed=SEED),
        "copy": _train(seeded_pack, root / "copy", episodes=SHORT, seed=None),
        "declared": _train(pack, root / "declared", episodes=SHORT, seed=None),
    }
    return SimpleNamespace(root=root, pack=pack, pack_before=before, **checkpoints)


def _resumable(runs: SimpleNamespace, name: str, tmp_path: Path) -> Path:
    """A private copy of one finished run directory, so each resume test starts from the same boundary."""
    return shutil.copytree(runs.root / name, tmp_path / name)


# --- The launch view -------------------------------------------------------------------------


def test_launch_view_equals_a_pack_that_declares_the_seed_and_leaves_the_pack_alone(tmp_path):
    pack, copy = _pack(tmp_path, "pack", seed=None), _pack(tmp_path, "copy", seed=SEED)
    declared = resolve_launch(pack, level_name=LEVEL).compiled
    recompiled = resolve_launch(copy, level_name=LEVEL).compiled
    before = declared.to_dict()

    view = declared.with_run_seed(LEVEL, SEED)

    selected, expected, original = view.get_level(LEVEL), recompiled.get_level(LEVEL), declared.get_level(LEVEL)
    assert selected.run == expected.run and selected.run.identity.seed == SEED
    assert selected.family_hashes == expected.family_hashes and view.family_hashes == recompiled.family_hashes
    assert view.resume_hash_for_level(LEVEL) == recompiled.resume_hash_for_level(LEVEL) != declared.resume_hash_for_level(LEVEL)
    # Only the run identity moved: every other level hash, and the pack fingerprint, is the declared one.
    assert {key for key, digest in selected.family_hashes.items() if digest != original.family_hashes[key]} == {"run_hash"}
    assert view.metadata.config_hash == declared.metadata.config_hash != recompiled.metadata.config_hash
    assert original.run.identity.seed == DECLARED_SEED and declared.to_dict() == before
    # Selecting the declared seed is the declared level.
    assert declared.with_run_seed(LEVEL, DECLARED_SEED).get_level(LEVEL).family_hashes == original.family_hashes


@pytest.mark.parametrize(
    ("seed", "message"),
    (
        (-1, "non-negative integer"),
        (True, "non-negative integer"),
        ("7", "non-negative integer"),
        (EVALUATION_SEED, "must differ from evaluation.seed"),
    ),
)
def test_launch_view_refuses_an_invalid_seed(tmp_path, seed, message):
    compiled = resolve_launch(_pack(tmp_path, "pack", seed=None), level_name=LEVEL).compiled
    with pytest.raises(ValueError, match=message):
        compiled.with_run_seed(LEVEL, seed)


# --- The launch record -----------------------------------------------------------------------


def test_launch_record_states_declared_override_and_effective_values():
    declared = RunIdentityConfig(seed=42, worlds=8, episodes=100)
    plain = json.loads(encode_launch_overrides(declared=declared, seed_override=None, episodes_override=None, seed=42, episodes=100))
    assert plain == {
        "schema_version": 1,
        "seed": {"declared": 42, "override": None, "effective": 42},
        "episodes": {"declared": 100, "override": None, "effective": 100},
    }
    both = json.loads(encode_launch_overrides(declared=declared, seed_override=7, episodes_override=20, seed=7, episodes=20))
    assert both["seed"] == {"declared": 42, "override": 7, "effective": 7}
    assert both["episodes"] == {"declared": 100, "override": 20, "effective": 20}
    # An override that restates the declared value is still recorded as an override.
    same = json.loads(encode_launch_overrides(declared=declared, seed_override=42, episodes_override=None, seed=42, episodes=100))
    assert same["seed"] == {"declared": 42, "override": 42, "effective": 42}


@pytest.mark.parametrize(
    "values",
    (
        {"seed_override": None, "episodes_override": None, "seed": 7, "episodes": 100},
        {"seed_override": 7, "episodes_override": None, "seed": 42, "episodes": 100},
        {"seed_override": None, "episodes_override": 20, "seed": 42, "episodes": 100},
    ),
)
def test_launch_record_refuses_an_effective_value_nothing_accounts_for(values):
    with pytest.raises(ValueError, match="disagrees with its declaration and override"):
        encode_launch_overrides(declared=RunIdentityConfig(seed=42, worlds=8, episodes=100), **values)


@pytest.mark.parametrize("override", [True, 1.0, -1, 2**63])
def test_launch_record_refuses_an_unrepresentable_stop(override):
    with pytest.raises(ValueError, match="episodes"):
        encode_launch_overrides(
            declared=RunIdentityConfig(seed=42, worlds=8, episodes=100),
            seed_override=None,
            episodes_override=override,
            seed=42,
            episodes=int(override),
        )


# --- Selecting a seed on the runner ----------------------------------------------------------


def test_runner_selects_a_seed_once_and_keeps_the_declared_launch(tmp_path):
    pack = _pack(tmp_path, "pack", seed=None)
    with _runner(pack, tmp_path / "out", episodes=3, seed=None) as runner:
        assert dict(runner.launch_overrides) == {"max_episodes": 3}
        assert json.loads(runner._launch_overrides_record())["seed"] == {
            "declared": DECLARED_SEED,
            "override": None,
            "effective": DECLARED_SEED,
        }
        declared_hash = runner.level.run_hash
        for invalid in (-1, EVALUATION_SEED):
            with pytest.raises(ValueError):
                runner.select_run_seed(invalid)
        assert dict(runner.launch_overrides) == {"max_episodes": 3} and runner.level.run.identity.seed == DECLARED_SEED

        runner.select_run_seed(SEED)

        assert dict(runner.launch_overrides) == {"max_episodes": 3, "seed": SEED}
        with pytest.raises(TypeError):
            runner.launch_overrides["seed"] = 9  # type: ignore[index]
        assert runner.level.run.identity.seed == SEED and runner.level.run_hash != declared_hash
        selected = runner.compiled.get_level(LEVEL)
        assert runner.level is not selected
        assert runner.level.run == selected.run and runner.level.family_hashes == selected.family_hashes
        # The declared launch is still what the pack says.
        assert runner.declared_run.seed == DECLARED_SEED
        assert runner.resolved_launch.compiled.get_level(LEVEL).run_hash == declared_hash
        assert json.loads(runner._launch_overrides_record()) == {
            "schema_version": 1,
            "seed": {"declared": DECLARED_SEED, "override": SEED, "effective": SEED},
            "episodes": {"declared": DECLARED_EPISODES, "override": 3, "effective": 3},
        }
        with pytest.raises(RuntimeError, match="selected once"):
            runner.select_run_seed(SEED)
    assert not (tmp_path / "out").exists()


def test_runner_without_overrides_records_that_nothing_was_overridden(tmp_path):
    with _runner(_pack(tmp_path, "pack", seed=None), tmp_path / "out", episodes=None, seed=None) as runner:
        assert dict(runner.launch_overrides) == {}
        assert json.loads(runner._launch_overrides_record()) == {
            "schema_version": 1,
            "seed": {"declared": DECLARED_SEED, "override": None, "effective": DECLARED_SEED},
            "episodes": {"declared": DECLARED_EPISODES, "override": None, "effective": DECLARED_EPISODES},
        }


def test_selected_preflight_uses_effective_limits_and_recorded_sources_before_any_run_output(tmp_path, caplog):
    pack = _pack(tmp_path, "pack", seed=None)
    root = pack / "levels" / LEVEL
    shutil.copytree(root, root.with_name("L1_other"))
    config = yaml.safe_load((pack / "brain.yaml").read_text())
    config["brain"]["encoder"]["hidden"] = [64, 64]
    (root / "choice.yml").write_text(yaml.safe_dump(config))
    groups = (pack / "groups.yaml").rename(pack / "readings.yml")
    groups.write_text(groups.read_text().replace("clip: true, min: 0.0, max: 1.0", "clip: true, min: 0.0, max: 0.5", 1))
    compiled = UniverseCompiler().compile(pack)
    out = tmp_path / "out"
    caplog.set_level(logging.INFO, logger="townlet.demo.runner")
    with _runner(pack, out, episodes=1, seed=SEED) as runner:
        caplog.clear()
        # Stop collecting once the trainer admits any run outputs.
        before = []
        runner.on_outputs_preflight = lambda: before.extend(caplog.messages)
        runner.run()
        assert runner.current_episode == 1
        text = "\n".join(before)
        assert "L1_other" not in text and text.count("OBSERVATION_CLIPPED") == 1
        for fact in (
            LEVEL,
            "energy",
            str(groups),
            "RESOURCE_ESTIMATE",
            "256 transitions",
            "seed 7",
            "declared 42",
            "seed override",
            "stop after 1",
            "declared 10",
            "16 live transitions",
            "replacement",
            "choice.yml",
            "[64, 64]",
            compiled.pack_brain_hash[:16],
            runner.level.brain_hash[:16],
            runner.level.run_hash[:16],
            "priority 1",
            "move_cost",
            "WAIT",
        ):
            assert fact in text
    original = _tree(out)
    with _runner(pack, out, episodes=2, seed=SEED + 1) as refused:
        caplog.clear()
        with pytest.raises(ValueError, match="seed"):
            refused.run()
        assert "OBSERVATION_CLIPPED" in caplog.text
    assert _tree(out) == original


def test_launch_record_reaches_the_run_log_and_database_before_any_episode(tmp_path, caplog):
    """A launch that trains nothing still says what it ran on, and says it once the run's log is open."""
    out = tmp_path / "out"
    admitted: list[int] = []
    caplog.set_level(logging.INFO, logger="townlet.demo.runner")
    with _runner(_pack(tmp_path, "pack", seed=None), out, episodes=0, seed=SEED) as runner:
        # The unified server attaches training.log at this point of admission.
        runner.on_outputs_admitted = lambda: admitted.append(len(caplog.records))
        runner.run()
    expected = {
        "schema_version": 1,
        "seed": {"declared": DECLARED_SEED, "override": SEED, "effective": SEED},
        "episodes": {"declared": DECLARED_EPISODES, "override": 0, "effective": 0},
    }
    assert _record(out) == expected
    ((position, logged),) = [
        (index, record.getMessage().removeprefix("Launch overrides: "))
        for index, record in enumerate(caplog.records)
        if record.getMessage().startswith("Launch overrides: ")
    ]
    assert json.loads(logged) == expected and admitted and position >= admitted[0]


# --- Real runs: determinism, equivalence and what a run records ----------------------------------


def test_two_runs_on_the_same_override_are_bit_identical(runs):
    assert runs.override["population_state"]["clock_ledger"]["optimizer_updates"] > 0
    assert runs.override.keys() == runs.repeat.keys()
    for field in runs.override.keys() - WRITER_FIELDS:
        _equal(runs.override[field], runs.repeat[field])


def test_override_run_equals_the_run_of_a_pack_copy_that_declares_the_seed(runs):
    """Every checkpoint field, identity stamps and RNG state included, except the writer's own two."""
    assert runs.override.keys() == runs.copy.keys()
    for field in runs.override.keys() - WRITER_FIELDS:
        _equal(runs.override[field], runs.copy[field])
    assert runs.override["run_identity"] == {"seed": SEED, "worlds": 8, "episodes": DECLARED_EPISODES}
    assert runs.override["native_boundary"]["world_state"]["training_seed"] == SEED


def test_override_moves_only_the_run_identity_stamps_and_the_learned_state(runs):
    changed = {field for field in runs.override.keys() - WRITER_FIELDS if not _same(runs.override[field], runs.declared[field])}
    # The seed reaches training, and no stamp but the run's own moves: every other family hash is the pack's.
    assert {"run_hash", "run_identity", "population_state", "native_boundary", "vfs_random_state"} <= changed
    assert changed <= {"run_hash", "run_identity", "training_evidence", *LEARNED_FIELDS}
    for checkpoint, seed in ((runs.override, SEED), (runs.declared, DECLARED_SEED)):
        evidence = checkpoint["training_evidence"]
        assert evidence["seed"] == seed
        assert evidence["declared_episodes"] == DECLARED_EPISODES
        assert evidence["requested_episodes"] == SHORT
        assert evidence["lifetime"] == checkpoint["population_state"]["clock_ledger"]
    assert runs.declared["run_identity"] == {"seed": DECLARED_SEED, "worlds": 8, "episodes": DECLARED_EPISODES}
    # The episode bound is not identity: a five-episode launch keeps the declared horizon and its run_hash.
    declared = resolve_launch(runs.pack, level_name=LEVEL).compiled.get_level(LEVEL)
    assert runs.declared["run_hash"] == declared.run_hash and runs.declared["declared_horizon_verdict"] == {"status": "pending"}


def _same(left: Any, right: Any) -> bool:
    try:
        _equal(left, right)
    except AssertionError:
        return False
    return True


def test_override_leaves_the_pack_and_its_artifact_untouched(runs):
    assert _tree(runs.pack) == runs.pack_before
    assert not list(runs.pack.rglob(".compiled")) and not list(runs.pack.rglob("*.msgpack"))
    assert resolve_launch(runs.pack, level_name=LEVEL).compiled.get_level(LEVEL).run.identity.seed == DECLARED_SEED


def test_run_records_the_effective_seed_and_bound_and_whether_each_was_overridden(runs):
    overridden = {
        "schema_version": 1,
        "seed": {"declared": DECLARED_SEED, "override": SEED, "effective": SEED},
        "episodes": {"declared": DECLARED_EPISODES, "override": SHORT, "effective": SHORT},
    }
    assert _record(runs.root / "override") == overridden
    assert [json.loads(text) for text in _event_texts(runs.root / "override", "Training/Launch_Overrides/text_summary")] == [overridden]
    # The seed was not overridden here, and the record says so; it is not left out.
    assert _record(runs.root / "declared")["seed"] == {"declared": DECLARED_SEED, "override": None, "effective": DECLARED_SEED}
    assert _record(runs.root / "copy")["seed"] == {"declared": SEED, "override": None, "effective": SEED}
    # The existing effective-settings record and its hparams read the launch view.
    telemetry = _system_state(runs.root / "override", "effective_telemetry")
    assert telemetry["settings"]["run"]["identity"] == {"seed": SEED, "worlds": 8, "episodes": DECLARED_EPISODES}
    assert telemetry["hparams"]["run_hash"] == runs.override["run_hash"] == runs.copy["run_hash"] != runs.declared["run_hash"]
    # The run declaration beside the database keeps its format.
    assert read_training_run(runs.root / "override" / "run.db").world_roster.world_ids == tuple(f"w{lane}" for lane in range(8))


# --- Resume ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seed", "message"),
    (
        (None, rf"trained on seed {SEED}, but this launch selects seed {DECLARED_SEED} \(declared, with no override.*--run-seed {SEED}\)"),
        (9, rf"trained on seed {SEED}, but this launch selects seed 9 \(an explicit override of the declared seed.*--run-seed {SEED}\)"),
    ),
)
def test_resume_refuses_another_seed_before_changing_the_run(runs, tmp_path, seed, message):
    out = _resumable(runs, "override", tmp_path)

    def state() -> tuple[Any, ...]:
        # A refused resume may rewrite only the writer locks, which hold the owner's PID.
        publications = {name: digest for name, digest in _tree(out / "checkpoints").items() if not name.endswith(".lock")}
        events = _tree(out / "tensorboard")
        return publications, events, _record(out), (out / "run.db.run.json").read_bytes()

    before = state()
    with _runner(runs.pack, out, episodes=LONG, seed=seed) as runner:
        with pytest.raises(ValueError, match=message):
            runner.run()
    assert state() == before


def test_resume_of_a_declared_seed_run_refuses_a_seed_override(runs, tmp_path):
    out = _resumable(runs, "declared", tmp_path)
    with _runner(runs.pack, out, episodes=LONG, seed=SEED) as runner:
        with pytest.raises(
            ValueError, match=rf"trained on seed {DECLARED_SEED}, but this launch selects seed {SEED} .*Omit the seed override"
        ):
            runner.run()


def test_resume_on_the_same_seed_extends_the_bound_and_matches_an_uninterrupted_run(runs, tmp_path):
    """A short launch is the start of the declared run: extend it by flag, then let it reach the horizon."""
    out = _resumable(runs, "override", tmp_path)
    seed = {"declared": DECLARED_SEED, "override": SEED, "effective": SEED}

    extended = _train(runs.pack, out, episodes=LONG, seed=SEED)
    assert extended["episode"] == LONG and extended["declared_horizon_verdict"] == {"status": "pending"}
    # Each launch records its own bound; the seed stays the run's.
    assert _record(out) == {
        "schema_version": 1,
        "seed": seed,
        "episodes": {"declared": DECLARED_EPISODES, "override": LONG, "effective": LONG},
    }

    finished = _train(runs.pack, out, episodes=None, seed=SEED)
    assert _record(out)["episodes"] == {"declared": DECLARED_EPISODES, "override": None, "effective": DECLARED_EPISODES}
    assert _record(out)["seed"] == seed

    whole = _train(runs.pack, tmp_path / "whole", episodes=None, seed=SEED)
    for field in (*LEARNED_FIELDS, "run_identity", "run_hash", "episode", "declared_horizon_verdict"):
        _equal(finished[field], whole[field])
    assert finished["episode"] == DECLARED_EPISODES and finished["declared_horizon_verdict"] == {"status": "passed"}
    assert finished["run_identity"] == {"seed": SEED, "worlds": 8, "episodes": DECLARED_EPISODES}


# --- The viewer of an override run ---------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "selected", "refusal"),
    (
        ("override", SEED, None),
        (
            "override",
            None,
            rf"on seed {SEED}, but this launch selects seed {DECLARED_SEED} \(declared, with no override\).*--run-seed {SEED}",
        ),
        ("override", 9, rf"on seed {SEED}, but this launch selects seed 9 \(an explicit override of the declared seed {DECLARED_SEED}\)"),
        ("declared", SEED, rf"on seed {DECLARED_SEED}, but this launch selects seed {SEED} .*Omit the seed override"),
    ),
)
async def test_viewer_is_told_the_seed_and_each_checkpoint_verifies_it(runs, tmp_path, monkeypatch, name, selected, refusal):
    """The viewer builds its world before a checkpoint exists, so it cannot follow one: it is told.

    Mutant: a viewer that skips the seed comparison still refuses, but with the generic
    ``run_hash mismatch`` that names no seed; one that adopts the checkpoint's seed serves the run.
    """
    monkeypatch.chdir(tmp_path)  # the viewer opens its q-value log in the working directory
    out = runs.root / name
    run = read_training_run(out / "run.db")
    server = LiveInferenceServer(
        out / "checkpoints",
        level_name=LEVEL,
        port=8799,
        step_delay=0.0,
        total_episodes=SHORT,
        config_dir=runs.pack,
        world_roster=run.world_roster,
        source_run_id=run.run_id,
        source_db_path=out / "run.db",
    )
    if selected is not None:
        server.select_run_seed(selected)
        with pytest.raises(RuntimeError, match="selected once"):
            server.select_run_seed(selected)
    server._initialize_components()
    assert server.declared_run_seed == DECLARED_SEED
    assert server.compiled_universe.get_level(LEVEL).run.identity.seed == (DECLARED_SEED if selected is None else selected)
    if refusal is None:
        assert await server._check_and_load_checkpoint() is True
        assert server.current_checkpoint_episode == SHORT
    else:
        with pytest.raises(ValueError, match=f"Cannot serve checkpoint_.*{refusal}"):
            await server._check_and_load_checkpoint()
        assert server.current_checkpoint_path is None


@pytest.mark.parametrize("explicit", [None, 0, 3])
def test_viewer_uses_recorded_launch_limit_unless_explicit(runs, tmp_path, monkeypatch, explicit):
    monkeypatch.chdir(tmp_path)
    out = runs.root / "declared"
    run = read_training_run(out / "run.db")
    pack = _pack(tmp_path, "pack", seed=None)
    before = _tree(pack)
    server = LiveInferenceServer(
        out / "checkpoints",
        level_name=LEVEL,
        config_dir=pack,
        total_episodes=explicit,
        world_roster=run.world_roster,
        source_run_id=run.run_id,
        source_db_path=out / "run.db",
    )
    server._initialize_components()
    assert server.total_episodes == (SHORT if explicit is None else explicit)
    assert _tree(pack) == before


def test_viewer_refuses_a_damaged_launch_record():
    declared = RunIdentityConfig(seed=42, worlds=8, episodes=100)
    record = encode_launch_overrides(declared=declared, seed_override=None, episodes_override=0, seed=42, episodes=0)
    assert recorded_episode_limit(record, declared=declared) == 0
    for key, value in (("declared", 50), ("effective", False), ("override", 100)):
        data = json.loads(record)
        data["episodes"][key] = value
        with pytest.raises(ValueError, match="Invalid recorded"):
            recorded_episode_limit(json.dumps(data), declared=declared)
    with pytest.raises(ValueError, match="Invalid recorded"):
        recorded_episode_limit("{}", declared=declared)


def test_viewer_child_selects_the_launch_seed(tmp_path, monkeypatch):
    import uvicorn

    from townlet.demo import live_inference, run_identity

    selected: list[int] = []

    class _Server:
        def __init__(self, config: uvicorn.Config) -> None:
            self.started = False

        async def serve(self) -> None:
            return None

    monkeypatch.setattr(uvicorn, "Server", _Server)
    monkeypatch.setattr(run_identity, "read_training_run", lambda path: SimpleNamespace(world_roster=None, run_id="run"))
    monkeypatch.setattr(
        live_inference, "LiveInferenceServer", lambda **kwargs: SimpleNamespace(app=object(), select_run_seed=selected.append)
    )
    for seed in (None, SEED):
        with pytest.raises(RuntimeError, match="failed to start"):
            inference_worker.serve_live_viewer(
                tmp_path, tmp_path, LEVEL, 1, 0, tmp_path / "run.db", "127.0.0.1", (), seed, "operator", None, on_ready=print
            )
    assert selected == [SEED]


# --- The server and the command line ---------------------------------------------------------


def _server(pack: Path, tmp_path: Path, episodes: int | None) -> UnifiedServer:
    return UnifiedServer(str(pack), episodes, str(tmp_path / "run" / "checkpoints"), 8897, LEVEL, metrics_db=tmp_path / "run" / "run.db")


def test_training_cannot_be_edited_through_a_level_view(tmp_path):
    pack = _pack(tmp_path, "pack", seed=None)
    with _runner(pack, tmp_path / "run", episodes=1, seed=SEED) as runner:
        declared = runner.compiled.get_level(LEVEL).settings.episode.time_limit
        runner.level.settings.episode.time_limit = declared + 1
        assert runner.level.settings.episode.time_limit == declared
        assert runner.level.run.identity.seed == SEED


@pytest.mark.parametrize("requested", [None, 0, 3])
def test_server_readmits_the_same_episode_limit_for_trainer_and_viewer(tmp_path, requested):
    pack = _pack(tmp_path, "pack", seed=None)
    server = _server(pack, tmp_path, requested)
    level = pack / "levels" / LEVEL
    document = read_level_documents(level)
    document["run"]["identity"]["episodes"] = 17
    write_level_documents(level, document)
    server.shutdown_requested = True  # finish admission, without starting any threads
    server.start()
    assert server._load_run_config().identity.episodes == 17
    assert server.total_episodes == (17 if requested is None else requested)


def test_server_keeps_an_absent_episode_bound_absent(tmp_path):
    pack = _pack(tmp_path, "pack", seed=None)
    server = _server(pack, tmp_path, None)
    try:
        assert dict(server.launch_request) == {"total_episodes": None} and server.total_episodes == DECLARED_EPISODES
        assert server.run_seed is None
    finally:
        server.stop()
    with pytest.raises(ValueError, match="non-negative integer or None"):
        _server(pack, tmp_path, -1)


def test_server_hands_the_seed_and_bound_to_the_trainer_and_the_viewer(tmp_path, monkeypatch):
    pack = _pack(tmp_path, "pack", seed=None)
    received: dict[str, Any] = {}

    class _Runner:
        def __init__(self, **kwargs: Any) -> None:
            received["runner"] = kwargs
            self.compiled = resolve_launch(pack, level_name=LEVEL).compiled

        def __enter__(self) -> _Runner:
            return self

        def __exit__(self, *error: object) -> None:
            return None

        def select_run_seed(self, seed: int) -> None:
            received["selected"] = seed

        def run(self) -> None:
            received["ran"] = True

    class _Session:
        process = None

        def __init__(self, *args: object, **kwargs: object) -> None:
            received["session"] = kwargs
            received["viewer_pack"] = args[1]

        def start(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(unified_server, "DemoRunner", _Runner)
    monkeypatch.setattr(unified_server, "InferenceSession", _Session)
    server = _server(pack, tmp_path, None)
    try:
        for invalid in (-1, EVALUATION_SEED):
            with pytest.raises(ValueError):
                server.select_run_seed(invalid)
        assert server.run_seed is None
        server.select_run_seed(SEED)
        with pytest.raises(RuntimeError, match="selected once"):
            server.select_run_seed(SEED)
        server._run_training()
        snapshot = server._persist_config_snapshot(tmp_path / "run")
        server._snapshot_dir = snapshot
        # A pack edit after admission belongs to a future launch.
        level = pack / "levels" / LEVEL
        document = read_level_documents(level)
        document["run"]["identity"]["episodes"] = 17
        write_level_documents(level, document)
        server._start_inference()
    finally:
        server.stop()
    assert received["runner"]["max_episodes"] is None and received["selected"] == SEED and received["ran"]
    assert received["session"]["run_seed"] == SEED
    assert received["viewer_pack"] == snapshot
    assert resolve_launch(snapshot, level_name=LEVEL).compiled.get_level(LEVEL).run.identity.episodes == DECLARED_EPISODES
    # The server's own launch stays the declared pack: the snapshot it takes is the pack as written.
    assert server.resolved_launch.compiled.get_level(LEVEL).run.identity.seed == DECLARED_SEED


def _cli(monkeypatch, tmp_path: Path, *extra: str) -> tuple[dict[str, Any], list[int]]:
    from scripts import run_demo

    pack = _pack(tmp_path, "pack", seed=None)
    arguments = ["run_demo.py", "--config", str(pack), "--level", LEVEL, "--inference-port", "8766", *extra]
    monkeypatch.setattr(sys, "argv", [*arguments, "--checkpoint-dir", str(tmp_path / "checkpoints")])
    received: dict[str, Any] = {}
    selected: list[int] = []

    def server(**kwargs: Any) -> SimpleNamespace:
        received.update(kwargs)
        return SimpleNamespace(start=lambda: None, select_run_seed=selected.append)

    monkeypatch.setattr(run_demo, "UnifiedServer", server)
    monkeypatch.setattr(run_demo.signal, "signal", lambda *_: None)
    with pytest.raises(SystemExit) as stopped:
        run_demo.main()
    assert stopped.value.code == 0
    return received, selected


def test_cli_without_overrides_states_none(tmp_path, monkeypatch):
    received, selected = _cli(monkeypatch, tmp_path)
    assert received["total_episodes"] is None and selected == []


def test_cli_forwards_the_seed_and_the_episode_bound(tmp_path, monkeypatch):
    received, selected = _cli(monkeypatch, tmp_path, "--run-seed", str(SEED), "--episodes", "200")
    assert received["total_episodes"] == 200 and selected == [SEED]


@pytest.mark.parametrize(
    ("flag", "value"), [("--run-seed", "-1"), ("--episodes", "-1"), ("--run-seed", str(2**64)), ("--episodes", str(2**63))]
)
def test_cli_refuses_an_out_of_range_override(tmp_path, monkeypatch, capsys, flag, value):
    from scripts import run_demo

    monkeypatch.setattr(sys, "argv", ["run_demo.py", "--config", "pack", "--level", LEVEL, "--inference-port", "8766", flag, value])
    with pytest.raises(SystemExit) as stopped:
        run_demo.parse_args()
    assert stopped.value.code == 2 and f"{flag} must be non-negative" in capsys.readouterr().err


def test_cli_spells_the_run_seed_one_way(monkeypatch, capsys):
    """``--seed`` means the evaluation seed in ``evaluate_policy.py``; the run seed is ``--run-seed`` everywhere."""
    from scripts import run_demo

    monkeypatch.setattr(sys, "argv", ["run_demo.py", "--config", "pack", "--level", LEVEL, "--inference-port", "8766", "--seed", "7"])
    with pytest.raises(SystemExit) as stopped:
        run_demo.parse_args()
    assert stopped.value.code == 2 and "unrecognized arguments: --seed 7" in capsys.readouterr().err


def test_standalone_viewer_takes_the_run_seed_by_the_same_flag(monkeypatch, tmp_path, capsys):
    """``python -m townlet.demo.live_inference --run-seed S`` reaches the viewer's ``select_run_seed``.

    Mutant: a flag that is parsed but not forwarded leaves the viewer on the declared seed.
    """
    import uvicorn

    from townlet.demo import live_inference

    launches: list[int | None] = []
    selected: list[int] = []
    required = ["--checkpoint-dir", "c", "--source-db", "d", "--config", "p", "--level", LEVEL]
    with monkeypatch.context() as patched:
        patched.setattr(live_inference, "run_server", lambda *args, **kwargs: launches.append(kwargs["run_seed"]))
        live_inference.main(required)
        live_inference.main([*required, "--run-seed", str(SEED)])
        for value in ("-1", str(2**63)):
            with pytest.raises(SystemExit) as stopped:
                live_inference.main([*required, "--episodes", value])
            assert stopped.value.code == 2 and "--episodes" in capsys.readouterr().err
        for value in ("-1", str(2**64)):
            with pytest.raises(SystemExit) as stopped:
                live_inference.main([*required, "--run-seed", value])
            assert stopped.value.code == 2 and "--run-seed must be non-negative" in capsys.readouterr().err
    assert launches == [None, SEED]

    viewer = SimpleNamespace(app=object(), allowed_origins=(), select_run_seed=selected.append)
    monkeypatch.setattr(uvicorn, "run", lambda app, *, host, port: None)
    monkeypatch.setattr(live_inference, "read_training_run", lambda path: SimpleNamespace(world_roster=None, run_id="run"))
    monkeypatch.setattr(live_inference, "LiveInferenceServer", lambda *args, **kwargs: viewer)
    for seed in (None, SEED):
        live_inference.run_server("c", config_dir="p", level_name=LEVEL, source_db_path=tmp_path / "run.db", run_seed=seed)
    assert selected == [SEED]
