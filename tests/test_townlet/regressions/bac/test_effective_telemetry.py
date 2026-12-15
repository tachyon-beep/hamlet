"""Runner telemetry reports effective values."""

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util.tensor_util import make_ndarray

from tests.test_townlet.helpers.config_builder import use_fixed_survival_arena
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.effective_telemetry import EFFECTIVE_TELEMETRY_SCHEMA_VERSION, HPARAMS_SCHEMA_VERSION
from townlet.demo.runner import DemoRunner
from townlet.training.checkpoint_utils import attach_universe_metadata
from townlet.training.load_modes import select_latest_checkpoint
from townlet.universe.families import Role, checkpoint_fields

LEVEL = "L0_0_minimal"


@pytest.mark.parametrize("avoid_affordances", [False, True], ids=["fixed", "random"])
def test_effective_hparams(tmp_path, monkeypatch, avoid_affordances):
    repository = Path(__file__).resolve().parents[4]
    pack = tmp_path / "pack"
    shutil.copytree(repository / "configs/test/bac_remediation/feedforward", pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels" / LEVEL
    level_path = level_dir / "level.yaml"
    level_doc = yaml.safe_load(level_path.read_text())
    level_doc["level"]["episode"]["time_limit"] = 1
    if not avoid_affordances:
        use_fixed_survival_arena(level_dir)
    level_path.write_text(yaml.safe_dump(level_doc, sort_keys=False))
    learner_path = level_dir / "learner.yaml"
    learner = yaml.safe_load(learner_path.read_text())
    learner["learner"]["optimizer"]["learning_rate"] = 0.0007
    learner["learner"]["algorithm"]["gamma"] = 0.87
    learner["learner"]["replay"].update(capacity=32, batch_size=8, min_size=16)
    learner_path.write_text(yaml.safe_dump(learner, sort_keys=False))
    run_path = level_dir / "run.yaml"
    run = yaml.safe_load(run_path.read_text())
    run["run"]["envelope"]["checkpoint_interval"] = 2
    run_path.write_text(yaml.safe_dump(run, sort_keys=False))
    drive_path = level_dir / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"]["initial_weight"] = 0.375
    drive["drive"]["intrinsic"]["rnd_config"]["predictor_batch_size"] = 8
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    roster = WorldRosterDeclaration(tuple(f"world-{lane}" for lane in range(8)))
    db_path = tmp_path / "demo.db"
    with DemoRunner(
        config_dir=pack,
        db_path=db_path,
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=roster,
        max_episodes=2,
        level_name=LEVEL,
    ) as runner:
        saves = []
        selected = []
        open_outputs = runner._open_training_outputs
        save = runner._publish_checkpoint

        def observe_outputs():
            open_outputs()
            logger = runner.tb_logger
            record_hparams = logger.log_in_stream_hparams

            def observe_hparams(*, hparams, metrics, step):
                selected.append((dict(hparams), dict(metrics)))
                record_hparams(hparams=hparams, metrics=metrics, step=step)

            monkeypatch.setattr(logger, "log_in_stream_hparams", observe_hparams)

        def observe_save(*, save_reason):
            save(save_reason=save_reason)
            saves.append((save_reason, runner.population.clock_ledger.completed_batch_episodes, runner._committed_checkpoint_sequence))

        monkeypatch.setattr(runner, "_open_training_outputs", observe_outputs)
        monkeypatch.setattr(runner, "_publish_checkpoint", observe_save)
        runner.run()
        hparams, final = selected[-1]
        level = runner.compiled.get_level(LEVEL)
        resume_hashes = {
            field.key for is_level in (False, True) for field in checkpoint_fields(is_level) if field.role is Role.GATES_RESUME
        }
        stamp = {}
        attach_universe_metadata(stamp, runner.compiled, runner.level_name)
        assert stamp["experiment_hash"] == runner.compiled.experiment_hash
        for hparams_record, _ in selected:
            assert hparams_record["schema_version"] == HPARAMS_SCHEMA_VERSION
            assert hparams_record["level_hash"] == level.level_hash
            assert "curriculum_hash" not in hparams_record
            assert (hparams_record["network_encoder"], hparams_record["network_memory"], hparams_record["network_head"]) == (
                "flat_mlp",
                "none",
                "q",
            )
            assert "network_architecture" not in hparams_record
            assert {key: hparams_record[key] for key in resume_hashes} == {
                key: stamp[key] if stamp[key] is not None else "absent" for key in resume_hashes
            }
            assert {"effective_execution_hash", "authored_identity", "evaluation_hash", "experiment_hash"}.isdisjoint(hparams_record)
        assert hparams["learning_rate"] == level.learner.optimizer.learning_rate == 0.0007
        assert hparams["gamma"] == level.learner.algorithm.gamma == 0.87
        assert hparams["initial_intrinsic_weight"] == pytest.approx(0.375)
        assert hparams["replay_buffer_min_size"] == 16
        assert hparams["spawn_avoid_affordances"] is avoid_affordances
        assert "intervention_batch_episode" not in hparams
        assert "predictor_service_mode" not in hparams
        assert hparams["checkpoint_periodic_interval_completed_batch_episodes"] == 2
        assert final["completed_batch_episodes"] == 2
        assert saves == [("periodic", 2, 1), ("final", 2, 2)]
        latest = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
        assert latest is not None and (latest.sequence, latest.next_episode) == (2, 2)

    with closing(sqlite3.connect(db_path)) as db:
        telemetry = json.loads(db.execute("SELECT value FROM system_state WHERE key='effective_telemetry'").fetchone()[0])
        assert telemetry["schema_version"] == EFFECTIVE_TELEMETRY_SCHEMA_VERSION
        assert telemetry["hparams"]["schema_version"] == HPARAMS_SCHEMA_VERSION
        assert telemetry["hparams"]["level_hash"] == level.level_hash
        assert "curriculum_hash" not in telemetry["hparams"]
        assert telemetry["settings"] == {
            "level_name": LEVEL,
            "brain": level.brain.model_dump(mode="json"),
            "learner": level.learner.model_dump(mode="json"),
            "level": level.settings.model_dump(mode="json"),
            "arena": level.arena.arena.model_dump(mode="json"),
            "run": level.run.model_dump(mode="json"),
            "drive": level.drive.model_dump(mode="json"),
            "exploration": json.loads(json.dumps(runner.compiled.exploration_policy_for_level(LEVEL).to_dict())),
        }
        assert "effective_run" not in telemetry
        assert {key for (key,) in db.execute("SELECT key FROM system_state")}.isdisjoint(
            {"affordance_intervention", "affordance_randomization_episode", "old_affordance_positions", "new_affordance_positions"}
        )
        assert set(telemetry["clock_units"]) == set(final) - {"final_episode", "total_training_steps"}

    events = EventAccumulator(str(runner.tb_logger.log_dir)).Reload()
    (settings,) = events.Tensors("Training/Effective_Settings/text_summary")
    assert not [tag for tag in events.Tags()["tensors"] if tag.startswith("Interventions/")]
    assert settings.step == 0 and json.loads(make_ndarray(settings.tensor_proto).item()) == telemetry

    assert not [path for path in runner.tb_logger.log_dir.iterdir() if path.is_dir()]
    assert events.Scalars("final_episode")[0].value == final["final_episode"]
