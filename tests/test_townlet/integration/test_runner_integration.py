"""Integration tests for DemoRunner orchestration.

This module tests the runner's integration with core components:
- Episode recording (migrated tests)
- Episode loop execution
- Checkpoint saving at intervals
- Database logging after episodes
"""

import sqlite3

import pytest

from tests.test_townlet.helpers.config_builder import mutate_arena_yaml, mutate_curriculum_yaml, mutate_level_documents
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.universe.errors import CompilationError

LEVEL_NAME = "L0_test"
RUNNER_WORLDS = WorldRosterDeclaration(tuple(f"runner-{idx}" for idx in range(8)))


def _force_huber_loss(config_dir) -> None:
    """Run the test learner with explicitly configured Huber loss."""
    mutate_level_documents(
        config_dir / "levels" / LEVEL_NAME,
        lambda declarations: declarations["learner"].update(loss={"type": "huber", "huber_delta": 1.0}),
    )


def _use_two_affordances(pack) -> None:
    # The pack's drive shapes on both, so retain both in the roster and in the arena.
    names = ["EAT", "SLEEP"]
    mutate_curriculum_yaml(pack, lambda doc: doc["curriculum"].update(enabled_affordances=names))
    mutate_arena_yaml(
        pack / "levels" / LEVEL_NAME,
        lambda arena: arena["placement"].update(affordances={name: {"type": "random", "zone": None} for name in names}),
    )


class TestRunnerRecordingIntegration:
    """Test runner integration with recording system (migrated from test_recording)."""

    def test_runner_initializes_recorder_attribute(self, tmp_path, config_pack_factory):
        """Runner should have recorder attribute initialized to None."""

        def modifier(data: dict) -> None:
            data["run"]["identity"]["episodes"] = 2

        config_dir = config_pack_factory(modifier=modifier)
        _force_huber_loss(config_dir)
        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"

        # Initialize runner (use context manager to ensure cleanup)
        with DemoRunner(
            config_dir=config_dir,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=2,
            world_roster=RUNNER_WORLDS,
            level_name=LEVEL_NAME,
        ) as runner:
            # Verify recorder attribute exists and starts as None
            assert hasattr(runner, "recorder")
            assert runner.recorder is None

    def test_runner_config_has_recording_field(self, tmp_path, config_pack_factory):
        """Runner should load recording config when present."""

        def modifier(data: dict) -> None:
            data["run"]["identity"]["episodes"] = 2
            data["run"]["envelope"]["recording"] = {
                "enabled": True,
                "output_dir": "recordings",
                "max_queue_size": 100,
                "lane": 0,
                "compression": "lz4",
                "criteria": {"periodic": {"interval": 1}},
            }

        config_dir = config_pack_factory(modifier=modifier)
        _force_huber_loss(config_dir)
        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"

        # Initialize runner (use context manager to ensure cleanup)
        with DemoRunner(
            config_dir=config_dir,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=2,
            world_roster=RUNNER_WORLDS,
            level_name=LEVEL_NAME,
        ) as runner:
            # Verify recording config is loaded
            assert runner.level.run.envelope.recording is not None
            assert runner.level.run.envelope.recording.enabled is True
            assert runner.level.run.envelope.recording.output_dir == "recordings"


class TestRunnerOrchestration:
    """Test runner orchestration of training loop, checkpointing, and database logging."""

    def test_runner_episode_loop_execution(self, tmp_path, config_pack_factory):
        """Verify runner executes episode loop with env reset, steps, and done handling.

        Critical integration test: Runner orchestrates env reset, population steps,
        and episode completion. Tests the core training loop.
        """
        from townlet.demo.runner import DemoRunner

        def modifier(data: dict) -> None:
            data["run"]["identity"]["episodes"] = 3

        config_dir = config_pack_factory(modifier=modifier)
        _use_two_affordances(config_dir)
        _force_huber_loss(config_dir)
        # Create runner
        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"
        runner = DemoRunner(
            config_dir=config_dir,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=3,
            world_roster=RUNNER_WORLDS,
            level_name=LEVEL_NAME,
        )

        # Run training
        runner.run()

        # Verify: Runner completed all episodes
        assert runner.current_episode == 3, "Runner should complete 3 episodes"

        # Verify: Database has episode records
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM episodes")
        episode_count = cursor.fetchone()[0]
        conn.close()

        assert episode_count == 3, f"Database should have 3 episode records, got {episode_count}"

    def test_runner_checkpoint_save_at_interval(self, tmp_path, config_pack_factory):
        """Verify runner saves checkpoints at the authored interval.

        Critical integration test: Runner should automatically save checkpoints
        at the configured interval without manual intervention.
        """
        from townlet.demo.runner import DemoRunner

        def modifier(data: dict) -> None:
            data["run"]["identity"]["episodes"] = 15
            data["run"]["envelope"]["checkpoint_interval"] = 5

        config_dir = config_pack_factory(modifier=modifier)
        _use_two_affordances(config_dir)
        _force_huber_loss(config_dir)
        # Create runner
        checkpoint_dir = tmp_path / "checkpoints"
        db_path = tmp_path / "test.db"
        runner = DemoRunner(
            config_dir=config_dir,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=15,
            world_roster=RUNNER_WORLDS,
            level_name=LEVEL_NAME,
        )

        # Run training
        runner.run()

        from townlet.training.checkpoint_utils import load_checkpoint_for_mode
        from townlet.training.load_modes import publications, run_directory

        run_id = runner.training_run.run_id
        paths = publications(run_directory(checkpoint_dir, run_id))
        saved = [
            load_checkpoint_for_mode(paths[seq], source_run_id=run_id, requested_mode="learned_fresh_episode")["checkpoint_boundary"]
            for seq in sorted(paths)
        ]
        assert [boundary["next_episode"] for boundary in saved if boundary["save_reason"] == "periodic"] == [5, 10, 15]
        assert saved[-1]["save_reason"] == "final" and saved[-1]["next_episode"] == 15

    def test_runner_database_logging_after_episode(self, tmp_path, config_pack_factory):
        """Verify runner logs episode metrics to database after each episode.

        Critical integration test: After each episode, runner should write
        episode record to database with survival_time, rewards, stage, epsilon.
        """
        from townlet.demo.runner import DemoRunner

        def modifier(data: dict) -> None:
            data["run"]["identity"]["episodes"] = 5

        config_dir = config_pack_factory(modifier=modifier)
        _use_two_affordances(config_dir)
        _force_huber_loss(config_dir)

        # Create runner
        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"
        runner = DemoRunner(
            config_dir=config_dir,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=5,
            world_roster=RUNNER_WORLDS,
            level_name=LEVEL_NAME,
        )

        # Run training
        runner.run()

        # Verify: Database has 5 episode records
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        # Check episode count
        cursor.execute("SELECT COUNT(*) FROM episodes")
        episode_count = cursor.fetchone()[0]
        assert episode_count == 5, f"Should have 5 episode records, got {episode_count}"

        # Check required fields exist (database schema uses survival_time not survival_steps)
        cursor.execute("SELECT survival_time, total_reward, curriculum_stage, epsilon, observation_schema_hash FROM episodes LIMIT 1")
        record = cursor.fetchone()
        assert record is not None, "Episode record should exist"

        survival_time, total_reward, curriculum_stage, epsilon, observation_schema_hash = record

        # Verify all fields are populated (not NULL)
        assert survival_time is not None, "survival_time should be populated"
        assert total_reward is not None, "total_reward should be populated"
        assert curriculum_stage is not None, "curriculum_stage should be populated"
        assert epsilon is not None, "epsilon should be populated"
        level = runner.compiled.get_level(runner.compiled.metadata.primary_level)
        assert observation_schema_hash == level.observation_schema_hash

        # Verify types are reasonable
        assert isinstance(survival_time, int), "survival_time should be integer"
        assert isinstance(total_reward, float) or isinstance(total_reward, int), "total_reward should be numeric"
        assert isinstance(curriculum_stage, int), "curriculum_stage should be integer"
        assert isinstance(epsilon, float) or isinstance(epsilon, int), "epsilon should be numeric"

        conn.close()


class TestRunnerAffordanceTransitions:
    """Test runner tracking of affordance transitions (Phase 2)."""

    def test_runner_persists_transitions_to_database(self, tmp_path, config_pack_factory, monkeypatch):
        """Walk to SLEEP and repeatedly interact, then compare the database with the executed sequence."""
        import torch

        horizon = 20

        def modifier(data):
            data["run"]["identity"]["worlds"] = 1
            data["curriculum"]["episode"]["time_limit"] = horizon

        pack = config_pack_factory(modifier=modifier)
        _use_two_affordances(pack)
        _force_huber_loss(pack)
        with DemoRunner(
            config_dir=pack,
            db_path=tmp_path / "visits.db",
            checkpoint_dir=tmp_path / "checkpoints",
            max_episodes=1,
            world_roster=WorldRosterDeclaration(("visitor",)),
            level_name=LEVEL_NAME,
        ) as runner:
            selected = []
            load = runner.load_checkpoint

            def enter():
                env = runner.env
                moves = {tuple(action.delta): action.id for action in env.action_space.actions if action.type == "movement"}

                def walk_then_interact(q_values, state, action_masks, *, draws):
                    dest = env.affordance_layout["SLEEP"].reshape(-1, 2)[0]
                    dx, dy = (dest - env.positions[0]).sign().tolist()
                    if dx:
                        action = moves[(dx, 0)]
                    elif dy:
                        action = moves[(0, dy)]
                    else:
                        action = env.action_ids["INTERACT"]
                    assert action_masks[0, action]
                    selected.append(action)
                    return torch.tensor([action], device=env.device)

                monkeypatch.setattr(runner.exploration, "select_actions", walk_then_interact)
                return load()

            monkeypatch.setattr(runner, "load_checkpoint", enter)
            runner.run()
            assert len(selected) == horizon
            interactions = selected.count(runner.env.action_ids["INTERACT"])
            assert interactions >= 2
            with sqlite3.connect(runner.db_path) as db:
                rows = db.execute(
                    "SELECT episode_id, from_affordance, to_affordance, visit_count "
                    "FROM affordance_visits JOIN episodes USING (episode_id)"
                ).fetchall()
            assert rows == [(0, "SLEEP", "SLEEP", interactions - 1)]


class TestRunnerConfigValidation:
    """Test runner config validation and error messages."""

    def test_missing_required_environment_params_raises_helpful_error(self, tmp_path, config_pack_factory):
        """Missing required environment params should raise ValueError with helpful message.

        Required behavioral parameters must be explicit.
        Error message should show which params are missing and how to fix.
        """
        from townlet.demo.runner import DemoRunner

        config_dir = config_pack_factory()
        _force_huber_loss(config_dir)

        env_yaml = config_dir / "environment.yaml"
        # Overwrite environment.yaml with an invalid minimal structure to trigger validation failure
        env_yaml.write_text('environment:\n  version: "1.0"\n')
        _force_huber_loss(config_dir)

        with pytest.raises(CompilationError):
            DemoRunner(
                config_dir=config_dir,
                db_path=tmp_path / "test.db",
                checkpoint_dir=tmp_path / "checkpoints",
                max_episodes=1,
                world_roster=RUNNER_WORLDS,
                level_name=LEVEL_NAME,
            )

    def test_missing_required_training_params_raises_helpful_error(self, tmp_path, config_pack_factory):
        """Missing required training params should raise ValueError with helpful message."""
        from townlet.demo.runner import DemoRunner

        def modifier(data: dict) -> None:
            data["learner"]["update"] = {}
            data["learner"]["replay"] = {}
            data["learner"]["behaviour"] = {}

        config_dir = config_pack_factory(modifier=modifier)
        _force_huber_loss(config_dir)

        with pytest.raises(CompilationError):
            DemoRunner(
                config_dir=config_dir,
                db_path=tmp_path / "test.db",
                checkpoint_dir=tmp_path / "checkpoints",
                max_episodes=1,
                world_roster=RUNNER_WORLDS,
                level_name=LEVEL_NAME,
            )


class TestRunnerResourceCleanup:
    """Test runner resource cleanup and context manager protocol (QUICK-002)."""

    def test_context_manager_cleanup_on_normal_exit(self, tmp_path, config_pack_factory, monkeypatch):
        from townlet.demo.runner import DemoRunner

        config_dir = config_pack_factory()
        _use_two_affordances(config_dir)
        _force_huber_loss(config_dir)
        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"

        with DemoRunner(
            config_dir=config_dir,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=1,
            world_roster=RUNNER_WORLDS,
            level_name=LEVEL_NAME,
        ) as runner:
            assert not db_path.exists()
            open_outputs = runner._open_training_outputs

            def observe_open():
                open_outputs()
                assert runner.db.conn.execute("SELECT 1").fetchone()[0] == 1
                assert runner.tb_logger is not None

            monkeypatch.setattr(runner, "_open_training_outputs", observe_open)
            runner.run()

        assert runner.db._closed is True, "Database connection should be closed after context exit"

    def test_idempotent_cleanup_safe_to_call_multiple_times(self, tmp_path, config_pack_factory):
        from townlet.demo.runner import DemoRunner

        config_dir = config_pack_factory()
        _use_two_affordances(config_dir)
        _force_huber_loss(config_dir)
        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"

        with DemoRunner(
            config_dir=config_dir,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=1,
            world_roster=RUNNER_WORLDS,
            level_name=LEVEL_NAME,
        ) as runner:
            assert not db_path.exists()
            runner.run()

        runner._cleanup()
        runner._cleanup()
        runner._cleanup()

        assert runner.db._closed is True

    def test_context_manager_cleanup_on_exception(self, tmp_path, config_pack_factory, monkeypatch):
        from townlet.demo.runner import DemoRunner

        def modifier(data: dict) -> None:
            data["run"]["identity"]["episodes"] = 1

        config_dir = config_pack_factory(modifier=modifier)
        _use_two_affordances(config_dir)
        _force_huber_loss(config_dir)
        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"

        runner_ref = None
        with pytest.raises(RuntimeError, match="Intentional test exception"):
            with DemoRunner(
                config_dir=config_dir,
                db_path=db_path,
                checkpoint_dir=checkpoint_dir,
                max_episodes=1,
                world_roster=RUNNER_WORLDS,
                level_name=LEVEL_NAME,
            ) as runner:
                runner_ref = runner
                open_outputs = runner._open_training_outputs

                def fail_after_open():
                    open_outputs()
                    assert runner.db.conn.execute("SELECT 1").fetchone()[0] == 1
                    raise RuntimeError("Intentional test exception")

                monkeypatch.setattr(runner, "_open_training_outputs", fail_after_open)
                runner.run()

        assert runner_ref is not None
        assert runner_ref.db._closed is True, "Database should be closed even after exception"


class TestDatabaseDefensiveChecks:
    """Test database defensive checks after close() (Issue #5)."""

    def test_database_operations_after_close_raise_runtime_error(self, tmp_path):
        """Database operations after close() should raise RuntimeError with helpful message."""
        import pytest

        from townlet.demo.database import DemoDatabase

        db_path = tmp_path / "test.db"
        db = DemoDatabase(db_path)

        # Close the database
        db.close()

        # Verify all database operations raise RuntimeError after close
        with pytest.raises(RuntimeError, match="Database connection is closed"):
            db.insert_episode(
                episode_id=1,
                timestamp=1234567890.0,
                survival_time=100,
                total_reward=50.0,
                extrinsic_reward=45.0,
                intrinsic_reward=5.0,
                intrinsic_weight=0.5,
                curriculum_stage=1,
                epsilon=0.5,
                observation_schema_hash="abc123",
                batch_episode_steps=100,
                live_agent_transitions=100,
                terminal_id=None,
                terminal_outcome=None,
                completion_reason="cap",
                shaping_reward=0.0,
                composition_reward=0.0,
            )

        with pytest.raises(RuntimeError, match="Database connection is closed"):
            db.get_latest_episodes()

        with pytest.raises(RuntimeError, match="Database connection is closed"):
            db.set_system_state("test_key", "test_value")

        with pytest.raises(RuntimeError, match="Database connection is closed"):
            db.get_system_state("test_key")

        with pytest.raises(RuntimeError, match="Database connection is closed"):
            db.insert_affordance_visits(1, {"Bed": {"Hospital": 3}})

        with pytest.raises(RuntimeError, match="Database connection is closed"):
            db.get_scoped_recording(run_id="closed", episode_id=1, lane=0)

        with pytest.raises(RuntimeError, match="Database connection is closed"):
            db.list_scoped_recordings(run_id="closed", lane=0)

    def test_database_close_is_idempotent(self, tmp_path):
        """Database close() should be idempotent - safe to call multiple times."""
        from townlet.demo.database import DemoDatabase

        db_path = tmp_path / "test.db"
        db = DemoDatabase(db_path)

        # Close multiple times - should not raise exception
        db.close()
        db.close()
        db.close()

        # Verify state is still closed
        assert db._closed is True
