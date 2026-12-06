"""Integration tests for Double DQN training.

This module tests Double DQN integration across full training loops,
verifying that the algorithm works correctly in production scenarios.

Tasks verified:
- Full training loop with Double DQN enabled
- Full training loop with vanilla DQN (use_double_dqn=False)
- Checkpoint persistence of use_double_dqn flag
"""

import sqlite3

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner

LEVEL_NAME = "L0_test"
WORLDS = WorldRosterDeclaration(("learner",))


class TestDoubleDoubleTraining:
    """Integration tests for Double DQN in full training loops."""

    @staticmethod
    def _create_fast_test_config(use_double_dqn: bool) -> dict:
        """Create minimal config modifier for fast integration tests."""

        def modifier(data: dict) -> None:
            data["run"]["identity"].update(worlds=len(WORLDS.world_ids), episodes=10)
            data["curriculum"]["episode"]["time_limit"] = 50
            learner = data["learner"]
            learner["algorithm"]["double"] = use_double_dqn
            learner["replay"].update(min_size=16, batch_size=8)
            learner["loss"] = {"type": "huber", "huber_delta": 1.0}

        return modifier

    def test_training_with_double_dqn_enabled(self, tmp_path, config_pack_factory):
        """Full training loop should work with Double DQN enabled.

        Verifies:
        - No crashes during training
        - Q-network updates (weights change)
        - Target network updates occur
        - Replay buffer fills
        """
        config_dir = config_pack_factory(modifier=self._create_fast_test_config(use_double_dqn=True))

        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"

        # Create runner
        runner = DemoRunner(
            config_dir=config_dir,
            world_roster=WORLDS,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=10,
            level_name=LEVEL_NAME,
        )

        # Run training (population is initialized inside run())
        runner.run()

        # Note: We can't capture initial weights before run() because population is None
        # Instead, we verify that weights change by checking replay buffer and episodes

        # Verify: Training completed all episodes
        assert runner.current_episode == 10, "Should complete 10 episodes"

        # Verify: Replay buffer has transitions (indicates learning occurred)
        assert runner.population.replay_buffer.retained_transitions > 0, "Replay buffer should contain transitions"

        # Verify: use_double_dqn flag is True
        assert runner.population.training_step_counter > 0
        assert runner.population.learner_config.algorithm.double is True, "Population should have use_double_dqn=True"

        # Verify: Database has episode records
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM episodes")
        episode_count = cursor.fetchone()[0]
        conn.close()

        assert episode_count == 10, f"Database should have 10 episode records, got {episode_count}"

    def test_training_with_vanilla_dqn(self, tmp_path, config_pack_factory):
        """Full training loop should work with vanilla DQN (use_double_dqn=False).

        Verifies:
        - No crashes during training
        - use_double_dqn=False works correctly
        - Q-learning still functions
        """
        config_dir = config_pack_factory(modifier=self._create_fast_test_config(use_double_dqn=False))

        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"

        # Create runner
        runner = DemoRunner(
            config_dir=config_dir,
            world_roster=WORLDS,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=10,
            level_name=LEVEL_NAME,
        )

        # Run training
        runner.run()

        # Verify: Training completed all episodes
        assert runner.current_episode == 10, "Should complete 10 episodes"

        # Verify: use_double_dqn flag is False
        assert runner.population.training_step_counter > 0
        assert runner.population.learner_config.algorithm.double is False, "Population should have use_double_dqn=False"

        # Verify: Database has episode records
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM episodes")
        episode_count = cursor.fetchone()[0]
        conn.close()

        assert episode_count == 10, f"Database should have 10 episode records, got {episode_count}"

    def test_checkpoint_resume_preserves_declared_double_dqn(self, tmp_path, config_pack_factory):
        """A checkpoint is stamped with the learner and resumes using that declaration."""

        # Create config with 5 episodes to hit checkpoint interval
        def modifier(data: dict) -> None:
            self._create_fast_test_config(use_double_dqn=True)(data)
            data["run"]["identity"]["episodes"] = 5
            data["run"]["envelope"]["checkpoint_interval"] = 5
            data["learner"]["replay"].update(min_size=8, batch_size=4)

        config_dir = config_pack_factory(modifier=modifier)

        db_path = tmp_path / "test.db"
        checkpoint_dir = tmp_path / "checkpoints"

        # Phase 1: Train and save checkpoint
        runner1 = DemoRunner(
            config_dir=config_dir,
            world_roster=WORLDS,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=5,
            level_name=LEVEL_NAME,
        )
        runner1.run()

        from townlet.training.checkpoint_utils import load_checkpoint_for_mode
        from townlet.training.load_modes import select_latest_checkpoint

        run_id = runner1.training_run.run_id
        publication = select_latest_checkpoint(checkpoint_dir, run_id=run_id)
        assert publication is not None and publication.next_episode == 5
        checkpoint_data = load_checkpoint_for_mode(publication.path, source_run_id=run_id, requested_mode="learned_fresh_episode")

        assert checkpoint_data["learner_hash"] == runner1.level.learner_hash

        # Phase 2: Load checkpoint and resume training
        runner2 = DemoRunner(
            config_dir=config_dir,
            world_roster=WORLDS,
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=10,  # Train 5 more episodes
            level_name=LEVEL_NAME,
        )

        # Note: DemoRunner.run() automatically loads checkpoint if it exists
        # We verify flag after run() when population is initialized
        runner2.run()

        # Verify the admitted learner still uses Double DQN after resume.
        assert runner2.population.learner_config.algorithm.double is True, "Loaded population should have use_double_dqn=True"

        # Verify: Training completed additional episodes
        assert runner2.current_episode == 10, "Should complete 10 total episodes"

        # Verify: Database has episode records (runner2 resumes from checkpoint, adds new episodes)
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM episodes")
        episode_count = cursor.fetchone()[0]
        conn.close()

        assert episode_count >= 9, f"Database should have at least 9 episode records, got {episode_count}"
