"""Reporting fixtures publish real two-world native boundaries with known lane lifetimes."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.test_townlet.helpers.run_declaration import declare_training_run
from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, controlled_action_schedule, copy_authored_config
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.run_identity import run_identity_path
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.checkpoint_utils import publish_next_checkpoint

REPORTING_ROSTER = WorldRosterDeclaration(("short-world", "continuing-world"))


def publish_reporting_boundary(run_dir: Path, lifetimes: tuple[tuple[int, int], ...]) -> Path:
    """Drive real completions off-side, keeping the reporting database under the test's sole custody."""
    db_path = run_dir / "demo.db"
    selected = declare_training_run(db_path, world_roster=REPORTING_ROSTER)
    actions = iter(
        tuple("END_LANE" if tick == end else "WAIT" for end in lengths) for lengths in lifetimes for tick in range(1, max(lengths) + 1)
    )
    step = VectorizedPopulation.step_population

    def selected_step(population, env):
        with controlled_action_schedule(population.exploration, env, [next(actions)]):
            return step(population, env)

    with TemporaryDirectory(dir=run_dir.parent) as private:
        work = Path(private)
        pack = copy_authored_config(work / "pack", lifespan=6, num_agents=2)
        copyfile(run_identity_path(db_path), run_identity_path(work / "demo.db"))
        with (
            patch.object(VectorizedPopulation, "step_population", selected_step),
            DemoRunner(
                config_dir=pack,
                level_name=LEVEL_NAME,
                world_roster=REPORTING_ROSTER,
                db_path=work / "demo.db",
                checkpoint_dir=work / "checkpoints",
                max_episodes=len(lifetimes),
            ) as runner,
        ):
            runner.run()
            capture = runner._last_native_checkpoint
            assert capture is not None and capture["episode"] == len(lifetimes)
            assert capture["completed_live_agent_steps"] == sum(sum(pair) for pair in lifetimes)
            return publish_next_checkpoint(run_dir / "checkpoints", capture, run_id=selected.run_id, save_reason="final").path
