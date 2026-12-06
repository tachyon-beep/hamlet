"""WP16 (F13): `persistent` VFS state survives demo checkpoint resume.

The spec says `persistent` retains state across episode resets and promises exact
checkpoint resume. A season, a reputation or a market price driven by a transition rule
must therefore come back from a checkpoint with exactly the value it was saved at, under
the identity gate, and only after that gate has passed.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, copy_authored_config
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.load_modes import select_latest_checkpoint

NUM_AGENTS = 2
LIFESPAN = 4
PERSISTENT = ("season", "standing")
EPISODE = "episode_count"


def _variable(var_id: str, *, scope: str, lifetime: str, initial_value: float) -> dict[str, object]:
    return {
        "id": var_id,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "scope": scope,
        "type": "scalar",
        "lifetime": lifetime,
        "semantic_type": "custom",
        "exposed_to": [],
        "initial_value": initial_value,
    }


def _advance(var_id: str, expression: str) -> dict[str, object]:
    return {
        "variable_id": var_id,
        "effect": "advance",
        "expression": expression,
        "composition": "additive_delta",
        "condition": None,
        "clamp": [0.0, 1000.0],
    }


def _author_pack(destination: Path, *, season_initial: float = 0.0) -> Path:
    """The episode-lanes pack plus a persistent global, a persistent agent variable and an
    episode-lifetime control, all advanced once per tick by one transition rule."""
    pack = copy_authored_config(destination, lifespan=LIFESPAN, num_agents=NUM_AGENTS)
    variables_path = pack / "variables.yaml"
    payload = yaml.safe_load(variables_path.read_text())
    payload["variables"]["declarations"] += [
        _variable("season", scope="global", lifetime="persistent", initial_value=season_initial),
        _variable("standing", scope="agent", lifetime="persistent", initial_value=0.0),
        _variable(EPISODE, scope="global", lifetime="episode", initial_value=0.0),
    ]
    variables_path.write_text(yaml.safe_dump(payload, sort_keys=False))
    rules = {
        "version": "1.0",
        "transition_rules": [
            {
                "id": "advance_world",
                "phase": "apply_transition_rules",
                "condition": None,
                "writes": [
                    _advance("season", "1.0"),
                    _advance(EPISODE, "1.0"),
                    # Agent-shaped, so the per-agent rows genuinely differ from one another.
                    _advance("standing", "0.25 + bar.energy * 0.0"),
                ],
            }
        ],
    }
    (pack / "transition_rules.yaml").write_text(yaml.safe_dump({"transition_rules": rules}, sort_keys=False))
    return pack


def _runner(pack: Path, tmp_path: Path) -> DemoRunner:
    return DemoRunner(
        config_dir=pack,
        db_path=tmp_path / "training.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=4,
        level_name=LEVEL_NAME,
        world_roster=WorldRosterDeclaration(tuple(f"authored-lane-{i}" for i in range(NUM_AGENTS))),
    )


def _values(population: VectorizedPopulation) -> dict[str, torch.Tensor]:
    registry = population.env.vfs_registry
    return {var_id: registry.get(var_id, reader="engine").clone() for var_id in (*PERSISTENT, EPISODE)}


def _trained_checkpoint(tmp_path: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    pack = _author_pack(tmp_path / "pack")
    with _runner(pack, tmp_path) as runner:
        complete = runner._complete_training_episode

        def stop_at_third_boundary():
            complete()
            if runner.population.clock_ledger.completed_batch_episodes == 3:
                runner.should_shutdown = True

        with patch.object(runner, "_complete_training_episode", side_effect=stop_at_third_boundary):
            runner.run()
        assert runner.population.clock_ledger.completed_batch_episodes == 3
        saved = _values(runner.population)
        assert torch.equal(saved["season"], saved["standing"] * 4)
        assert bool((saved["season"] > LIFESPAN).all())
        assert bool((saved[EPISODE] <= LIFESPAN).all())
        publication = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
        assert publication is not None and publication.next_episode == 3
        payload = torch.load(publication.path, weights_only=False)
        assert set(payload["vfs_persistent_state"]) == set(PERSISTENT)
        return pack, saved


def test_persistent_state_survives_resume_exactly_and_episode_state_is_not_restored(tmp_path: Path) -> None:
    pack, saved = _trained_checkpoint(tmp_path)
    with _runner(pack, tmp_path) as runner:
        load = runner.load_checkpoint
        observed = []

        def observe_load():
            registry = runner.env.vfs_registry
            marker = torch.full_like(registry.get(EPISODE, reader="engine"), 42.0)
            registry.set_engine_value(EPISODE, marker)
            episode = load()
            assert episode == 3
            restored = _values(runner.population)
            for name in PERSISTENT:
                assert torch.equal(restored[name], saved[name])
            assert torch.equal(restored[EPISODE], marker)
            return episode

        step = VectorizedPopulation.step_population

        def observe_step(population, env):
            if not observed:
                reset = _values(population)
                for name in PERSISTENT:
                    assert torch.equal(reset[name], saved[name])
                assert (reset[EPISODE] == 0).all()
            state = step(population, env)
            if not observed:
                assert torch.equal(_values(population)["season"], saved["season"] + 1.0)
            observed.append(env.global_tick)
            return state

        with (
            patch.object(runner, "load_checkpoint", side_effect=observe_load),
            patch.object(VectorizedPopulation, "step_population", observe_step),
        ):
            runner.run()
        assert observed and observed[0] == 1
        assert runner.population.clock_ledger.completed_batch_episodes == 4


def test_a_mismatched_pack_is_refused_before_any_state_is_applied(tmp_path: Path) -> None:
    _trained_checkpoint(tmp_path)
    other_pack = _author_pack(tmp_path / "other", season_initial=5.0)
    with _runner(other_pack, tmp_path) as runner:
        load = runner.load_checkpoint

        def observe_load():
            registry = runner.env.vfs_registry
            before = registry.persistent_state()
            with (
                patch.object(registry, "validate_persistent_state", wraps=registry.validate_persistent_state) as validate,
                patch.object(registry, "prepare_native_persistent_state", wraps=registry.prepare_native_persistent_state) as prepare,
            ):
                try:
                    return load()
                finally:
                    validate.assert_not_called()
                    prepare.assert_not_called()
                    after = registry.persistent_state()
                    assert after.keys() == before.keys()
                    assert all(torch.equal(after[name], before[name]) for name in before)
                    assert after["season"].tolist() == [5.0] * NUM_AGENTS

        with patch.object(runner, "load_checkpoint", side_effect=observe_load), pytest.raises(ValueError, match="vfs_hash mismatch"):
            runner.run()


def _server(pack: Path, checkpoint_dir: Path):
    from townlet.demo.live_inference import LiveInferenceServer

    server = LiveInferenceServer(
        source_run_id=read_training_run(checkpoint_dir.parent / "training.db").run_id,
        world_roster=WorldRosterDeclaration(tuple(f"authored-lane-{i}" for i in range(NUM_AGENTS))),
        checkpoint_dir=checkpoint_dir,
        level_name=LEVEL_NAME,
        port=8799,
        step_delay=0.0,
        total_episodes=1,
        config_dir=pack,
    )
    server._initialize_components()
    return server


@pytest.mark.asyncio
async def test_serving_a_checkpoint_restores_its_persistent_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Live inference serves the policy in the persistent world state it was trained into."""
    pack, saved = _trained_checkpoint(tmp_path)
    monkeypatch.chdir(tmp_path)
    checkpoint_dir = tmp_path / "checkpoints"

    server = _server(pack, checkpoint_dir)
    registry = server.env.vfs_registry
    assert bool((registry.get("season", reader="engine") == 0.0).all())
    assert await server._check_and_load_checkpoint() is True
    for var_id in PERSISTENT:
        assert torch.equal(registry.get(var_id, reader="engine"), saved[var_id]), var_id
    server.env.begin_viewer_episode()
    assert torch.equal(registry.get("season", reader="engine"), saved["season"])
    wait = torch.full((NUM_AGENTS,), server.env.action_ids["WAIT"], dtype=torch.long, device=server.env.device)
    server.env.step_viewer_episode(wait)
    assert torch.equal(registry.get("season", reader="engine"), saved["season"] + 1)
    server.env.end_viewer_episode()
