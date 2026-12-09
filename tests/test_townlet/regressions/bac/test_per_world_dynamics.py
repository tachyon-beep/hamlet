"""Per-world passive dynamics and the three physical admission boundaries."""

from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import torch
import yaml

from tests.test_townlet.regressions.bac.test_manual_physical_session import Rig, bind, policy
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import make_parent
from townlet.config.world_roster import same_value
from townlet.environment.viewer_world import ViewerWorld
from townlet.universe.compiler import UniverseCompiler


@pytest.fixture(scope="module")
def compiled():
    return UniverseCompiler().compile(Path("configs/test/model_config"), primary_level="L0_test")


def state(env):
    session = env._manual_session
    manual_state = None if session is None else (session._tick, session._stage, session._failed, session._pending, session._failure)
    return (
        env._participation_state(),
        env._get_observations().clone(),
        env._world_revision,
        env._world_phase,
        env._world_accepted,
        env._world_generation,
        dict(env._world_cursors),
        dict(env._world_equal),
        tuple(sorted(env._world_records)),
        env._build_action_masks().clone(),
        manual_state,
        env._vfs_random_state(),
        torch.get_rng_state().clone(),
    )


def wait(env):
    action = next(action.id for action in env.action_space.actions if action.name == "WAIT")
    return torch.full((env.num_agents,), action, device=env.device, dtype=torch.int64)


def manual(universe, ids):
    rig = Rig(universe, policy(universe, "rnd", "per_world"), ids=ids, membership=("A", "B"), seed=701)
    session = bind(rig)
    rig.begin(0)
    return rig, session


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory):
    pack = tmp_path_factory.mktemp("dynamics") / "pack"
    copytree(Path("configs/test/model_config"), pack, ignore=ignore_patterns(".compiled"))
    f = pack / "levels/L0_test/bars.yaml"
    bars = yaml.safe_load(f.read_text())
    energy = next(meter for meter in bars["bars"]["meters"] if meter["name"] == "energy")
    energy["depletion"]["passive"] = 0.1
    f.write_text(yaml.safe_dump(bars, sort_keys=False))
    return UniverseCompiler().compile(pack, primary_level="L0_test")


@pytest.mark.parametrize("ids", [("A", "B"), ("B", "A")])
def test_authored_depletion_preserves_retired_world(calibrated, ids):
    rig, session = manual(calibrated, ids)
    env = rig.env
    session.step(accepted=rig.accepted, actions=wait(env))
    session.retire(accepted=rig.accepted, world_ids=("B",), reason="cap")
    before = env.vfs_registry.get("energy", reader="engine").clone()
    session.step(accepted=rig.accepted, actions=wait(env))
    active = torch.tensor([world != "B" for world in ids])
    torch.testing.assert_close(env.vfs_registry.get("energy", reader="engine"), before - 0.1 * active, rtol=0, atol=1e-7)


@pytest.mark.parametrize("route", ["ordinary", "manual", "viewer"])
def test_removed_depletion_is_refused_without_consuming_step_authority(compiled, monkeypatch, route):
    def refuse_then_retry(env, invoke):
        before = state(env)
        with pytest.raises(TypeError, match="depletion_multiplier"):
            invoke(depletion_multiplier=1.0)
        assert same_value(before, state(env))
        return invoke()

    if route == "ordinary":
        rig = make_parent(compiled)
        rig.enter()
        env = rig.env
        native = env.step

        def observe(actions, *, vector_step):
            return refuse_then_retry(env, lambda **kwargs: native(actions, vector_step=vector_step, **kwargs))

        monkeypatch.setattr(env, "step", observe)
        rig.population.step_population(env)
    elif route == "manual":
        rig, session = manual(compiled, ("A", "B"))
        env = rig.env
        result = refuse_then_retry(env, lambda **kwargs: session.step(accepted=rig.accepted, actions=wait(env), **kwargs))
        assert result.physical_tick == 1
    else:
        base = make_parent(compiled).env
        env = ViewerWorld(
            universe=compiled,
            level_name=base.level_name,
            num_agents=base.num_agents,
            device=base.device,
            world_roster=base._world_roster,
            training_seed=base._world_seed,
            lane_world_ids=base.world_ids,
        )
        env.begin_viewer_episode()
        refuse_then_retry(env, lambda **kwargs: env.step_viewer_episode(wait(env), **kwargs))
        env.end_viewer_episode()


@pytest.mark.parametrize("substrate", ["aspatial", "continuous1d"])
def test_viewer_passive_dynamics_across_substrates(compiled, tmp_path, substrate):
    pack = tmp_path / "pack"
    copytree(Path("configs/test/action_space") / substrate, pack, ignore=ignore_patterns(".compiled"))
    f = pack / "levels/L0/bars.yaml"
    bars = yaml.safe_load(f.read_text())
    next(m for m in bars["bars"]["meters"] if m["name"] == "energy")["depletion"]["passive"] = 0.1
    f.write_text(yaml.safe_dump(bars, sort_keys=False))
    universe = UniverseCompiler().compile(pack, primary_level="L0")
    basis = make_parent(compiled).env
    kwargs = dict(
        universe=universe,
        level_name="L0",
        num_agents=basis.num_agents,
        device=basis.device,
        world_roster=basis._world_roster,
        training_seed=basis._world_seed,
        lane_world_ids=basis.world_ids,
    )
    env = ViewerWorld(**kwargs)
    env.begin_viewer_episode()
    before = env.vfs_registry.get("energy", reader="engine").clone()
    env.step_viewer_episode(wait(env))
    torch.testing.assert_close(env.vfs_registry.get("energy", reader="engine"), before - 0.1, rtol=0, atol=1e-7)
    env.end_viewer_episode()
