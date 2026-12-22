"""The practised stage is fixed for an episode and in place before a world reads it."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import create_world_environment, reset_manual_episode, start_manual_episode
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, compile_pack, copy_counters, edit
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.viewer_world import ViewerWorld
from townlet.universe.__main__ import main
from townlet.universe.behavior_check import check

WORLDS = ("w0", "w1", "w2", "w3", "w4")
NEAR, FAR = 0, 1


@pytest.fixture
def pack(tmp_path):
    return copy_counters(tmp_path)


def _env(universe):
    return create_world_environment(universe, level=LEVEL, worlds=WORLDS, device="cpu")


def _start(env, stage):
    return start_manual_episode(env, practice_stage=stage)


def _bits(value):
    return value.detach().cpu().numpy().tobytes()


@pytest.mark.parametrize(("stage", "open_name", "cell"), [(NEAR, "NEAR_COUNTER", [1, 0]), (FAR, "FAR_COUNTER", [5, 0])])
def test_the_first_mask_sees_the_stage_in_every_world(pack, stage, open_name, cell):
    edit(pack, f"{LEVEL_FILES}/arena.yaml", "spawn: {type: fixed, at: [0, 0]}", f"spawn: {{type: fixed, at: {cell}}}")
    universe = compile_pack(pack)
    for practised in (NEAR, FAR):
        env = _env(universe)
        _start(env, practised)
        legal = env.get_action_masks()[:, env.action_ids["INTERACT"]]
        assert legal.tolist() == [practised == stage] * len(WORLDS), open_name


def test_the_first_observation_sees_the_stage_in_every_world(pack):
    universe = compile_pack(pack)
    seen = {}
    for stage in (NEAR, FAR):
        env = _env(universe)
        seen[stage], _ = _start(env, stage)
        assert env.practice_stage == stage
        for name, value in (("open_counter", stage), ("far_is_open", float(stage))):
            assert env.vfs_registry.get(name, reader="engine").tolist() == [value] * len(WORLDS)
    differs = (seen[NEAR] != seen[FAR]).any(dim=1)
    assert differs.tolist() == [True] * len(WORLDS)


def test_reset_programs_and_item_draws_come_after_the_setting(pack):
    """The profiles that run at reset, which later formulas read, already hold the stage's value."""
    env = _env(compile_pack(pack))
    order = []
    publish, evaluate = env._publish_practice_settings, env._evaluate_vfs_profiles
    env._publish_practice_settings = lambda: (order.append("settings"), publish())[1]
    env._evaluate_vfs_profiles = lambda *args, **kwargs: (order.append("profiles"), evaluate(*args, **kwargs))[1]
    _start(env, FAR)
    assert order[0] == "settings" and "profiles" in order


def test_the_stage_holds_for_the_whole_episode(pack):
    env = _env(compile_pack(pack))
    _, step = _start(env, FAR)
    wait = torch.full((len(WORLDS),), env.action_ids["WAIT"], dtype=torch.long)
    for _ in range(12):
        step(wait)
        assert env.vfs_registry.get("open_counter", reader="engine").tolist() == [FAR] * len(WORLDS)


def test_the_layout_and_its_draws_do_not_depend_on_the_stage(pack):
    edit(pack, f"{LEVEL_FILES}/arena.yaml", "resample: never", "resample: every_episode")
    edit(pack, f"{LEVEL_FILES}/arena.yaml", "NEAR_COUNTER: {type: fixed, at: [1, 0]}", "NEAR_COUNTER: {type: random, zone: null}")
    universe = compile_pack(pack)
    layouts = []
    for stage in (NEAR, FAR):
        env = _env(universe)
        _start(env, stage)
        layouts.append(torch.stack([env.affordance_layout[name] for name in ("NEAR_COUNTER", "FAR_COUNTER")]))
    assert torch.equal(*layouts)
    assert len({tuple(place) for place in layouts[0][0].tolist()}) > 1


@pytest.mark.parametrize("stage", [None, -1, 2, True, 1.0])
def test_a_plan_needs_a_declared_stage(pack, stage):
    with pytest.raises(ValueError, match="stage"):
        reset_manual_episode(_env(compile_pack(pack)), training_seed=42, practice_stage=stage)


def _without_plan(pack):
    (pack / f"{LEVEL_FILES}/practice.yaml").unlink()
    return compile_pack(pack)


def test_a_level_without_a_plan_has_only_stage_zero(pack):
    universe = _without_plan(pack)
    with pytest.raises(ValueError, match="declares no practice"):
        reset_manual_episode(_env(universe), training_seed=42, practice_stage=FAR)
    env = _env(universe)
    _start(env, None)
    assert env.practice_stage == 0


def test_stage_values_equal_to_the_declared_start_change_no_bit(pack):
    """The plan's own machinery draws nothing. Stage near sets what the pack already declares."""
    planned = compile_pack(pack)
    plain = _without_plan(pack)
    traces = []
    for universe, stage in ((planned, NEAR), (plain, None)):
        env = _env(universe)
        observation, step = _start(env, stage)
        trace = [_bits(observation), _bits(env.get_action_masks())]
        generator = torch.Generator().manual_seed(5)
        for _ in range(8):
            masks = env.get_action_masks()
            # A stopped world has no legal action. Any index will do.
            chosen = torch.multinomial(masks.float() + ~masks.any(dim=1, keepdim=True), 1, generator=generator).squeeze(1)
            result = step(chosen)
            trace += [_bits(result.observations), _bits(result.rewards), _bits(result.dones)]
        traces.append(trace)
    assert traces[0] == traces[1]


def test_a_used_reservation_cannot_change_stage(pack):
    env = _env(compile_pack(pack))
    reset_manual_episode(env, training_seed=42, practice_stage=NEAR)
    reservation = env._world_reservation
    assert env.reset(reservation=reservation) is env._world_reset
    with pytest.raises((ValueError, RuntimeError)):
        env.reset(reservation=replace(reservation, practice_stage=FAR))
    assert env.practice_stage == NEAR


def _viewer(universe):
    return ViewerWorld(
        universe=universe,
        level_name=LEVEL,
        num_agents=2,
        device=torch.device("cpu"),
        world_roster=WorldRosterDeclaration(("a", "b")),
        training_seed=42,
        lane_world_ids=("a", "b"),
    )


def test_a_viewer_plays_the_stage_it_was_given_in_every_episode(pack):
    viewer = _viewer(compile_pack(pack))
    with pytest.raises(ValueError, match="Name the stage to run"):
        viewer.begin_viewer_episode()
    with pytest.raises(ValueError, match="Unknown practice stage 'other'"):
        viewer.select_practice_stage("other")
    viewer.select_practice_stage("far")
    for _ in range(2):
        viewer.begin_viewer_episode()
        assert viewer.vfs_registry.get("open_counter", reader="engine").tolist() == [FAR, FAR]
        viewer.end_viewer_episode()


def test_a_viewer_of_a_level_without_a_plan_has_no_stage_to_select(pack):
    viewer = _viewer(_without_plan(pack))
    with pytest.raises(ValueError, match="declares no practice"):
        viewer.select_practice_stage("near")
    viewer.begin_viewer_episode()


def test_check_plays_the_declared_initial_stage(pack, capsys, monkeypatch):
    begin, played = ViewerWorld.begin_viewer_episode, []

    def begin_and_note(world):
        observation = begin(world)
        played.append(world.vfs_registry.get("open_counter", reader="engine").tolist())
        return observation

    monkeypatch.setattr(ViewerWorld, "begin_viewer_episode", begin_and_note)
    edit(pack, f"{LEVEL_FILES}/practice.yaml", "initial: near", "initial: far")
    findings = check(compile_pack(pack), level_name=LEVEL, ticks=12, seed=7)
    assert findings.practice_stage == "far"
    assert played and all(values == [FAR] for values in played)
    assert "open_counter" not in findings.never_changed
    assert main(["check", str(pack), "--level", LEVEL, "--ticks", "12", "--seed", "7"]) == 0
    assert "Practice stage far (the declared initial stage)" in capsys.readouterr().out
