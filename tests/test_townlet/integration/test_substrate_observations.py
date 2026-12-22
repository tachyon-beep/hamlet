"""Check reset and stepped observation widths under each declared vision mode."""

import shutil

import pytest
import torch

from tests.test_townlet.helpers.config_builder import mutate_level_yaml
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


@pytest.mark.parametrize(("vision", "radius"), [("global", None), ("partial", 0.5)])
def test_observation_width_matches_substrate_schema(config_pack_factory, cpu_env_factory, vision, radius):
    pack = config_pack_factory(name=vision)
    mutate_level_yaml(pack, lambda doc: doc["level"].update(active_vision=vision, vision_range=radius))
    env = cpu_env_factory(config_dir=pack, num_agents=1)
    observation, step = start_manual_episode(env)
    assert observation.shape == (1, env.observation_dim)
    assert step(torch.tensor([env.action_ids["WAIT"]])).observations.shape == observation.shape


def _line_course(tmp_path, low, high):
    pack = shutil.copytree("configs/test/action_space/continuous1d", tmp_path / "line", ignore=shutil.ignore_patterns(".compiled"))
    with edit(pack / "stratum.yaml") as doc:
        doc["stratum"]["substrate"]["continuous"].update(movement_delta=5, interaction_radius=5)
    with edit(pack / "levels/L0/arena.yaml") as doc:
        arena = doc["arena"]
        arena.update(bounds=[[low, high]], spawn={"type": "fixed", "at": [low]})
        arena["placement"]["affordances"]["Bed"]["at"] = [high]
    with edit(pack / "groups.yaml") as doc:
        members = agent_members(doc)
        members.append(dict(members[0], id="trip", expression='distance_to_affordance("Bed")', bounds=None))
        members.append(dict(members[0], id="walk", expression='distance_to_affordance("Bed", "manhattan")', bounds=None))
    with edit(pack / "levels/L0/affordances.yaml") as doc:
        doc["affordances"]["affordances"][0]["available_when"] = 'in_range("Bed", 5)'
    return pack


@pytest.mark.parametrize("origin", [0, 100_000_000, -100_000_000])
def test_translation_preserves_trip_reach_and_bounded_publication(tmp_path, origin):
    pack = _line_course(tmp_path, origin, origin + 5)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env = create_world_environment(universe, level="L0", worlds=("travel", "work"), device="cpu")
    observation, step = start_manual_episode(env)
    target = env.token_spec.compact_layout().get_type("affordance")
    actor = env.token_spec.compact_layout().get_type("self")
    assert env.vfs_registry.get("trip", reader="engine").tolist() == [5, 5]
    assert env.vfs_registry.get("walk", reader="engine").tolist() == [5, 5]
    assert env.get_action_masks()[:, env.action_ids["INTERACT"]].all()
    for feature in ("position_0", "egocentric_0"):
        assert observation[:, target.start + target.dynamic_features.index(feature)].tolist() == [1, 1]
    result = step(torch.tensor([env.action_ids["RIGHT"], env.action_ids["INTERACT"]]))
    assert result.info["successful_interactions"] == {1: "Bed"}
    assert env.positions.tolist() == [[origin + 5], [origin]]
    assert env.vfs_registry.get("trip", reader="engine").tolist() == [0, 5]
    assert result.observations[:, actor.start + actor.dynamic_features.index("velocity_0")].tolist() == [1, 0]


def test_continuous_coordinates_must_survive_storage_before_launch(tmp_path):
    # The endpoints fit binary64, but one proposed fixed coordinate would silently round to the low endpoint.
    pack = _line_course(tmp_path, 2**53, 2**53 + 8)
    with edit(pack / "stratum.yaml") as doc:
        doc["stratum"]["substrate"]["continuous"].update(movement_delta=4, interaction_radius=4)
    with edit(pack / "levels/L0/arena.yaml") as doc:
        doc["arena"]["placement"]["affordances"]["Bed"]["at"] = [2**53 + 1]
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any("arena.yaml:" in issue.location and "Bed" in issue.message and "float64" in issue.message for issue in caught.value.issues)


@pytest.mark.parametrize(
    ("low", "high", "reason"), [(2**53, 2**53 + 8, "movement_delta"), (2**56, 2**56 + 32, "movement_delta"), (2**53, 2**53 + 7, "endpoint")]
)
def test_precision_loss_is_located_at_the_arena(tmp_path, low, high, reason):
    pack = _line_course(tmp_path, low, high)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any("arena.yaml:" in issue.location and reason in issue.message and "float64" in issue.message for issue in caught.value.issues)


def test_translated_random_placement_stays_in_bounds_and_preserves_offsets(tmp_path):
    courses = []
    for origin in (0, 100_000_000):
        pack = _line_course(tmp_path / str(origin), origin, origin + 5)
        with edit(pack / "levels/L0/arena.yaml") as doc:
            doc["arena"]["spawn"] = {"type": "random", "zone": None, "avoid_affordances": False}
            doc["arena"]["placement"]["affordances"]["Bed"] = {"type": "random", "zone": None}
        universe = UniverseCompiler().compile(pack, use_cache=False)
        env = create_world_environment(universe, level="L0", worlds=("a", "b", "c"), device="cpu")
        observation, _ = start_manual_episode(env)
        relative = torch.cat([env.positions, env.affordance_layout["Bed"]], dim=1) - origin
        assert ((relative >= 0) & (relative <= 5)).all()
        courses.append((relative, observation))
    for before, after in zip(*courses, strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=1e-7)
