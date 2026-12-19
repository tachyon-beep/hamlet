"""`completed()`, `interacted()`, `fraction()` and the substrate's affordance geometry in a live world.

`interacted("NAME")` is every tick with a successful interaction (an instant success or a
multi-tick progress tick), `completed("NAME")` the ticks that completed one (an instant
success or a multi-tick final tick). Both read one `[N]` slot tensor the action executor
writes each step, reset to -1 so the instant-0 evaluation reads false, and per world (S1).
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.viewer_world import ViewerWorld
from townlet.universe.compiler import UniverseCompiler

REPO = Path(__file__).resolve().parents[4]
MODEL_PACK = REPO / "configs" / "reference" / "model_pack"  # EAT instant; SLEEP 3 ticks, WORK 2 ticks
MODEL_LEVEL = "L0_demo"
INSTANT_PACK = REPO / "configs" / "static_epistemic_access"  # instant affordances only
INSTANT_LEVEL = "L0_simple"
WRAP_PACK = REPO / "configs" / "test" / "substrate_variants" / "boundary_wrap"
WRAP_LEVEL = "L1_full_observability"
MONEY_PACK = REPO / "configs" / "trial002_money_log_gdp"  # money bounds [1, 1e6]
MONEY_LEVEL = "L0_simple"
N = 3


def _decl(var_id: str, type_: str, expression: str) -> dict:
    return {
        "id": var_id,
        "type": type_,
        "lifetime": "episode",
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": False if type_ == "bool" else 0.0,
        "expression": expression,
    }


def _universe(source: Path, tmp_path: Path, declarations: list[dict]):
    pack = tmp_path / source.name
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "groups.yaml"
    payload = yaml.safe_load(path.read_text())
    agent_members(payload).extend(declarations)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


def _world(universe, level: str) -> ViewerWorld:
    ids = tuple(f"interaction-{i}" for i in range(N))
    env = ViewerWorld.from_universe(
        universe,
        level_name=level,
        num_agents=N,
        device="cpu",
        world_roster=WorldRosterDeclaration(ids),
        training_seed=7,
        lane_world_ids=ids,
    )
    env.begin_viewer_episode()
    return env


def _reg(env, name: str) -> torch.Tensor:
    return env.vfs_registry.get(name, reader="engine").clone()


def _decode(env, slots: torch.Tensor) -> dict[int, str]:
    names = {slot: name for name, slot in env.affordance_slots.items()}
    return {lane: names[slot] for lane, slot in enumerate(slots.tolist()) if slot >= 0}


def _random_step(env, rngs: list[random.Random], *, prefer: int | None = None) -> dict:
    """One step of random legal actions (``prefer`` taken 80% of the time when legal), in a new episode once all are done."""
    if bool(env.dones.all()):
        env.end_viewer_episode()
        env.begin_viewer_episode()
    masks = env.get_action_masks()
    actions = []
    for world, rng in enumerate(rngs):
        legal = torch.where(masks[world])[0].tolist()
        if not legal:  # a done world: its action is not executed
            actions.append(0)
        elif prefer in legal and rng.random() < 0.8:
            actions.append(prefer)
        else:
            actions.append(rng.choice(legal))
    return env.step_viewer_episode(torch.tensor(actions))[3]


INTERACTION_VARIABLES = [
    _decl("sleep_progress", "scalar", 'interaction_progress("SLEEP")'),
    _decl("work_progress", "scalar", 'interaction_progress("WORK")'),
    _decl("eat_progress", "scalar", 'interaction_progress("EAT")'),
    _decl("sleep_done", "bool", 'completed("SLEEP")'),
    _decl("sleep_on", "bool", 'interacted("SLEEP")'),
    _decl("eat_done", "bool", 'completed("EAT")'),
    _decl("eat_on", "bool", 'interacted("EAT")'),
    _decl("sleep_streak", "scalar", 'where(interacted("SLEEP"), lag(sleep_streak, 1) + 1, 0)'),
]
WATCHED = [declaration["id"] for declaration in INTERACTION_VARIABLES]


@pytest.fixture(scope="module")
def interaction_universe(tmp_path_factory: pytest.TempPathFactory):
    return _universe(MODEL_PACK, tmp_path_factory.mktemp("interactions"), INTERACTION_VARIABLES)


class _Driver:
    """World 0 walks to an affordance and interacts while its peers WAIT; a control driver WAITs in every world."""

    def __init__(self, env: ViewerWorld, *, world0_acts: bool, watched=WATCHED) -> None:
        self.watched = watched
        self.env = env
        self.world0_acts = world0_acts
        self.wait = env.action_ids["WAIT"]
        self.interact = env.action_ids["INTERACT"]
        self.trace: list[dict[str, torch.Tensor]] = []

    def step(self, world0_action: int) -> dict[str, torch.Tensor]:
        actions = torch.full((N,), self.wait, dtype=torch.long)
        if self.world0_acts:
            actions[0] = world0_action
        self.env.step_viewer_episode(actions)
        values = {name: _reg(self.env, name) for name in self.watched}
        self.trace.append(values)
        return values

    def walk_to(self, name: str) -> None:
        env = self.env
        target = env.affordance_layout[name][0]
        while bool((env.positions[0] != target).any()):
            here = (env.positions[0] - target).abs().sum()
            successors = (env.positions[0] + env._movement_deltas - target).abs().sum(dim=1)
            moves = torch.where(env.get_action_masks()[0] & (successors < here))[0]
            self.step(int(moves[0]))


def _sleep_script(driver: _Driver) -> list[dict[str, torch.Tensor]]:
    driver.walk_to("SLEEP")
    start = len(driver.trace)
    for _ in range(4):  # three ticks complete SLEEP; the fourth starts the next one
        driver.step(driver.interact)
    driver.step(driver.wait)
    driver.step(driver.interact)
    return driver.trace[start:]


def test_interacted_is_every_progress_tick_and_completed_only_the_final_tick(interaction_universe) -> None:
    env = _world(interaction_universe, MODEL_LEVEL)
    for name in WATCHED:
        assert not _reg(env, name).any(), f"{name} must read false at instant 0"
    trace = _sleep_script(_Driver(env, world0_acts=True))
    world0 = [{name: values[name][0].item() for name in WATCHED} for values in trace]
    assert [row["sleep_on"] for row in world0] == [True, True, True, True, False, True]
    assert [row["sleep_done"] for row in world0] == [False, False, True, False, False, False]
    assert [row["sleep_progress"] for row in world0] == pytest.approx([1 / 3, 2 / 3, 0.0, 1 / 3, 0.0, 1 / 3])
    assert not any(row["eat_progress"] or row["work_progress"] for row in world0)
    assert [row["sleep_streak"] for row in world0] == [1.0, 2.0, 3.0, 4.0, 0.0, 1.0]
    assert not any(row["eat_on"] or row["eat_done"] for row in world0)
    for values in trace:  # the peers WAIT: nothing of world 0's reaches them
        for name in WATCHED:
            assert not values[name][1:].any(), name


def test_an_instant_success_is_both_interacted_and_completed(interaction_universe) -> None:
    env = _world(interaction_universe, MODEL_LEVEL)
    driver = _Driver(env, world0_acts=True)
    driver.walk_to("EAT")
    values = driver.step(driver.interact)
    assert values["eat_on"].tolist() == [True, False, False]
    assert not values["eat_progress"].any()
    assert values["eat_done"].tolist() == [True, False, False]
    values = driver.step(driver.wait)
    assert not values["eat_on"].any() and not values["eat_done"].any()


def test_interaction_progress_matches_the_viewer_rule_observation_and_reward(tmp_path):
    pack = tmp_path / "sleep"
    shutil.copytree(MODEL_PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    folder = pack / "levels" / MODEL_LEVEL
    expression = 'interaction_progress("SLEEP")'
    variables = yaml.safe_load((pack / "groups.yaml").read_text())
    guide = (REPO / "docs/config-schemas/variables.md").read_text()
    example = guide.split("## Observe an unfinished interaction", 1)[1].split("```yaml", 1)[1].split("```", 1)[0]
    (observed,) = yaml.safe_load(example)
    assert observed["expression"] == expression
    record = _decl("by_rule", "scalar", expression)
    record["expression"] = None
    agent_members(variables).extend([observed, record])
    (pack / "groups.yaml").write_text(yaml.safe_dump(variables, sort_keys=False))
    rules = yaml.safe_load((folder / "rules.yaml").read_text())
    template = rules["rules"]["rules"][0]
    write = dict(template["writes"][0], variable_id="by_rule", expression=expression, composition="overwrite")
    rules["rules"]["rules"].append(
        dict(template, id="read_fraction", phase="resolve_affordance_access_and_occupancy", condition=None, writes=[write])
    )
    (folder / "rules.yaml").write_text(yaml.safe_dump(rules, sort_keys=False))
    drive = yaml.safe_load((folder / "drive.yaml").read_text())
    drive["drive"]["extrinsic"][0]["value"] = expression
    drive["drive"]["shaping"] = []
    (folder / "drive.yaml").write_text(yaml.safe_dump(drive, sort_keys=False))

    compiler = UniverseCompiler()
    compiler.compile(pack)
    env = _world(compiler.compile(pack, write_cache=False), MODEL_LEVEL)
    spec = env.token_spec
    schema = spec.get_type("variable_element")
    layout = spec.compact_layout().get_type("variable_element")
    (slot,) = [b.slot_index for b in schema.slot_bindings if b.filler_ref == "sleep_fraction"]
    (column,) = [
        start + layout.dynamic_features.index("value_0")
        for key, index, start, _ in spec.row_layout()
        if key == "variable_element" and index == slot
    ]
    assert not _reg(env, "sleep_fraction").any()
    driver = _Driver(env, world0_acts=True, watched=())
    driver.walk_to("SLEEP")
    for action, fraction in [
        (driver.interact, 1 / 3),
        (driver.interact, 2 / 3),
        (driver.interact, 0.0),
        (driver.interact, 1 / 3),
        (driver.wait, 0.0),
        (driver.interact, 1 / 3),
    ]:
        observation, reward, _, _ = env.step_viewer_episode(torch.tensor([action, driver.wait, driver.wait]))
        expected = torch.tensor([fraction, 0.0, 0.0])
        assert env.interaction_progress_fraction(lane=0) == fraction
        assert torch.equal(_reg(env, "sleep_fraction"), expected)
        assert torch.equal(_reg(env, "by_rule"), expected)
        assert torch.equal(observation[:, column], expected)
        assert torch.equal(reward, expected)
    env.end_viewer_episode()
    env.begin_viewer_episode()
    assert not _reg(env, "sleep_fraction").any()
    assert not _reg(env, "by_rule").any()


def test_the_next_episode_starts_with_no_interaction(interaction_universe) -> None:
    env = _world(interaction_universe, MODEL_LEVEL)
    driver = _Driver(env, world0_acts=True)
    driver.walk_to("EAT")
    assert driver.step(driver.interact)["eat_done"][0]
    env.end_viewer_episode()
    env.begin_viewer_episode()
    for name in WATCHED:
        assert not _reg(env, name).any(), f"{name} must read false at the next episode's instant 0"


def test_world_zero_interactions_leave_its_peers_bitwise_identical(interaction_universe) -> None:
    """World-0 differential (S1): only world 0's actions differ between the two runs."""
    acting = _Driver(_world(interaction_universe, MODEL_LEVEL), world0_acts=True)
    control = _Driver(_world(interaction_universe, MODEL_LEVEL), world0_acts=False)
    acted = _sleep_script(acting)
    assert any(values["sleep_done"][0] for values in acted)
    for _ in range(len(acting.trace)):
        control.step(control.wait)
    assert len(control.trace) == len(acting.trace)
    for step, (a, b) in enumerate(zip(acting.trace, control.trace, strict=True)):
        for name in WATCHED:
            assert torch.equal(a[name][1:], b[name][1:]), (step, name)
    assert torch.equal(acting.env.vfs_registry.agent_state()[1:], control.env.vfs_registry.agent_state()[1:])


@pytest.mark.parametrize(("source", "level"), [(MODEL_PACK, MODEL_LEVEL), (INSTANT_PACK, INSTANT_LEVEL)])
def test_the_slot_tensors_decode_to_the_executor_interaction_sets(source: Path, level: str, tmp_path: Path) -> None:
    """Under random play the two slot tensors are exactly the step's successful and completed interactions.

    A successful interaction completed when its affordance is instant, or when the progress
    program ended it this step (which clears the world's last interaction affordance)."""
    env = _world(_universe(source, tmp_path, []), level)
    interact = env.action_ids["INTERACT"]
    rngs = [random.Random(f"slots:{world}") for world in range(N)]
    seen = {"progress": 0, "completed": 0}
    executor = env._action_executor
    progress = env.vtc_interaction_progress_program
    for _ in range(400):
        info = _random_step(env, rngs, prefer=interact)
        successful = info["successful_interactions"]
        completed = {
            lane: name
            for lane, name in successful.items()
            if not progress.contains_affordance(name) or env.last_interaction_affordance[lane] is None
        }
        assert _decode(env, executor.interacted_slot) == successful
        assert _decode(env, executor.completed_slot) == completed
        seen["completed"] += len(completed)
        seen["progress"] += len(successful) - len(completed)
    assert seen["completed"] > 0
    if source == MODEL_PACK:
        assert seen["progress"] > 0, "no multi-tick progress tick that did not complete"


def test_fraction_is_the_reward_normalisation_bitwise(tmp_path: Path) -> None:
    universe = _universe(MONEY_PACK, tmp_path, [_decl("wealth", "scalar", "fraction(money)")])
    env = _world(universe, MONEY_LEVEL)
    column = env.vfs_registry.agent_state_columns["money"]
    assert (float(env.vfs_registry.agent_state_bounds[0][column]), float(env.vfs_registry.agent_state_bounds[1][column])) == (1.0, 1e6)
    rngs = [random.Random(f"fraction:{world}") for world in range(N)]
    for _ in range(40):
        normalised = (env.vfs_registry.agent_state() - env.vfs_registry.agent_state_bounds[0]) / (
            env.vfs_registry.agent_state_bounds[1] - env.vfs_registry.agent_state_bounds[0]
        )
        assert torch.equal(_reg(env, "wealth"), normalised[:, column])
        _random_step(env, rngs)


def test_affordance_geometry_on_a_wrap_arena_is_the_substrate_distance(tmp_path: Path) -> None:
    """The expression measures exactly as `substrate.compute_distance` on the env's own tensors (DAC's approach bonus)."""
    declarations = [
        _decl("to_eat", "scalar", 'distance_to_affordance("EAT")'),
        _decl("near_eat", "bool", 'in_range("EAT", 2.0)'),
    ]
    env = _world(_universe(WRAP_PACK, tmp_path, declarations), WRAP_LEVEL)
    assert set(env.substrate.boundaries) == {"wrap"}
    rngs = [random.Random(f"wrap:{world}") for world in range(N)]
    wrapped = 0
    for _ in range(60):
        target = env.affordance_layout["EAT"]
        expected = env.substrate.compute_distance(env.positions, target)
        assert torch.equal(_reg(env, "to_eat"), expected)
        assert torch.equal(_reg(env, "near_eat"), expected <= 2.0)
        wrapped += int((expected < (env.positions - target).abs().sum(dim=-1)).sum())
        _random_step(env, rngs)
    assert wrapped > 0, "no step measured a distance across the seam"
