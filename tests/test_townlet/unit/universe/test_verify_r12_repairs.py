"""Repairs for the adversarial verification of 39825727 (`verify_R12/RESULTS.md`).

Each case edits a scratch copy of a shipped pack and compiles it with the public compiler.
A refusal carries its registry code and a `file:line` inside the pack; a positive case
compiles AND steps an environment, and reads the value the authoring promised.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.item_episode import place_agents_at_origin, place_start_item_at_origin
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode, start_vector_action_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

CONFIGS = Path(__file__).parents[4] / "configs"
SEA = ("static_epistemic_access", "L0_simple")


def _pack(tmp_path: Path, source: str) -> Path:
    dest = tmp_path / Path(source).name
    shutil.copytree(CONFIGS / source, dest, ignore=shutil.ignore_patterns(".compiled"))
    return dest


def _edit(pack: Path, file: str, old: str, new: str) -> None:
    path = pack / file
    text = path.read_text()
    assert old in text, f"{file} no longer contains {old!r}; re-derive the edit"
    path.write_text(text.replace(old, new, 1))


def _compile(pack: Path):
    return UniverseCompiler().compile(pack, use_cache=False)


def _env(universe, level: str, num_agents: int = 2):
    return start_vector_action_episode(universe, level=level, worlds=tuple(f"r12-{i}" for i in range(num_agents)))


def _step(env, step, steps: int = 4) -> None:
    generator = torch.Generator().manual_seed(0)
    for _ in range(steps):
        actions = torch.multinomial(env.get_action_masks().float(), 1, generator=generator).flatten()
        step(actions)


def _placement_parent(pack, level, count):
    path = pack / "levels" / level / "run.yaml"
    training = yaml.safe_load(path.read_text())
    training["run"]["identity"]["worlds"] = count
    path.write_text(yaml.safe_dump(training, sort_keys=False))
    parent = build_authored_parent(pack, tuple(f"placement-{i}" for i in range(count)), level_name=level)
    parent.enter()
    return parent


def _next_placement(parent, batch, steps):
    with controlled_action_schedule(parent.runtime, parent.env, [("WAIT",) * parent.env.num_agents] * steps):
        for _ in range(steps):
            parent.population.step_population(parent.env)
    parent.complete()
    parent.enter(batch=batch)


def _refused(pack: Path, level: str, code: ErrorCode, located_in: str) -> CompilationError:
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    issues = [issue for issue in caught.value.issues if issue.code == code]
    assert issues, f"expected {code}; got {caught.value}"
    location = issues[0].location
    assert location is not None and located_in in location, f"{code} located at {location!r}, not in {located_in!r}"
    path, _, line = location.rpartition(":")
    assert Path(path).is_relative_to(pack) and int(line) > 0, location
    return caught.value


def _located_line(pack: Path, error: CompilationError, code: ErrorCode) -> str:
    location = next(issue.location for issue in error.issues if issue.code == code)
    assert location is not None
    path, _, line = location.rpartition(":")
    return Path(path).read_text().splitlines()[int(line) - 1].strip()


def _agent_variable(identifier: str, kind: str, initial: object, expression: str | None = None) -> str:
    text = (
        f"  - id: {identifier}\n    scope: agent\n    type: {kind}\n    lifetime: episode\n"
        f"    readable_by: [engine]\n    writable_by: [engine]\n    exposed_to: []\n    initial_value: {initial}\n    bounds: null\n"
    )
    if expression is not None:
        text += f"    expression: {expression}\n"
    else:
        text += "    expression: null\n"
    return text


def _declare(pack: Path, *declarations: str) -> None:
    """Use the scope in each fixture to place variables with their storage owner."""
    groups = yaml.safe_load((pack / "groups.yaml").read_text())
    world = yaml.safe_load((pack / "variables.yaml").read_text())
    for declaration in declarations:
        for row in yaml.safe_load(declaration):
            scope = row.pop("scope")
            if scope == "agent":
                agent_members(groups).append(row)
            else:
                assert scope == "global"
                world["variables"]["declarations"].append(row)
    (pack / "groups.yaml").write_text(yaml.safe_dump(groups, sort_keys=False))
    (pack / "variables.yaml").write_text(yaml.safe_dump(world, sort_keys=False))


# --- D1: keyword prefixes are identifiers, never a keyword plus a remainder ------------


KEYWORD_PREFIXED = ["notable", "nothing", "true_count", "falsey", "iffy", "orbit", "order", "android", "thenx", "elsewhere"]


def test_d1_keyword_prefixed_ids_declare_and_read_their_own_value(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    declarations = [_agent_variable(name, "scalar", float(index + 1)) for index, name in enumerate(KEYWORD_PREFIXED)]
    # Each reader adds 100 to one keyword-prefixed id: the value proves which variable was read.
    readers = [_agent_variable(f"read_{name}", "scalar", 0.0, f"{name} + 100.0") for name in KEYWORD_PREFIXED]
    # `nothing` beside `hing`: once read as `not hing`.
    _declare(pack, *declarations, *readers, _agent_variable("hing", "scalar", -5.0))
    universe = _compile(pack)
    env, step = _env(universe, SEA[1])
    _step(env, step)
    registry = env.vfs_registry
    for index, name in enumerate(KEYWORD_PREFIXED):
        expected = float(index + 1) + 100.0
        assert registry.get(f"read_{name}", reader="engine").tolist() == [expected, expected], name


def test_d1_notable_beside_able_reads_notable_not_not_able(tmp_path: Path) -> None:
    """The silent misread: with both declared, `notable` once parsed as `not able`."""
    pack = _pack(tmp_path, SEA[0])
    _declare(
        pack,
        _agent_variable("able", "bool", "true"),
        _agent_variable("notable", "bool", "true"),
        _agent_variable("pick", "scalar", 0.0, "if notable then 7.0 else 3.0"),
        _agent_variable("mix", "bool", "true", "notable and not able"),
        _agent_variable("mix_or", "bool", "false", "able or not notable"),
    )
    universe = _compile(pack)
    env, step = _env(universe, SEA[1])
    _step(env, step)
    registry = env.vfs_registry
    assert registry.get("pick", reader="engine").tolist() == [7.0, 7.0]
    assert registry.get("mix", reader="engine").tolist() == [False, False]
    assert registry.get("mix_or", reader="engine").tolist() == [True, True]


def test_d1_every_keyword_token_is_whole_word() -> None:
    from townlet.world.expression import ExpressionParser
    from townlet.world.expression.ast_nodes import BinaryOp, IfThenElse, UnaryOp, Variable

    parser = ExpressionParser()
    for name in KEYWORD_PREFIXED + ["not_x", "and_x", "if_open", "false_alarm", "truex"]:
        assert parser.parse(name) == Variable(name=name), name
    assert isinstance(parser.parse("not able"), UnaryOp)
    assert isinstance(parser.parse("notable and not able"), BinaryOp)
    assert isinstance(parser.parse("if iffy then thenx else elsewhere"), IfThenElse)
    # A keyword glued to an operand is not an infix operator either.
    for text in ("a orbit", "a android", "x notable"):
        with pytest.raises(Exception):
            parser.parse(text)


# --- D2: random placement is per world and never reads a declared position --------------


def test_d2_static_epistemic_access_runs_at_61_worlds(tmp_path: Path) -> None:
    """61 worlds used to exceed the one-grid head count and crash on a missing declared position."""
    pack = _pack(tmp_path, SEA[0])
    parent = _placement_parent(pack, SEA[1], 61)
    env = parent.env
    _next_placement(parent, batch=1, steps=4)
    for lane, spawn in enumerate(env.positions):
        affordance_cells = {tuple(pos[lane].tolist()) for _, pos in env.affordance_layout.items()}
        assert len(affordance_cells) == len(env.affordance_slots)
        assert tuple(spawn.tolist()) not in affordance_cells


def test_d2_random_layout_never_uses_fixed_placement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from townlet.environment.vectorized_env import VectorizedHamletEnv

    level = "L1_full_observability"
    pack = _pack(tmp_path, "default_curriculum")

    def _refuse_declared(self: VectorizedHamletEnv, placement) -> None:
        raise AssertionError("The random layout tried to install fixed positions")

    monkeypatch.setattr(VectorizedHamletEnv, "_apply_configured_affordance_positions", _refuse_declared)
    # 51 worlds tripped the old fallback onto declared positions; under S1 placement is per world.
    parent = _placement_parent(pack, level, 51)
    env = parent.env
    for batch in range(1, 4):
        _next_placement(parent, batch=batch, steps=2)
        for name, position in env.affordance_layout.items():
            assert bool(((position >= 0) & (position < 8)).all()), (name, position.tolist())


def test_d2_substrate_too_small_for_one_world_refuses_at_compile(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    arena_path = pack / f"levels/{SEA[1]}/arena.yaml"
    arena_path.write_text(arena_path.read_text().replace("size: 8", "size: 1"))
    error = _refused(pack, SEA[1], ErrorCode.GRID_CAPACITY_EXCEEDED, "arena.yaml")
    assert "the whole arena (zone: null)" in str(error) and "1 cell(s) free" in str(error)
    assert _located_line(pack, error, ErrorCode.GRID_CAPACITY_EXCEEDED).startswith("arena:")


def test_d2_capacity_is_per_world_not_per_population(tmp_path: Path) -> None:
    """A population far larger than the grid compiles: worlds do not share cells."""
    pack = _pack(tmp_path, SEA[0])
    _edit(pack, f"levels/{SEA[1]}/run.yaml", "    worlds: 1\n", "    worlds: 4096\n")
    _compile(pack)


# --- D3: a write to a meter is held to the meter's bounds when its phase commits --------


L1 = "L1_full_observability"


def _write(variable_id: str, expression: str, composition: str = "additive_delta", clamp: list[float] | None = None) -> dict:
    return {
        "variable_id": variable_id,
        "expression": expression,
        "composition": composition,
        "condition": None,
        "clamp": clamp,
        "phase": None,
        "priority": None,
        "telemetry_label": None,
    }


def _rules_pack(tmp_path: Path, rules: list[dict], name: str) -> Path:

    pack = tmp_path / name
    shutil.copytree(CONFIGS / "default_curriculum", pack, ignore=shutil.ignore_patterns(".compiled"))
    append_rules(pack, rules)
    return pack


def _meters_after_one_wait(pack: Path) -> dict[str, float]:
    universe = _compile(pack)
    env, step = _env(universe, L1, num_agents=1)
    wait = next(index for index, action in enumerate(env.action_space.actions) if action.name == "WAIT")
    before = {name: float(env.vfs_registry.agent_state()[0, index]) for name, index in env.vfs_registry.agent_state_columns.items()}
    step(torch.tensor([wait]))
    return {
        name: float(env.vfs_registry.agent_state()[0, index]) - before[name] for name, index in env.vfs_registry.agent_state_columns.items()
    }


@pytest.mark.parametrize("phase", ["tick", "after_tick", "before_movement"])
def test_d3_meter_rule_overshoot_does_not_drive_the_cascades(tmp_path: Path, phase: str) -> None:
    """`satiation += -5` before the cascades: the cascades read the clamped 0.0, not -4.x.

    In ``tick`` the drain shares satiation with the generated depletion, so it may not carry a
    clamp of its own (refused at compile): there the reference is a drain of -1.0, which the
    commit also holds at 0.0.
    """
    unclamped = [{"id": "drain", "priority": None, "phase": phase, "condition": None, "writes": [_write("satiation", "-5.0")]}]
    reference = _write("satiation", "-1.0") if phase == "tick" else _write("satiation", "-5.0", clamp=[0.0, 1.0])
    clamped = [{"id": "drain", "priority": None, "phase": phase, "condition": None, "writes": [reference]}]
    delta_unclamped = _meters_after_one_wait(_rules_pack(tmp_path, unclamped, "unclamped"))
    delta_clamped = _meters_after_one_wait(_rules_pack(tmp_path, clamped, "clamped"))
    assert delta_unclamped == pytest.approx(delta_clamped, abs=1e-7)
    assert delta_clamped["health"] < 0.0  # the starving cascade still fires, at its in-bounds magnitude


def test_d3_a_later_rule_reads_the_clamped_meter(tmp_path: Path) -> None:
    """m_oob2: a rule at the cascade phase overshoots; a later rule reading the meter sees 0.0."""

    def rules(clamp: list[float] | None) -> list[dict]:
        return [
            {
                "id": "drain",
                "priority": None,
                "phase": "after_tick",
                "condition": None,
                "writes": [_write("satiation", "-5.0", clamp=clamp)],
            },
            {
                "id": "mood_from_satiation",
                "priority": None,
                "phase": "after_effects",
                "condition": None,
                "writes": [_write("mood", "satiation * 0.01")],
            },
        ]

    delta_unclamped = _meters_after_one_wait(_rules_pack(tmp_path, rules(None), "unclamped"))
    delta_clamped = _meters_after_one_wait(_rules_pack(tmp_path, rules([0.0, 1.0]), "clamped"))
    assert delta_unclamped["mood"] == pytest.approx(delta_clamped["mood"], abs=1e-7)


def test_d3_a_same_phase_rule_reads_the_snapshot_and_the_action_write_commits_clamped(tmp_path: Path) -> None:
    import yaml

    rules = [
        {
            "id": "observe",
            "priority": None,
            "phase": "after_interactions",
            "condition": None,
            "writes": [_write("seen_satiation", "satiation", composition="overwrite")],
        }
    ]
    pack = _rules_pack(tmp_path, rules, "action_write")
    variables = yaml.safe_load((pack / "groups.yaml").read_text())
    agent_members(variables).append(
        {
            "id": "seen_satiation",
            "type": "scalar",
            "lifetime": "episode",
            "expression": None,
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": 9.0,
        }
    )
    (pack / "groups.yaml").write_text(yaml.safe_dump(variables, sort_keys=False))
    actions = yaml.safe_load((pack / "actions.yaml").read_text())
    actions["actions"]["custom_actions"].append(
        {
            "name": "DRAIN",
            "when": "true",
            "description": "overshoot satiation",
            "writes": [
                {
                    "variable_id": "satiation",
                    "expression": "-5.0",
                    "condition": None,
                    "composition": "additive_delta",
                    "phase": "after_interactions",
                    "priority": 0,
                    "clamp": None,
                    "telemetry_label": "drain",
                }
            ],
            "source_affordance": None,
            "commands": [],
        }
    )
    (pack / "actions.yaml").write_text(yaml.safe_dump(actions, sort_keys=False))
    level_path = pack / "levels" / L1 / "level.yaml"
    level_doc = yaml.safe_load(level_path.read_text())
    level_doc["level"]["enabled_actions"]["custom"].append("DRAIN")
    level_path.write_text(yaml.safe_dump(level_doc, sort_keys=False))
    universe = _compile(pack)
    env, step = _env(universe, L1, num_agents=2)
    drain = next(index for index, action in enumerate(env.action_space.actions) if action.name == "DRAIN")
    satiation = env.vfs_registry.agent_state_columns["satiation"]
    # Nothing writes satiation before after_interactions on this step, so its phase-entry
    # snapshot is the value it enters the step with.
    entry = env.vfs_registry.agent_state()[:, satiation].clone()
    step(torch.tensor([drain, drain]))
    # Action writes and rules of one phase read one phase-entry snapshot and commit together:
    # the rule reads satiation as the phase began, and the action's write is held to
    # satiation's declared bounds [0, 1] when the phase commits.
    assert torch.equal(env.vfs_registry.get("seen_satiation", reader="engine"), entry)
    assert bool((entry > 0.0).all())  # the rule's read differs from the committed 0.0
    assert env.vfs_registry.agent_state()[:, satiation].tolist() == [0.0, 0.0]


def test_d3_writes_in_one_phase_compose_before_the_meter_is_clamped(tmp_path: Path) -> None:
    """+0.8 and -0.8 on one meter in one phase cancel: the clamp applies once, at the phase commit.

    Satiation starts at its upper bound 1.0, so a per-write clamp would end at 0.2.
    """
    baseline_pack = _rules_pack(tmp_path, [], "baseline")
    cancelling = [
        {"id": "up", "priority": None, "phase": "after_effects", "condition": None, "writes": [_write("satiation", "0.8")]},
        {"id": "down", "priority": None, "phase": "after_effects", "condition": None, "writes": [_write("satiation", "-0.8")]},
    ]
    pack = _rules_pack(tmp_path, cancelling, "cancelling")
    variables = yaml.safe_load((pack / "groups.yaml").read_text())
    (satiation,) = [variable for variable in agent_members(variables) if variable["id"] == "satiation"]
    assert satiation["initial_value"] == satiation["bounds"][1] == 1.0  # at the upper bound, or the test is vacuous
    baseline = _meters_after_one_wait(baseline_pack)
    cancelled = _meters_after_one_wait(pack)
    assert cancelled["satiation"] == pytest.approx(baseline["satiation"], abs=1e-6)


# --- D4 + P3(a): substrate constructor rules refuse at parse, located ------------------


CONTINUOUS = ("test/action_space/continuous1d", "L0")
GRIDND = ("test/gridnd_4d_pack", "L0_test")


def test_d4_interaction_radius_wider_than_the_bounds_refuses_at_arena(tmp_path: Path) -> None:
    pack = _pack(tmp_path, CONTINUOUS[0])
    _edit(pack, "stratum.yaml", "interaction_radius: 1.0", "interaction_radius: 20.0")
    error = _refused(pack, CONTINUOUS[1], ErrorCode.ARENA_INVALID, "arena.yaml")
    assert "Space too small for affordance interaction" in str(error)


def test_d4_continuousnd_interaction_radius_refuses_at_arena(tmp_path: Path) -> None:
    pack = _pack(tmp_path, CONTINUOUS[0])
    _edit(pack, "stratum.yaml", "type: continuous\n", "type: continuousnd\n")
    _edit(pack, "stratum.yaml", "dimensions: 1", "dimensions: 4")
    _edit(pack, f"levels/{CONTINUOUS[1]}/arena.yaml", "[[0.0, 10.0]]", "[[0, 10], [0, 10], [0, 0.5], [0, 10]]")
    error = _refused(pack, CONTINUOUS[1], ErrorCode.ARENA_INVALID, "arena.yaml")
    assert "Dimension 2 range" in str(error)


def test_d4_positive_control_radius_equal_to_the_span_compiles_and_steps(tmp_path: Path) -> None:
    pack = _pack(tmp_path, CONTINUOUS[0])
    _edit(pack, "stratum.yaml", "interaction_radius: 1.0", "interaction_radius: 10.0")
    env, step = _env(_compile(pack), CONTINUOUS[1])
    _step(env, step)


@pytest.mark.parametrize("rank", [9, 13, 100])
def test_p3a_gridnd_rank_above_max_position_rank_refuses_at_the_declaration(tmp_path: Path, rank: int) -> None:
    from townlet.config.stratum_config import MAX_POSITION_RANK

    pack = _pack(tmp_path, GRIDND[0])
    _edit(pack, "stratum.yaml", "rank: 4", f"rank: {rank}")
    error = _refused(pack, GRIDND[1], ErrorCode.LOAD_ERROR, "stratum.yaml")
    assert f"less than or equal to {MAX_POSITION_RANK}" in str(error)
    assert not any(issue.code == ErrorCode.TOKEN_SPEC for issue in error.issues)


def test_p3a_the_dto_bound_is_the_token_specs_constant() -> None:
    from townlet.config import stratum_config
    from townlet.universe.dto import token_spec

    assert token_spec.MAX_POSITION_RANK is stratum_config.MAX_POSITION_RANK
    assert stratum_config.ContinuousConfig.model_fields["dimensions"].metadata[-1].le == stratum_config.MAX_POSITION_RANK


def test_p3a_gridnd_at_max_position_rank_compiles(tmp_path: Path) -> None:
    pack = _pack(tmp_path, GRIDND[0])
    import yaml

    _edit(pack, "stratum.yaml", "rank: 4", "rank: 8")
    level_dir = pack / f"levels/{GRIDND[1]}"
    arena_path = level_dir / "arena.yaml"
    document = yaml.safe_load(arena_path.read_text())
    document["arena"]["axes"] = [{"size": 2, "boundary": "clamp"}] * 8
    arena_path.write_text(yaml.safe_dump(document, sort_keys=False))
    universe = _compile(pack)
    shipped = _compile(CONFIGS / GRIDND[0]).get_level(GRIDND[1])  # the rank-4 pack as shipped
    assert universe.get_level(GRIDND[1]).token_type_schema_hash == shipped.token_type_schema_hash


# --- R3 follow-up: a position function on an aspatial substrate refuses at compile ------


ASPATIAL = ("test/action_space/aspatial", "L0")
_ASPATIAL_VARIABLE = (
    "  - id: near_bed\n    scope: agent\n    type: {kind}\n    lifetime: episode\n"
    "    readable_by: [engine]\n    writable_by: [engine]\n    exposed_to: []\n    initial_value: {initial}\n    bounds: null\n"
    "    expression: '{expression}'\n"
)


@pytest.mark.parametrize(
    ("kind", "initial", "expression"),
    [
        ("scalar", 0.0, 'distance_to_affordance("Bed")'),
        ("bool", "false", 'in_range("Bed", 1.0)'),
        ("scalar", 0.0, 'energy + distance_to_affordance("Bed")'),
    ],
)
def test_aspatial_position_function_in_a_variable_refuses_at_its_expression(
    tmp_path: Path, kind: str, initial: object, expression: str
) -> None:
    pack = _pack(tmp_path, ASPATIAL[0])
    declaration = _ASPATIAL_VARIABLE.format(kind=kind, initial=initial, expression=expression.replace("'", "''"))
    _declare(pack, declaration)
    error = _refused(pack, ASPATIAL[1], ErrorCode.EXPRESSION_POSITION_ASPATIAL, "groups.yaml")
    assert "the substrate is aspatial" in str(error)
    assert _located_line(pack, error, ErrorCode.EXPRESSION_POSITION_ASPATIAL).startswith("expression:")


def test_aspatial_position_function_in_an_interaction_refuses_at_its_command(tmp_path: Path) -> None:
    pack = _pack(tmp_path, ASPATIAL[0])
    _edit(pack, "levels/L0/affordances.yaml", "value: energy + 0.1", "value: 'energy + distance_to_affordance(\"Bed\")'")
    error = _refused(pack, ASPATIAL[1], ErrorCode.EXPRESSION_POSITION_ASPATIAL, "affordances.yaml")
    assert "distance_to_affordance" in str(error)
    assert _located_line(pack, error, ErrorCode.EXPRESSION_POSITION_ASPATIAL).startswith("value:")


def test_aspatial_positive_control_non_positional_expressions_compile_and_step(tmp_path: Path) -> None:
    pack = _pack(tmp_path, ASPATIAL[0])
    declaration = _ASPATIAL_VARIABLE.format(kind="scalar", initial=0.0, expression="energy * 2.0")
    _declare(pack, declaration)
    _step(*_env(_compile(pack), ASPATIAL[1]))


def test_spatial_substrate_still_admits_position_functions(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    _declare(pack, _agent_variable("to_sleep", "scalar", 0.0, "'distance_to_affordance(\"SLEEP\")'"))
    env, step = _env(_compile(pack), SEA[1])
    _step(env, step)
    assert bool((env.vfs_registry.get("to_sleep", reader="engine") >= 0.0).all())


# --- P3(b): reference refusals locate the exact child key, not the parent mapping -------


def test_p3b_learner_weight_refusal_points_at_the_weight_line(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "default_curriculum")
    _edit(pack, "learner.yaml", "weight: where(energy >= 0.2", "weight: where(nosuch >= 0.2")
    error = _refused(pack, L1, ErrorCode.DRIVE_TERM, "learner.yaml")
    assert _located_line(pack, error, ErrorCode.DRIVE_TERM) == "weight: where(nosuch >= 0.2, 1.0, 0.0)"


def test_p3b_drive_term_refusal_is_exact_when_the_field_is_not_the_first_child(tmp_path: Path) -> None:
    """`value` is the fourth key of its term; a parent lookup would point at the term's `id` line."""
    pack = _pack(tmp_path, "default_curriculum")
    _edit(pack, "drive.yaml", 'distance_to_affordance("EAT")', 'distance_to_affordance("NOPE")')
    error = _refused(pack, L1, ErrorCode.EXPRESSION_AFFORDANCE_UNKNOWN, "drive.yaml")
    assert _located_line(pack, error, ErrorCode.EXPRESSION_AFFORDANCE_UNKNOWN).startswith(
        'value: \'clamp(0.01 * (1.0 - distance_to_affordance("NOPE")'
    )


def test_p3b_clock_reference_refusal_points_at_the_period_of_line(tmp_path: Path) -> None:
    level = "L3_temporal_mechanics"
    pack = _pack(tmp_path, "default_curriculum")
    _edit(pack, f"levels/{level}/level.yaml", "period_of: day_phase", "period_of: nosuch")
    error = _refused(pack, level, ErrorCode.CLOCK_REFERENCE, "level.yaml")
    assert _located_line(pack, error, ErrorCode.CLOCK_REFERENCE).startswith("period_of: nosuch")


# --- P3(c): effects_hash is content, not transport order --------------------------------


ITEMS_SMOKE = ("test/items_smoke", "L0_smoke")


def _split_food_decay(pack: Path, fragment: str) -> None:
    effects = pack / "effects.yaml"
    data = yaml.safe_load(effects.read_text())["effects"]
    food = [effect for effect in data["effect_definitions"] if effect["id"] == "food_decay"]
    data["effect_definitions"] = [effect for effect in data["effect_definitions"] if effect["id"] != "food_decay"]
    effects.write_text(yaml.safe_dump({"effects": data}, sort_keys=False))
    (pack / fragment).write_text(
        yaml.safe_dump({"effects": {"version": data["version"], "traits": {}, "effect_definitions": food}}, sort_keys=False)
    )


@pytest.mark.parametrize("fragment", ["aa_more_effects.yaml", "zz_more_effects.yaml"])
def test_p3c_moving_an_effect_to_another_fragment_keeps_effects_hash(tmp_path: Path, fragment: str) -> None:
    base = _compile(_pack(tmp_path / "base", ITEMS_SMOKE[0]))
    moved_pack = _pack(tmp_path / "moved", ITEMS_SMOKE[0])
    _split_food_decay(moved_pack, fragment)
    moved = _compile(moved_pack)
    assert base.effects_hash is not None
    assert moved.effects_hash == base.effects_hash


def test_p3c_swapping_effect_definitions_keeps_effects_hash_and_a_body_edit_moves_it(tmp_path: Path) -> None:
    base = _compile(_pack(tmp_path / "base", ITEMS_SMOKE[0]))
    swapped_pack = _pack(tmp_path / "swapped", ITEMS_SMOKE[0])
    effects = swapped_pack / "effects.yaml"
    text = effects.read_text()
    first, second, third = (text.index(f'  - id: "{name}"') for name in ("wear_and_tear", "item_degradation", "item_break"))
    effects.write_text(text[:first] + text[second:third] + text[first:second] + text[third:])
    assert _compile(swapped_pack).effects_hash == base.effects_hash

    edited_pack = _pack(tmp_path / "edited", ITEMS_SMOKE[0])
    _edit(edited_pack, "effects.yaml", "(1.0 * intensity)", "(1.5 * intensity)")
    assert _compile(edited_pack).effects_hash != base.effects_hash


def test_p3c_int_and_float_literals_hash_as_every_sibling_canonical_ast_hash_does(tmp_path: Path) -> None:
    """`1` and `1.0` are distinct DSL constants (by value and type) in every canonical-AST pack hash."""
    from townlet.identity import identity
    from townlet.world.expression import ExpressionParser

    parser = ExpressionParser()
    assert identity(parser.parse("x * 1.0")) != identity(parser.parse("x * 1"))
    base = _compile(_pack(tmp_path / "base", ITEMS_SMOKE[0]))
    edited_pack = _pack(tmp_path / "edited", ITEMS_SMOKE[0])
    _edit(edited_pack, "effects.yaml", "(1.0 * intensity)", "(1 * intensity)")
    assert _compile(edited_pack).effects_hash != base.effects_hash


# --- P3(g): a persistent reference to an episode row refuses at its declaration ---------


def _ref_variable(identifier: str, kind: str, scope: str, lifetime: str) -> str:
    return (
        f"  - id: {identifier}\n    scope: {scope}\n    type: {kind}\n    lifetime: {lifetime}\n"
        "    readable_by: [engine]\n    writable_by: [engine]\n    exposed_to: []\n"
        "    initial_value: null\n    expression: null\n    bounds: null\n"
    )


@pytest.mark.parametrize("kind", ["effect_ref", "affordance_ref", "item_ref"])
@pytest.mark.parametrize("scope", ["agent", "global"])
def test_p3g_persistent_episode_row_reference_refuses_at_the_declaration_line(tmp_path: Path, kind: str, scope: str) -> None:
    pack = _pack(tmp_path, SEA[0])
    _declare(pack, _ref_variable("held", kind, scope, "persistent"))
    error = _refused(pack, SEA[1], ErrorCode.LOAD_ERROR, "groups.yaml" if scope == "agent" else "variables.yaml")
    assert f"is an {kind} with lifetime persistent" in str(error) and "lifetime: episode" in str(error)
    assert _located_line(pack, error, ErrorCode.LOAD_ERROR) == "- id: held"


@pytest.mark.parametrize("kind", ["effect_ref", "affordance_ref"])
def test_p3g_episode_lifetime_references_compile_and_step(tmp_path: Path, kind: str) -> None:
    pack = _pack(tmp_path, SEA[0])
    _declare(pack, _ref_variable("held", kind, "agent", "episode"))
    _step(*_env(_compile(pack), SEA[1]))


# --- P3(f): the schema docs' examples are what they claim to be -------------------------


DOCS = Path(__file__).parents[4] / "docs"


def _yaml_blocks(path: Path) -> list[tuple[int, str]]:
    import re

    text = path.read_text()
    return [(text[: match.start()].count("\n") + 1, match.group(1)) for match in re.finditer(r"```yaml\n(.*?)```", text, flags=re.DOTALL)]


@pytest.mark.parametrize("doc", ["config-schemas/expressions.md", "config-schemas/variables.md", "config-schemas/rules.md"])
def test_p3f_every_yaml_block_in_the_schema_docs_parses(doc: str) -> None:
    import yaml

    for line, body in _yaml_blocks(DOCS / doc):
        try:
            yaml.safe_load(body)
        except yaml.YAMLError as exc:  # pragma: no cover - the failure message is the point
            pytest.fail(f"{doc}:{line} is not valid YAML: {exc}")


def test_p3f_variables_md_time_since_declaration_is_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (body,) = [body for _, body in _yaml_blocks(DOCS / "config-schemas/variables.md") if "id: time_since_last_sleep" in body]
    (declaration,) = yaml.safe_load(body)
    pack = _pack(tmp_path, "test/items_smoke")
    groups = pack / "groups.yaml"
    document = yaml.safe_load(groups.read_text())
    agent_members(document).append(declaration)
    groups.write_text(yaml.safe_dump(document, sort_keys=False))
    place_start_item_at_origin(pack, "L0_smoke", "apple")
    env = create_world_environment(_compile(pack), level="L0_smoke", worlds=("restless", "restored"), device="cpu")
    place_agents_at_origin(env, monkeypatch)
    _, step = start_manual_episode(env)

    def counter() -> list[float]:
        return env.vfs_registry.get("time_since_last_sleep", reader="engine").tolist()

    # The declared -1 seed produces zero at reset. An energy gain resets
    # the counter even when the gain comes from eating an apple.
    assert counter() == [0.0, 0.0]
    for action, expected in (("GET", [1.0, 1.0]), ("WAIT", [2.0, 2.0]), ("USE_SLOT_0", [3.0, 0.0])):
        step(torch.tensor([env.action_ids["WAIT"], env.action_ids[action]]))
        assert counter() == expected


def test_p3f_expressions_md_names_only_the_real_effect_locals() -> None:
    from townlet.world.expression.references import EFFECT_LOCALS

    text = (DOCS / "config-schemas/expressions.md").read_text()
    assert '"duration"' not in text and "'duration'" not in text
    assert "(future)" not in text
    for local in EFFECT_LOCALS:
        assert local in text


def test_p3f_vfs_md_marks_every_undeclared_rule_name_as_illustrative() -> None:
    import re

    text = (DOCS / "architecture/VFS.md").read_text()
    for match in re.finditer(r"```yaml\n(.*?)```", text, flags=re.DOTALL):
        if "rules:" not in match.group(1) or "public_reputation" not in match.group(1):
            continue
        preceding = text[: match.start()].rstrip().splitlines()[-1]
        assert preceding.startswith("*Illustrative names:"), text[: match.start()].count("\n") + 1
