"""Position and vector functions reach VFS state (re-review `authoring` A3).

The profile shape proof derives a call's row shape from the registry
(`FunctionSpec.shape`), not from a hand list: a position function is one row per agent,
a vector function joins its arguments' axes and the type checker proves the payload. So
"distance to the nearest food" is an observed feature, live from the first observation
(`reset()` lays out affordances and positions before the instant-0 evaluation), and a
declared `vec2f` is consumed by `distance`, `within_radius`, `gather`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode, walk_to_affordances
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.determinism import seed_all
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

REPO = Path(__file__).resolve().parents[4]
WITNESS = REPO / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"
N = 3
DIST = {"kind": "minmax", "min": 0.0, "max": 16.0, "clip": True}


def _decl(var_id: str, *, scope: str = "agent", type_: str = "scalar", **extra: object) -> dict:
    declaration: dict[str, object] = {
        "id": var_id,
        "scope": scope,
        "type": type_,
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": False if type_ == "bool" else 0.0,
    }
    declaration.update(extra)
    return declaration


def _rule(rule_id: str, variable_id: str, expression: str) -> dict:
    return {
        "id": rule_id,
        "priority": None,
        "phase": "after_effects",
        "condition": None,
        "writes": [
            {
                "variable_id": variable_id,
                "expression": expression,
                "composition": "overwrite",
                "condition": None,
                "clamp": None,
                "phase": None,
                "priority": None,
                "telemetry_label": None,
            }
        ],
    }


def _pack(
    tmp_path: Path,
    declarations: list[dict],
    *,
    rules: list[dict] | None = None,
    advance_writes: list[dict] | None = None,
    name: str = "pack",
) -> Path:
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, declarations)
    if rules is not None:
        append_rules(pack, rules)
    if advance_writes is not None:
        actions_path = pack / "actions.yaml"
        actions = yaml.safe_load(actions_path.read_text())
        advance = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "ADVANCE")
        advance["writes"] += advance_writes
        actions_path.write_text(yaml.safe_dump(actions, sort_keys=False))
    return pack


def _compile(pack: Path):
    return UniverseCompiler().compile(pack, use_cache=False)


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack)
    return str(excinfo.value)


def _action(env, name: str) -> int:
    return next(index for index, action in enumerate(env.action_space.actions) if action.name == name)


def _reg(env, var_id: str) -> torch.Tensor:
    return env.vfs_registry.get(var_id, reader="engine")


def _manhattan(env, name: str) -> torch.Tensor:
    target = env.affordance_layout[name].to(dtype=torch.float32)
    return (env.positions.to(dtype=torch.float32) - target).abs().sum(dim=-1)


def _variable_rows(env, observation: torch.Tensor) -> tuple[torch.Tensor, int, list[str]]:
    """The `variable_element` token rows of `observation`, the value lane, and the slot order."""
    layout = env.token_spec.compact_layout().get_type("variable_element")
    assert layout is not None
    rows = observation[:, layout.start : layout.start + layout.capacity * layout.compact_row_width].reshape(
        env.num_agents, layout.capacity, layout.compact_row_width
    )
    slots = [binding.filler_ref for binding in env.token_spec.get_type("variable_element").slot_bindings]
    return rows, layout.dynamic_features.index("value_0"), slots


# --- distance to an affordance is an observed feature, from the first observation -------------


@pytest.fixture(scope="module")
def spatial_universe(tmp_path_factory: pytest.TempPathFactory):
    declarations = [
        _decl("food_dist", expression='distance_to_affordance("SLEEP")', semantic_type="custom", exposed_to=["agent"], normalization=DIST),
        _decl("near_food", type_="bool", expression='in_range("SLEEP", 2.0)'),
        _decl("nearest_care", expression='min(distance_to_affordance("SLEEP"), distance_to_affordance("DOCTOR"))'),
    ]
    return _compile(_pack(tmp_path_factory.mktemp("spatial"), declarations))


def _episode(universe):
    worlds = tuple(f"spatial-expression-{i}" for i in range(N))
    env = create_world_environment(universe, level=LEVEL, worlds=worlds, device="cpu")
    observation, step = start_manual_episode(env)
    return env, observation, step


def test_the_first_observation_after_reset_carries_the_distance_to_food(spatial_universe) -> None:
    seed_all(3)
    env, observation, advance = _episode(spatial_universe)
    expected = _manhattan(env, "SLEEP")
    assert torch.equal(_reg(env, "food_dist"), expected)
    assert torch.equal(_reg(env, "near_food"), expected <= 2.0)
    assert torch.equal(_reg(env, "nearest_care"), torch.minimum(expected, _manhattan(env, "DOCTOR")))
    rows, value_lane, slots = _variable_rows(env, observation)
    slot = slots.index("food_dist")
    assert torch.all(rows[:, slot, 0] == 1)
    assert torch.allclose(rows[:, slot, value_lane], expected / 16.0)


def test_moving_the_agent_changes_the_observed_distance(spatial_universe) -> None:
    seed_all(3)
    env, observation, advance = _episode(spatial_universe)
    movement = [action.id for action in env.action_space.actions if action.type == "movement"]
    moved = False
    for step in range(6):
        before = env.positions.clone()
        options = movement[step % len(movement) :] + movement[: step % len(movement)]
        masks = env.get_action_masks()[:, options]
        actions = torch.tensor(options)[masks.long().argmax(dim=1)]
        observation = advance(actions).observations
        expected = _manhattan(env, "SLEEP")
        assert torch.equal(_reg(env, "food_dist"), expected), step
        rows, value_lane, slots = _variable_rows(env, observation)
        assert torch.allclose(rows[:, slots.index("food_dist"), value_lane], expected / 16.0), step
        moved = moved or not torch.equal(before, env.positions)
    assert moved


@pytest.mark.parametrize(
    ("target", "edge", "walk", "straight"),
    [([3, 4], "clamp", 7, 5), ([7, 4], "wrap", 7, 5), ([0, 0], "wrap", 0, 0), ([1, 4], "clamp", 5, 4.123105525970459)],
)
def test_several_metrics_share_strata_displacement_without_changing_reach(tmp_path, target, edge, walk, straight):
    declarations = [
        _decl("walking", expression='distance_to_affordance("SLEEP", "manhattan")'),
        _decl("line", expression='distance_to_affordance("SLEEP", "euclidean")'),
        _decl("close_enough", type_="bool", expression='distance_to_affordance("SLEEP", "euclidean") <= 4.123105525970459'),
        _decl("nearby", type_="bool", expression='in_range("SLEEP", 4.123105525970459)'),
    ]
    pack = _pack(tmp_path, declarations)
    with edit(pack / "levels" / LEVEL / "arena.yaml") as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": 10, "boundary": edge}, {"size": 10, "boundary": "clamp"}]
        arena["spawn"] = {"type": "fixed", "at": [0, 0]}
        arena["placement"]["affordances"]["SLEEP"] = {"type": "fixed", "at": target}
    env, _, step = _episode(_compile(pack))
    for _ in range(2):
        assert _reg(env, "walking").tolist() == [walk] * N
        assert _reg(env, "line").tolist() == [straight] * N
        assert _reg(env, "close_enough").tolist() == [straight <= 4.123105525970459] * N
        assert _reg(env, "nearby").tolist() == [walk <= 4.123105525970459] * N
        assert env.substrate.is_on_position(env.positions, env.affordance_layout["SLEEP"]).tolist() == [walk == 0] * N
        step(torch.full((N,), env.action_ids["RIGHT"]))
        assert _reg(env, "walking").tolist() != [walk] * N
        step(torch.full((N,), env.action_ids["LEFT"]))


# --- vector variables are consumed by vector functions ---------------------------------------


def test_vector_functions_read_declared_vectors_in_expressions_rules_and_writes(tmp_path: Path) -> None:
    declarations = [
        _decl("a", type_="vec2f", initial_value=[1.0, 2.0]),
        _decl("b", type_="vec2f", initial_value=[4.0, 6.0]),
        _decl("apart", expression="distance(a, b)"),
        _decl("close", type_="bool", expression="within_radius(a, b, 10.0)"),
        _decl("second", expression="gather(a, 1)"),
        _decl("far_global", scope="global"),
        _decl("far_agent"),
    ]
    advance = [
        {
            "variable_id": "far_agent",
            "expression": 'distance(a, b, "manhattan")',
            "condition": None,
            "composition": "overwrite",
            "phase": "after_completions",
            "priority": 0,
            "clamp": None,
            "telemetry_label": "advance_far",
        }
    ]
    universe = _compile(_pack(tmp_path, declarations, advance_writes=advance))
    env, observation, advance = _episode(universe)
    assert torch.equal(_reg(env, "apart"), torch.full((N,), 5.0))  # euclidean by default
    assert torch.equal(_reg(env, "close"), torch.ones(N, dtype=torch.bool))
    assert torch.equal(_reg(env, "second"), torch.full((N,), 2.0))
    advance(torch.full((N,), _action(env, "ADVANCE"), dtype=torch.long))
    assert torch.equal(_reg(env, "far_agent"), torch.full((N,), 7.0))


def test_a_vector_valued_expression_on_a_scalar_variable_names_the_vector_route(tmp_path: Path) -> None:
    message = _refusal(_pack(tmp_path, [_decl("a", type_="vec2f", initial_value=[1.0, 2.0]), _decl("unit", expression="normalize(a)")]))
    assert "declared as scalar but expression returns vec2f" in message


def test_a_vector_variable_may_not_carry_an_expression(tmp_path: Path) -> None:
    message = _refusal(
        _pack(
            tmp_path,
            [
                _decl("a", type_="vec2f", initial_value=[1.0, 2.0]),
                _decl("twice", type_="vec2f", initial_value=[0.0, 0.0], expression="normalize(a)"),
            ],
        )
    )
    assert "an expression variable is scalar, int or bool" in message
    assert "distance, within_radius, gather" in message


# --- the shape rule: what each scope admits, said with the fix ----------------------------------


def test_a_position_function_in_a_global_expression_refuses_and_names_scope_agent(tmp_path: Path) -> None:
    message = _refusal(_pack(tmp_path, [_decl("food", scope="global", expression='distance_to_affordance("SLEEP")')]))
    assert "Variable 'food' is global-scope but its expression" in message
    assert "agent-shaped" in message
    assert "Move 'food' to the agent group's members" in message
    assert "scope: agent" not in message


def test_an_agent_expression_over_world_state_only_refuses_and_names_scope_global(tmp_path: Path) -> None:
    message = _refusal(_pack(tmp_path, [_decl("night", type_="bool", expression="tick >= 2 and tick < 6")]))
    assert "Variable 'night' is agent-scope but its expression" in message
    assert "Move 'night' to variables.declarations" in message
    assert "scope: global" not in message


def test_a_stacked_function_joins_a_literal_with_a_per_agent_argument(tmp_path: Path) -> None:
    """`mean(energy, 0.5)` is each agent's mean; the runtime broadcasts, so the proof joins."""
    universe = _compile(_pack(tmp_path, [_decl("half", expression="mean(energy, 0.5)")]))
    env, observation, advance = _episode(universe)
    assert torch.allclose(
        _reg(env, "half"), (env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]] + 0.5) / 2.0
    )


def test_a_position_function_in_a_rule_refuses_at_the_rule_and_names_the_expression_variable_route(tmp_path: Path) -> None:
    message = _refusal(_pack(tmp_path, [_decl("food")], rules=[_rule("food_rule", "food", 'distance_to_affordance("SLEEP")')]))
    assert "rules.yaml" in message
    assert "'distance_to_affordance', which needs agent and affordance positions on the context" in message
    assert "a transition rule does not carry" in message
    assert "agent expression variable" in message and "global or agent" not in message


def test_a_rule_reads_a_position_expression_variable_by_its_stored_value(tmp_path: Path) -> None:
    """A position expression is stored (its context is the evaluator's), so the rule sees the distance the observation showed."""
    universe = _compile(
        _pack(
            tmp_path,
            [_decl("food_dist", expression='distance_to_affordance("SLEEP")'), _decl("seen")],
            rules=[_rule("copy", "seen", "food_dist")],
        )
    )
    seed_all(3)
    env, observation, advance = _episode(universe)
    shown = _reg(env, "food_dist").clone()
    advance(torch.full((N,), _action(env, "WAIT"), dtype=torch.long))
    assert torch.equal(_reg(env, "seen"), shown)


def test_a_named_interaction_retains_the_previous_reading_while_a_direct_call_sees_this_turn(tmp_path: Path) -> None:
    universe = _compile(
        _pack(
            tmp_path,
            [
                _decl("cooking", type_="bool", expression='interacted("COOK")'),
                _decl("saw_cooking", type_="bool"),
                _decl("cooking_now", type_="bool"),
            ],
            rules=[_rule("copy_cooking", "saw_cooking", "cooking"), _rule("current", "cooking_now", 'interacted("COOK")')],
        )
    )
    seed_all(3)
    env, _, advance = _episode(universe)
    walk_to_affordances(env, advance, ("COOK",) * N)
    advance(torch.full((N,), _action(env, "INTERACT"), dtype=torch.long))
    assert _reg(env, "cooking_now").all() and not _reg(env, "saw_cooking").any()
    advance(torch.full((N,), _action(env, "WAIT"), dtype=torch.long))
    assert _reg(env, "saw_cooking").all() and not _reg(env, "cooking_now").any()
