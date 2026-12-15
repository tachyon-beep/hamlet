"""Selections preserve reference provenance and broadcast only compatible tensor axes."""

from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.unit.vfs.test_integer_scalar import _commands
from tests.test_townlet.unit.vfs.test_wp12_write_shapes import LEVEL, _action_write, _compile, _declaration, _pack, _refusal, _rule
from townlet.universe.compiled import CompiledUniverse


def _owner():
    return _declaration("owner", "agent", type="agent_ref", initial_value=None)


@pytest.mark.parametrize(
    ("site", "value"),
    [
        ("variables", "is_null(where(true, cursor, owner))"),
        ("variables", "owner == (if true then cursor else owner)"),
        ("variables", "is_null(if true then owner else where(false, cursor, -1))"),
        ("actions", "where(true, cursor, owner)"),
        ("actions", "if true then owner else cursor"),
        ("actions", "masked_set(owner, where(true, cursor, owner), true)"),
    ],
)
def test_a_branch_cannot_disguise_an_integer_as_a_reference(tmp_path: Path, site: str, value: str) -> None:
    declarations = [_owner(), _declaration("cursor", "agent", type="int", initial_value=0)]
    if site == "variables":
        declarations.append(_declaration("probe", "agent", type="bool", initial_value=False, expression=value))
    pack = _pack(tmp_path, site, declarations=declarations)
    if site == "actions":
        _commands(pack, [{"modify": "owner", "value": value}])
    refusal = _refusal(pack)
    assert f"{site}.yaml:" in refusal and "agent_ref" in refusal and "cursor" in refusal, refusal


def test_invalid_literal_inside_a_constant_reference_branch_stays_located(tmp_path: Path) -> None:
    value = "is_null(where(true, owner, if gather(one_hot(0, 1), 0) > 0.5 then -1 else 0))"
    declarations = [_owner(), _declaration("probe", "agent", type="bool", initial_value=False, expression=value)]
    refusal = _refusal(_pack(tmp_path, "bad_constant", declarations=declarations))
    assert "variables.yaml:" in refusal and "classes must be an integer literal" in refusal, refusal


def test_transition_reference_writes_keep_their_restricted_choice_grammar(tmp_path: Path) -> None:
    action = {**_action_write("owner", "masked_set(owner, where(true, agent_id, owner), true)"), "composition": "overwrite"}
    refusal = _refusal(_pack(tmp_path, "masked", declarations=[_owner()], action_write=action))
    assert "actions.yaml:" in refusal and "not provably an entity" in refusal, refusal


@pytest.mark.parametrize("choice", ["where(is_null(owner), agent_id, owner)", "if is_null(owner) then agent_id else owner"])
def test_reference_choices_keep_their_world_across_commands_and_writes(tmp_path: Path, choice: str) -> None:
    action = {**_action_write("owner", choice), "composition": "overwrite"}
    rule = _rule("observe", "matches", "owner == (if is_null(owner) then owner else agent_id)")
    rule["writes"][0]["composition"] = "overwrite"
    declarations = [_owner(), _declaration("matches", "agent", type="bool", initial_value=False)]
    pack = _pack(tmp_path, "worlds", declarations=declarations, action_write=action, rules=[rule])
    _commands(pack, [{"modify": "owner", "value": "masked_set(owner, where(true, 0 - 1, owner), true)"}])
    universe = CompiledUniverse.from_dict(_compile(pack).to_dict())
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("left", "right"))
    advance, wait = env.action_ids["ADVANCE"], env.action_ids["WAIT"]
    step(torch.tensor([wait, advance]))
    assert env.vfs_registry.get("owner", reader="engine").tolist() == [-1, 1]
    assert env.vfs_registry.get("matches", reader="engine").tolist() == [True, True]


def _matrices():
    return [
        _declaration("narrow", "agent", type="tensor2d", shape=[2, 1], initial_value=[[1.0], [2.0]]),
        _declaration("wide", "agent", type="tensor2d", shape=[2, 2], initial_value=[[0.0, 0.0], [0.0, 0.0]]),
    ]


@pytest.mark.parametrize("value", ["if true then narrow else wide", "where(false, wide, narrow)", "masked_set(wide, narrow, true)"])
def test_tensor_choice_broadcasts_a_singleton_axis_within_each_world(tmp_path: Path, value: str) -> None:
    pack = _pack(tmp_path, "broadcast", declarations=_matrices())
    _commands(pack, [{"modify": "wide", "value": value}])
    universe = CompiledUniverse.from_dict(_compile(pack).to_dict())
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("left", "right"))
    step(torch.tensor([env.action_ids["ADVANCE"], env.action_ids["WAIT"]]))
    assert env.vfs_registry.get("wide", reader="engine").tolist() == [
        [[1.0, 1.0], [2.0, 2.0]],
        [[0.0, 0.0], [0.0, 0.0]],
    ]


def test_tensor_choice_proves_broadcast_width_against_the_modify_destination(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "wrong_target", declarations=_matrices())
    _commands(pack, [{"modify": "narrow", "value": "where(true, narrow, wide)"}])
    refusal = _refusal(pack)
    assert "actions.yaml:" in refusal and "has width 2, but the target 'narrow' has width 1" in refusal, refusal


@pytest.mark.parametrize(
    ("formula", "needle"),
    [
        ("nearest(one_hot(0, 3), where(true, narrow, wide))", "widths 3 and 2"),
        ("nearest(one_hot(0, 2), narrow)", "widths 2 and 1"),
        ("gather(masked_set(one, two, true), 2)", "index 2 into width 2"),
        ("gather(if true then one else three, 3)", "index 3 into width 3"),
        ("gather(where(true, two, three), 0)", "widths 2 and 3"),
        ("gather(where(true, v1, v2), 0)", "widths 1 and 2"),
    ],
)
def test_tensor_choices_prove_their_width_for_consumers_and_vectors_stay_strict(tmp_path: Path, formula: str, needle: str) -> None:
    declarations = [
        *_matrices(),
        _declaration("one", "agent", type="tensor1d", shape=[1], initial_value=[1.0]),
        _declaration("two", "agent", type="tensor1d", shape=[2], initial_value=[2.0] * 2),
        _declaration("three", "agent", type="tensor1d", shape=[3], initial_value=[3.0] * 3),
        _declaration("v1", "agent", type="vecNf", dims=1, initial_value=[1.0]),
        _declaration("v2", "agent", type="vecNf", dims=2, initial_value=[2.0] * 2),
        _declaration("probe", "agent", expression=formula),
    ]
    refusal = _refusal(_pack(tmp_path, "consumer", declarations=declarations))
    assert "variables.yaml:" in refusal and needle in refusal, refusal
