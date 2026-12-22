"""Every semantic edit to a world variable or group member moves a compared hash.

Expression and semantic-type edits used to move NOTHING a checkpoint compares — a hidden expression could go from
``x * 1`` to ``x * 3`` and a resume accepted the checkpoint while the reward tripled — because
expression text and ``semantic_type`` lived only on the compiled profiles, which no hash read,
and the pack-scope ``variables`` declaration had no pack hash at all.

Two things now carry that identity, and this file pins both plus what "canonical" means:

- ``vfs_hash`` gains a fifth term over the compiled global/agent expression programs
  (``compute_expression_schema_hash``: canonical AST, result type, lifetime, semantic_type,
  dependency set) and ``variable_schema_hash`` binds ``semantic_type``, ``exposed_to`` and the
  complete normalization.
- The world declaration and the group rosters have separate pack hashes. Each
  preserves declaration order because it determines storage and flat slot layout.
  Reordering access roles or moving YAML without changing that order preserves identity.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.identity import identity, resolve_value
from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    LEVEL_HASH_KEYS,
    PACK_HASH_KEYS,
    assert_checkpoint_identity,
    attach_universe_metadata,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.world.expression import ExpressionParser

REPO = Path(__file__).resolve().parents[4]
WITNESS = REPO / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"

# Every field `assert_checkpoint_identity` hard-compares (mirrors the pack-hash guard test).
COMPARED = frozenset(
    {
        "vfs_hash",
        "action_dim",
        "layout_hash",
        "token_type_schema_hash",
        "level_name",
        *(key for key, _ in LEVEL_HASH_KEYS),
        *PACK_HASH_KEYS,
    }
)

MINMAX = {"kind": "minmax", "min": 0.0, "max": 10.0, "clip": True}


def _pack(tmp_path: Path, name: str) -> Path:
    dest = tmp_path / name
    shutil.copytree(WITNESS, dest, ignore=shutil.ignore_patterns(".compiled", "*.msgpack"))
    return dest


def _edit_yaml(path: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    payload = yaml.safe_load(path.read_text())
    mutate(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _edit_agent(pack: Path, mutate: Callable[[list[dict[str, Any]]], None]) -> None:
    _edit_yaml(pack / "groups.yaml", lambda payload: mutate(agent_members(payload)))


def _set_field(var_id: str, **fields: Any) -> Callable[[list[dict[str, Any]]], None]:
    def mutate(members: list[dict[str, Any]]) -> None:
        for declaration in members:
            if declaration["id"] == var_id:
                declaration.update(fields)
                return
        raise AssertionError(f"witness lost declaration {var_id!r}; re-derive this test")

    return mutate


def _declaration(var_id: str, **extra: Any) -> dict[str, Any]:
    declaration: dict[str, Any] = {
        "id": var_id,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": 0.0,
    }
    declaration.update(extra)
    return declaration


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _stamped(universe: CompiledUniverse) -> dict[str, object]:
    checkpoint: dict[str, object] = {"version": CHECKPOINT_FORMAT_VERSION}
    attach_universe_metadata(checkpoint, universe, LEVEL)
    return checkpoint


def _moved(base: CompiledUniverse, other: CompiledUniverse) -> set[str]:
    base_checkpoint, other_checkpoint = _stamped(base), _stamped(other)
    return {key for key in COMPARED if base_checkpoint[key] != other_checkpoint[key]}


# --- Every edit moves at least one compared hash ------------------------------------------

R8_LINES = {
    # scaled_public is a HIDDEN agent expression: public_state * immutable_scale
    "hidden_expression_text": _set_field("scaled_public", expression="public_state * 10.0"),
    "exposed_semantic_type": _set_field("public_state", semantic_type="temporal"),
    "hidden_initial_value": _set_field("hidden_score", initial_value=3.0),
    "exposed_norm_kind_minmax_to_log": _set_field(
        "public_state", normalization={"kind": "log_scaled", "min": 0.0, "max": 4.0, "clip": True}
    ),
}


@pytest.mark.parametrize("line", sorted(R8_LINES), ids=sorted(R8_LINES))
def test_r8_every_semantic_edit_moves_vfs_hash_and_groups_hash_and_refuses_resume(tmp_path: Path, line: str) -> None:
    base_pack = _pack(tmp_path, "base")
    mutated_pack = _pack(tmp_path, "mutated")
    _edit_agent(mutated_pack, R8_LINES[line])

    base, mutated = _compile(base_pack), _compile(mutated_pack)
    moved = _moved(base, mutated)

    # Both carriers move: the VFS identity and the
    # pack-scope declaration content (a hard refusal, like every other pack hash).
    assert {"vfs_hash", "groups_hash"} <= moved, f"{line}: moved={sorted(moved)}"

    # The unedited pack resumes; the edited universe is refused through the composed gate.
    assert assert_checkpoint_identity(_stamped(base), base, LEVEL) is True
    with pytest.raises(ValueError, match="mismatch"):
        assert_checkpoint_identity(_stamped(base), mutated, LEVEL)


def test_r8_exposed_rewarded_expression_x1_to_x3_moves_hashes_and_changes_reward(tmp_path: Path) -> None:
    """The behavioural half: the same checkpoint, a tripled reward, and (now) a refusal."""
    outcomes: dict[str, tuple[CompiledUniverse, list[float]]] = {}
    for label, expression in (("x1", "public_state * 1.0"), ("x3", "public_state * 3.0")):
        pack = _pack(tmp_path, label)
        _edit_agent(
            pack,
            lambda members, expression=expression: members.append(
                _declaration("bonus", semantic_type="custom", exposed_to=["agent"], normalization=MINMAX, expression=expression)
            ),
        )
        _edit_yaml(
            pack / "levels" / LEVEL / "drive.yaml",
            lambda payload: payload["drive"]["extrinsic"][0].update(value=payload["drive"]["extrinsic"][0]["value"] + " + 1.0 * bonus"),
        )
        universe = _compile(pack)
        _, step = start_named_action_episode(universe, level=LEVEL, worlds=("reward-world",))
        step("ADVANCE")
        reward = step("ADVANCE").rewards
        outcomes[label] = (universe, reward.tolist())

    (x1, reward_x1), (x3, reward_x3) = outcomes["x1"], outcomes["x3"]
    assert reward_x1 != reward_x3, "the expression edit no longer changes the reward; re-derive this test"
    moved = _moved(x1, x3)
    assert {"vfs_hash", "groups_hash"} <= moved, f"moved={sorted(moved)}"
    with pytest.raises(ValueError, match="mismatch"):
        assert_checkpoint_identity(_stamped(x1), x3, LEVEL)


def test_removing_an_expression_moves_vfs_hash(tmp_path: Path) -> None:
    """An expression vanishing is a move the registry entry alone cannot see: the literal stays."""
    base_pack = _pack(tmp_path, "base")
    literal_pack = _pack(tmp_path, "literal")

    def drop_expression(members: list[dict[str, Any]]) -> None:
        for declaration in members:
            if declaration["id"] == "scaled_public":
                declaration["expression"] = None

    _edit_agent(literal_pack, drop_expression)
    moved = _moved(_compile(base_pack), _compile(literal_pack))
    assert {"vfs_hash", "groups_hash"} <= moved, f"moved={sorted(moved)}"


# --- canonical: transport and spelling are not identity -------------------------------------


def test_moving_the_declaration_to_another_file_moves_nothing(tmp_path: Path) -> None:
    """`variables_hash` hashes the DISCOVERED declaration, never `variables.yaml` by name."""
    base_pack = _pack(tmp_path, "base")
    moved_pack = _pack(tmp_path, "moved")
    source = moved_pack / "variables.yaml"
    target = moved_pack / "state" / "roster.yml"
    target.parent.mkdir()
    target.write_text(source.read_text())
    source.unlink()

    assert _moved(_compile(base_pack), _compile(moved_pack)) == set()


def test_explicit_fragment_order_moves_variables_identity_independently_of_filename(tmp_path: Path) -> None:
    """A hidden variable moves only if the author reorders the merged roster."""
    base_pack = _pack(tmp_path, "base")
    split_pack = _pack(tmp_path, "split")
    hidden = _declaration("world_score")
    _edit_yaml(base_pack / "variables.yaml", lambda doc: doc["variables"]["declarations"].append(hidden))
    _edit_yaml(split_pack / "variables.yaml", lambda doc: doc["variables"].update(fragment_order={"declarations": 10}))
    fragment = {"variables": {"version": "1.0", "traits": {}, "declarations": [hidden], "fragment_order": {"declarations": 20}}}
    path = split_pack / "aaa_more_state.yaml"
    path.write_text(yaml.safe_dump(fragment, sort_keys=False))
    assert _moved(_compile(base_pack), _compile(split_pack)) == set()
    fragment["variables"]["fragment_order"]["declarations"] = 5
    path.write_text(yaml.safe_dump(fragment, sort_keys=False))
    assert _moved(_compile(base_pack), _compile(split_pack)) == {"variables_hash"}


def test_hidden_agent_member_reorder_moves_group_identity(tmp_path: Path) -> None:
    """A hidden scalar moves in the state roster without binding a token slot."""
    base_pack = _pack(tmp_path, "base")
    reordered_pack = _pack(tmp_path, "reordered")

    def hidden_first(members: list[dict[str, Any]]) -> None:
        hidden = next(member for member in members if member["id"] == "hidden_score")
        members.remove(hidden)
        members.insert(0, hidden)

    _edit_agent(reordered_pack, hidden_first)
    assert _moved(_compile(base_pack), _compile(reordered_pack)) == {"groups_hash"}


def test_exposed_declaration_reorder_moves_layout_and_group_identity(tmp_path: Path) -> None:
    """Order is semantic: a flat reader binds variable-element slots in declaration order
    (`layout_hash`), and the agent state roster follows it (`groups_hash`)."""
    base_pack = _pack(tmp_path, "base")
    reordered_pack = _pack(tmp_path, "reordered")
    # The witness exposes one variable; a permutation needs two. `bonus` binds a second
    # variable-element slot after `public_state` in the base pack.
    second_exposed = _declaration("bonus", semantic_type="custom", exposed_to=["agent"], normalization=MINMAX)
    _edit_agent(base_pack, lambda members: members.append(second_exposed))

    def second_exposed_first(members: list[dict[str, Any]]) -> None:
        members.insert(0, second_exposed)

    _edit_agent(reordered_pack, second_exposed_first)
    base, reordered = _compile(base_pack), _compile(reordered_pack)
    moved = _moved(base, reordered)
    assert "layout_hash" in moved, f"the exposed permutation no longer moves the flat layout; moved={sorted(moved)}"
    assert "groups_hash" in moved
    assert moved <= {"layout_hash", "groups_hash", "vfs_hash"}, f"moved={sorted(moved)}"


def test_role_order_and_expression_whitespace_are_spelling(tmp_path: Path) -> None:
    base_pack = _pack(tmp_path, "base")
    respelled_pack = _pack(tmp_path, "respelled")

    def respell(members: list[dict[str, Any]]) -> None:
        for declaration in members:
            declaration["readable_by"] = list(reversed(declaration["readable_by"]))
            if declaration["id"] == "scaled_public":
                declaration["expression"] = "(public_state)*immutable_scale"

    _edit_agent(respelled_pack, respell)
    assert _moved(_compile(base_pack), _compile(respelled_pack)) == set()


def _respell_advance_write(expression: str) -> Callable[[dict[str, Any]], None]:
    def mutate(payload: dict[str, Any]) -> None:
        (advance,) = [action for action in payload["actions"]["custom_actions"] if action["name"] == "ADVANCE"]
        (write,) = [write for write in advance["writes"] if write["variable_id"] == "public_state"]
        assert write["expression"] == "1.0", "witness ADVANCE write changed; re-derive this test"
        write["expression"] = expression

    return mutate


def test_action_write_expression_respelling_moves_nothing(tmp_path: Path) -> None:
    """Action-write text reaches two hashes — `actions_hash` (the declaration) and `vfs_hash`
    (slot 4, the compiled transition rules). Both hash the canonical AST, so `'1.0'` and
    `'( 1.0 )'` are one write; `'2.0'` is another and moves both."""
    base_pack = _pack(tmp_path, "base")
    respelled_pack = _pack(tmp_path, "respelled")
    changed_pack = _pack(tmp_path, "changed")
    _edit_yaml(respelled_pack / "actions.yaml", _respell_advance_write("( 1.0 )"))
    _edit_yaml(changed_pack / "actions.yaml", _respell_advance_write("2.0"))

    base = _compile(base_pack)
    assert _moved(base, _compile(respelled_pack)) == set()
    assert {"actions_hash", "vfs_hash"} <= _moved(base, _compile(changed_pack))


def test_yaml_comment_is_not_content(tmp_path: Path) -> None:
    base_pack = _pack(tmp_path, "base")
    commented_pack = _pack(tmp_path, "commented")
    path = commented_pack / "variables.yaml"
    path.write_text("# an author's note\n" + path.read_text())
    assert _moved(_compile(base_pack), _compile(commented_pack)) == set()


def test_variables_hash_is_canonical_content_of_the_parsed_declaration(tmp_path: Path) -> None:
    universe = _compile(_pack(tmp_path, "base"))
    from townlet.universe.parsed_pack import ParsedPack

    raw = ParsedPack.from_experiment_dir(universe.experiment_dir)
    from townlet.universe.compilers.expressions import resolve_expressions

    checked = resolve_expressions(raw, raw.source_map)
    for key, stamp in (("variables", universe.variables_hash), ("groups", universe.groups_hash)):
        site = f"{key}:"
        operands = {k: v for k, v in checked.sites.items() if k.startswith(site)}
        assert stamp == identity(resolve_value(raw.family_values[key], site=site, operands=operands))
        assert len(stamp) == 64


def test_canonical_expression_ast_strips_positions_and_keeps_constant_types() -> None:
    parser = ExpressionParser()
    assert identity(parser.parse("x*1")) == identity(parser.parse("( x ) * 1"))
    assert identity(parser.parse("x * 1")) != identity(parser.parse("x * 3"))
    assert identity(parser.parse("1")) != identity(parser.parse("1.0"))


def _change_tick_energy_rule(payload: dict[str, Any]) -> None:
    (rule,) = [rule for rule in payload["rules"]["rules"] if rule["id"] == "tick_energy"]
    (write,) = rule["writes"]
    assert write["expression"] == "(-0.01)", "witness tick_energy write changed; re-derive this test"
    write["expression"] = "(-0.02)"


@pytest.mark.parametrize(
    ("relative_path", "mutate"),
    [
        ("actions.yaml", _respell_advance_write("2.0")),
        (f"levels/{LEVEL}/rules.yaml", _change_tick_energy_rule),
    ],
    ids=["action_write", "transition_rule"],
)
def test_a_changed_write_expression_moves_transition_graph_and_vfs_hash(
    tmp_path: Path, relative_path: str, mutate: Callable[[dict[str, Any]], None]
) -> None:
    """A compiled write's expression text and AST are not identity; `authored_expression` is the
    one copy that is, so an edited expression moves `transition_graph_hash` and `vfs_hash`."""
    base_pack = _pack(tmp_path, "base")
    changed_pack = _pack(tmp_path, "changed")
    _edit_yaml(changed_pack / relative_path, mutate)

    base = _compile(base_pack).get_level(LEVEL)
    changed = _compile(changed_pack).get_level(LEVEL)
    assert base.transition_graph_hash != changed.transition_graph_hash
    assert base.vfs_hash != changed.vfs_hash
