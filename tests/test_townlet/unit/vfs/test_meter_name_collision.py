"""A meter is a variable, so a second variable with a meter's id is a duplicate declaration.

Meters used to be ``environment.yaml`` names beside the registry variables, and a variable
named like a meter compiled into two ``energy`` namespaces (caught first at run time, later
at the symbol table). A meter is now the bounded agent variable its ``bars`` entry drives:
one declaration, one namespace, read by its bare id. A second declaration of the id refuses
at parse, citing both origins, in every scope that shares the namespace; an item variable
is profile-qualified and stays separate.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"
METER = "energy"


def _pack(tmp_path: Path, name: str) -> Path:
    dest = tmp_path / name
    shutil.copytree(WITNESS, dest, ignore=shutil.ignore_patterns(".compiled"))
    return dest


def _edit_yaml(path: Path, edit: Any) -> None:
    payload = yaml.safe_load(path.read_text())
    edit(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _declaration(variable_id: str, scope: str = "agent", **extra: Any) -> dict[str, Any]:
    declaration: dict[str, Any] = {
        "id": variable_id,
        "scope": scope,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "initial_value": 0.25,
        "bounds": None,
    }
    declaration.update(extra)
    return declaration


def _write(variable_id: str, expression: str, *, composition: str = "additive_delta") -> dict[str, Any]:
    return {
        "variable_id": variable_id,
        "expression": expression,
        "condition": None,
        "composition": composition,
        "phase": "after_completions",
        "priority": 0,
        "clamp": None,
        "telemetry_label": f"w_{variable_id}",
    }


def _declare(pack: Path, *declarations: dict[str, Any]) -> None:
    append_members(pack, declarations)


def _set_advance_writes(pack: Path, writes: list[dict[str, Any]]) -> None:
    def edit(payload: dict[str, Any]) -> None:
        advance = next(a for a in payload["actions"]["custom_actions"] if a["name"] == "ADVANCE")
        advance["writes"] = writes

    _edit_yaml(pack / "actions.yaml", edit)


def _line_of(path: Path, needle: str) -> int:
    return next(number for number, line in enumerate(path.read_text().splitlines(), start=1) if needle in line)


def _assert_refused_as_a_duplicate(pack: Path, refusal: CompilationError, scope: str) -> None:
    locations = [
        f"{path}:{number}"
        for path in (pack / "groups.yaml", pack / "variables.yaml")
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if f"id: {METER}" in line
    ]
    assert len(locations) == 2
    message = str(refusal)
    duplicate = f"agent:{METER}" if scope == "agent" else METER
    assert "Duplicate" in message and repr(duplicate) in message
    assert all(location in message for location in locations), message


@pytest.mark.parametrize("scope", ["agent", "global"])
def test_a_second_variable_with_a_meters_id_refuses_citing_both_declarations(tmp_path: Path, scope: str) -> None:
    pack = _pack(tmp_path, f"collide_{scope}")
    _declare(pack, _declaration(METER, scope=scope, readable_by=["engine"]))
    _set_advance_writes(pack, [_write("public_state", METER, composition="overwrite")])

    with pytest.raises(CompilationError) as refusal:
        _compile(pack)
    _assert_refused_as_a_duplicate(pack, refusal.value, scope)


def test_the_retired_meter_spelling_in_a_vtc_expression_refuses_naming_the_bare_id(tmp_path: Path) -> None:
    """One spelling: a meter is read by its bare id; ``bar.<id>`` refuses, naming it."""
    pack = _pack(tmp_path, "bar_meter_vtc")
    _set_advance_writes(pack, [_write("public_state", f"bar.{METER}", composition="overwrite")])
    with pytest.raises(CompilationError, match=f"write '{METER}'"):
        _compile(pack)


def test_the_bare_meter_id_in_a_vtc_expression_reads_the_meter(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "meter_vtc")
    _set_advance_writes(pack, [_write("public_state", METER, composition="overwrite")])

    universe = _compile(pack)
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=("first", "second"))
    step("ADVANCE")

    # The write phase (after_completions) precedes passive depletion in the
    # same tick, so the copied value is the meter's initial 1.0, not the
    # post-depletion 0.99 and not the variable's own initial.
    assert env.vfs_registry.get("public_state", reader="engine").tolist() == [1.0, 1.0]
    assert env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns[METER]].tolist() == pytest.approx([0.99, 0.99])


def test_item_variable_named_like_a_meter_is_a_separate_namespace(tmp_path: Path) -> None:
    """Item variables are profile-qualified and live in item storage; they never meet the meters.

    Uses ``trial_k_cold`` because the witness pack declares no item profile.
    """
    source = WITNESS.parent / "trial_k_cold"
    pack = tmp_path / "item_scope_meter_name"
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    _declare(
        pack,
        _declaration(
            METER,
            scope="item",
            item_profile="coat",
            readable_by=["engine", "agent"],
            bounds=None,
            initial_value=0.6,
        ),
    )

    UniverseCompiler().compile(pack, use_cache=False)
