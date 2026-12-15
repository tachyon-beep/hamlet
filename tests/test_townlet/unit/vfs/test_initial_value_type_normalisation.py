"""An initial value is identified by its declared type, not by how the YAML spelled it.

`initial_value: 1` and `initial_value: 1.0` on a scalar are the same world: both are stored as
float32 1.0. The hashes that gate resume (`variables_hash`, `variable_schema_hash`,
`vfs_hash`) must therefore agree on them, as they must for `[1, 2]` and `[1.0, 2.0]` on an
integer vector or `-1` and `-1.0` on a reference. The declaration normalises the literal to
its declared type at validation, so every consumer, the hashes included, reads one value.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from townlet.config.variables_config import VariableDeclaration
from townlet.universe.compiler import UniverseCompiler

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"


def _declaration(variable_id: str, variable_type: str, initial_value: Any, **extra: Any) -> dict[str, Any]:
    declaration: dict[str, Any] = {
        "id": variable_id,
        "scope": "agent",
        "type": variable_type,
        "lifetime": "episode",
        "expression": None,
        "semantic_type": "custom",
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": initial_value,
    }
    declaration.update(extra)
    return declaration


def _spellings(integral: bool) -> list[dict[str, Any]]:
    """The same declarations, spelled with integer or with float literals."""

    def number(value: int) -> int | float:
        return value if integral else float(value)

    return [
        _declaration("spelled_scalar", "scalar", number(1)),
        _declaration("spelled_ivec", "vec2i", [number(1), number(2)]),
        _declaration("spelled_fvec", "vec2f", [number(3), number(4)]),
        _declaration("spelled_ref", "effect_ref", number(-1)),
        _declaration("spelled_tensor", "tensor1d", [number(5), number(6)], shape=[2]),
    ]


def _compile_with(tmp_path: Path, name: str, declarations: list[dict[str, Any]]):
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled", "*.msgpack"))
    path = pack / "variables.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["variables"]["declarations"].extend(declarations)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return UniverseCompiler().compile(pack, use_cache=False)


def test_integer_and_float_spellings_give_one_identity(tmp_path: Path) -> None:
    as_int = _compile_with(tmp_path, "as_int", _spellings(integral=True))
    as_float = _compile_with(tmp_path, "as_float", _spellings(integral=False))

    assert as_int.variables_hash == as_float.variables_hash
    int_level, float_level = as_int.get_level(LEVEL), as_float.get_level(LEVEL)
    assert int_level.variable_schema_hash == float_level.variable_schema_hash
    assert int_level.vfs_hash == float_level.vfs_hash


@pytest.mark.parametrize(
    ("variable_type", "authored", "expected", "extra"),
    [
        ("scalar", 1, 1.0, {}),
        ("vec2i", [1.0, 2.0], [1, 2], {}),
        ("vecNi", [3.0], [3], {"dims": 1}),
        ("vec3f", [1, 2, 3], [1.0, 2.0, 3.0], {}),
        ("tensor2d", [[1, 0], [0, 1]], [[1.0, 0.0], [0.0, 1.0]], {"shape": [2, 2]}),
        ("effect_ref", -1.0, -1, {}),
        ("affordance_ref", 2.0, 2, {}),
    ],
)
def test_literal_takes_its_declared_type(variable_type: str, authored: Any, expected: Any, extra: dict[str, Any]) -> None:
    declaration = VariableDeclaration.model_validate(_declaration("v", variable_type, authored, **extra))

    assert declaration.initial_value == expected
    assert repr(declaration.initial_value) == repr(expected)


def test_per_affordance_literal_takes_the_scalar_type() -> None:
    declaration = VariableDeclaration.model_validate(_declaration("stock", "scalar", {"Bed": 3, "Job": 0.5}, scope="affordance"))

    assert declaration.initial_value == {"Bed": 3.0, "Job": 0.5}
    assert all(type(value) is float for value in declaration.initial_value.values())


def test_bool_and_null_literals_are_unchanged() -> None:
    assert VariableDeclaration.model_validate(_declaration("flag", "bool", True)).initial_value is True
    assert VariableDeclaration.model_validate(_declaration("ref", "effect_ref", None)).initial_value is None
