"""Arithmetic compositions into a `bool` target refuse at compile.

An `additive_delta` or `multiplicative_modifier` write on a `bool` variable compiled green and then
raised at the first `step()` (a dtype error for the sum, `torch.iinfo` for the product). A truth
value has no sum or product, so both refuse at compile with `[VTC-WRITE-TYPE]`, for rule writes and
action writes alike. `min` and `max` are `and` and `or` on a truth value and keep compiling and
running, as does `overwrite`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from tests.test_townlet.unit.vfs.test_wp12_write_shapes import LEVEL, _action_write, _compile, _declaration, _pack, _refusal, _rule


def _flag() -> list[dict[str, Any]]:
    return [_declaration("flag", "agent", type="bool", initial_value=False)]


def _bool_pack(tmp_path: Path, path: str, composition: str) -> Path:
    if path == "rule":
        rule = _rule("r", "flag", "true")
        rule["writes"][0]["composition"] = composition
        return _pack(tmp_path, f"{path}_{composition}", declarations=_flag(), rules=[rule])
    write = _action_write("flag", "true")
    write["composition"] = composition
    return _pack(tmp_path, f"{path}_{composition}", declarations=_flag(), action_write=write)


@pytest.mark.parametrize("path", ["rule", "action"])
@pytest.mark.parametrize("composition", ["additive_delta", "multiplicative_modifier"])
def test_arithmetic_composition_into_a_bool_refuses_at_compile(tmp_path: Path, path: str, composition: str) -> None:
    message = _refusal(_bool_pack(tmp_path, path, composition))

    assert "[VTC-WRITE-TYPE]" in message, message
    assert f"{'rules' if path == 'rule' else 'actions'}.yaml:" in message, message
    assert f"composes '{composition}' into bool 'flag'" in message, message


@pytest.mark.parametrize("path", ["rule", "action"])
@pytest.mark.parametrize(("composition", "expected"), [("min", False), ("max", True), ("overwrite", True)])
def test_logical_compositions_into_a_bool_still_run(tmp_path: Path, path: str, composition: str, expected: bool) -> None:
    env, step = start_named_action_episode(_compile(_bool_pack(tmp_path, path, composition)), level=LEVEL, worlds=("only",))
    step("ADVANCE")

    assert env.vfs_registry.get("flag", reader="engine").tolist() == [expected]
