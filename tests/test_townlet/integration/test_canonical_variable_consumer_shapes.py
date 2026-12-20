"""Authored variable consumers honor actual evaluator and reward tensor shapes."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import terminal_pay_terms
from tests.test_townlet.helpers.group_declarations import write_roster
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LEVEL = "L0_simple"


def _pack(tmp_path: Path, declaration: dict) -> Path:
    pack = tmp_path / "world"
    shutil.copytree(Path("configs/simple"), pack)
    path = pack / "variables.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["variables"]["declarations"] = write_roster(pack, [declaration], retain_meters=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return pack


def _declaration(scope: str, variable_type: str, initial: float | bool, expression: str | None = None) -> dict:
    declaration = {
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "id": "signal",
        "scope": scope,
        "type": variable_type,
        "lifetime": "episode",
        "expression": None,
        "exposed_to": [],
        "bounds": None,
        "initial_value": initial,
    }
    if expression is not None:
        declaration["expression"] = expression
    return declaration


@pytest.mark.parametrize(
    ("scope", "variable_type", "expression", "expected"),
    [
        ("global", "scalar", "sum(2.0, 4.0)", 6.0),
        ("global", "scalar", "argmin(2.0, 4.0)", 0.0),
        ("global", "bool", "any(true, false)", True),
        ("agent", "scalar", "mean(energy, health)", 0.9925),
        ("agent", "scalar", "argmax(energy, health)", 1.0),
        ("agent", "bool", "all(energy > 0.5, health > 0.5)", True),
        ("agent", "scalar", "count_where(energy > 0.5, health > 0.5)", 2.0),
        ("agent", "bool", "threshold(0.5, energy, 0.9)", False),
        ("agent", "scalar", "where(energy > 0.5, 1.0, 0.0)", 1.0),
        # A stacked function joins a literal with a per-agent argument (the runtime broadcasts;
        # the shape proof derives the join from the registry's shape rule, re-review A3).
        ("agent", "scalar", "mean(energy, 3.0)", 1.995),
        ("agent", "scalar", "argmax(energy, 3.0)", 1.0),
        ("agent", "bool", "all(energy > 0.5, true)", True),
    ],
)
def test_expression_functions_produce_declared_state_shape(
    tmp_path: Path, scope: str, variable_type: str, expression: str, expected: float | bool
) -> None:
    initial = False if variable_type == "bool" else 0.0
    pack = _pack(tmp_path, _declaration(scope, variable_type, initial, expression))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=("first", "second"))
    step("WAIT")
    actual = env.vfs_registry.get("signal", reader="engine")
    assert actual.shape == (2,)  # a global holds one row per world (S1), an agent variable one per agent
    assert torch.allclose(actual, torch.full_like(actual, expected))


@pytest.mark.parametrize(
    ("scope", "variable_type", "expression", "reason"),
    [
        # A meter is per-agent state; a global expression reading it is refused as a widening.
        ("global", "scalar", "energy", "cannot widen to per-agent state"),
        ("global", "scalar", "mean(energy, health)", "cannot widen to per-agent state"),
        ("global", "scalar", "argmin(energy, health)", "cannot widen to per-agent state"),
        ("agent", "scalar", "3.0", "shape"),
    ],
)
def test_incompatible_function_shapes_refuse_before_execution(
    tmp_path: Path, scope: str, variable_type: str, expression: str, reason: str
) -> None:
    initial = False if variable_type == "bool" else 0.0
    pack = _pack(tmp_path, _declaration(scope, variable_type, initial, expression))
    with pytest.raises(CompilationError, match=reason) as error:
        UniverseCompiler().compile(pack, use_cache=False)
    source = "groups.yaml" if scope == "agent" else "variables.yaml"
    assert f"{source}:" in str(error.value)


@pytest.mark.parametrize("scope", ["global", "agent"])
@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize("consumer", ["gate", "weighted"])
def test_boolean_state_has_numeric_reward_consumer_semantics(tmp_path: Path, scope: str, value: bool, consumer: str) -> None:
    pack = _pack(tmp_path, _declaration(scope, "bool", value))
    path = pack / "levels" / LEVEL / "drive.yaml"
    payload = yaml.safe_load(path.read_text())
    drive = payload["drive"]
    learner_path = path.with_name("learner.yaml")
    config = yaml.safe_load(learner_path.read_text())
    config["learner"]["intrinsic"] = {"strategy": "none"}
    learner_path.write_text(yaml.safe_dump(config))
    drive["shaping"] = []
    if consumer == "gate":
        drive["extrinsic"] = [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "signal",
                "kind": "step",
                "when": "true",
                "value": "1.0 * where(signal, 2.0, 0.25)",
            }
        ]
        expected = 2.0 if value else 0.25
    else:
        drive["extrinsic"] = [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "signal",
                "kind": "step",
                "when": "true",
                "value": "0.0 + 0.5 * where(signal, 1.0, 0.0)",
            }
        ]
        expected = 0.5 if value else 0.0
    drive["extrinsic"] += terminal_pay_terms(pack / "levels" / LEVEL)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    _, step = start_named_action_episode(universe, level=LEVEL, worlds=("first", "second"))
    result = step("WAIT")
    rewards = result.rewards
    assert rewards.shape == (2,)
    assert rewards.dtype == torch.float32
    assert torch.allclose(rewards, torch.full((2,), expected))
    assert torch.allclose(result.info["reward_components"]["extrinsic"], rewards.double())
