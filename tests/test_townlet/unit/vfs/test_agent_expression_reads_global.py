"""V7 (review-2026-10-24 F8, probe2 A `expr_agent_reads_global`): agent expressions read globals.

The runtime evaluates the global profile before the agent profile and hands the agent
profile the registry state, so a global is an input of an agent expression by bare name.
The reverse direction is scope widening and refuses at compile.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import copy_config_pack
from tests.test_townlet.helpers.expression import evaluate_profile
from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode, walk_to_affordances
from townlet.config.variables_config import VariablesConfig
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.vfs import VFSCompiler
from townlet.universe.errors import CompilationError
from townlet.vfs.evaluator import VFSEvaluator

PACK = Path("configs/static_epistemic_access")
LEVEL = "L0_simple"


def _declaration(identifier: str, *, scope: str, expression: str | None = None, writable: bool = True, **extra) -> dict:
    payload = {
        "id": identifier,
        "scope": scope,
        "type": extra.pop("type", "scalar"),
        "lifetime": "episode",
        "semantic_type": "custom",
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"] if writable else [],
        "exposed_to": [],
        "bounds": None,
        "initial_value": extra.pop("initial_value", 0.0),
        **extra,
    }
    if expression is not None:
        payload["expression"] = expression
    return payload


def _pack_with(tmp_path: Path, declarations: list[dict]) -> Path:
    pack = copy_config_pack(PACK, tmp_path)
    path = pack / "variables.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["variables"]["declarations"].extend(declarations)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return pack


def _episode(pack: Path):
    universe = UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=("first", "second"))
    return universe, env, step


def test_agent_expression_compiles_against_a_global_and_tracks_engine_writes(tmp_path: Path):
    """probe2 A `expr_agent_reads_global`, plus the tracking half over an engine-writable global."""
    pack = _pack_with(
        tmp_path,
        [
            _declaration("scale", scope="global", initial_value=0.5),
            _declaration("scaled", scope="agent", expression="public_state * scale"),
            _declaration("scaled_immutable", scope="agent", expression="public_state * immutable_scale"),
        ],
    )
    path = pack / "levels" / LEVEL / "affordances.yaml"
    data = yaml.safe_load(path.read_text())
    values = {"SLEEP": "2.0", "WORK": "3.0"}
    for affordance in data["affordances"]["affordances"]:
        if affordance["name"] in values:
            affordance["interactions"]["on_start"].append({"modify": "scale", "value": values[affordance["name"]]})
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    universe = UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("first", "second"))
    advance = torch.full((2,), env.action_ids["ADVANCE"])
    assert {"scaled", "scaled_immutable"} <= universe.vfs_evaluation_marks["agent"]

    step(advance)  # public_state 0 -> 1 per agent
    assert torch.equal(env.vfs_registry.get("scaled", reader="engine"), torch.tensor([0.5, 0.5]))
    assert torch.equal(env.vfs_registry.get("scaled_immutable", reader="engine"), torch.tensor([0.5, 0.5]))

    walk_to_affordances(env, step, ("SLEEP", "WORK"))
    step(torch.full((2,), env.action_ids["INTERACT"]))
    assert env.vfs_registry.get("scale", reader="engine").tolist() == [2.0, 3.0]
    step(advance)  # public_state 1 -> 2 per agent, each read against its own world's global
    assert torch.equal(env.vfs_registry.get("scaled", reader="engine"), torch.tensor([4.0, 6.0]))
    assert torch.equal(env.vfs_registry.get("scaled_immutable", reader="engine"), torch.tensor([1.0, 1.0]))


def test_global_expression_reading_an_agent_variable_refuses_at_compile(tmp_path: Path):
    """probe2 A `expr_global_reads_agent`: scope widening refuses by name, not as 'not found'."""
    pack = _pack_with(tmp_path, [_declaration("gb", scope="global", expression="public_state * 2.0")])
    with pytest.raises(CompilationError, match="cannot widen to per-agent state") as caught:
        UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    assert "gb" in str(caught.value) and "'public_state' names the variable 'public_state', declared scope 'agent'" in str(caught.value)


def test_agent_expression_over_a_global_expression_reads_the_same_tick_value(tmp_path: Path):
    """The motivating case: `is_night: day_phase > 0.5` where the clock is itself a global expression."""
    pack = _pack_with(
        tmp_path,
        [
            _declaration("clock", scope="global", expression="tick * 1.0"),
            _declaration("clock_seen", scope="agent", expression="clock + 0.0 * public_state"),
        ],
    )
    _, env, step = _episode(pack)
    for _ in range(3):
        step("ADVANCE")
        clock = env.vfs_registry.get("clock", reader="engine")
        assert torch.equal(env.vfs_registry.get("clock_seen", reader="engine"), clock.expand(env.num_agents))


def test_evaluator_feeds_global_outputs_to_the_agent_profile_in_order():
    """The evaluator needs no change: globals ride in `vfs_state`, so evaluating the global
    profile first and handing its outputs on makes the agent profile read this tick's value."""
    config = VariablesConfig(
        version="1.0",
        traits={},
        item_profiles=[],
        declarations=[
            _declaration("clock", scope="global", expression="tick * 1.0"),
            _declaration("is_night", scope="agent", type="bool", initial_value=False, expression="clock > 0.5 and energy >= 0.0"),
            _declaration("energy", scope="agent", initial_value=1.0),  # a meter is an agent variable
        ],
    )
    compiler = VFSCompiler()
    from townlet.vfs.namespace import AGENT_EXPRESSION, GLOBAL_EXPRESSION, Namespace
    from townlet.world.expression.checked import Origin, check_expr

    namespace = Namespace(variables=[(v.id, v.scope, v.type, tuple(v.shape or ())) for v in config.declarations], item_profiles={})
    checked = {}
    for i, v in enumerate(config.declarations):
        if v.expression is None:
            continue
        key = f"variables:declarations[{i}].expression"
        context = GLOBAL_EXPRESSION if v.scope == "global" else AGENT_EXPRESSION
        checked[key] = check_expr(v.expression, Origin.synthetic("<test>", key), context, namespace)
    profiles = compiler.compile_profiles(config, checked)
    marks = compiler.derive_evaluation_marks(config)
    assert marks == {"global": {"clock"}, "agent": {"is_night"}}
    assert profiles.global_profile is not None and profiles.agent_profile is not None

    evaluator = VFSEvaluator(history_spec=None)
    bars = {"energy": torch.tensor([1.0, 1.0])}
    for tick, expected in ((0.0, False), (1.0, True)):
        state = {
            "tick": torch.full((2,), tick, dtype=torch.float32),
            "clock": torch.full((2,), -1.0),
            "is_night": torch.tensor([False, False]),
        }
        state.update(evaluate_profile(evaluator, profiles.global_profile, bars, state, marks=marks["global"]))
        assert state["clock"].tolist() == [tick, tick]
        agent_values = evaluate_profile(evaluator, profiles.agent_profile, bars, state, marks=marks["agent"])
        assert torch.equal(agent_values["is_night"], torch.tensor([expected, expected]))
