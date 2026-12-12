"""Integration tests for VFS runtime evaluation."""

import shutil
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.evaluator import VFSEvaluator


def test_vfs_expressions_evaluated_at_runtime():
    """VFS expressions should be evaluated during environment step."""
    # Setup: Compile universe with VFS profiles
    config_dir = Path(__file__).parent.parent.parent.parent / "configs" / "test" / "effects_smoke"

    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, primary_level="L0_effects", use_cache=False)

    # Create environment
    env, step = start_vector_action_episode(compiled, level="L0_effects", worlds=("a", "b", "c", "d"))

    # Exercise: Step environment
    step(torch.full((4,), env.action_ids["WAIT"]))

    # Verify: VFS variables should be in registry and updated
    # (day_count should increment each step if expression is "day_count + 1")
    assert hasattr(env, "vfs_registry")
    # Check that global VFS variables exist
    assert "day_count" in env.vfs_registry._storage or "day_count" in env.vfs_registry.variables


def test_mark_and_sweep_evaluates_unexposed_authored_expressions(tmp_path):
    """Expressions execute because they are state, independently of observation exposure."""
    config_dir = tmp_path / "world"
    shutil.copytree("configs/test/effects_smoke", config_dir)
    variables_path = config_dir / "variables.yaml"
    variables = yaml.safe_load(variables_path.read_text())
    day_count = next(variable for variable in variables["variables"]["declarations"] if variable["id"] == "day_count")
    day_count["expression"] = "tick"
    assert day_count["exposed_to"] == []
    variables_path.write_text(yaml.safe_dump(variables))

    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, primary_level="L0_effects", use_cache=False)

    # Track which variables are evaluated
    evaluated_vars = []
    original_evaluate = VFSEvaluator.evaluate_global_profile

    def track_evaluation(self, profile, vfs_state, marks=None, device=None, **kwargs):
        """Track which variables are evaluated."""
        result = original_evaluate(self, profile, vfs_state, marks, device, **kwargs)
        if profile is compiled.compiled_vfs_profiles.global_profile:
            evaluated_vars.extend(result.keys())
        return result

    with patch.object(VFSEvaluator, "evaluate_global_profile", track_evaluation):
        # Create environment
        env, step = start_vector_action_episode(compiled, level="L0_effects", worlds=("a", "b", "c", "d"))

        # Exercise: Step environment
        evaluated_vars.clear()  # Clear any evaluation from reset
        step(torch.full((4,), env.action_ids["WAIT"]))

    assert compiled.vfs_evaluation_marks is not None
    assert compiled.vfs_evaluation_marks["global"] == {"day_count"}
    assert set(evaluated_vars) == {"day_count"}


def test_vfs_expression_dependency_chain():
    """VFS variables with complex dependency chains should evaluate correctly.

    Tests:
    - Multi-level dependencies (a → b → c)
    - Expression reuse across variables
    - Marked expressions pull their static inputs at the current runtime value
    """
    # Setup: Use vfs_dependency_chain which has dependency chains
    config_dir = Path(__file__).parent.parent.parent.parent / "configs" / "test" / "vfs_dependency_chain"

    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, primary_level="L0_deps", use_cache=False)

    # Create environment
    env, step = start_vector_action_episode(compiled, level="L0_deps", worlds=("a", "b", "c", "d"))

    # Exercise: Reset and step environment
    step(torch.full((4,), env.action_ids["WAIT"]))

    # Verify: Registry exists and has variables
    assert hasattr(env, "vfs_registry")

    # Verify values: a = 10 (initial_value), b = a + 5 = 15, c = b * 2 = 30
    assert "a" in env.vfs_registry._storage, "Variable 'a' not found in registry"
    assert "b" in env.vfs_registry._storage, "Variable 'b' not found in registry"
    assert "c" in env.vfs_registry._storage, "Variable 'c' not found in registry"

    a_value = env.vfs_registry._storage["a"]
    b_value = env.vfs_registry._storage["b"]
    c_value = env.vfs_registry._storage["c"]

    # Global VFS variables hold one value per world (S1: shape [num_worlds])
    assert torch.all(a_value == 10.0), f"Expected a=10.0, got {a_value}"
    assert torch.all(b_value == 15.0), f"Expected b=15.0, got {b_value}"
    assert torch.all(c_value == 30.0), f"Expected c=30.0, got {c_value}"


def test_vfs_expressions_access_bars(tmp_path):
    """Authored actions set different energy values in four worlds; the expression follows each successor."""
    pack = tmp_path / "bars"
    shutil.copytree("configs/test/vfs_bar_access", pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "actions.yaml"
    doc = yaml.safe_load(path.read_text())
    for name, value in (("ENERGIZE", 0.8), ("DEPLETE", 0.2)):
        doc["actions"]["custom_actions"].append(
            dict(
                name=name,
                description="Set the acting world's energy",
                when="true",
                commands=[],
                writes=[
                    dict(
                        variable_id="energy",
                        expression=str(value),
                        condition=None,
                        composition="overwrite",
                        phase="after_interactions",
                        priority=0,
                        clamp=None,
                        telemetry_label="set_energy",
                    )
                ],
            )
        )
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    curriculum_path = pack / "levels/L0_bars/curriculum.yaml"
    curriculum = yaml.safe_load(curriculum_path.read_text())
    curriculum["curriculum"]["enabled_actions"]["custom"].extend(["ENERGIZE", "DEPLETE"])
    curriculum_path.write_text(yaml.safe_dump(curriculum, sort_keys=False))
    compiled = UniverseCompiler().compile(pack, primary_level="L0_bars", use_cache=False)
    env, step = start_vector_action_episode(compiled, level="L0_bars", worlds=("a", "b", "c", "d"))
    high, low = env.action_ids["ENERGIZE"], env.action_ids["DEPLETE"]
    for actions in ((high,) * 4, (low,) * 4, (low, high, low, high)):
        step(torch.tensor(actions))
        flags = env.vfs_registry.get("low_energy_flag", reader="engine")
        assert flags.dtype == torch.bool and flags.shape == (4,)
        assert flags.tolist() == [action == low for action in actions]
        assert torch.equal(flags, env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]] < 0.3)
