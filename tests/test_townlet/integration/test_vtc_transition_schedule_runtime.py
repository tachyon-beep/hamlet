"""Runtime checks for compiled VTC transition schedules."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LEVEL_NAME = "L5_multi_agent"


def _copy_l5_pack(tmp_path: Path, name: str) -> Path:
    """L5 plus one rule-writable agent-scope variable, ``reputation`` (initial 0.5)."""
    target = tmp_path / name
    shutil.copytree(Path("configs") / LEVEL_NAME, target, ignore=shutil.ignore_patterns(".compiled"))
    variables_path = target / "variables.yaml"
    payload = yaml.safe_load(variables_path.read_text())
    payload["variables"]["declarations"].append(
        {
            "id": "reputation",
            "scope": "agent",
            "type": "scalar",
            "lifetime": "episode",
            "expression": None,
            "semantic_type": "custom",
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": 0.5,
        }
    )
    variables_path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return target


def _write_transition_rule(config_dir: Path, *, variable_id: str = "reputation", delta: float = 0.1) -> None:
    payload = {
        "version": "1.0",
        "rules": [
            {
                "id": "constant_reputation_delta",
                "priority": None,
                "phase": "after_effects",
                "condition": None,
                "writes": [
                    {
                        "variable_id": variable_id,
                        "phase": None,
                        "priority": None,
                        "telemetry_label": "reputation_delta",
                        "expression": str(delta),
                        "composition": "additive_delta",
                        "condition": None,
                        "clamp": [0.0, 1.0],
                    }
                ],
            }
        ],
    }
    append_rules(config_dir, payload["rules"])


def test_transition_rules_are_config_driven_runtime_transitions(tmp_path: Path) -> None:
    baseline_dir = _copy_l5_pack(tmp_path, "baseline")
    social_dir = _copy_l5_pack(tmp_path, "social")
    _write_transition_rule(social_dir, delta=0.1)

    compiler = UniverseCompiler()
    baseline = compiler.compile(baseline_dir, use_cache=False)
    social = compiler.compile(social_dir, use_cache=False)
    baseline_level = baseline.get_level(LEVEL_NAME)
    social_level = social.get_level(LEVEL_NAME)

    assert baseline_level.transition_graph_hash != social_level.transition_graph_hash
    assert baseline_level.vfs_hash != social_level.vfs_hash
    baseline_rules = [rule.rule_id for rule in baseline_level.transition_schedule.transition_rule_program.rules]
    social_rules = [rule.rule_id for rule in social_level.transition_schedule.transition_rule_program.rules]
    assert social_rules == [*baseline_rules, "constant_reputation_delta"]

    worlds = ("north", "central", "south")
    baseline_env, base_step = start_named_action_episode(baseline, level=LEVEL_NAME, worlds=worlds)
    social_env, social_step = start_named_action_episode(social, level=LEVEL_NAME, worlds=worlds)

    assert baseline_env.__class__ is social_env.__class__
    assert torch.allclose(baseline_env.vfs_registry.get("reputation", reader="engine"), torch.full((3,), 0.5))
    assert torch.allclose(social_env.vfs_registry.get("reputation", reader="engine"), torch.full((3,), 0.5))

    base_step("WAIT")
    social_step("WAIT")

    assert torch.allclose(baseline_env.vfs_registry.get("reputation", reader="engine"), torch.full((3,), 0.5))
    assert torch.allclose(social_env.vfs_registry.get("reputation", reader="engine"), torch.full((3,), 0.6))


def test_transition_rules_typo_key_fails_at_load_not_silently(tmp_path: Path) -> None:
    """A typo'd write key must fail at config load; the raw-dict path used to
    silently drop it, turning a conditional rule unconditional."""
    config_dir = _copy_l5_pack(tmp_path, "typo-key")
    payload = {
        "version": "1.0",
        "rules": [
            {
                "id": "constant_reputation_delta",
                "priority": None,
                "phase": "after_effects",
                "condition": None,
                "writes": [
                    {
                        "variable_id": "reputation",
                        "phase": None,
                        "priority": None,
                        "telemetry_label": "reputation_delta",
                        "expression": "0.1",
                        "composition": "additive_delta",
                        "clamp": [0.0, 1.0],
                        "condtion": "reputation > 0.5",
                    }
                ],
            }
        ],
    }
    (config_dir / "rules.yaml").write_text(yaml.safe_dump({"rules": payload}, sort_keys=False))

    with pytest.raises(Exception, match="condtion"):
        UniverseCompiler().compile(config_dir, use_cache=False)


def test_transition_rules_missing_version_fails_at_load(tmp_path: Path) -> None:
    config_dir = _copy_l5_pack(tmp_path, "missing-version")
    payload = {
        "rules": [],
    }
    (config_dir / "rules.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))

    with pytest.raises(Exception, match="version"):
        UniverseCompiler().compile(config_dir, use_cache=False)


def test_transition_rules_fail_loudly_for_unknown_targets(tmp_path: Path) -> None:
    config_dir = _copy_l5_pack(tmp_path, "missing-target")
    _write_transition_rule(config_dir, variable_id="missing_social_variable")

    with pytest.raises(CompilationError, match="the write target 'missing_social_variable' names no variable") as refusal:
        UniverseCompiler().compile(config_dir, use_cache=False)
    (issue,) = refusal.value.issues
    assert issue.location is not None and "rules.yaml" in issue.location


def test_environment_runtime_does_not_embed_social_domain_semantics() -> None:
    source = Path("src/townlet/environment/vectorized_env.py").read_text()

    forbidden_tokens = (
        "social_residue",
        "trust",
        "obligation",
        "reputation",
        "norm_legitimacy",
        "faction",
        "institution",
    )
    for token in forbidden_tokens:
        assert token not in source
