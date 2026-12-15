"""The ``rules`` declaration: a level family with a pack default.

A pack-scope ``rules`` declaration applies to every level that does not declare its own; a
level's declaration replaces the pack's whole, with no key or rule merge. The deleted
``transition_rules`` wrapper is an unknown declaration, not an alias.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.universe.raw_configs_v21 import RawConfigsV21

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
WITNESS = CONFIGS / "static_epistemic_access"
LEVEL = "L0_simple"


def _rule(rule_id: str, amount: float) -> dict:
    return {
        "id": rule_id,
        "priority": None,
        "phase": "after_effects",
        "condition": None,
        "writes": [
            {
                "variable_id": "public_state",
                "expression": str(amount),
                "composition": "additive_delta",
                "condition": None,
                "clamp": None,
                "phase": None,
                "priority": None,
                "telemetry_label": None,
            }
        ],
    }


def _declaration(*rules: dict) -> str:
    return yaml.safe_dump({"rules": {"version": "1.0", "rules": list(rules)}}, sort_keys=False)


def _witness(tmp_path: Path, name: str) -> Path:
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    # The witness level declares its own rules (its meters' dynamics); each test places them itself.
    (pack / "levels" / LEVEL / "rules.yaml").unlink()
    return pack


def _public_state_after_wait(pack: Path) -> float:
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=("witness",))
    before = env.vfs_registry.get("public_state", reader="engine").item()
    step("WAIT")
    return env.vfs_registry.get("public_state", reader="engine").item() - before


def _rule_ids(pack: Path, level: str) -> tuple[str, ...]:
    universe = UniverseCompiler().compile(pack, use_cache=False)
    return tuple(rule.rule_id for rule in universe.get_level(level).transition_schedule.transition_rule_program.rules)


def test_a_pack_scope_rules_declaration_applies_to_a_level_without_its_own(tmp_path: Path) -> None:
    pack = _witness(tmp_path, "pack_only")
    (pack / "rules.yaml").write_text(_declaration(_rule("pack_bump", 1.0)))
    assert _public_state_after_wait(pack) == 1.0


def test_a_level_rules_declaration_replaces_the_packs_whole(tmp_path: Path) -> None:
    pack = _witness(tmp_path, "level_replaces")
    (pack / "rules.yaml").write_text(_declaration(_rule("pack_bump", 1.0), _rule("shared_id", 100.0)))
    (pack / "levels" / LEVEL / "rules.yaml").write_text(_declaration(_rule("shared_id", 10.0)))
    # Neither the pack's other rule nor the pack's rule of the same id survives: no merge.
    assert _rule_ids(pack, LEVEL) == ("shared_id",)
    assert _public_state_after_wait(pack) == 10.0


def test_each_level_takes_its_own_rules_or_the_packs(tmp_path: Path) -> None:
    pack = tmp_path / "curriculum"
    shutil.copytree(CONFIGS / "default_curriculum", pack, ignore=shutil.ignore_patterns(".compiled"))
    bump = _rule("pack_rest", 1.0)
    bump["writes"][0]["variable_id"] = "energy"
    own = _rule("level_rest", 1.0)
    own["writes"][0]["variable_id"] = "energy"
    (pack / "rules.yaml").write_text(_declaration(bump))
    (pack / "levels" / "L0_0_minimal" / "rules.yaml").write_text(_declaration(own))
    assert _rule_ids(pack, "L1_full_observability") == ("pack_rest",)
    assert _rule_ids(pack, "L0_0_minimal") == ("level_rest",)


def test_the_level_rules_hash_follows_the_effective_declaration(tmp_path: Path) -> None:
    pack = _witness(tmp_path, "hashes")
    (pack / "rules.yaml").write_text(_declaration(_rule("bump", 1.0)))
    pack_default = UniverseCompiler().compile(pack, use_cache=False)
    (pack / "levels" / LEVEL / "rules.yaml").write_text(_declaration(_rule("bump", 2.0)))
    replaced = UniverseCompiler().compile(pack, use_cache=False)
    before = pack_default.get_level(LEVEL).family_hashes["rules_hash"]
    after = replaced.get_level(LEVEL).family_hashes["rules_hash"]
    assert before is not None and after is not None and before != after
    assert "rules_hash" not in pack_default.family_hashes


def test_the_transition_rules_wrapper_refuses_as_an_unknown_declaration(tmp_path: Path) -> None:
    pack = _witness(tmp_path, "old_wrapper")
    (pack / "transition_rules.yaml").write_text(
        yaml.safe_dump({"transition_rules": {"version": "1.0", "transition_rules": [_rule("bump", 1.0)]}}, sort_keys=False)
    )
    with pytest.raises(CompilationError) as refusal:
        RawConfigsV21.from_experiment_dir(pack)
    (issue,) = refusal.value.issues
    assert issue.code == ErrorCode.DECLARATION_UNKNOWN
    assert "transition_rules" in issue.message
    assert "rules" in issue.message.split("Use a wrapper key:")[1]
    assert issue.location == f"{pack / 'transition_rules.yaml'}:1"
