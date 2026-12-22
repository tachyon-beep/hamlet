"""The documented starting limits, for tests that build a scheduler or an effects declaration."""

from pathlib import Path
from typing import Final

import yaml

from townlet.effects.limits import DeclaredLimit, ExecutionLimits

#: What docs/config-schemas/effects.md#execution-limits and every starter pack declare.
STARTING_LIMITS: Final = {
    "max_work_per_world_tick": 100_000,
    "max_pending_per_world": 10_000,
    "max_delay_ticks": 1_000,
    "max_cascade_depth": 10,
}


def declared_limits(**changes: int) -> ExecutionLimits:
    """Resolved limits as a compiled level carries them, with ``changes`` by declared name."""
    values = STARTING_LIMITS | changes
    assert values.keys() == STARTING_LIMITS.keys()
    return ExecutionLimits(**{name: DeclaredLimit(name, value, "effects.yaml:1") for name, value in values.items()})


def declare_no_effects(pack: Path) -> None:
    """Replace the pack's effects with an empty catalog. Its other command programs keep their limits."""
    declaration = {"version": "1.0", "traits": {}, "execution_limits": STARTING_LIMITS, "effect_definitions": []}
    (pack / "effects.yaml").write_text(yaml.safe_dump({"effects": declaration}, sort_keys=False))


def remove_affordance_programs(pack: Path) -> None:
    """Leave every affordance selectable with nothing to run, so the pack needs no limits."""
    for path in sorted(pack.rglob("affordances.yaml")):
        document = yaml.safe_load(path.read_text())
        for affordance in document["affordances"]["affordances"]:
            affordance["interactions"] = {stage: [] for stage in affordance["interactions"]}
        path.write_text(yaml.safe_dump(document, sort_keys=False))
