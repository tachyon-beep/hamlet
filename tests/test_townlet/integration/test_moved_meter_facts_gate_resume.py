"""Every fact a meter used to carry still gates resume, under the family that now holds it.

A meter's rate, cascade, lethal bound, cost, modulation, opening hours, command and bound
moved out of the deleted `bars` declaration into variables, rules, terminals and affordances.
Each case changes one such fact in a copy of the shipped pack. Resume must refuse, and with
every other moved stamp aligned it must still refuse, naming the holding family: so the
family's own gate bites, not only a broader hash that happens to cover it.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    assert_checkpoint_identity,
    attach_universe_metadata,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

REPO = Path(__file__).resolve().parents[3]
PACK = REPO / "configs" / "default_curriculum"
L1 = "L1_full_observability"
L3 = "L3_temporal_mechanics"


@dataclass(frozen=True)
class MovedFact:
    name: str
    level: str
    file: str
    old: str
    new: str
    holder: str


FACTS = (
    MovedFact(
        "rate",
        L1,
        "rules.yaml",
        'variable_id: energy, expression: "-0.01",',
        'variable_id: energy, expression: "-0.02",',
        "rules_hash",
    ),
    MovedFact(
        "cascade",
        L1,
        "rules.yaml",
        "expression: -0.004 * ((0.3 - satiation) / 0.3)",
        "expression: -0.005 * ((0.3 - satiation) / 0.3)",
        "rules_hash",
    ),
    MovedFact("lethal_bound", L1, "terminals.yaml", "when: energy <= 0.0}", "when: energy <= 0.05}", "terminals_hash"),
    MovedFact(
        "cost",
        L1,
        "rules.yaml",
        'variable_id: energy, expression: "-0.05",',
        'variable_id: energy, expression: "-0.06",',
        "rules_hash",
    ),
    MovedFact(
        "modulation_literal",
        L1,
        "affordances.yaml",
        "where(energy < 0.3, 0.5 + 0.5 * (energy / 0.3), 1.0)",
        "where(energy < 0.3, 0.4 + 0.6 * (energy / 0.3), 1.0)",
        "affordances_hash",
    ),
    MovedFact(
        "hours_window",
        L3,
        f"levels/{L3}/affordances.yaml",
        "time_in_window(day_phase, 9, 17)",
        "time_in_window(day_phase, 9, 18)",
        "affordances_hash",
    ),
    MovedFact(
        "command",
        L1,
        "affordances.yaml",
        "money + 22.5 * eff",
        "money + 25.0 * eff",
        "affordances_hash",
    ),
    MovedFact(
        "bound",
        L1,
        "groups.yaml",
        "          bounds: [0.0, 1.0]\n"
        "          normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}\n"
        "          description: Physical energy",
        "          bounds: [0.0, 2.0]\n"
        "          normalization: {kind: minmax, clip: true, min: 0.0, max: 2.0}\n"
        "          description: Physical energy",
        "groups_hash",
    ),
)


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _stamped(universe: CompiledUniverse, level: str) -> dict[str, object]:
    checkpoint: dict[str, object] = {"version": CHECKPOINT_FORMAT_VERSION}
    attach_universe_metadata(checkpoint, universe, level)
    return checkpoint


@pytest.mark.parametrize("fact", FACTS, ids=[fact.name for fact in FACTS])
def test_a_moved_meter_fact_refuses_resume_naming_its_holder(tmp_path: Path, fact: MovedFact) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled", "*.msgpack"))
    before = _stamped(_compile(pack), fact.level)

    path = pack / fact.file
    text = path.read_text()
    assert text.count(fact.old) == 1, f"{fact.file} no longer contains {fact.old!r} once; re-derive the edit"
    path.write_text(text.replace(fact.old, fact.new))
    universe = _compile(pack)
    after = _stamped(universe, fact.level)

    moved = {key for key in before if before[key] != after.get(key)}
    assert fact.holder in moved
    with pytest.raises(ValueError, match="mismatch"):
        assert_checkpoint_identity(before, universe, fact.level)

    aligned = dict(before)
    for key in moved - {fact.holder}:
        aligned[key] = after[key]
    with pytest.raises(ValueError, match=f"Checkpoint {fact.holder} mismatch"):
        assert_checkpoint_identity(aligned, universe, fact.level)


def test_a_changed_critical_threshold_still_resumes(tmp_path: Path) -> None:
    """The viewer's critical cue is observer-only: changing it moves no stamp, and resume accepts."""
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled", "*.msgpack"))
    before = _stamped(_compile(pack), L1)

    path = pack / "presentation.yaml"
    text = path.read_text()
    old = "      critical_below: 0.2\n"
    assert text.count(old) == 2, "presentation.yaml no longer marks two meters critical below 0.2; re-derive the edit"
    path.write_text(text.replace(old, "      critical_below: 0.35\n"))
    universe = _compile(pack)
    assert universe.presentation is not None
    assert universe.presentation.meters["energy"].critical_below == 0.35

    assert _stamped(universe, L1) == before
    assert_checkpoint_identity(before, universe, L1)
