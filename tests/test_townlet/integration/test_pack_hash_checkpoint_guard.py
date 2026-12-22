"""The five pack-scope content hashes are stamped AND compared."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    PACK_HASH_KEYS,
    assert_checkpoint_identity,
    attach_universe_metadata,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

REPO = Path(__file__).resolve().parents[3]

# Every field `assert_checkpoint_identity` hard-compares. `observation_schema_hash` and
# `agent_state_names` are stamped for the nested population gate, not compared here.
COMPARED = frozenset(
    {
        "vfs_hash",
        "action_dim",
        "layout_hash",
        "token_type_schema_hash",
        "drive_hash",
        "brain_hash",
        "level_hash",
        "affordances_hash",
        "items_appearance_hash",
        "learner_hash",
        "run_hash",
        "level_name",
        *PACK_HASH_KEYS,
    }
)


@dataclass(frozen=True)
class Edit:
    name: str
    pack: Path
    level: str
    file: str
    old: str
    new: str
    mover: str
    #: True when the edit must move the named pack hash and NOTHING else the gate compares:
    #: before this guard such an edit resumed silently.
    only_mover: bool


SIMPLE = REPO / "configs" / "simple"
ITEMS_SMOKE = REPO / "configs" / "test" / "items_smoke"

EDITS = (
    Edit(
        "stratum_metric_manhattan_to_chebyshev",
        SIMPLE,
        "L0_simple",
        "stratum.yaml",
        "distance_metric: manhattan",
        "distance_metric: chebyshev",
        "stratum_hash",
        True,
    ),
    Edit(
        "stratum_diagonals_true_to_false",
        SIMPLE,
        "L0_simple",
        "stratum.yaml",
        "diagonals: true",
        "diagonals: false",
        "stratum_hash",
        False,
    ),
    Edit(
        "actions_add_disabled_alternative",
        SIMPLE,
        "L0_simple",
        "actions.yaml",
        "  labels:\n",
        '    - name: OTHER_WAIT\n      description: Unselected alternative\n      when: "true"\n'
        "      source_affordance: null\n      writes: []\n      commands: []\n  labels:\n",
        "actions_hash",
        False,
    ),
    Edit(
        "group_affordance_order_swapped",
        SIMPLE,
        "L0_simple",
        "groups.yaml",
        "    - {name: SLEEP, kind: affordance, capacity: 1, identity: observed, members: []}\n"
        "    - {name: DOCTOR, kind: affordance, capacity: 1, identity: observed, members: []}\n",
        "    - {name: DOCTOR, kind: affordance, capacity: 1, identity: observed, members: []}\n"
        "    - {name: SLEEP, kind: affordance, capacity: 1, identity: observed, members: []}\n",
        "groups_hash",
        False,
    ),
    Edit(
        "variables_first_meter_minmax_to_binary",
        SIMPLE,
        "L0_simple",
        "groups.yaml",
        "normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}",
        "normalization: {kind: binary, threshold: 0.5}",
        "groups_hash",
        False,
    ),
    Edit("items_medkit_duration_changed", ITEMS_SMOKE, "L0_smoke", "items.yaml", "duration: 100", "duration: 200", "items_hash", False),
)


def _pack(tmp_path: Path, source: Path, name: str) -> Path:
    """Copy a shipped pack, stripping every compiled artifact (stale-cache hazard)."""
    dest = tmp_path / name
    shutil.copytree(source, dest)
    for compiled in dest.rglob(".compiled"):
        shutil.rmtree(compiled, ignore_errors=True)
    for artifact in dest.rglob("*.msgpack"):
        artifact.unlink()
    return dest


def _apply(pack: Path, edit: Edit) -> None:
    path = pack / edit.file
    text = path.read_text()
    assert edit.old in text, f"{edit.file} no longer contains {edit.old!r}; re-derive the edit"
    path.write_text(text.replace(edit.old, edit.new, 1))


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _stamped(universe: CompiledUniverse, level: str) -> dict[str, object]:
    checkpoint: dict[str, object] = {"version": CHECKPOINT_FORMAT_VERSION}
    attach_universe_metadata(checkpoint, universe, level)
    return checkpoint


@pytest.mark.parametrize("domain", ["expression_timing", "command_draws"])
def test_world_identity_includes_execution_semantics_even_with_unchanged_declarations(monkeypatch, domain):
    from townlet.effects import streams
    from townlet.vfs import schema_hashes

    with monkeypatch.context() as prior:
        if domain == "expression_timing":
            prior.setattr(schema_hashes, "EXPRESSION_SEMANTICS_VERSION", "prior-evaluation")
        else:
            prior.setattr(streams, "COMMAND_DRAW_DOMAIN", "prior-sampling")
        old = _compile(ITEMS_SMOKE)
        before = old.resume_hash_for_level("L0_smoke")
    current = _compile(ITEMS_SMOKE)
    assert old.get_level("L0_smoke").token_type_schema_hash == current.get_level("L0_smoke").token_type_schema_hash
    assert old.get_level("L0_smoke").brain_hash == current.get_level("L0_smoke").brain_hash
    assert current.resume_hash_for_level("L0_smoke") != before


@pytest.mark.parametrize("edit", EDITS, ids=[edit.name for edit in EDITS])
def test_pack_edit_moves_a_compared_hash_and_refuses_resume(tmp_path: Path, edit: Edit) -> None:
    base_pack = _pack(tmp_path, edit.pack, "base")
    mutated_pack = _pack(tmp_path, edit.pack, "mutated")
    _apply(mutated_pack, edit)

    base = _compile(base_pack)
    mutated = _compile(mutated_pack)
    base_checkpoint = _stamped(base, edit.level)
    mutated_checkpoint = _stamped(mutated, edit.level)

    # LEG 1 — mover: the named pack hash moves and the stamp carries it.
    assert base_checkpoint[edit.mover] == getattr(base, edit.mover)
    moved = {key for key in COMPARED if base_checkpoint[key] != mutated_checkpoint[key]}
    assert edit.mover in moved, f"{edit.mover} did not move; moved={sorted(moved)}"

    # LEG 2 — narrowness: before this guard these edits moved nothing the gate compared.
    if edit.only_mover:
        assert moved == {edit.mover}, f"edit is no longer narrow: moved={sorted(moved)}"

    # LEG 3 — negative control: the unedited pack resumes.
    assert assert_checkpoint_identity(base_checkpoint, base, edit.level) is True

    # LEG 4 — guard: the edited universe is refused through the composed gate. A narrow
    # edit is refused by the pack-hash leg itself, by name.
    expected = f"{edit.mover} mismatch" if edit.only_mover else "mismatch"
    with pytest.raises(ValueError, match=expected):
        assert_checkpoint_identity(base_checkpoint, mutated, edit.level)


def test_experiment_rename_is_stamped_without_gating_resume_or_world_identity(tmp_path: Path) -> None:
    base_pack = _pack(tmp_path, SIMPLE, "base")
    renamed_pack = _pack(tmp_path, SIMPLE, "renamed")
    experiment = renamed_pack / "experiment.yaml"
    before = experiment.read_text()
    after = before.replace('experiment_name: "Simple"', 'experiment_name: "Simple (renamed)"')
    assert after != before
    experiment.write_text(after)
    level = "L0_simple"
    base = _compile(base_pack)
    renamed = _compile(renamed_pack)
    assert base.experiment_hash != renamed.experiment_hash
    assert _stamped(renamed, level)["experiment_hash"] == renamed.experiment_hash
    assert assert_checkpoint_identity(_stamped(base, level), renamed, level)
    assert base.resume_hash_for_level(level) == renamed.resume_hash_for_level(level)
