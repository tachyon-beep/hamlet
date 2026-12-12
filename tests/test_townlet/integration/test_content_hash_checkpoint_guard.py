"""Checkpoint content gates for authored learner, curriculum and run identity changes.

Each runtime content edit can be witnessed in behaviour and in the exact hashes it
moves. The corresponding gate refuses it, but accepts an unmodified checkpoint.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.declaration_docs import editable_level_document_path
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import tick_drain
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.identity import identity
from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    assert_checkpoint_dimensions,
    assert_checkpoint_identity,
    attach_universe_metadata,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

SOURCE_PACK = Path("configs/default_curriculum")
L0 = "L0_0_minimal"
L1 = "L1_full_observability"
L2 = "L2_partial_observability"
L3 = "L3_temporal_mechanics"


def _pack(tmp_path: Path, name: str = "pack") -> Path:
    """Copy the shipped pack, stripping every compiled artifact.

    Cache validity keys on config hash + provenance, and provenance is the package source
    digest (`_compute_package_source_digest`, SHA-256 over every townlet `.py`), which this
    test's edits do not move, so a stale artifact would be judged valid and report the OLD hash.
    """
    dest = tmp_path / name
    shutil.copytree(SOURCE_PACK, dest)
    for compiled in dest.rglob(".compiled"):
        shutil.rmtree(compiled, ignore_errors=True)
    for artifact in dest.rglob("*.msgpack"):
        artifact.unlink()
    return dest


def _edit(pack: Path, level: str, filename: str, mutator: Callable[[dict], None]) -> None:
    path = editable_level_document_path(pack / "levels" / level, filename)
    data = yaml.safe_load(path.read_text())
    mutator(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _affordance(data: dict, name: str) -> dict:
    return next(a for a in data["affordances"]["affordances"] if a["name"] == name)


# Older identity hashes whose mover/narrowness contract remains independently pinned here.
# A meter declaration now moves observation_schema_hash and therefore vfs_hash because its
# compiled static signature is network-visible content; it must still leave the layout and
# action/transition identities alone.
_PRE_EXISTING = ("vfs_hash", "observation_schema_hash", "transition_graph_hash", "action_schema_hash")


def _preexisting_hash_witness(base: CompiledUniverse, mutated: CompiledUniverse, level: str, movers: frozenset[str]) -> None:
    assert movers <= frozenset(_PRE_EXISTING)
    base_level = base.get_level(level)
    mutated_level = mutated.get_level(level)
    for field in _PRE_EXISTING:
        if field in movers:
            assert getattr(base_level, field) != getattr(mutated_level, field), f"{field} did not move"
        else:
            assert getattr(base_level, field) == getattr(mutated_level, field), f"{field} moved outside its identity contract"


def _six_legs(
    tmp_path: Path,
    level: str,
    filename: str,
    mutator: Callable[[dict], None],
    hash_field: str,
    preexisting_movers: frozenset[str],
    runtime_leg: Callable[[VectorizedHamletEnv, VectorizedHamletEnv], None] | None,
    *,
    arena_mutator: Callable[[dict], None] | None = None,
) -> tuple[CompiledUniverse, CompiledUniverse]:
    base_pack = _pack(tmp_path, "base")
    mut_pack = _pack(tmp_path, "mutated")
    _edit(mut_pack, level, filename, mutator)
    if arena_mutator is not None:
        _edit(mut_pack, level, "arena.yaml", arena_mutator)

    base = _compile(base_pack)
    mutated = _compile(mut_pack)
    base_level = base.get_level(level)
    mutated_level = mutated.get_level(level)

    # LEG 1 — runtime. The edit changes observable behaviour, so the config is not inert and
    # the hash is guarding something real.
    if runtime_leg is not None:
        base_env, _ = start_vector_action_episode(base, level=level, worlds=("checkpoint-world",))
        mut_env, _ = start_vector_action_episode(mutated, level=level, worlds=("checkpoint-world",))
        runtime_leg(base_env, mut_env)

    # LEG 2 — pre-existing identity witness. Pin every older mover and non-mover.
    _preexisting_hash_witness(base, mutated, level, preexisting_movers)

    # LEG 3 — mover. The target hash does move.
    assert base_level.family_hashes[hash_field] is not None, f"{hash_field} is not stamped at all"
    assert base_level.family_hashes[hash_field] != mutated_level.family_hashes[hash_field], f"{hash_field} did not move"

    # LEG 4 — stamp. It reaches the checkpoint.
    checkpoint: dict = {}
    attach_universe_metadata(checkpoint, base, level)
    assert checkpoint[hash_field] == base_level.family_hashes[hash_field]

    # LEG 5 — negative control. An unedited pack still resumes.
    assert_checkpoint_dimensions(checkpoint, base, level)

    # LEG 6 — guard. The edited universe is rejected, and the message names the field.
    with pytest.raises(ValueError, match=f"{hash_field} mismatch"):
        assert_checkpoint_dimensions(checkpoint, mutated, level)

    return base, mutated


def test_meter_drain_edit_is_caught(tmp_path: Path) -> None:
    """`energy`'s authored tick drain 0.01 -> 0.05 moves the transition identity and the rules guard."""

    def runtime(base_env: VectorizedHamletEnv, mut_env: VectorizedHamletEnv) -> None:
        assert (tick_drain(base_env.level, "energy"), tick_drain(mut_env.level, "energy")) == (0.01, 0.05)

    def faster(data: dict) -> None:
        (write,) = (write for rule in data["rules"]["rules"] if rule["id"] == "energy_drain" for write in rule["writes"])
        assert (write["expression"], write["composition"]) == ("-0.01", "additive_delta"), f"fixture drifted: energy tick rule is {write}"
        write["expression"] = "-0.05"

    _six_legs(
        tmp_path,
        L1,
        "rules.yaml",
        faster,
        "rules_hash",
        frozenset({"transition_graph_hash", "vfs_hash"}),
        runtime,
    )


def test_affordances_edit_is_caught(tmp_path: Path) -> None:
    """`EAT` money price 5.0 -> 50.0 on L1 (its ``requires`` bound and its leading command).

    L1 declares `money.initial: 0.0`, so seed money before reading the requirement — otherwise
    both sides refuse and the leg is vacuous. At 22.5 money the base EAT's requirement holds
    and the mutated one does not.
    """

    def mutate(data: dict) -> None:
        eat = _affordance(data, "EAT")
        assert eat["requires"] == "energy >= 0.05 and money >= 5.0", f"fixture drifted: {eat['requires']}"
        assert eat["interactions"]["on_start"][1] == {"modify": "money", "value": "money - 5.0"}, "fixture drifted"
        eat["requires"] = "energy >= 0.05 and money >= 50.0"
        eat["interactions"]["on_start"][1] = {"modify": "money", "value": "money - 50.0"}

    def runtime(base_env: VectorizedHamletEnv, mut_env: VectorizedHamletEnv) -> None:
        for env in (base_env, mut_env):
            env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["money"]] = 22.5
            resolving = torch.ones(env.num_agents, dtype=torch.bool, device=env.device)
            assert env._affordance_requirement_mask("EAT", resolving)[0].item() == (env is base_env)

    _six_legs(
        tmp_path,
        L1,
        "affordances.yaml",
        mutate,
        "affordances_hash",
        # An affordance token carries no effect summary, so a price is not observation content.
        frozenset(),
        runtime,
    )


def test_curriculum_affordance_selection_edit_is_caught(tmp_path: Path) -> None:
    """Drop `DOCTOR` from L1 `enabled_affordances`.

    Plan §0.3 correction 17 claimed this edit is "compile-time inert" and specified no runtime
    leg. **That correction was wrong**, measured 2026-08-12: the edit deterministically removes
    DOCTOR from the deployed affordance set (14 → 13, stable across trials). The runtime leg is
    restored, so this test is not structurally blind to `enabled_affordances` becoming a dead
    config key — the exact inert-surface class WS-1 keeps finding.

    The affordance SET is the right witness; the observation tensor and action mask are not.
    L1 uses randomized placement, so dropping a slot also changes the placement draw.
    """

    def mutate(data: dict) -> None:
        enabled = data["curriculum"]["enabled_affordances"]
        assert "DOCTOR" in enabled, "fixture drifted: DOCTOR is not in enabled_affordances"
        enabled.remove("DOCTOR")

    def runtime(base_env: VectorizedHamletEnv, mut_env: VectorizedHamletEnv) -> None:
        assert "DOCTOR" in base_env.affordance_slots
        assert "DOCTOR" not in mut_env.affordance_slots
        assert len(mut_env.affordance_slots) == len(base_env.affordance_slots) - 1

    def drop_placement(doc: dict) -> None:
        del doc["arena"]["placement"]["affordances"]["DOCTOR"]

    _six_legs(tmp_path, L1, "curriculum.yaml", mutate, "curriculum_hash", frozenset(), runtime, arena_mutator=drop_placement)


def test_curriculum_edit_is_caught(tmp_path: Path) -> None:
    """Partial-vision radius changes runtime perception and the curriculum guard."""

    def runtime(base_env: VectorizedHamletEnv, mut_env: VectorizedHamletEnv) -> None:
        assert base_env.vision_range == 0.5
        assert mut_env.vision_range == 0.25

    _six_legs(
        tmp_path,
        L2,
        "curriculum.yaml",
        lambda d: d["curriculum"].__setitem__("vision_range", 0.25),
        "curriculum_hash",
        frozenset(),
        runtime,
    )


def test_global_vision_radius_edit_refuses_instead_of_moving_curriculum_hash(tmp_path: Path) -> None:
    """A global level has no radius to edit: a value refuses at load rather than moving `curriculum_hash`.

    Global vision passes every entity, so a radius there is inert. Were it accepted, an edit
    that changes nothing at runtime would still move the resume-gating `curriculum_hash`.
    """
    pack = _pack(tmp_path)
    level = _compile(pack).get_level(L1)
    assert level.curriculum.curriculum.active_vision == "global", "fixture drifted: L1 is not a global-vision level"

    _edit(pack, L1, "curriculum.yaml", lambda d: d["curriculum"].__setitem__("vision_range", 0.25))
    with pytest.raises(CompilationError, match=r"vision_range must be null when active_vision=global.*vision_range: null"):
        _compile(pack)


def test_target_sync_cadence_moves_learner_hash_not_brain_hash(tmp_path: Path) -> None:
    """A learner algorithm edit is caught without changing the network declaration hash."""
    base_pack = _pack(tmp_path, "base")
    mut_pack = _pack(tmp_path, "mutated")
    path = editable_level_document_path(mut_pack / "levels" / L0, "learner.yaml")
    data = yaml.safe_load(path.read_text())
    data["learner"]["algorithm"]["target_sync_updates"] += 1
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    base = _compile(base_pack)
    mutated = _compile(mut_pack)
    assert base.get_level(L0).brain_hash == identity(base.get_level(L0).brain) == mutated.get_level(L0).brain_hash
    assert base.get_level(L0).learner_hash != mutated.get_level(L0).learner_hash

    checkpoint: dict = {}
    attach_universe_metadata(checkpoint, base, L0)
    with pytest.raises(ValueError, match="learner_hash"):
        assert_checkpoint_dimensions(checkpoint, mutated, L0)


def test_episode_time_limit_edit_is_caught(tmp_path: Path) -> None:
    def extend_limit(data: dict) -> None:
        data["curriculum"]["episode"]["time_limit"] += 100

    base, edited = _six_legs(tmp_path, L1, "curriculum.yaml", extend_limit, "curriculum_hash", frozenset(), None)
    original = base.exploration_policy_for_level(L1)
    updated = edited.exploration_policy_for_level(L1)
    assert original.strategy == updated.strategy == "adaptive_rnd"
    assert updated.max_episode_length == original.max_episode_length + 100


def test_optimizer_learning_rate_edit_is_caught(tmp_path: Path) -> None:
    def increase_rate(data: dict) -> None:
        data["learner"]["optimizer"]["learning_rate"] *= 2

    base, edited = _six_legs(tmp_path, L1, "learner.yaml", increase_rate, "learner_hash", frozenset(), None)
    assert base.get_level(L1).brain_hash == edited.get_level(L1).brain_hash
    assert edited.get_level(L1).learner.optimizer.learning_rate == 2 * base.get_level(L1).learner.optimizer.learning_rate


def test_authored_run_horizon_edit_is_caught(tmp_path: Path) -> None:
    def extend_horizon(data: dict) -> None:
        data["run"]["identity"]["episodes"] += 1

    _six_legs(tmp_path, L1, "run.yaml", extend_horizon, "run_hash", frozenset(), None)


def test_cross_level_resume_is_rejected_by_level_name(tmp_path: Path) -> None:
    """Even where the registered gates collide, level selection is independent."""
    pack = _pack(tmp_path)
    sibling = "L1_sibling"
    sibling_dir = pack / "levels" / sibling
    shutil.copytree(pack / "levels" / L1, sibling_dir)
    run_path = sibling_dir / "run.yaml"
    run = yaml.safe_load(run_path.read_text())
    run["run"]["envelope"]["output_subdir"] = sibling
    run_path.write_text(yaml.safe_dump(run, sort_keys=False))
    universe = _compile(pack)
    a_level = universe.get_level(L1)
    b_level = universe.get_level(sibling)

    assert a_level.run.envelope.output_subdir != b_level.run.envelope.output_subdir
    assert universe.resume_hash_for_level(L1) == universe.resume_hash_for_level(sibling)
    assert a_level.vfs_hash == b_level.vfs_hash

    checkpoint: dict = {"version": CHECKPOINT_FORMAT_VERSION, "episode": 1}
    attach_universe_metadata(checkpoint, universe, L1)

    # The honest resume is accepted...
    assert assert_checkpoint_identity(checkpoint, universe, L1) is True

    # ...and the cross-level resume is rejected, by the ONE check that can see it.
    with pytest.raises(ValueError, match=f"Checkpoint level mismatch: checkpoint={L1}, selected={sibling}"):
        assert_checkpoint_identity(checkpoint, universe, sibling)
