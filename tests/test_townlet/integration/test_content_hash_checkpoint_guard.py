"""WS-1 task 4: the four per-level content hashes are stamped AND compared.

`curriculum_hash`, `bars_hash`, `affordances_hash` and `training_hash` have been computed,
serialized and round-tripped through the compile cache since the compiler was written — and
**compared against a checkpoint by nobody**. A level's bars, affordances, curriculum or
training config could change underneath a checkpoint and resume would accept it silently.
That is breach 2 of 3 on the Provenance-integrity guardrail (`PDR-0008`).

**SEVEN tests, not six** (plan §0.3 correction 12): four config-edit tests carrying the full
six-leg template, two `brain_hash` semantics tests of two legs each, and one cross-level
collision test. The six-leg template applies to the config-edit tests only — padding legs onto
the `brain_hash` tests gives them no meaning.

The six legs, in order: **runtime** (the edit changes behaviour, so the config is not inert)
→ **pre-existing hash witness** (pin exactly which older hashes move and which remain narrow)
→ **mover** (the target hash DOES move) → **stamp** (it reaches the checkpoint) → **negative
control** (an unedited pack still resumes) → **guard** (the edit is rejected, by name).

`brain_hash` is fixed here too: it hashed `brain.yaml` RAW, so a `training.yaml` override that
changes the network that actually trains left it byte-identical.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.config.brain_config import apply_training_overrides, compute_brain_hash
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    assert_checkpoint_dimensions,
    assert_checkpoint_identity,
    attach_universe_metadata,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

SOURCE_PACK = Path("configs/default_curriculum")
L0 = "L0_0_minimal"
L1 = "L1_full_observability"
L0_5 = "L0_5_dual_resource"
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
    path = pack / "levels" / level / filename
    data = yaml.safe_load(path.read_text())
    mutator(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def _compile(pack: Path, level: str) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, primary_level=level, use_cache=False)


def _meter(data: dict, name: str) -> dict:
    return next(m for m in data["bars"]["meters"] if m["name"] == name)


def _affordance(data: dict, name: str) -> dict:
    return next(a for a in data["affordances"]["affordances"] if a["name"] == name)


# Older identity hashes whose mover/narrowness contract remains independently pinned here.
# A meter declaration now moves observation_schema_hash and therefore vfs_hash because its
# compiled static signature is network-visible content; it must still leave the layout and
# action/transition identities alone.
_PRE_EXISTING = ("vfs_hash", "observation_schema_hash", "transition_graph_hash", "action_schema_hash")


def _preexisting_hash_witness(base: CompiledUniverse, mutated: CompiledUniverse, movers: frozenset[str]) -> None:
    assert movers <= frozenset(_PRE_EXISTING)
    base_level = base.get_level(base.metadata.primary_level)
    mutated_level = mutated.get_level(mutated.metadata.primary_level)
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
) -> None:
    base_pack = _pack(tmp_path, "base")
    mut_pack = _pack(tmp_path, "mutated")
    _edit(mut_pack, level, filename, mutator)

    base = _compile(base_pack, level)
    mutated = _compile(mut_pack, level)
    base_level = base.get_level(level)
    mutated_level = mutated.get_level(level)

    # LEG 1 — runtime. The edit changes observable behaviour, so the config is not inert and
    # the hash is guarding something real.
    if runtime_leg is not None:
        base_env, _ = start_vector_action_episode(base, level=level, worlds=("checkpoint-world",))
        mut_env, _ = start_vector_action_episode(mutated, level=level, worlds=("checkpoint-world",))
        runtime_leg(base_env, mut_env)

    # LEG 2 — pre-existing identity witness. Pin every older mover and non-mover.
    _preexisting_hash_witness(base, mutated, preexisting_movers)

    # LEG 3 — mover. The target hash does move.
    assert getattr(base_level, hash_field) is not None, f"{hash_field} is not stamped at all"
    assert getattr(base_level, hash_field) != getattr(mutated_level, hash_field), f"{hash_field} did not move"

    # LEG 4 — stamp. It reaches the checkpoint.
    checkpoint: dict = {}
    attach_universe_metadata(checkpoint, base)
    assert checkpoint[hash_field] == getattr(base_level, hash_field)

    # LEG 5 — negative control. An unedited pack still resumes.
    assert_checkpoint_dimensions(checkpoint, base)

    # LEG 6 — guard. The edited universe is rejected, and the message names the field.
    with pytest.raises(ValueError, match=f"{hash_field} mismatch"):
        assert_checkpoint_dimensions(checkpoint, mutated)


def test_bars_edit_is_caught(tmp_path: Path) -> None:
    """`energy.initial 1.0 -> 0.5` moves static identity and the bars guard."""

    def runtime(base_env: VectorizedHamletEnv, mut_env: VectorizedHamletEnv) -> None:
        idx = base_env.meter_name_to_index["energy"]
        assert base_env.meters[0, idx].item() == pytest.approx(1.0)
        assert mut_env.meters[0, idx].item() == pytest.approx(0.5)

    _six_legs(
        tmp_path,
        L1,
        "bars.yaml",
        lambda d: _meter(d, "energy").__setitem__("initial", 0.5),
        "bars_hash",
        frozenset({"observation_schema_hash", "vfs_hash"}),
        runtime,
    )


def test_affordances_edit_is_caught(tmp_path: Path) -> None:
    """`EAT` money cost 5.0 -> 50.0 on L1.

    L1 declares `money.initial: 0.0`, so seed money before asserting affordability — otherwise
    both sides are all-False and the leg is vacuous. Since WS-1(e) money survives the tick, so
    a plain `can_afford` assertion is the discriminating runtime leg (plan §0.3 correction 16).
    """

    def mutate(data: dict) -> None:
        costs = _affordance(data, "EAT")["costs"]
        assert costs["money"] == 5.0, f"fixture drifted: EAT money cost is {costs['money']}"
        costs["money"] = 50.0

    def runtime(base_env: VectorizedHamletEnv, mut_env: VectorizedHamletEnv) -> None:
        for env in (base_env, mut_env):
            meters = env.meters.clone()
            meters[:, env.meter_name_to_index["money"]] = 22.5
            assert env.affordance_engine.can_afford("EAT", meters)[0].item() == (env is base_env)

    _six_legs(
        tmp_path,
        L1,
        "affordances.yaml",
        mutate,
        "affordances_hash",
        frozenset({"observation_schema_hash", "vfs_hash"}),
        runtime,
    )


def test_training_edit_is_caught(tmp_path: Path) -> None:
    """Drop `DOCTOR` from L1 `enabled_affordances`.

    NOT a q_learning edit — that moves `brain_hash` too and makes the message ambiguous.

    Plan §0.3 correction 17 claimed this edit is "compile-time inert" and specified no runtime
    leg. **That correction was wrong**, measured 2026-08-12: the edit deterministically removes
    DOCTOR from the deployed affordance set (14 → 13, stable across trials). The runtime leg is
    restored, so this test is not structurally blind to `enabled_affordances` becoming a dead
    config key — the exact inert-surface class WS-1 keeps finding.

    The affordance SET is the right witness; the observation tensor and action mask are not.
    L1 declares `randomize_affordances: true`, so those differ run to run even base-vs-base.
    """

    def mutate(data: dict) -> None:
        enabled = data["training"]["enabled_affordances"]
        assert "DOCTOR" in enabled, "fixture drifted: DOCTOR is not in enabled_affordances"
        enabled.remove("DOCTOR")

    def runtime(base_env: VectorizedHamletEnv, mut_env: VectorizedHamletEnv) -> None:
        assert "DOCTOR" in base_env.affordances
        assert "DOCTOR" not in mut_env.affordances
        assert len(mut_env.affordances) == len(base_env.affordances) - 1

    _six_legs(tmp_path, L1, "training.yaml", mutate, "training_hash", frozenset(), runtime)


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


def test_brain_hash_covers_the_effective_training_config(tmp_path: Path) -> None:
    """`brain_hash` is the hash of the EFFECTIVE brain config, not of `brain.yaml`.

    Authored against **L0_0_minimal** deliberately: it is the only `default_curriculum` level
    whose `training.yaml` actually overrides `brain.yaml` (`use_double_dqn: false`,
    `target_update_frequency: 500` against `true`/`1000`). On L0_5/L1/L2/L3 the shipped
    overrides are no-ops, so this assertion is vacuously green there. **Do not parametrize
    this over levels and do not "harmonize" it onto L1** — it silently stops discriminating.
    """
    universe = _compile(_pack(tmp_path), L0)
    level = universe.get_level(L0)

    # Vacuity guard: the overrides must actually change something, or leg 1 proves nothing.
    effective = apply_training_overrides(universe.brain, level.training)
    assert effective != universe.brain, "L0_0 no longer overrides brain.yaml — this test is now vacuous"

    # LEG 1 — the discriminating one. It pins the INPUT (effective, not raw) and the FUNCTION
    # (compute_brain_hash, not the compiler's _compute_pydantic_hash) simultaneously.
    assert universe.brain_hash == compute_brain_hash(effective)

    # LEG 2 — passes even if only the training_hash half shipped. Keep leg 1.
    assert universe.brain_hash != compute_brain_hash(universe.brain)


def test_brain_hash_follows_the_primary_level(tmp_path: Path) -> None:
    """`brain_hash` is the effective config of the level the universe was COMPILED AT.

    Sibling to the test above, and it exists because that one cannot cash this claim: it
    compiles only L0_0, which is also the level `next(iter(raw.levels))` yields. A wrong-level
    bug — reading the overrides from the first level rather than the primary one — is therefore
    invisible to it, and was measured to leave the full suite green.

    L0_0 is the only `default_curriculum` level whose `training.yaml` overrides `brain.yaml`,
    so L0_0 and the rest MUST land on different hashes. If a future edit makes every level's
    overrides identical, the inequality below fails loudly rather than silently un-pinning.
    """
    pack = _pack(tmp_path)
    hashes = {}
    for level in (L0, L0_5, L1, L3):
        universe = _compile(pack, level)
        expected = compute_brain_hash(apply_training_overrides(universe.brain, universe.get_level(level).training))
        assert universe.brain_hash == expected, f"{level}: brain_hash is not that level's effective config"
        hashes[level] = universe.brain_hash

    assert hashes[L0] != hashes[L1], "L0_0 and L1 no longer differ — this test can no longer detect a wrong-level hash"


def test_overridden_brain_yaml_value_does_not_block_resume(tmp_path: Path) -> None:
    """A `brain.yaml` edit that the level's `training.yaml` fully overrides is a NO-OP.

    Pins the absence of the false positive: before this task, editing an overridden
    `brain.yaml` value raised `brain_hash mismatch` on a run that was bit-identical.
    """
    base_pack = _pack(tmp_path, "base")
    mut_pack = _pack(tmp_path, "mutated")

    brain_path = mut_pack / "brain.yaml"
    data = yaml.safe_load(brain_path.read_text())
    overridden = data["q_learning"]["target_update_frequency"]
    assert overridden == 1000, f"fixture drifted: brain.yaml target_update_frequency is {overridden}"
    data["q_learning"]["target_update_frequency"] = 777
    brain_path.write_text(yaml.safe_dump(data, sort_keys=False))

    # L0_0's training.yaml pins target_update_frequency to 500, overriding both values.
    base = _compile(base_pack, L0)
    mutated = _compile(mut_pack, L0)
    assert base.brain_hash == mutated.brain_hash, "an overridden brain.yaml value still moved brain_hash"

    checkpoint: dict = {}
    attach_universe_metadata(checkpoint, base)
    assert_checkpoint_dimensions(checkpoint, mutated)


def test_two_levels_collide_on_almost_every_identity_field(tmp_path: Path) -> None:
    """D5's documentation half: why `primary_level` has to be stamped at all.

    `L0_5_dual_resource` and `L1_full_observability` are indistinguishable on nearly every
    identity field the system computes. `primary_level` (stamped in task 2) is what separates
    them.

    **This test does NOT assert rejection.** The comparison that rejects a cross-level resume
    is `assert_checkpoint_identity`, which task 5 introduces — it does not exist yet (its only
    mention in the repo today is a comment in `checkpoint_utils.py`). Task 5 owns that leg.

    `training_hash` is the one content hash that DOES differ, and only because
    `run_metadata.output_subdir` is a different string — not because the training config
    differs in any way that affects learning. L0_5 and L1 `training.yaml` are otherwise
    byte-identical.
    """
    pack = _pack(tmp_path)
    a = _compile(pack, L0_5)
    b = _compile(pack, L1)
    a_level = a.get_level(L0_5)
    b_level = b.get_level(L1)

    for field in ("curriculum_hash", "bars_hash", "affordances_hash"):
        assert getattr(a_level, field) == getattr(
            b_level, field
        ), f"{field} unexpectedly differs — the collision this documents has changed"
    for field in ("vfs_hash", "drive_hash", "observation_schema_hash", "transition_graph_hash"):
        assert getattr(a_level, field) == getattr(b_level, field), f"{field} unexpectedly differs"
    assert a.brain_hash == b.brain_hash, "brain_hash unexpectedly differs"

    assert a_level.training_hash != b_level.training_hash, "training_hash no longer differs — output_subdir was the only separator"
    assert a.metadata.primary_level == L0_5
    assert b.metadata.primary_level == L1

    checkpoint: dict = {}
    attach_universe_metadata(checkpoint, a)
    assert checkpoint["primary_level"] == L0_5


def test_cross_level_resume_is_rejected_by_primary_level(tmp_path: Path) -> None:
    """D5's rejection half (task 5): `assert_checkpoint_identity` refuses a cross-level resume.

    `run_metadata.output_subdir` is normalised to L0_5's value FIRST, so all four content
    hashes (and every other identity hash) collide and `primary_level` is provably the only
    check that fires. Without the normalisation, `training_hash` raises first — the string
    embeds the level name — and this test would pass for the wrong reason (§0.3 correction 14).
    """
    pack = _pack(tmp_path)
    l0_5_training = yaml.safe_load((pack / "levels" / L0_5 / "training.yaml").read_text())

    def _normalise_subdir(data: dict) -> None:
        data["run_metadata"]["output_subdir"] = l0_5_training["run_metadata"]["output_subdir"]

    _edit(pack, L1, "training.yaml", _normalise_subdir)

    a = _compile(pack, L0_5)
    b = _compile(pack, L1)
    a_level = a.get_level(L0_5)
    b_level = b.get_level(L1)

    # With output_subdir normalised, the collision is TOTAL across the identity hashes —
    # if any of these differs, primary_level is no longer the only separator and the
    # rejection below stops being evidence for D5.
    for field in ("curriculum_hash", "bars_hash", "affordances_hash", "training_hash", "vfs_hash", "drive_hash"):
        assert getattr(a_level, field) == getattr(b_level, field), f"{field} differs — primary_level is not the lone separator any more"
    assert a.brain_hash == b.brain_hash, "brain_hash differs — primary_level is not the lone separator any more"

    checkpoint: dict = {"version": CHECKPOINT_FORMAT_VERSION, "episode": 1}
    attach_universe_metadata(checkpoint, a)

    # The honest resume is accepted...
    assert assert_checkpoint_identity(checkpoint, a, force_new_vfs=False) is True

    # ...and the cross-level resume is rejected, by the ONE check that can see it.
    with pytest.raises(ValueError, match="primary_level"):
        assert_checkpoint_identity(checkpoint, b, force_new_vfs=False)
