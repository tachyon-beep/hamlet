"""Evaluation and policy transfer read the run seed from the checkpoint they hold (#89).

A launch that overrides the seed to S is the run of a pack that declares S. A tool that has the
checkpoint in hand therefore reads the pack's level on the checkpoint's recorded seed, once the
publication loader has bound that seed to the checkpoint's ``run_hash``, its world's
``training_seed`` and its world execution identity. Every other identity still gates against
the pack. Every run takes this path: for a run on the declared seed the level read is the
declared level, and the tool's output is what it was before.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.unit.demo.test_launch_overrides import DECLARED_SEED, EVALUATION_SEED, LEVEL, SEED, _pack, _train
from townlet.config.run_config import RunIdentityConfig
from townlet.demo import policy_evaluation
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.policy_transfer import PolicyTransfer
from townlet.demo.run_identity import read_training_run, transfer_report_path
from townlet.demo.runner import DemoRunner
from townlet.identity import identity
from townlet.training import transfer as transfer_module
from townlet.training.load_modes import select_latest_checkpoint

REPO = Path(__file__).resolve().parents[4]
EPISODES = 3
NOTE = f"Run seed {SEED}, from the checkpoint; the pack declares {DECLARED_SEED}"
# Where the checkpoint and its pack are, and which run wrote it: not what was measured.
EVALUATION_LOCATION = {"policy.checkpoint.path", "policy.checkpoint.sha256", "run.config_root", "run.source_run_id"}
TRANSFER_LOCATION = {"provenance.logical_db", "provenance.path", "provenance.publication_digest", "provenance.run_id"}

TRANSFER_PACK = REPO / "configs/test/token_transfer_a"
TRANSFER_LEVEL = "L0_transfer"


def _latest(out: Path, database: str) -> Path:
    published = select_latest_checkpoint(out / "checkpoints", run_id=read_training_run(out / database).run_id)
    assert published is not None
    return published.path


def _differences(left: Any, right: Any, path: str = "") -> set[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        return {found for key in left.keys() | right.keys() for found in _differences(left.get(key), right.get(key), f"{path}.{key}")}
    return set() if left == right else {path.removeprefix(".")}


def _notes(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.getMessage().startswith("Run seed")]


def _republish(path: Path, checkpoint: dict[str, Any]) -> None:
    """Rewrite a publication and its digest sidecar, as someone editing the file would have to."""
    torch.save(checkpoint, path)
    path.with_suffix(".pt.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n")


def _alter_seed(path: Path, depth: int, seed: int) -> None:
    """Change the recorded seed and then, one at a time, each field the loader binds it to."""
    checkpoint = torch.load(path, weights_only=False)
    recorded = checkpoint["run_identity"]
    checkpoint["run_identity"] = {**recorded, "seed": seed}
    if depth > 1:
        checkpoint["run_hash"] = identity(RunIdentityConfig(seed=seed, worlds=recorded["worlds"], episodes=recorded["episodes"]))
    if depth > 2:
        checkpoint["native_boundary"]["world_state"]["training_seed"] = seed
    _republish(path, checkpoint)


SEED_BINDINGS = (
    (1, "run identity disagrees with run_hash"),
    (2, "native world roster or seed disagrees with run identity"),
    (3, "native world execution identity disagrees with resume gates"),
)

# --- Evaluation ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> SimpleNamespace:
    """Three short real runs: the seed override, a pack copy declaring that seed, and the declared seed."""
    root = tmp_path_factory.mktemp("seed-readers")
    pack = _pack(root, "pack", seed=None)
    seeded_pack = _pack(root, "pack-declaring-seed", seed=SEED)
    _train(pack, root / "override", episodes=EPISODES, seed=SEED)
    _train(seeded_pack, root / "copy", episodes=EPISODES, seed=None)
    _train(pack, root / "declared", episodes=EPISODES, seed=None)
    return SimpleNamespace(root=root, pack=pack, seeded_pack=seeded_pack)


def _evaluate(pack: Path, checkpoint: Path, **overrides: object) -> dict[str, Any]:
    return evaluate_policy(config=pack, level=LEVEL, checkpoint=checkpoint, episodes=1, overrides=overrides)


def test_evaluation_of_an_override_run_equals_evaluation_of_the_pack_copy_run(runs, caplog):
    """Mutants: reading the declared level refuses the run with ``run_hash mismatch``; a report
    field taken from the pack in place of the view (``seeds.training``, ``run.family_hashes``)
    differs from the pack copy's; an unannounced override leaves no note."""
    caplog.set_level(logging.WARNING, logger="townlet.training.checkpoint_utils")
    override = _evaluate(runs.pack, _latest(runs.root / "override", "run.db"))
    assert _notes(caplog) == [f"{NOTE}. Level '{LEVEL}' is read on the checkpoint's seed."]
    caplog.clear()
    copy = _evaluate(runs.seeded_pack, _latest(runs.root / "copy", "run.db"))
    assert _notes(caplog) == []

    assert _differences(override, copy) == EVALUATION_LOCATION
    assert override["seeds"] == {"evaluation": EVALUATION_SEED, "training": SEED}


def test_evaluation_of_a_declared_seed_run_is_byte_identical_to_reading_the_declared_level(runs, monkeypatch, caplog):
    """Mutants: a view that moves any hash or value when it selects the declared seed changes the
    report; a note printed for every run appears here."""
    caplog.set_level(logging.WARNING, logger="townlet.training.checkpoint_utils")
    checkpoint = _latest(runs.root / "declared", "run.db")
    followed = json.dumps(_evaluate(runs.pack, checkpoint), indent=2, sort_keys=True)
    assert _notes(caplog) == []

    # The reader before it followed the checkpoint: the pack's compiled level, as declared.
    monkeypatch.setattr(policy_evaluation, "follow_checkpoint_seed", lambda checkpoint, universe, level_name: universe)
    assert json.dumps(_evaluate(runs.pack, checkpoint), indent=2, sort_keys=True) == followed
    assert json.loads(followed)["seeds"]["training"] == DECLARED_SEED


@pytest.mark.parametrize(("depth", "refusal"), SEED_BINDINGS)
def test_evaluation_refuses_a_seed_altered_without_everything_it_is_bound_to(runs, tmp_path, depth, refusal):
    """The seed is trusted only after the loader's three bindings hold.

    Mutants: dropping one binding from the loader lets the altered seed through to the next one,
    which names another field; reading the seed from an unverified load reaches the identity
    gate instead and fails there with ``run_hash mismatch``.
    """
    out = shutil.copytree(runs.root / "override", tmp_path / "override")
    checkpoint = _latest(out, "run.db")
    _alter_seed(checkpoint, depth, 9)
    with pytest.raises(ValueError, match=f"Invalid checkpoint .*{refusal}"):
        _evaluate(runs.pack, checkpoint)


@pytest.mark.parametrize(("field", "value"), (("episodes", 12), ("worlds", 4)))
def test_evaluation_still_gates_the_run_worlds_and_episodes_against_the_pack(runs, tmp_path, field, value):
    """Mutant: a view that takes the checkpoint's whole run identity, not its seed alone, accepts this."""
    pack = _pack(tmp_path, "pack", seed=None)
    level = pack / "levels" / LEVEL
    document = read_level_documents(level)
    document["run"]["identity"][field] = value
    write_level_documents(level, document)
    for name in ("override", "declared"):
        with pytest.raises(ValueError, match="run_hash mismatch"):
            _evaluate(pack, _latest(runs.root / name, "run.db"))


def test_evaluation_seed_must_differ_from_the_checkpoint_seed(runs, tmp_path):
    """Mutant: a rule that compares with the pack's declared seed refuses 42 here and accepts 7."""
    checkpoint = _latest(runs.root / "override", "run.db")
    with pytest.raises(ValueError, match="Evaluation seed must differ from run.identity.seed"):
        _evaluate(runs.pack, checkpoint, seed=SEED)
    assert _evaluate(runs.pack, checkpoint, seed=DECLARED_SEED)["seeds"] == {"evaluation": DECLARED_SEED, "training": SEED}


def test_evaluation_refuses_a_checkpoint_trained_on_the_declared_evaluation_seed(runs, tmp_path):
    """Such a run cannot come from this pack; it comes from one that declares another evaluation seed.

    Mutant: a view built without the launch view's own check reads the level on the evaluation
    seed, and the refusal, if any, no longer names the seeds.
    """
    pack = _pack(tmp_path, "pack", seed=None)
    level = pack / "levels" / LEVEL
    document = read_level_documents(level)
    document["evaluation"]["seed"] = EVALUATION_SEED + 1000
    write_level_documents(level, document)
    _train(pack, tmp_path / "run", episodes=1, seed=EVALUATION_SEED)
    with pytest.raises(ValueError, match=rf"run seed {EVALUATION_SEED} must differ from evaluation.seed \({EVALUATION_SEED}\)"):
        _evaluate(runs.pack, _latest(tmp_path / "run", "run.db"))


# --- Policy transfer -------------------------------------------------------------------------


def _transfer_pack(root: Path, name: str, **run_identity: int) -> Path:
    pack = shutil.copytree(TRANSFER_PACK, root / name, ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels" / TRANSFER_LEVEL
    document = read_level_documents(level)
    document["run"]["identity"].update(run_identity)
    write_level_documents(level, document)
    return pack


def _donor(pack: Path, out: Path, *, seed: int | None) -> None:
    with DemoRunner(pack, out / "metrics.db", out / "checkpoints", level_name=TRANSFER_LEVEL, max_environment_steps=16) as runner:
        if seed is not None:
            runner.select_run_seed(seed)
        runner.run()
        assert runner.population.clock_ledger.optimizer_updates > 0


@pytest.fixture(scope="module")
def donors(tmp_path_factory) -> SimpleNamespace:
    """Three donors that trained: the seed override, a pack copy declaring that seed, and the declared seed."""
    root = tmp_path_factory.mktemp("seed-donors")
    seeded_pack = _transfer_pack(root, "pack-declaring-seed", seed=SEED)
    _donor(TRANSFER_PACK, root / "override", seed=SEED)
    _donor(seeded_pack, root / "copy", seed=None)
    _donor(TRANSFER_PACK, root / "declared", seed=None)
    return SimpleNamespace(root=root, seeded_pack=seeded_pack)


def _receive(donor: Path, source_pack: Path, out: Path, *, checkpoint: Path | None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Start a receiver from the donor's checkpoint (None: its latest); return its transfer report and installed weights."""
    if checkpoint is None:
        checkpoint = _latest(donor, "metrics.db")
    transfer = PolicyTransfer(checkpoint, donor / "metrics.db", source_pack, TRANSFER_LEVEL, "strict_complete", "fresh_target")
    with DemoRunner(
        TRANSFER_PACK, out / "metrics.db", out / "checkpoints", level_name=TRANSFER_LEVEL, max_episodes=0, transfer=transfer
    ) as receiver:
        receiver.run()
    report = json.loads(transfer_report_path(out / "metrics.db").read_text())["report"]
    weights = torch.load(_latest(out, "metrics.db"), weights_only=False)["population_state"]["q_network"]
    return report, weights


def _same_weights(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[name], right[name]) for name in left)


def test_transfer_from_an_override_run_equals_transfer_from_the_pack_copy_run(donors, tmp_path, caplog):
    """Mutants: a decode projection without ``run_identity`` cannot name the seed; a source read
    as declared is refused as not identifying the source universe; installing other weights
    than the pack copy's source breaks the bit-identity of the two donors."""
    caplog.set_level(logging.WARNING, logger="townlet.training.checkpoint_utils")
    report, weights = _receive(donors.root / "override", TRANSFER_PACK, tmp_path / "from-override", checkpoint=None)
    assert _notes(caplog) == [f"{NOTE}. Level '{TRANSFER_LEVEL}' is read on the checkpoint's seed."]
    caplog.clear()
    copy_report, copy_weights = _receive(donors.root / "copy", donors.seeded_pack, tmp_path / "from-copy", checkpoint=None)
    assert _notes(caplog) == []

    assert _differences(report, copy_report) == TRANSFER_LOCATION
    assert _same_weights(weights, copy_weights)
    donor_weights = torch.load(_latest(donors.root / "override", "metrics.db"), weights_only=False)["population_state"]["q_network"]
    assert _same_weights(weights, donor_weights)


def test_transfer_from_a_declared_seed_run_is_unchanged(donors, tmp_path, monkeypatch, caplog):
    """Mutants: a view that moves the source identity when it selects the declared seed changes
    the report; a note printed for every source appears here."""
    caplog.set_level(logging.WARNING, logger="townlet.training.checkpoint_utils")
    report, weights = _receive(donors.root / "declared", TRANSFER_PACK, tmp_path / "followed", checkpoint=None)
    assert _notes(caplog) == []

    # The source reader before it followed the checkpoint: the source pack's level, as declared.
    monkeypatch.setattr(transfer_module, "follow_checkpoint_seed", lambda checkpoint, universe, level_name: universe)
    declared_report, declared_weights = _receive(donors.root / "declared", TRANSFER_PACK, tmp_path / "declared", checkpoint=None)
    assert json.dumps(report, sort_keys=True) == json.dumps(declared_report, sort_keys=True)
    assert _same_weights(weights, declared_weights)


def _refused(donor: Path, source_pack: Path, out: Path, *, checkpoint: Path | None) -> str:
    with pytest.raises(ValueError) as refused:
        _receive(donor, source_pack, out, checkpoint=checkpoint)
    assert not out.exists()
    return str(refused.value)


@pytest.mark.parametrize(("depth", "refusal"), SEED_BINDINGS)
def test_transfer_refuses_a_seed_altered_without_everything_it_is_bound_to(donors, tmp_path, depth, refusal):
    """The isolated decoder verifies the same three bindings before it hands the seed over.

    Mutant: a parent that reads the seed itself, before the decoder's checks, reaches the source
    identity comparison instead and fails there without naming the field.
    """
    donor = shutil.copytree(donors.root / "override", tmp_path / "override")
    checkpoint = _latest(donor, "metrics.db")
    _alter_seed(checkpoint, depth, 9)
    message = _refused(donor, TRANSFER_PACK, tmp_path / "receiver", checkpoint=checkpoint)
    assert "restricted checkpoint decoding failed" in message and refusal in message


def test_transfer_still_gates_the_source_run_episodes_against_the_source_pack(donors, tmp_path):
    """Mutant: a view that takes the checkpoint's whole run identity, not its seed alone, accepts this."""
    longer = _transfer_pack(tmp_path, "longer", episodes=12)
    for name in ("override", "declared"):
        message = _refused(donors.root / name, longer, tmp_path / f"receiver-{name}", checkpoint=None)
        assert "does not identify the declared source universe" in message
