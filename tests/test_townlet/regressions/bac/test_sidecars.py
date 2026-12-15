"""Run identity and envelope transport, and located split-family refusals."""

from __future__ import annotations

from pathlib import Path
from shutil import copyfile

import pytest
import yaml

from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LEVEL = "L0_0_minimal"
RECORDING = {
    "output_dir": "recordings",
    "max_queue_size": 1000,
    "lane": 0,
    "compression": "lz4",
    "criteria": {"periodic": {"interval": 1}},
}


@pytest.fixture
def authored_pack(tmp_path: Path) -> Path:
    """Copy YAML DATA only, retaining one complete authored level."""
    source = Path(__file__).resolve().parents[4] / "configs/test/bac_remediation/feedforward"
    pack = tmp_path / "pack"
    for document in source.rglob("*"):
        if not document.is_file() or document.suffix not in {".yaml", ".yml"}:
            continue
        relative = document.relative_to(source)
        if relative.parts[0] == "levels" and relative.parts[1] != LEVEL:
            continue
        destination = pack / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(document, destination)
    return pack


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("envelope", "recording", RECORDING),
        ("envelope", "checkpoint_interval", 3),
        ("envelope", "output_subdir", "registry-test"),
        ("identity", "seed", 138),
        ("identity", "worlds", 2),
        ("identity", "episodes", 20_000),
    ],
)
def test_run_identity_is_gated_and_envelope_round_trips(authored_pack: Path, tmp_path: Path, section, key, value) -> None:
    baseline = _compile(authored_pack).get_level(LEVEL)
    path = authored_pack / "levels" / LEVEL / "run.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["run"][section][key] = value
    path.write_text(yaml.safe_dump(doc, sort_keys=False))

    compiled = _compile(authored_pack)
    level = compiled.get_level(LEVEL)
    assert (level.run_hash != baseline.run_hash) == (section == "identity")
    cache = tmp_path / "run.msgpack"
    compiled.save_to_cache(cache)
    for restored in (CompiledUniverse.from_dict(compiled.to_dict()), CompiledUniverse.load_from_cache(cache)):
        assert restored.get_level(LEVEL).run_hash == level.run_hash
        assert restored.get_level(LEVEL).run.model_dump()[section][key] == value


@pytest.mark.parametrize("sidecar", ["run_metadata", "recording"])
def test_bare_training_sidecar_refused_at_its_key(authored_pack: Path, sidecar: str) -> None:
    path = authored_pack / "levels" / LEVEL / "run.yaml"
    path.write_text(f"{sidecar}: {{}}\n" + path.read_text())
    with pytest.raises(CompilationError) as raised:
        _compile(authored_pack)
    assert any(issue.location == f"{path}:1" and "'run:'" in issue.message for issue in raised.value.issues)


def _write_envelope(pack: Path, transform) -> tuple[Path, str]:
    path = pack / "levels" / LEVEL / "run.yaml"
    document = yaml.safe_load(path.read_text())
    envelope = document["run"]["envelope"]
    envelope["recording"] = RECORDING
    transform(envelope)
    text = yaml.safe_dump(document, sort_keys=False)
    path.write_text(text)
    return path, text


def _line_of(text: str, authored: str) -> int:
    matches = [number for number, line in enumerate(text.splitlines(), 1) if line.strip() == authored]
    assert len(matches) == 1, f"Expected one authored {authored!r}, found {matches}"
    return matches[0]


def _refusal_at(pack: Path, path: Path, line: int, needle: str) -> None:
    from townlet.universe.error_codes import ErrorCode

    with pytest.raises(CompilationError) as raised:
        _compile(pack)
    assert any(
        issue.code == ErrorCode.LEVEL_LOAD_ERROR and issue.location == f"{path}:{line}" and needle in issue.message
        for issue in raised.value.issues
    ), raised.value.issues


def test_unexecuted_recording_criterion_in_a_compiled_pack_refuses_at_its_line(authored_pack: Path) -> None:
    """A criterion the recorder never executes refuses at compile, located at the criterion's key."""

    def add_criterion(envelope):
        envelope["recording"] = {**RECORDING, "criteria": {**RECORDING["criteria"], "stage_transitions": {"enabled": True}}}

    path, text = _write_envelope(authored_pack, add_criterion)
    _refusal_at(authored_pack, path, _line_of(text, "stage_transitions:"), "recording.criteria.stage_transitions")


@pytest.mark.parametrize(
    "key,malformed,authored,needle",
    [
        ("recording", {**RECORDING, "output_dir": "checkpoint_saves.pt"}, "output_dir: checkpoint_saves.pt", "recording.output_dir"),
        ("recording", {**RECORDING, "enabled": True}, "enabled: true", "recording.enabled"),
        ("recording", {**RECORDING, "enabled": False}, "enabled: false", "recording.enabled"),
        ("recording", {**RECORDING, "invalid_option": True}, "invalid_option: true", "recording.invalid_option"),
        ("output_subdir", "", "output_subdir: ''", "envelope.output_subdir"),
    ],
)
def test_malformed_run_envelope_field_refuses_at_its_line(authored_pack, key, malformed, authored, needle) -> None:
    path, text = _write_envelope(authored_pack, lambda envelope: envelope.update({key: malformed}))
    _refusal_at(authored_pack, path, _line_of(text, authored), needle)


@pytest.mark.parametrize(
    "family,path,value,needles",
    [
        ("learner", ("optimizer", "schedule", "gamma"), 0.5, ("optimizer.schedule", "gamma")),
        ("learner", ("optimizer", "sgd_momentum"), 0.5, ("optimizer", "sgd_momentum")),
        ("learner", ("replay", "priority_alpha"), 0.5, ("replay", "priority_alpha")),
        ("learner", ("replay", "min_size"), 100_001, ("replay.min_size", "capacity")),
        ("learner", ("replay", "batch_size"), 100_001, ("replay.batch_size", "without replacement")),
        ("learner", ("update", "sequence_length"), 2, ("update.sequence_length", "brain.memory.type", "LSTM")),
        (
            "learner",
            ("replay",),
            {
                "type": "sequential_uniform",
                "capacity": 100_000,
                "min_size": 32,
                "batch_size": 16,
                "sequence_mode": "adaptive_prefix",
                "retention_mode": "whole_episode",
                "sequence_objective": "window_mean",
            },
            ("replay.type", "brain.memory.type", "learner.yaml:", "brain.yaml:"),
        ),
        ("learner", ("behaviour", "start"), 0.0, ("behaviour", "end")),
        ("learner", ("intrinsic",), {"strategy": "none", "schedule": {}}, ("intrinsic", "schedule")),
        ("evaluation", ("seed",), 42, ("evaluation.seed", "run.identity.seed", "evaluation.yaml:", "run.yaml:")),
    ],
)
def test_split_refuses_invalid_declarations_at_source(
    authored_pack: Path, family: str, path: tuple[str, ...], value: object, needles: tuple[str, ...]
) -> None:
    level = authored_pack / "levels" / LEVEL
    _compile(authored_pack)  # A clean baseline prevents accidental refusal for another reason.
    target = level / f"{family}.yaml"
    document = yaml.safe_load(target.read_text())
    item = document[family]
    for key in path[:-1]:
        item = item.setdefault(key, {})
    item[path[-1]] = value
    target.write_text(yaml.safe_dump(document, sort_keys=False))
    with pytest.raises(CompilationError) as raised:
        _compile(authored_pack)
    assert any(
        issue.location.startswith(f"{target}:") and all(needle in issue.message for needle in needles) for issue in raised.value.issues
    ), raised.value.issues
