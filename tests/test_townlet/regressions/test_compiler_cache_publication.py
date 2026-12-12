"""Cache inspection and publication through the compiler's public entry points."""

import json
import shutil
from pathlib import Path

import pytest

from townlet.universe import __main__ as cli
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LEVEL = "L0_test"


def cached_pack(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/episode_lanes", pack, ignore=shutil.ignore_patterns(".compiled"))
    compiled = UniverseCompiler().compile(pack, use_cache=True)
    return pack, UniverseCompiler().cache_artifact_path(pack, compiled.metadata.provenance_id)


def test_inspect_reports_visible_refused_transport(tmp_path, capsys):
    pack, artifact = cached_pack(tmp_path)
    refused = pack / "addition.YAML"
    refused.write_text("notes: pending\n")
    for target in (pack, artifact):
        assert cli.main(["inspect", str(target), "--format", "json"]) == 0
        freshness = json.loads(capsys.readouterr().out)["freshness"]
        assert freshness["status"] == "stale"
        assert any("DECLARATION_SCOPE" in reason and refused.name in reason for reason in freshness["reasons"])
    with pytest.raises(CompilationError, match="DECLARATION_SCOPE"):
        UniverseCompiler().compile(pack, use_cache=True)
    refused.unlink()
    assert cli.main(["inspect", str(pack), "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["freshness"]["status"] == "fresh"


def test_failed_cache_refresh_preserves_previous_artifact(tmp_path, monkeypatch):
    pack, artifact = cached_pack(tmp_path)
    artifact.chmod(0o640)
    original = artifact.read_bytes()
    training = pack / "levels" / LEVEL / "curriculum.yaml"
    training.write_text(training.read_text().replace("time_limit: 1000", "time_limit: 200"))
    write = Path.write_bytes

    def interrupted_write(path, data):
        write(path, data[:1024])
        raise OSError("interrupted artifact write")

    with monkeypatch.context() as fault:
        fault.setattr(Path, "write_bytes", interrupted_write)
        with pytest.raises(CompilationError, match="CACHE_WRITE_FAILED"):
            UniverseCompiler().compile(pack, use_cache=True)
    assert artifact.read_bytes() == original
    assert list(artifact.parent.iterdir()) == [artifact]
    assert CompiledUniverse.load_from_cache(artifact).get_level(LEVEL).curriculum.curriculum.episode.time_limit == 1000
    UniverseCompiler().compile(pack, use_cache=True)
    # The edited pack has a new address; the superseded artifact is removed.
    (refreshed,) = artifact.parent.iterdir()
    assert refreshed != artifact
    assert CompiledUniverse.load_from_cache(refreshed).get_level(LEVEL).curriculum.curriculum.episode.time_limit == 200
    # Republishing at the same address keeps the operator's file mode.
    refreshed.chmod(0o640)
    refreshed.write_bytes(b"an unreadable artifact")
    UniverseCompiler().compile(pack, use_cache=True)
    assert list(artifact.parent.iterdir()) == [refreshed]
    assert refreshed.stat().st_mode & 0o777 == 0o640
    assert CompiledUniverse.load_from_cache(refreshed).get_level(LEVEL).curriculum.curriculum.episode.time_limit == 200
