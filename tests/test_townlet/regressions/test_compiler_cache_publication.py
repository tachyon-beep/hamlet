"""Cache inspection and publication through the compiler's public entry points."""

import json
import shutil
import subprocess
import sys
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
    training = pack / "levels" / LEVEL / "level.yaml"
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
    assert CompiledUniverse.load_from_cache(artifact).get_level(LEVEL).settings.episode.time_limit == 1000
    UniverseCompiler().compile(pack, use_cache=True)
    # The edited pack has a new address; the superseded artifact is removed.
    (refreshed,) = artifact.parent.iterdir()
    assert refreshed != artifact
    assert CompiledUniverse.load_from_cache(refreshed).get_level(LEVEL).settings.episode.time_limit == 200
    # Republishing at the same address keeps the operator's file mode.
    refreshed.chmod(0o640)
    refreshed.write_bytes(b"an unreadable artifact")
    UniverseCompiler().compile(pack, use_cache=True)
    assert list(artifact.parent.iterdir()) == [refreshed]
    assert refreshed.stat().st_mode & 0o777 == 0o640
    assert CompiledUniverse.load_from_cache(refreshed).get_level(LEVEL).settings.episode.time_limit == 200


def edit(pack):
    """Any change gives the pack a new address, so its artifact is out of date."""
    settings = pack / "levels" / LEVEL / "level.yaml"
    settings.write_text(settings.read_text() + "\n# edited\n")


def test_a_compile_succeeds_when_another_process_removed_the_old_artifact_first(tmp_path, monkeypatch, caplog):
    pack, artifact = cached_pack(tmp_path)
    edit(pack)
    unlink = Path.unlink

    def beaten(path, *args, **kwargs):
        if path == artifact:
            unlink(path)
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", beaten)
    assert cli.main(["compile", str(pack)]) == 0
    assert not artifact.exists() and len(list(artifact.parent.iterdir())) == 1
    assert not [record for record in caplog.records if record.levelname == "WARNING"]


def test_an_old_artifact_that_cannot_be_removed_is_a_warning(tmp_path):
    pack, artifact = cached_pack(tmp_path)
    edit(pack)
    # A folder stands in for a protected file. The system refuses to unlink either.
    artifact.unlink()
    artifact.mkdir()

    def run(*arguments):
        command = [sys.executable, "-m", "townlet.universe", *arguments]
        return subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)

    compiled = run("compile", str(pack))
    assert compiled.returncode == 0, compiled.stderr
    assert "Compilation succeeded" in compiled.stdout
    assert compiled.stderr.count(str(artifact)) == 1 and "Traceback" not in compiled.stderr
    inspected = run("inspect", str(pack), "--format", "json")
    assert inspected.returncode == 0, inspected.stderr
    report = json.loads(inspected.stdout)
    assert report["freshness"]["status"] == "fresh" and report["artifact"] in compiled.stdout
