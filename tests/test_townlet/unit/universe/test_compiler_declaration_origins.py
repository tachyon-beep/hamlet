"""Compiler-domain refusals retain discovery origins after transport relocation."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.metadata import MetadataCompiler
from townlet.universe.errors import CompilationError
from townlet.universe.raw_configs_v21 import RawConfigsV21


@pytest.fixture
def relocated_pack(tmp_path: Path) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/model_config"), pack)
    for original, relocated in (
        ("experiment.yaml", "definitions/project.yml"),
        ("levels/L0_test/curriculum.yaml", "levels/L0_test/scene/timing.yml"),
        ("levels/L0_test/rules.yaml", "levels/L0_test/mechanics/resources.yml"),
        ("levels/L0_test/affordances.yaml", "levels/L0_test/mechanics/opportunities.yml"),
    ):
        target = pack / relocated
        target.parent.mkdir(parents=True, exist_ok=True)
        (pack / original).rename(target)
    return pack


def _metadata_compiler() -> MetadataCompiler:
    return MetadataCompiler(
        schema_version="test",
        compiler_version="test",
        get_git_sha=lambda: "test",
    )


@pytest.mark.parametrize("failure", ["version", "day_length"])
def test_metadata_refusals_name_relocated_declaration(relocated_pack: Path, failure: str) -> None:
    raw = RawConfigsV21.from_experiment_dir(relocated_pack)
    compiled = UniverseCompiler().compile(relocated_pack, primary_level="L0_test", use_cache=False)
    level = compiled.get_level("L0_test")
    assert raw.source_map is not None
    if failure == "version":
        raw.experiment.experiment.version = ""
        key = "experiment:version"
        expected_code = "UAC-META-VERSION"
    else:
        level.curriculum.curriculum.active_temporal = True
        level.curriculum.curriculum.day_length = None
        key = "levels/L0_test/curriculum:day_length"
        expected_code = "UAC-META-DAY-LENGTH"

    with pytest.raises(CompilationError) as raised:
        _metadata_compiler().build_universe_metadata(
            raw,
            level,
            experiment_dir=relocated_pack,
            config_hash="transport",
            config_mtime=0.0,
            provenance_id="provenance",
        )

    issue = raised.value.issues[0]
    assert issue.code == expected_code
    assert issue.location == raw.source_map.lookup(key)
    assert issue.location is not None and issue.location.rsplit(":", 1)[-1].isdigit()
    assert ".yaml" not in issue.message
