"""Actions, groups and experiment schema versions are pinned to the supported version."""

import shutil
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from townlet.config.actions_config import ActionsConfigRoot
from townlet.config.experiment_config import ExperimentConfigRoot
from townlet.config.groups_config import GroupsConfig
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

_SUPPORTED_VERSION = "1.0"

_PACK_DTOS: list[tuple[str, type[BaseModel], dict[str, Any]]] = [
    ("actions", ActionsConfigRoot, {"custom_actions": [], "labels": {"preset": "gaming"}}),
    (
        "groups",
        GroupsConfig,
        {
            "groups": [{"kind": "agent", "name": "agent", "identity": "observed", "capacity": 1, "members": []}],
            "traits": {},
            "member_traits": {},
        },
    ),
    ("experiment", ExperimentConfigRoot, {"experiment_name": "pack", "metadata": {"name": "Pack", "description": "A pack"}}),
]


@pytest.mark.parametrize(("family", "dto", "payload"), _PACK_DTOS)
def test_pack_version_is_pinned(family: str, dto: type[BaseModel], payload: dict[str, Any]) -> None:
    dto.model_validate({"version": _SUPPORTED_VERSION, **payload})
    with pytest.raises(ValidationError) as caught:
        dto.model_validate({"version": "2.0", **payload})
    issue = caught.value.errors()[0]
    assert issue["loc"] == ("version",)
    assert issue["type"] == "literal_error"


@pytest.mark.parametrize("family", ["actions", "groups", "experiment"])
def test_unsupported_pack_version_refuses_at_its_authored_line(tmp_path: Path, family: str) -> None:
    pack = tmp_path / family
    shutil.copytree(Path("configs/simple"), pack)
    document = pack / f"{family}.yaml"
    document.write_text(document.read_text().replace('version: "1.0"', 'version: "2.0"', 1))

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)

    issue = next(issue for issue in caught.value.issues if issue.code == ErrorCode.LOAD_ERROR)
    assert issue.location == f"{document}:2"
    assert issue.message == f"Invalid {family} declaration (version): Input should be '1.0'"
