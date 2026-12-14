"""A typo must never switch a level into complete-set action masking."""

import shutil
from pathlib import Path

import pytest
import yaml

from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


@pytest.mark.parametrize(
    ("source", "level", "typo"),
    [
        ("aspatial_test", "L0", "WIAT"),
        ("default_curriculum", "L1_full_observability", "WIAT"),
        ("test/items_smoke", "L0_smoke", "USE_SLOT_3"),
    ],
)
def test_unknown_enabled_action_is_located_before_reachability(tmp_path: Path, source: str, level: str, typo: str) -> None:
    pack = shutil.copytree(Path("configs") / source, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels" / level / "curriculum.yaml"
    data = yaml.safe_load(path.read_text())
    data["curriculum"]["enabled_actions"]["custom"].append(typo)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    line = next(n for n, text in enumerate(path.read_text().splitlines(), 1) if typo in text)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert issue.code == "ENABLED_ACTIONS_INVALID"
    assert typo in issue.message
    assert issue.location == f"{path}:{line}"


def test_composed_action_names_can_still_select_the_complete_set(tmp_path: Path) -> None:
    pack = shutil.copytree("configs/test/items_smoke", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels/L0_smoke/curriculum.yaml"
    data = yaml.safe_load(path.read_text())
    selected = ["WAIT", "INTERACT", "GET", "USE_SLOT_2", "UP", "DOWN", "LEFT", "RIGHT"]
    data["curriculum"]["enabled_actions"]["custom"] = selected
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    level = UniverseCompiler().compile(pack, use_cache=False).get_level("L0_smoke")
    assert {a.name for a in level.runtime_action_space.actions if a.enabled} == set(selected)
