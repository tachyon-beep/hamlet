"""Exercise the public object action API on a real, compiled two-world fixture."""

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.item_episode import place_agents_at_origin, place_start_item_at_origin
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.universe.compiler import UniverseCompiler


@pytest.fixture
def object_pack(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/items_smoke"), pack, ignore=shutil.ignore_patterns(".compiled"))
    place_start_item_at_origin(pack, "L0_smoke", "apple")
    return pack


@pytest.fixture
def object_env(object_pack, monkeypatch):
    def build(*, catalog=None):
        if catalog is not None:
            (object_pack / "items.yaml").write_text(yaml.safe_dump({"items": catalog}, sort_keys=False))
        universe = UniverseCompiler().compile(object_pack, use_cache=False, write_cache=False)
        env = create_world_environment(universe, level="L0_smoke", worlds=("first", "second"), device="cpu")
        place_agents_at_origin(env, monkeypatch)
        start_manual_episode(env)
        return env

    return build


@pytest.fixture
def catalog_data(object_pack):
    return yaml.safe_load((object_pack / "items.yaml").read_text())["items"]
