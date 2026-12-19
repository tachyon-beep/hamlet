"""Item command delays start at the physical tick when the item is used."""

import shutil
from pathlib import Path

import torch
import yaml

from tests.test_townlet.helpers.item_episode import place_agents_at_origin, place_start_item_at_origin
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.universe.compiler import UniverseCompiler


def test_item_delay_uses_current_tick(tmp_path: Path, monkeypatch):
    pack = shutil.copytree("configs/test/items_smoke", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    level = "L0_smoke"
    place_start_item_at_origin(pack, level, "apple")
    path = pack / "items.yaml"
    items = yaml.safe_load(path.read_text())
    apple = next(t for t in items["items"]["item_types"] if t["id"] == "apple")
    apple["programs"]["use"] = [{"delay": "2", "do": [{"modify": "money", "value": "money + 1.0"}]}]
    path.write_text(yaml.safe_dump(items, sort_keys=False))
    path = pack / "stratum.yaml"
    stratum = yaml.safe_load(path.read_text())
    stratum["stratum"]["temporal_support"] = "enabled"
    path.write_text(yaml.safe_dump(stratum, sort_keys=False))
    path = pack / "levels" / level / "level.yaml"
    declaration = yaml.safe_load(path.read_text())
    declaration["level"].update(active_temporal=True, day_length=24)
    path.write_text(yaml.safe_dump(declaration, sort_keys=False))

    universe = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    env = create_world_environment(universe, level=level, worlds=("first", "second"), device="cpu")
    place_agents_at_origin(env, monkeypatch)
    _, step = start_manual_episode(env)
    ids = env.action_ids
    for action in ("GET", "WAIT", "WAIT", "WAIT", "WAIT", "USE_SLOT_0"):
        step(torch.tensor([ids[action], ids["WAIT"]]))
    assert tuple(env.delayed_commands.scheduler.pending) == (7,)
    assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, 0.0]
    wait = torch.tensor([ids["WAIT"], ids["WAIT"]])
    step(wait)
    assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, 0.0]
    step(wait)
    assert env.vfs_registry.get("money", reader="engine").tolist() == [1.0, 0.0]
    assert not env.delayed_commands.scheduler.pending
