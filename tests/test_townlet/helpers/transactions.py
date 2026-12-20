"""Small authored transaction streams for training, recovery and information comparisons."""

import shutil
from pathlib import Path
from typing import Literal

import yaml


def transaction_pack(
    path: Path,
    *,
    worlds: int = 1,
    episodes: int = 3,
    minimum: int = 4,
    information: Literal["amount", "flag"] | None = None,
    fault: int | None = None,
    record: bool = False,
) -> Path:
    source = Path(__file__).resolve().parents[3] / "openspec/recovery/examples/transaction-alerts"
    shutil.copytree(source, path, ignore=shutil.ignore_patterns(".compiled"))
    settings = path / "levels/L0/level.yaml"
    level = yaml.safe_load(settings.read_text())
    level["run"]["identity"].update(worlds=worlds, episodes=episodes)
    level["run"]["envelope"]["checkpoint_interval"] = 1
    if record:
        level["run"]["envelope"]["recording"] = {
            "output_dir": "recordings",
            "max_queue_size": 128,
            "lane": 0,
            "compression": "lz4",
            "criteria": {"periodic": {"interval": 1}},
        }
    settings.write_text(yaml.safe_dump(level, sort_keys=False))
    controls = path / "learning.yaml"
    learning = yaml.safe_load(controls.read_text())
    learning["learner"]["replay"].update(capacity=256, min_size=minimum, batch_size=minimum)
    learning["evaluation"]["epsilon"] = 0.0
    learning["measures"] = {
        "fatigue_end": {
            "source": {"variable": "fatigue", "stat": "final"},
            "aggregate": {"over": "worlds", "by": "mean"},
            "empty": None,
            "better": "lower",
            "select": "true",
            "perspective": "actor",
        }
    }
    world_path = path / "world.yaml"
    world = yaml.safe_load(world_path.read_text())
    members = world["groups"]["groups"][0]["members"]
    if information is not None:
        amount = next(member for member in members if member["id"] == "amount")
        flag = {
            **amount,
            "id": "flag",
            "expression": "where(amount >= 80.0, 1.0, 0.0)",
            "initial_value": 0.0,
            "bounds": None,
            "normalization": dict(amount["normalization"], max=1.0),
        }
        members.insert(1, flag)
        hidden = flag if information == "amount" else amount
        hidden["exposed_to"] = []
        del hidden["semantic_type"], hidden["normalization"]
    if fault is not None:
        counter = dict(
            next(member for member in members if member["id"] == "alerted"), id="position_in_stream", lifetime="persistent", bounds=None
        )
        members.append(counter)
        writes = world["rules"]["rules"][0]["writes"]
        writes.append(dict(writes[0], variable_id="position_in_stream", expression="position_in_stream + 1.0"))
        learning["drive"]["extrinsic"][0].update(when="true", value=f"1.0 / ({fault}.0 - position_in_stream)")
    controls.write_text(yaml.safe_dump(learning, sort_keys=False))
    world_path.write_text(yaml.safe_dump(world, sort_keys=False))
    return path
