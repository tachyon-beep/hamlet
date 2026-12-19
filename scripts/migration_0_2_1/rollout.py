"""Capture CPU rollouts with a single checkout's compiler, runtime and test helpers.

Run as an isolated file from verify.py so neither the installed package nor the
parent interpreter can supply the other checkout's code.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import msgpack
import torch

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledUniverse


def _freeze(tensor: torch.Tensor) -> tuple[str, list[int], bytes]:
    return str(tensor.dtype), list(tensor.shape), tensor.detach().cpu().contiguous().numpy().tobytes()


def _prefer_item(names: dict[int, str], legal: list[int], previous: str | None, fallback: int) -> int:
    """Exercise the old item verbs without editing a world or forcing an illegal action."""
    preferred: tuple[str, ...]
    if previous == "GET":
        preferred = ("ITEM_INVENTORY_", "USE_SLOT_", "DROP_SLOT_")
    elif previous is not None and previous.startswith(("USE_SLOT_", "ITEM_INVENTORY_")):
        preferred = ("DROP_SLOT_",)
    else:
        return next((index for index in legal if names[index] == "GET"), fallback)
    for prefix in preferred:
        for index in legal:
            if names[index].startswith(prefix):
                return index
    return fallback


def _trace(universe: CompiledUniverse, level: str, *, prefer_items: bool) -> tuple[str, int, dict[str, object] | None]:
    from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode

    rng = random.Random(187)
    torch.manual_seed(233)
    worlds = ("w0", "w1", "w2")
    env = create_world_environment(universe, level=level, worlds=worlds, device="cpu")
    initial, step = start_manual_episode(env)
    names = env.get_action_names()
    played: Counter[str] = Counter()
    data: list[object] = [_freeze(initial), env.items_per_world]
    previous: list[str | None] = [None] * len(worlds)
    ticks = min(24, universe.get_level(level).settings.episode.time_limit) if prefer_items else 24
    for _ in range(ticks):
        masks = env.get_action_masks()
        choices = []
        for lane, row in enumerate(masks):
            legal = row.nonzero().flatten().tolist()
            sampled = rng.choice(legal or [0])
            selected = _prefer_item(names, legal, previous[lane], sampled) if prefer_items else sampled
            choices.append(selected)
            if legal:
                played[names[selected]] += 1
                previous[lane] = names[selected]
        actions = torch.tensor(choices, dtype=torch.int64)
        result = step(actions)
        data.append(tuple(map(_freeze, (masks, actions, result.observations, result.rewards, result.dones))))
        if result.dones.all().item():
            break
    # The original digest captures action IDs, but a renaming or permutation
    # of unsampled verbs can leave the sampled tensor stream unchanged.
    vocabulary: dict[str, object] | None = (
        {"actions": [names[i] for i in range(env.action_dim)], "played": dict(played)} if env.items_per_world else None
    )
    return hashlib.sha256(msgpack.packb(data, use_bin_type=True)).hexdigest(), len(data) - 2, vocabulary


def capture(root: Path, schema: str, destination: Path) -> None:
    sys.path[:0] = [str(root / "src"), str(root)]
    import townlet
    from scripts.validate_compiler_cli import CONFIGS_ROOT, EXPECTED_FAIL_DIRS, iter_config_dirs
    from townlet.config import CONFIG_SCHEMA_VERSION
    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.compiler import UniverseCompiler
    from townlet.universe.errors import CompilationError

    if not Path(townlet.__file__).resolve().is_relative_to(root / "src") or CONFIGS_ROOT != root / "configs":
        raise RuntimeError(f"Compiler and fixtures must both come from {root}")
    if CONFIG_SCHEMA_VERSION != schema:
        raise ValueError(f"Expected configuration schema {schema} at {root}, found {CONFIG_SCHEMA_VERSION}")
    torch.set_num_threads(1)
    records: dict[str, dict[str, object]] = {}
    for pack in iter_config_dirs(CONFIGS_ROOT):
        key = pack.relative_to(CONFIGS_ROOT).as_posix()
        try:
            compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
        except CompilationError as exc:
            if pack.name not in EXPECTED_FAIL_DIRS or not exc.issues or any(issue.code is None for issue in exc.issues):
                raise
            records[key] = {"diagnostics": [issue.code for issue in exc.issues]}
            continue
        if pack.name in EXPECTED_FAIL_DIRS:
            raise ValueError(f"Negative fixture unexpectedly compiled at {pack}")
        # Exercise the serialized form of each compiler's output, including group tables.
        loaded = CompiledUniverse.from_dict(compiled.to_dict())
        levels = {}
        items = {}
        for name in compiled.all_levels:
            digest, ticks, vocabulary = _trace(loaded, name, prefer_items=False)
            levels[name] = (digest, ticks)
            if vocabulary is not None:
                action_digest, action_ticks, actions = _trace(loaded, name, prefer_items=True)
                if actions is None or actions["actions"] != vocabulary["actions"]:
                    raise ValueError(f"Unstable item vocabulary at {key}/{name}")
                items[name] = {**actions, "digest": action_digest, "steps": action_ticks}
        records[key] = {"levels": levels}
        if items:
            records[key]["item_levels"] = items
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(records, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    capture(Path(sys.argv[1]).resolve(strict=True), sys.argv[2], Path(sys.argv[3]))
