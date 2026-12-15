"""Structure tokens on a shipped walled arena: one row per blocked region, gated by vision.

`configs/test/two_rooms` is a 7x3 grid whose wall column x=3 is blocked at (3, 0) and (3, 2).
Under partial vision a wall row is present only while its cell is in range, and an out-of-range
row publishes nothing, so the width never changes.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.universe.compiler import UniverseCompiler

PACK = Path("configs/test/two_rooms")
LEVEL = "L1_two_rooms"


def _structure_rows(observation: torch.Tensor, level) -> dict[str, torch.Tensor]:
    refs = [binding.filler_ref.rsplit(":", 1)[0] for binding in level.token_spec.get_type("structure").slot_bindings]
    rows = [(start, end) for type_name, _slot, start, end in level.token_spec.row_layout() if type_name == "structure"]
    return {ref: observation[:, start:end] for ref, (start, end) in zip(refs, rows, strict=True)}


def _universe(tmp_path: Path, *, vision: str):
    pack = tmp_path / "two_rooms"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    curriculum = pack / "levels" / LEVEL / "curriculum.yaml"
    curriculum.write_text(curriculum.read_text().replace("active_vision: global\n  vision_range: null", vision))
    return UniverseCompiler().compile(pack, use_cache=False)


def _observe_at(universe, positions: list[list[int]]) -> torch.Tensor:
    env = create_world_environment(universe, level=LEVEL, worlds=tuple(f"w{i}" for i in range(len(positions))), device="cpu")
    start_manual_episode(env)
    env.positions[:] = torch.tensor(positions, dtype=env.positions.dtype)
    return env._get_observations()


def test_full_vision_publishes_both_regions(tmp_path: Path) -> None:
    universe = _universe(tmp_path, vision="active_vision: global\n  vision_range: null")
    level = universe.get_level(LEVEL)
    assert level.token_spec.census["structure"] == 2
    rows = _structure_rows(_observe_at(universe, [[0, 1], [6, 1]]), level)
    assert sorted(rows) == ["region:3,0", "region:3,2"]
    for ref, row in rows.items():
        assert row[:, 0].tolist() == [1.0, 1.0], ref


@pytest.mark.parametrize(
    ("position", "present"),
    (
        # vision_range 0.3 on the 7-wide axis is a manhattan radius of ceil(0.3 * 7 / 2) = 2.
        ([2, 0], {"region:3,0": 1.0, "region:3,2": 0.0}),  # distances 1 and 3
        ([2, 2], {"region:3,0": 0.0, "region:3,2": 1.0}),  # distances 3 and 1
        ([3, 1], {"region:3,0": 1.0, "region:3,2": 1.0}),  # the doorway: both at distance 1
        ([0, 1], {"region:3,0": 0.0, "region:3,2": 0.0}),  # both at distance 4
    ),
)
def test_partial_vision_toggles_wall_presence_by_range(tmp_path: Path, position: list[int], present: dict[str, float]) -> None:
    universe = _universe(tmp_path, vision="active_vision: partial\n  vision_range: 0.3")
    level = universe.get_level(LEVEL)
    global_width = (
        _universe(tmp_path / "global", vision="active_vision: global\n  vision_range: null").get_level(LEVEL).token_spec.total_dims
    )
    assert level.token_spec.total_dims == global_width
    rows = _structure_rows(_observe_at(universe, [position]), level)
    for ref, row in rows.items():
        assert row[0, 0].item() == present[ref], ref
        if present[ref] == 0.0:
            assert row.abs().sum().item() == 0.0, ref
        else:
            assert row[0, 1:].abs().sum().item() > 0.0, ref
