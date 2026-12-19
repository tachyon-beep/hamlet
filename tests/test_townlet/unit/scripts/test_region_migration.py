"""The 0.2.1 migration counts wall regions without rewriting the pack's existing YAML."""

from pathlib import Path

import pytest
import yaml

from scripts.migration_0_2_1.regions import migrate


@pytest.mark.parametrize("cell,issue", [([1], "rank 2"), ([1, 1, 1], "rank 2"), ([-1, 0], "outside"), ([3, 1], "outside")])
def test_reject_malformed_coordinates_before_region_counting(tmp_path, cell, issue):
    path = tmp_path / "geometry.yml"
    original = (
        "arena:\n  axes: [{size: 3, boundary: wrap}, {size: 2, boundary: clamp}]\n"
        f"  blocked: [{cell}]\n"
        "  zones: {}\n  placement: {resample: never, affordances: {}}\n  spawn: {type: fixed, at: [1, 0]}\n"
    )
    path.write_text(original)
    with pytest.raises(ValueError, match=rf"geometry\.yml: Blocked cell .*{issue}"):
        migrate(tmp_path)
    assert path.read_text() == original


def test_migrate_only_unmigrated_grid_declarations(tmp_path: Path):
    path = tmp_path / "nested/floor.yml"
    path.parent.mkdir()
    text = (
        "# Keep the spelling.\r\narena:\r\n    boundary: [wrap, clamp]  # X seam joins two cells\r\n"
        '    map: {rows: ["#..#", "....", ".##."], legend: {"#": blocked, ".": free}}\r\n'
        "    placement: {resample: never, affordances: {}}\r\n    spawn: {type: fixed, at: [1, 1]}\r\n"
        "---\r\narena: {axes: [{size: 2, boundary: clamp}, {size: 2, boundary: clamp}], blocked: [], zones: {}, "
        "placement: {resample: never, affordances: {}}, spawn: {type: fixed, at: [0, 0]}}\r\n"
        "---\r\narena: {bounds: [[0, 3]], boundary: clamp, zones: {}}\r\n"
        "---\r\narena: {axes: [], max_structure_regions: 12} # explicit\r\n"
        "---\r\nmetadata: {arena: {blocked: []}}\r\n"
    )
    path.write_bytes(text.encode())
    migrate(tmp_path)
    expected = text.replace("    boundary:", "    max_structure_regions: 2\r\n    boundary:", 1).replace(
        "{axes:", "{max_structure_regions: 0, axes:", 1
    )
    assert path.read_bytes() == expected.encode()
    migrate(tmp_path)
    assert path.read_bytes() == expected.encode()


def test_migrate_nd_and_duplicate_cells(tmp_path: Path):
    path = tmp_path / "world.yaml"
    path.write_text(
        "arena:\n"
        "  axes: [{size: 3, boundary: clamp}, {size: 2, boundary: clamp}, {size: 4, boundary: wrap}]\n"
        "  blocked: [[2, 1, 1], [0, 0, 0], [0, 0, 3], [0, 0, 3]]\n"
        "  zones: {}\n  placement: {resample: never, affordances: {}}\n  spawn: {type: fixed, at: [1, 0, 0]}\n"
    )
    migrate(tmp_path)
    assert yaml.safe_load(path.read_text())["arena"]["max_structure_regions"] == 2


def test_migration_names_invalid_map_transport(tmp_path: Path):
    path = tmp_path / "layout.yaml"
    path.write_text(
        "arena:\n  boundary: [clamp, clamp]\n"
        "  map: {rows: ['.?'], legend: {'.': free}}\n"
        "  placement: {resample: never, affordances: {}}\n  spawn: {type: fixed, at: [0, 0]}\n"
    )
    original = path.read_bytes()
    with pytest.raises(ValueError, match=r"(?s)layout\.yaml: .*unknown map character"):
        migrate(tmp_path)
    assert path.read_bytes() == original
