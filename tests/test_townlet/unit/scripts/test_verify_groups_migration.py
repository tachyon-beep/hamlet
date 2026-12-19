"""Independent regression checks for the schema 4 to 5 release comparison."""

from pathlib import Path

import pytest

from scripts.migration_0_2_1.verify import compare, compare_sources, summarize


def test_reports_all_differences_by_pack_and_level() -> None:
    source = {"pack": {"levels": {"L0": ["a", 24], "L2": ["b", 4]}}, "refusal": {"diagnostics": ["code1"]}}
    target = {"pack": {"levels": {"L0": ["a", 23], "L1": ["c", 4]}}, "refusal": {"diagnostics": ["code2"]}, "new": {}}
    with pytest.raises(ValueError) as error:
        compare(source, target)
    for key in ("pack/L0", "pack/L1", "pack/L2", "refusal/diagnostics", "new"):
        assert key in str(error.value)
    assert summarize(source) == "1 valid packs, 2 levels, 28 steps, 1 negative fixtures"


def test_cannot_pass_without_a_measurement() -> None:
    with pytest.raises(ValueError, match="empty"):
        compare({}, {})


def test_yaml_comparison_checks_both_file_roster_and_content(tmp_path: Path) -> None:
    before = tmp_path / "before"
    after = tmp_path / "after"
    for root in (before, after):
        root.mkdir()
        (root / "a.yml").write_bytes(b"a: 1\n")
        (root / "b.yaml").write_bytes(b"b: 1\n")
    (after / ".compiled").mkdir()
    (after / ".compiled" / "ignored.yaml").touch()
    assert compare_sources(before, after) == 2
    (after / "a.yml").write_bytes(b"a: 1\r\n")
    (after / "b.yaml").unlink()
    (after / "c.yaml").touch()
    with pytest.raises(ValueError) as error:
        compare_sources(before, after)
    for name in ("a.yml", "b.yaml", "c.yaml"):
        assert name in str(error.value)


def test_renamed_item_action_cannot_pass_a_matching_rollout() -> None:
    levels = {"L0": ["same", 10]}
    before = {"levels": levels, "item_levels": {"L0": {"actions": ["WAIT", "GET"], "played": {"WAIT": 30}}}}
    after = {"levels": levels, "item_levels": {"L0": {"actions": ["WAIT", "TAKE"], "played": {"WAIT": 30}}}}
    with pytest.raises(ValueError, match="pack/L0/item"):
        compare({"pack": before}, {"pack": after})
    with pytest.raises(ValueError, match="pack/L0/item"):
        compare({"pack": before}, {"pack": {"levels": levels}})


def test_item_rollout_prioritizes_the_legacy_verb_cycle_using_only_current_legal_ids() -> None:
    from scripts.migration_0_2_1.rollout import _prefer_item

    names = {0: "WAIT", 1: "GET", 2: "USE_SLOT_0", 3: "DROP_SLOT_0", 4: "ITEM_INVENTORY_LUNCHBOX_EAT"}
    assert _prefer_item(names, [0], None, 0) == 0
    assert _prefer_item(names, [0, 1], None, 0) == 1
    assert _prefer_item(names, [0, 2, 3], "GET", 0) == 2
    assert _prefer_item(names, [0, 3, 4], "GET", 0) == 4
    assert _prefer_item(names, [0, 2, 3], "USE_SLOT_0", 0) == 3
    assert _prefer_item(names, [0, 3, 4], "ITEM_INVENTORY_LUNCHBOX_EAT", 0) == 3
    assert _prefer_item(names, [0], "GET", 0) == 0


def test_summarizes_additional_item_steps_separately_from_the_original_rollout() -> None:
    source = {"pack": {"levels": {"L0": ["a", 24]}, "item_levels": {"L0": {"steps": 10}}}}
    assert summarize(source) == "1 valid packs, 1 levels, 24 steps, 0 negative fixtures, 1 extra item traces (10 steps)"
