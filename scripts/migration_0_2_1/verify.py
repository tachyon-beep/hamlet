"""Verify the shipped schema 5 packs against their schema 4 CPU rollouts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from scripts.migration_0_2_1 import migrate, migrate_4_to_5
from scripts.validate_compiler_cli import REPO_ROOT
from townlet.universe.declarations import config_documents

BASELINE = Path(__file__).with_name("schema4-rollouts.json")
Records = dict[str, dict[str, Any]]


def compare_sources(before: Path, after: Path) -> int:
    def declarations(root: Path) -> dict[str, bytes]:
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in config_documents(root)}

    old, new = declarations(before), declarations(after)
    changed = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
    if changed or not old:
        raise ValueError(f"Different or empty YAML trees at {before} and {after}: {', '.join(changed)}")
    return len(old)


def compare(expected: Records, actual: Records) -> None:
    if not expected:
        raise ValueError("Cannot compare an empty baseline")
    changes = sorted(expected.keys() ^ actual.keys())
    for pack in sorted(expected.keys() & actual.keys()):
        before, after = expected[pack], actual[pack]
        if "diagnostics" in before or "diagnostics" in after:
            if before != after:
                changes.append(f"{pack}/diagnostics")
            continue
        old_items, new_items = before.get("item_levels", {}), after.get("item_levels", {})
        for name in sorted(old_items.keys() | new_items.keys()):
            if old_items.get(name) != new_items.get(name):
                changes.append(f"{pack}/{name}/item actions")
        old, new = before["levels"], after["levels"]
        for name in sorted(old.keys() | new.keys()):
            if old.get(name) != new.get(name):
                changes.append(f"{pack}/{name}")
    if changes:
        raise ValueError(f"Pack, diagnostic or rollout changes: {', '.join(changes)}")


def summarize(records: Records) -> str:
    valid = [pack["levels"] for pack in records.values() if "levels" in pack]
    levels = sum(len(pack) for pack in valid)
    steps = sum(count for pack in valid for _, count in pack.values())
    summary = f"{len(valid)} valid packs, {levels} levels, {steps} steps, {len(records) - len(valid)} negative fixtures"
    extra = [trace["steps"] for pack in records.values() for trace in pack.get("item_levels", {}).values()]
    if extra:
        summary += f", {len(extra)} extra item traces ({sum(extra)} steps)"
    return summary


def _capture(root: Path, schema: str, work: Path) -> Records:
    path = work / f"schema-{schema}.json"
    subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).with_name("rollout.py")), str(root), schema, str(path)],
        cwd=root,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        check=True,
    )
    records: Records = json.loads(path.read_text(encoding="utf-8"))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, help="also execute a trusted schema 4 checkout and migrate its configs by both routes")
    args = parser.parse_args()
    expected = json.loads(BASELINE.read_text(encoding="utf-8"))
    with TemporaryDirectory() as temp:
        work = Path(temp)
        if args.before is not None:
            before = args.before.resolve(strict=True)
            compare(expected, _capture(before, "4.0.0", work))
            for convert in (migrate_4_to_5, migrate):
                migrated = work / convert.__name__
                convert(before / "configs", migrated)
                count = compare_sources(migrated, REPO_ROOT / "configs")
                print(f"{convert.__name__} reproduced {count} shipped YAML files byte for byte")
        current = _capture(REPO_ROOT, "5.0.0", work)
        compare(expected, current)
        print(f"Schema 4 rollouts and diagnostics matched for {summarize(current)}")


if __name__ == "__main__":
    main()
