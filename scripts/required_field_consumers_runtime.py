#!/usr/bin/env python3
"""Measure which reads of a family's classes execute, against the static report's read sites.

``required_field_consumers.py`` finds reads in source. This companion runs one real pack on
the CPU (compile, then step one level, cycling its legal actions) with the family's classes
instrumented, and records each field read with the townlet line that made it. It then asks
the static tracer which of those lines it resolved to the same field.

A read the tracer did not resolve is a measured blind spot: reflection (``getattr`` in a
hash or a serializer), a receiver with no inferred class, or a line the tracer attributes
differently. A static site that never ran says nothing: this run covers one pack.

It is a measurement, not a gate, and always exits 0 when the run completes.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections.abc import Callable, Sequence

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import required_field_consumers as static_report  # noqa: E402

# (class, field) -> {(path under the scan root, line)}
Reads = dict[tuple[str, str], set[tuple[str, int]]]


def instrument(cls: type, names: frozenset[str], scan_root: pathlib.Path, reads: Reads) -> Callable[[], None]:
    """Record every read of ``names`` on instances of ``cls`` with the nearest townlet frame."""
    original = cls.__getattribute__
    prefix = str(scan_root) + "/"

    def traced(self: object, name: str) -> object:
        if name in names:
            frame = sys._getframe(1)
            while frame is not None and not frame.f_code.co_filename.startswith(prefix):
                frame = frame.f_back
            if frame is not None:
                reads.setdefault((cls.__name__, name), set()).add((frame.f_code.co_filename[len(prefix) :], frame.f_lineno))
        return original(self, name)

    type.__setattr__(cls, "__getattribute__", traced)
    return lambda: type.__setattr__(cls, "__getattribute__", original)


def run_pack(pack: pathlib.Path, level_name: str, steps: int) -> None:
    """Compile the pack without the cache and step one level on the CPU, cycling its legal actions."""
    import torch

    from townlet.determinism import seed_all
    from townlet.environment.viewer_world import ViewerWorld
    from townlet.universe.compiler import UniverseCompiler

    universe = UniverseCompiler().compile(pack, use_cache=False)
    level = universe.get_level(level_name)
    roster = level.run.identity.world_roster
    seed = level.run.identity.seed
    seed_all(seed)
    env = ViewerWorld.from_universe(
        universe,
        level_name=level_name,
        num_agents=len(roster.world_ids),
        device="cpu",
        world_roster=roster,
        training_seed=seed,
        lane_world_ids=roster.world_ids,
    )
    env.begin_viewer_episode()
    for step in range(steps):
        masks = env.get_action_masks()
        actions = torch.zeros(masks.shape[0], dtype=torch.long)
        for lane in range(masks.shape[0]):
            legal = masks[lane].nonzero().flatten().tolist()
            actions[lane] = legal[step % len(legal)]
        _, _, dones, _ = env.step_viewer_episode(actions)
        if bool(dones.all()):
            env.end_viewer_episode()
            env.begin_viewer_episode()


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Compare executed reads of a family's classes with the static report's read sites.")
    parser.add_argument("--family", required=True, choices=list(static_report.iter_families()), help="Declaration family")
    parser.add_argument("--pack", required=True, type=pathlib.Path, help="Config pack to compile and run")
    parser.add_argument("--level", required=True, help="Level of the pack to step")
    parser.add_argument("--steps", required=True, type=int, help="Environment steps to run")
    parser.add_argument(
        "--product", required=True, action="append", help="Compiled class to instrument besides the declaration classes (repeatable)"
    )
    arguments = parser.parse_args(argv[1:])

    family = static_report.FAMILIES[arguments.family]
    scan_root = REPOSITORY_ROOT / family.scan_root
    analysis = static_report.analyse(scan_root, family.registry)
    program = analysis.program

    tracked = [*family.declaration_classes, *arguments.product]
    missing = [cid for cid in tracked if cid not in program.classes]
    if missing:
        parser.error(f"No such class under {family.scan_root}: {', '.join(missing)}")

    import importlib

    reads: Reads = {}
    restore: list[Callable[[], None]] = []
    for cid in tracked:
        info = program.classes[cid]
        module = importlib.import_module(program.modules[info.path].dotted)
        names = frozenset(name for name, field in info.fields.items() if field.declared)
        restore.append(instrument(getattr(module, info.name), names, scan_root, reads))
    try:
        run_pack(arguments.pack, arguments.level, arguments.steps)
    finally:
        for undo in restore:
            undo()

    print(f"Runtime read check: family `{family.name}`, pack {arguments.pack}, level {arguments.level}, {arguments.steps} steps, CPU.")
    print(f"Instrumented classes: {', '.join(tracked)}.")
    print()
    print("| Class | Field | Executed read sites | Resolved by the tracer | Not resolved |")
    print("|---|---|---|---|---|")
    executed = 0
    resolved = 0
    missed: list[tuple[str, str, str, int]] = []
    for cid in tracked:
        for name, field in program.classes[cid].fields.items():
            if not field.declared:
                continue
            sites = reads.get((program.classes[cid].name, name), set())
            known = analysis.findings.typed_reads.get((cid, name), set())
            unresolved = sorted(sites - known)
            executed += len(sites)
            resolved += len(sites) - len(unresolved)
            missed.extend((cid, name, path, line) for path, line in unresolved)
            print(f"| {cid} | {name} | {len(sites)} | {len(sites) - len(unresolved)} | {len(unresolved)} |")
    print()
    print(f"Executed read sites: {executed}. Resolved by the tracer: {resolved}. Not resolved: {executed - resolved}.")
    print()
    print("Executed reads the tracer did not resolve, by line:")
    by_line: dict[tuple[str, int], list[str]] = {}
    for cid, name, path, line in missed:
        by_line.setdefault((path, line), []).append(f"{cid}.{name}")
    for (path, line), fields in sorted(by_line.items()):
        print(f"- {path}:{line} ({len(fields)} field(s)): {', '.join(sorted(fields))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
