"""Run the baselines, the scripted policies and the probes on one level and one cohort.

Writes ``<level>__<cohort>[__<tag>].json`` under ``--out``: the shared starts once, then one
record per policy, world and episode. Every policy starts from a fresh world, and the run
fails unless all of them met the same spawn cells and affordance layouts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402
import policies  # noqa: E402


def _policy(name: str, static: harness.Static) -> harness.Policy | harness.Explore:
    if name == "random":
        return harness.Explore(name, None, 1.0)
    if name.startswith("eps:"):
        _, base, epsilon = name.split(":")
        return harness.Explore(name, policies.build(base, static), float(epsilon))
    return policies.build(name, static)


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _write(target: Path, meta: dict[str, Any], starts: list[dict[str, Any]], results: list[dict[str, Any]]) -> None:
    """One start and one record per line, so the file stays small and diffs stay readable."""
    lines = ["{", f'"meta": {_dump(meta)},', '"starts": [', ",\n".join(_dump(start) for start in starts), "],", '"policies": [']
    blocks = []
    for result in results:
        head = {key: value for key, value in result.items() if key != "records"}
        records = ",\n".join(_dump(record) for record in result["records"])
        blocks.append(f'{{"summary": {_dump(head)},\n"records": [\n{records}\n]}}')
    lines += [",\n".join(blocks), "]", "}"]
    target.write_text("\n".join(lines) + "\n")
    json.loads(target.read_text())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", choices=harness.LEVELS, required=True)
    p.add_argument("--cohort", choices=("heldout", "dev"), required=True)
    p.add_argument("--episodes", type=int, required=True, help="vector episodes per policy; the study used 10")
    p.add_argument("--policies", default=None, help="comma-separated names; default is every policy for the level")
    p.add_argument("--tag", default=None, help="suffix for the output file name")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)

    chosen = policies.names(a.level) if a.policies is None else a.policies.split(",")
    results: list[dict[str, Any]] = []
    starts: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    for name in chosen:
        started = time.perf_counter()
        world = harness.build_world(a.level, a.cohort)
        result = harness.run_policy(world, _policy(name, world.static), a.episodes, keep_rewards=name == "wait", first_episode=1)
        met = result.pop("starts")
        if starts and met != starts:
            raise SystemExit(f"{name} did not meet the same starts as {chosen[0]}")
        starts = met
        result["seconds"] = round(time.perf_counter() - started, 1)
        results.append(result)
        steps = [record["steps"] for record in result["records"]]
        print(f"{a.level} {a.cohort} {name}: mean steps {sum(steps) / len(steps):.2f} in {result['seconds']} s", flush=True)
        meta = {
            "level": a.level,
            "cohort": a.cohort,
            "seed": world.seed,
            "world_ids": list(world.world_ids),
            "episodes": a.episodes,
            "episode_cap": world.cap,
            "gamma": world.gamma,
            "world_identity": world.world_identity,
            "action_names": list(world.static.action_names),
            "grid": [world.static.scale[0] + 1, world.static.scale[1] + 1],
            "reward_terms": [f"{term.ledger}:{term.id}:{term.kind}" for term in world.program.terms],
            "learner": world.learner,
            "primary": policies.PRIMARY,
            "variants": {key: value.__dict__ for key, value in policies.VARIANTS.items() if key in chosen},
        }
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{a.level}__{a.cohort}" + (f"__{a.tag}" if a.tag else "") + ".json"
    _write(a.out / name, meta, starts, results)
    print(f"wrote {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
