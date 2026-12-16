"""Run the baselines, the scripted policies and the probes on one level and one cohort.

Writes ``<level>__<cohort>.json`` under ``--out``: one record per policy, world and episode.
Every policy starts from a fresh world, so all of them meet the same starts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402
import policies  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", choices=harness.LEVELS, required=True)
    p.add_argument("--cohort", choices=("heldout", "dev"), required=True)
    p.add_argument("--episodes", type=int, required=True, help="vector episodes per policy; the study used 10")
    p.add_argument("--policies", default=None, help="comma-separated subset; default is every policy for the level")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)

    chosen = policies.names(a.level) if a.policies is None else a.policies.split(",")
    unknown = sorted(set(chosen) - set(policies.names(a.level)))
    if unknown:
        raise SystemExit(f"Unknown policies for {a.level}: {unknown}")
    results = []
    meta: dict[str, object] = {}
    for name in chosen:
        started = time.perf_counter()
        world = harness.build_world(a.level, a.cohort)
        policy = harness.UniformLegal() if name == "random" else policies.build(name, world.static)
        result = harness.run_policy(world, policy, a.episodes, keep_rewards=name == "wait")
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
    target = a.out / f"{a.level}__{a.cohort}.json"
    target.write_text(json.dumps({"meta": meta, "policies": results}, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"wrote {target.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
