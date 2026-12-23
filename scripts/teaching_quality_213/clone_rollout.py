"""Roll a fitted network out in closed loop on one cohort and label every state it visits with the teacher.

The network chooses by the population's greedy rule over the legal actions. With
``--epsilon`` above 0 the evaluator's own sampler replaces that choice with a uniformly
random legal action at that rate.

Writes ``rollout__<level>__<tag>__s<seed>__r<round>__<cohort>__<first>-<last>__eps<epsilon>.json``:
one record per world and episode, and how often the network chose the teacher's action on the
states it visited. With ``--keep-states yes`` the visited states and their teacher labels go
to a ``.pt`` beside it, which a later round of ``clone_fit.py`` adds to its fit set.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clone  # noqa: E402
import clone_fit  # noqa: E402
import harness  # noqa: E402


def _departures(data: dict[str, torch.Tensor], world_ids: tuple[str, ...], names: tuple[str, ...]) -> list[dict[str, Any]]:
    """Per world and episode: decisions, how many matched the teacher, and the first that did not."""
    rows = []
    wrong = data["action"] != data["label"]
    for episode in sorted(set(data["episode"].tolist())):
        for lane, world_id in enumerate(world_ids):
            here = (data["episode"] == episode) & (data["lane"] == lane)
            first = (here & wrong).nonzero().flatten()
            row: dict[str, Any] = {
                "episode": episode,
                "world_id": world_id,
                "decisions": int(here.sum()),
                "agree": int((here & ~wrong).sum()),
                "first_departure_step": None,
                "teacher_type_at_departure": None,
                "teacher_action_at_departure": None,
                "network_action_at_departure": None,
            }
            if first.numel():
                at = int(first[0])
                row.update(
                    first_departure_step=int(data["step"][at]),
                    teacher_type_at_departure=clone.DECISION_TYPES[int(data["kind"][at])],
                    teacher_action_at_departure=names[int(data["label"][at])],
                    network_action_at_departure=names[int(data["action"][at])],
                )
            rows.append(row)
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", choices=harness.LEVELS, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--cohort", choices=("heldout", "dev"), required=True, help="dev is the level's training roster and seed")
    p.add_argument("--first-episode", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True, help="vector episodes, one per world each")
    p.add_argument("--epsilon", type=float, required=True, help="0 is greedy; the declared evaluation exploration is 0.01")
    p.add_argument("--keep-states", choices=("yes", "no"), required=True)
    p.add_argument("--out", type=Path, required=True, help="where clone_fit.py wrote; rollouts are written here too")
    a = p.parse_args()
    torch.set_num_threads(1)
    started = time.perf_counter()

    fit_name = clone_fit.fit_stem(a.level, a.tag, a.seed, a.round)
    fitted = json.loads((a.out / f"{fit_name}.json").read_text())
    world = harness.build_world(a.level, a.cohort)
    static = world.static
    network = clone.build_network(world, a.seed)
    network.load_state_dict(torch.load(a.out / f"{fit_name}.pt", weights_only=True))
    actor = clone.NetworkPolicy(fit_name, network, clone.money_index(static), fitted["money_factor"])
    recorder = clone.Recorder(fit_name, actor, clone.Traced(static, fitted["teacher"]), a.first_episode)
    policy: harness.Policy | harness.Explore = recorder if a.epsilon == 0.0 else harness.Explore(fit_name, recorder, a.epsilon)
    played = harness.run_policy(world, policy, a.episodes, keep_rewards=False, first_episode=a.first_episode)

    data = recorder.tensors()
    for record in played["records"]:
        record["band"] = clone.band(record["steps"], world.cap)
    last = a.first_episode + a.episodes - 1
    name = clone_fit.rollout_stem(a.level, a.tag, a.seed, a.round, a.cohort, a.first_episode, last, a.epsilon)
    result = {
        "level": a.level,
        "tag": a.tag,
        "seed": a.seed,
        "round": a.round,
        "cohort": a.cohort,
        "cohort_seed": world.seed,
        "world_ids": list(world.world_ids),
        "first_episode": a.first_episode,
        "last_episode": last,
        "epsilon": a.epsilon,
        "episode_cap": world.cap,
        "money_factor": fitted["money_factor"],
        "starts": played["starts"],
        "records": played["records"],
        "on_visited_states": clone.agreement(data["action"], data, static.action_names),
        "departures": _departures(data, world.world_ids, static.action_names),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (a.out / f"{name}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    if a.keep_states == "yes":
        torch.save(data, a.out / f"{name}.pt")
    steps = sorted(record["steps"] for record in played["records"])
    capped = sum(record["band"] == "cap" for record in played["records"])
    print(
        f"{name}: cap in {capped}/{len(steps)}, steps min {steps[0]} median {statistics.median(steps):g} max {steps[-1]}, "
        f"agreement on visited states {result['on_visited_states']['overall']['share']:.4f}, {result['seconds']} s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
