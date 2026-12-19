"""Roll the teacher out on one cohort and keep every state it visits with its action.

Writes ``teacher__<level>__<cohort>__<first>-<last>.pt`` (observations, masks, labels, decision
types) and a ``.json`` beside it with the starts and one record per world and episode for WAIT
and for the teacher. WAIT and the teacher start from fresh worlds and must meet the same starts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clone  # noqa: E402
import harness  # noqa: E402
import policies  # noqa: E402


def stem(level: str, cohort: str, first: int, last: int) -> str:
    return f"teacher__{level}__{cohort}__{first}-{last}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", choices=harness.LEVELS, required=True)
    p.add_argument("--cohort", choices=("heldout", "dev"), required=True, help="dev is the level's training roster and seed")
    p.add_argument("--first-episode", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True, help="vector episodes, one per world each")
    p.add_argument("--teacher", choices=tuple(policies.VARIANTS), required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    started = time.perf_counter()

    world = harness.build_world(a.level, a.cohort)
    wait = harness.run_policy(world, policies.build("wait", world.static), a.episodes, keep_rewards=False, first_episode=a.first_episode)
    world = harness.build_world(a.level, a.cohort)
    teacher = clone.Traced(world.static, a.teacher)
    recorder = clone.Recorder(a.teacher, None, teacher, a.first_episode)
    taught = harness.run_policy(world, recorder, a.episodes, keep_rewards=False, first_episode=a.first_episode)
    if taught["starts"] != wait["starts"]:
        raise SystemExit("WAIT and the teacher did not meet the same starts")

    last = a.first_episode + a.episodes - 1
    name = stem(a.level, a.cohort, a.first_episode, last)
    a.out.mkdir(parents=True, exist_ok=True)
    data = recorder.tensors()
    torch.save(data, a.out / f"{name}.pt")
    summary = {
        "level": a.level,
        "cohort": a.cohort,
        "seed": world.seed,
        "world_ids": list(world.world_ids),
        "first_episode": a.first_episode,
        "last_episode": last,
        "teacher": a.teacher,
        "episode_cap": world.cap,
        "states": int(data["label"].shape[0]),
        "starts": taught["starts"],
        "wait": wait["records"],
        "teacher_records": taught["records"],
        "max_decode_error": taught["max_decode_error"],
        "seconds": round(time.perf_counter() - started, 1),
    }
    (a.out / f"{name}.json").write_text(json.dumps(summary, sort_keys=True, allow_nan=False) + "\n")
    steps = [record["steps"] for record in taught["records"]]
    print(f"{name}: {summary['states']} states, teacher mean steps {sum(steps) / len(steps):.2f}, {summary['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
