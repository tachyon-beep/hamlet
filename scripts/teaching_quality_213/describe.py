"""Print what the compiled level gives an agent: files, actions, observation, rewards, first masks.

Writes ``declarations__<level>.txt`` under ``--out``. Reads the held-out world at its first
ten episodes and steps nothing: each episode is opened, read and closed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402

FAMILIES = ("level", "arena", "rules", "drive", "learner", "affordances", "terminals", "measures", "run", "evaluation", "brain")


def describe(level: str, episodes: int) -> str:
    world = harness.build_world(level, "heldout")
    env, static = world.env, world.static
    lines = [f"level {level}", f"held-out worlds {', '.join(world.world_ids)}, evaluation seed {world.seed}, cap {world.cap}", ""]

    lines.append("declaration files (level directory first, else the pack):")
    for family in FAMILIES:
        own = harness.PACK / "levels" / level / f"{family}.yaml"
        source = own if own.exists() else harness.PACK / f"{family}.yaml"
        lines.append(f"  {family:12s} {source.relative_to(harness.REPO).as_posix()}")

    lines += ["", f"grid {static.scale[0] + 1} x {static.scale[1] + 1}", "actions (index, name, movement delta):"]
    for index, name in enumerate(static.action_names):
        lines.append(f"  {index} {name:11s} {static.deltas[index]}")

    obs = env.begin_viewer_episode()
    lines += ["", f"observation: {obs.shape[1]} values per world"]
    lines.append(f"  own position (x, y) / (size - 1) at offset {static.self_position}")
    present = [name for name, offset in static.affordances.items() if float(obs[0, offset]) > 0.5]
    absent = [name for name in static.affordances if name not in present]
    lines.append("  affordance slots: presence, position x2, offset from the agent x2")
    lines.append(f"    present: {', '.join(present)}")
    lines.append(f"    declared in the pack but absent on this level (presence 0): {', '.join(absent) or 'none'}")
    lines.append("  variable slots: presence, value_0, value_1 (first values at episode start)")
    for name, offset in static.variables.items():
        lines.append(f"    {name:10s} {float(obs[0, offset + 1])!r:24} {float(obs[0, offset + 2])!r}")
    lines.append(f"  money is shown divided by {static.money_scale:g}")

    lines += ["", "reward terms (ledger, id, kind):"]
    for term in world.program.terms:
        lines.append(f"  {term.ledger:10s} {term.id:24s} {term.kind}")
    learner = world.learner
    lines += [
        "",
        "learner:",
        f"  algorithm {learner['algorithm']}",
        f"  behaviour {learner['behaviour']}",
        f"  replay {learner['replay']}",
        f"  update {learner['update']}",
        f"  intrinsic strategy {learner['intrinsic']['strategy']}, base_weight {learner['intrinsic']['base_weight']}, "
        f"weight {learner['intrinsic']['weight']!r}",
    ]

    lines += ["", "legal actions at the first decision of each held-out start (episode, world: legal names):"]
    interact = static.action_names.index("INTERACT")
    legal_interact = 0
    for episode in range(1, episodes + 1):
        if episode > 1:
            obs = env.begin_viewer_episode()
        masks = env.get_action_masks()
        for lane, world_id in enumerate(world.world_ids):
            legal = [name for index, name in enumerate(static.action_names) if bool(masks[lane, index])]
            legal_interact += int(bool(masks[lane, interact]))
            lines.append(f"  {episode:2d} {world_id}: {' '.join(legal)}")
        env.end_viewer_episode()
    lines.append(f"INTERACT legal at the first decision in {legal_interact} of {episodes * len(world.world_ids)} starts")
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=10, help="held-out episodes to open; the study used 10")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    for level in harness.LEVELS:
        (a.out / f"declarations__{level}.txt").write_text(describe(level, a.episodes))
        print(f"wrote declarations__{level}.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
