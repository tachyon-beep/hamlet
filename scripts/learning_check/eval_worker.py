"""Evaluate one checkpoint under one policy through the repo's evaluator. Run with the repo's python, PYTHONPATH=<repo>/src.

Policies, all through ``townlet.demo.policy_evaluation.evaluate_policy`` unchanged:
  trained  the level's declared evaluation view (no overrides)
  random   the declared view with the ``epsilon`` override 1.0: uniform over legal actions (the
           evaluator's own masked epsilon branch)
  wait     the declared view with ``epsilon`` 0.0 and every selected action replaced by WAIT
           (the Q-network still runs so the evaluator's Q-value bookkeeping is unchanged)

A class-level wrapper around ``LiveInferenceServer._served_decision`` records behaviour per world
episode: steps alive, steps with the meter below the threshold (read before the step), successful
interactions with the named affordance, the meter value at each, and actions taken outside the
pre-step legality mask (must be zero). Writes the evaluator's report plus a ``behaviour`` block.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--policy", choices=("trained", "random", "wait"), required=True)
    p.add_argument("--constant-action", default="WAIT")
    p.add_argument("--meter", default="energy")
    p.add_argument("--affordance", default="SLEEP")
    p.add_argument("--low", type=float, default=0.2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    import torch

    import townlet.demo.live_inference as li
    from townlet.demo.policy_evaluation import evaluate_policy

    server_cls = li.LiveInferenceServer
    for name in ("_served_decision", "_select_viewer_actions", "_begin_served_episode"):
        if not callable(getattr(server_cls, name, None)):
            raise SystemExit(f"evaluator hook moved: LiveInferenceServer.{name} is gone; update eval_worker.py")

    overrides: dict[str, object] = {}
    if a.policy == "random":
        overrides["epsilon"] = 1.0
    elif a.policy == "wait":
        overrides["epsilon"] = 0.0

    episodes: list[dict] = []
    state: dict = {}

    orig_begin = server_cls._begin_served_episode
    orig_decision = server_cls._served_decision
    orig_select = server_cls._select_viewer_actions

    def begin(self):  # type: ignore[no-untyped-def]
        out = orig_begin(self)
        worlds = self.env.num_agents
        state["alive"] = torch.ones(worlds, dtype=torch.bool)
        rec = {
            "steps": [0] * worlds,
            "low_steps": [0] * worlds,
            "uses": [0] * worlds,
            "low_uses": [0] * worlds,
            "meter_at_use_sum": [0.0] * worlds,
            "illegal_actions": 0,
            "action_counts": {},
        }
        episodes.append(rec)
        return out

    def select(self, population, env):  # type: ignore[no-untyped-def]
        actions = orig_select(self, population, env)
        if a.policy == "wait":
            return torch.full_like(actions, state["constant_index"])
        return actions

    def decision(self):  # type: ignore[no-untyped-def]
        env = self.env
        rec = episodes[-1]
        meter = env.vfs_registry.get(a.meter, reader="engine").detach().cpu().clone()  # meters are registry variables
        masks = env.get_action_masks().detach().cpu().clone()
        actions, q_values, rewards, dones, info = orig_decision(self)
        acts = actions.detach().cpu()
        uses = info.get("successful_interactions", {})
        names = state["action_names"]
        for world_index in state["alive"].nonzero().flatten().tolist():
            act = int(acts[world_index])
            rec["steps"][world_index] += 1
            low = float(meter[world_index]) < a.low
            rec["low_steps"][world_index] += int(low)
            rec["action_counts"][names.get(act, str(act))] = rec["action_counts"].get(names.get(act, str(act)), 0) + 1
            if not bool(masks[world_index, act]):
                rec["illegal_actions"] += 1
            if uses.get(world_index) == a.affordance:
                rec["uses"][world_index] += 1
                rec["low_uses"][world_index] += int(low)
                rec["meter_at_use_sum"][world_index] += float(meter[world_index])
        state["alive"] &= ~dones.detach().cpu().bool()
        return actions, q_values, rewards, dones, info

    from townlet.config.resolved_launch import resolve_launch

    level = resolve_launch(a.pack, level_name=a.level).compiled.get_level(a.level)
    state["action_names"] = {act.id: act.name for act in level.action_metadata.actions}
    matches = [act.id for act in level.action_metadata.actions if act.name == a.constant_action]
    if a.policy == "wait" and len(matches) != 1:
        raise SystemExit(f"constant action {a.constant_action!r} not in the level's action space")
    state["constant_index"] = matches[0] if matches else None

    server_cls._begin_served_episode = begin
    server_cls._served_decision = decision
    server_cls._select_viewer_actions = select
    report = evaluate_policy(config=a.pack, level=a.level, checkpoint=a.checkpoint, episodes=a.episodes, overrides=overrides)

    # One behaviour row per (episode, world), aligned with report["worlds"] order.
    rows = []
    for rec in episodes:
        for world_index in range(len(rec["steps"])):
            rows.append(
                {
                    "steps": rec["steps"][world_index],
                    "low_steps": rec["low_steps"][world_index],
                    "uses": rec["uses"][world_index],
                    "low_uses": rec["low_uses"][world_index],
                    "meter_at_use_sum": rec["meter_at_use_sum"][world_index],
                }
            )
    survival = [w["survival_steps"] for w in report["worlds"]]
    if [r["steps"] for r in rows] != survival:
        raise SystemExit("behaviour capture disagrees with the evaluator's survival counts")
    totals = {k: sum(r[k] for r in rows) for k in ("steps", "low_steps", "uses", "low_uses", "meter_at_use_sum")}
    action_counts: dict[str, int] = {}
    for rec in episodes:
        for k, v in rec["action_counts"].items():
            action_counts[k] = action_counts.get(k, 0) + v
    report["behaviour"] = {
        "policy": a.policy,
        "meter": a.meter,
        "affordance": a.affordance,
        "low_threshold": a.low,
        "illegal_actions": sum(rec["illegal_actions"] for rec in episodes),
        "action_counts": action_counts,
        "totals": totals,
        "low_exposure": totals["low_steps"] / totals["steps"] if totals["steps"] else None,
        "low_use_rate": totals["low_uses"] / totals["low_steps"] if totals["low_steps"] else None,
        "use_rate": totals["uses"] / totals["steps"] if totals["steps"] else None,
        "meter_at_use_mean": totals["meter_at_use_sum"] / totals["uses"] if totals["uses"] else None,
        "rows": rows,
    }
    report["harness_policy"] = a.policy
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
