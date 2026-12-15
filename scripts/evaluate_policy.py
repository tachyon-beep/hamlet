#!/usr/bin/env python3
"""Evaluate a published checkpoint or a named baseline on the experiment's held-out worlds.

    evaluate_policy.py --config PATH --level NAME --checkpoint PATH --episodes N
                       [--baseline NAME] [--episode-cap N] [--seed N] [--epsilon X] [--policy-mode MODE]
                       [--reward-metric METRIC] [--curiosity-source-world-ids ID ...] [--output PATH]

Unspecified view fields come from the selected level's declared evaluation protocol;
named overrides are validated there and recorded in the report. Survival, reward components
and end reason are reported per world. Learning quality requires comparison. The
importable core is ``townlet.demo.policy_evaluation.evaluate_policy``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from townlet.demo.policy_evaluation import evaluate_policy  # noqa: E402

OVERRIDES = ("episode_cap", "seed", "epsilon", "policy_mode", "reward_metric", "curiosity_source_world_ids")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="pack root or direct levels/<name> directory")
    parser.add_argument("--level", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="a published checkpoint file")
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--baseline", help="name in evaluation.baselines, using the checkpoint as the validated reference")
    parser.add_argument("--curiosity-source-world-ids", nargs="+", help="one explicit per-world snapshot source per held-out world")
    parser.add_argument("--episode-cap", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--policy-mode")
    parser.add_argument("--reward-metric")
    parser.add_argument("--output", type=Path, help="write the JSON report here instead of stdout")
    args = parser.parse_args(argv)
    overrides = {name: getattr(args, name) for name in OVERRIDES if getattr(args, name) is not None}
    try:
        report = evaluate_policy(
            config=args.config,
            level=args.level,
            checkpoint=args.checkpoint,
            episodes=args.episodes,
            overrides=overrides,
            baseline=args.baseline,
        )
    except ValueError as exc:
        parser.error(str(exc))
    for line in report["degraded"]:
        print(line, file=sys.stderr)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output is None:
        print(text)
    else:
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
