#!/usr/bin/env python3
"""Evaluate a published checkpoint or a named baseline on the experiment's held-out worlds.

    evaluate_policy.py --config PATH --level NAME --checkpoint PATH --episodes N
                       [--practice-stage NAME] [--candidate | --baseline NAME] [--episode-cap N] [--seed N]
                       [--epsilon X] [--policy-mode MODE]
                       [--reward-metric METRIC] [--curiosity-source-world-ids ID ...] [--output PATH]

Unspecified view fields come from the selected level's declared evaluation protocol;
named overrides are validated there and recorded in the report. A level that declares practice
needs ``--practice-stage``, because the stage decides the task. ``--candidate`` plays
the model that the run's training results selected instead of the learner it resumes from. Survival, reward components
and end reason are reported per world. Learning quality requires comparison. The
importable core is ``townlet.demo.policy_evaluation.evaluate_policy``.

``--seed`` overrides the evaluation seed. The run seed is read from the checkpoint, so a run
trained with ``run_demo.py --run-seed`` is evaluated against the same pack with no extra flag.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from townlet.supported_system import SUPPORTED, UNSUPPORTED_SYSTEM  # noqa: E402

if not SUPPORTED:
    sys.exit(UNSUPPORTED_SYSTEM)

from townlet.demo.policy_evaluation import evaluate_policy  # noqa: E402
from townlet.training.load_modes import is_checkpoint_member, is_reserved_checkpoint_name  # noqa: E402
from townlet.universe.errors import CompilationError  # noqa: E402

OVERRIDES = ("episode_cap", "seed", "epsilon", "policy_mode", "reward_metric", "curiosity_source_world_ids")


def _write_report(output: Path, checkpoint: Path, text: str) -> None:
    """Keep checkpoint publications intact, including aliases of other generations."""
    target = output.resolve()
    source_dir = checkpoint.resolve().parent
    inside = target.relative_to(source_dir).parts if target.is_relative_to(source_dir) else ()
    if (
        is_checkpoint_member(target.name)
        or (inside and is_reserved_checkpoint_name(inside[0]))
        or (target.exists() and any(target.samefile(member) for member in source_dir.iterdir() if is_reserved_checkpoint_name(member.name)))
    ):
        raise ValueError(f"--output {output} would overwrite a checkpoint, digest or writer path. Choose a separate report path.")
    if target.exists() and not target.is_file():
        raise ValueError(f"--output {output} must be a regular report file")

    # Replacing a directory entry avoids writing through a link swapped in after validation.
    with TemporaryDirectory(dir=target.parent, prefix=".evaluation-") as directory:
        staged = Path(directory) / "report.json"
        staged.write_text(text + "\n", encoding="utf-8")
        if target.exists():
            staged.chmod(target.stat().st_mode & 0o777)
        staged.replace(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="pack root or direct levels/<name> directory")
    parser.add_argument("--level", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="a published checkpoint file")
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--practice-stage", help="the declared stage to play, required exactly when the level declares practice")
    parser.add_argument(
        "--candidate", action="store_true", help="play the selected candidate in this checkpoint, not the learner that the run resumes"
    )
    parser.add_argument("--baseline", help="name in evaluation.baselines, using the checkpoint as the validated reference")
    parser.add_argument("--curiosity-source-world-ids", nargs="+", help="one explicit per-world snapshot source per held-out world")
    parser.add_argument("--episode-cap", type=int)
    parser.add_argument("--seed", type=int, help="evaluation seed (the run seed comes from the checkpoint)")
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
            practice_stage=args.practice_stage,
            candidate=args.candidate,
            baseline=args.baseline,
        )
    except (CompilationError, ValueError, OSError) as exc:
        parser.error(str(exc))
    for line in report["degraded"]:
        print(line, file=sys.stderr)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output is None:
        print(text)
    else:
        try:
            _write_report(args.output, args.checkpoint, text)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
