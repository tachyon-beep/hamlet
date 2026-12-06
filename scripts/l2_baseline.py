#!/usr/bin/env python3
"""L2 pre-raster baseline harness (token-obs unit 3, hamlet-fa6bb6da4a).

Freezes the shipped-L2 feedforward training baseline BEFORE the token cut kills the
raster observation path (spec §6 unit 3). Reversal trigger 1 reads this baseline
forever: token networks must reach >= 80% of its final greedy survival within the
same env-step budget (seed-level IQM).

Phase-0 constraint: src/townlet/ is FROZEN. This script only drives shipped code.
Greedy evaluation of any brain family is scripts/evaluate_policy.py.

Subcommands:
  train  --seed N --episodes E --world-roster <json> [--run-root runs/l2_baseline]
         Copy configs/default_curriculum with ONLY the L2 seed rewritten; run
         DemoRunner headlessly to E episodes. Refuses on a dirty src/townlet or a
         HEAD that differs from an existing run-root pin.
  curves --run-dir <dir>
         Per-episode survival series (slot 0, from the run DB) plus cumulative
         per-agent env-step accounting (all agents, from TensorBoard events).
         Writes <run-dir>/curves.csv.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACK = REPO_ROOT / "configs" / "default_curriculum"
LEVEL = "L2_partial_observability"

sys.path.insert(0, str(REPO_ROOT / "src"))

from townlet.config.world_roster import WorldRosterDeclaration  # noqa: E402
from townlet.training.episode_accounting import read_run_accounting, verified_checkpoint_counters  # noqa: E402

# ---------------------------------------------------------------------------
# Pure functions (unit-tested in tests/test_townlet/unit/scripts/)
# ---------------------------------------------------------------------------


def rewrite_seed(pack_src: Path, pack_dst: Path, seed: int, level: str = LEVEL) -> str:
    """Copy a config pack, rewriting exactly the one `seed:` line of the level's
    run.yaml. Returns the unified diff of that file. Raises ValueError unless
    exactly one seed line was found (a silent zero-rewrite would freeze the wrong
    baseline)."""
    shutil.copytree(pack_src, pack_dst)
    cfg = pack_dst / "levels" / level / "run.yaml"
    old_lines = cfg.read_text().splitlines(keepends=True)
    seed_re = re.compile(r"^(\s*)seed:\s*\S+\s*$")
    new_lines: list[str] = []
    hits = 0
    for line in old_lines:
        m = seed_re.match(line)
        if m:
            hits += 1
            new_lines.append(f"{m.group(1)}seed: {seed}\n")
        else:
            new_lines.append(line)
    if hits != 1:
        raise ValueError(f"expected exactly one seed line in {cfg}, found {hits}")
    cfg.write_text("".join(new_lines))
    rel = str(cfg.relative_to(pack_dst))
    return "".join(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}"))


def iqm(values: list[float] | list[int]) -> float:
    """Interquartile mean: mean of the middle 50% (drop floor(n/4) from each tail).
    For n < 4 a quartile cannot be shed from each side; falls back to the mean."""
    xs = sorted(float(v) for v in values)
    n = len(xs)
    if n == 0:
        raise ValueError("iqm of empty sequence")
    if n < 4:
        return sum(xs) / n
    q = n // 4
    mid = xs[q : n - q]
    return sum(mid) / len(mid)


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def cmd_train(args: argparse.Namespace) -> None:
    roster = WorldRosterDeclaration.from_dict(json.loads(Path(args.world_roster).read_bytes()))
    dirty = _git("status", "--porcelain", "src/townlet")
    if dirty:
        raise SystemExit(f"src/townlet is dirty — the baseline must run on committed code:\n{dirty}")
    head = _git("rev-parse", "HEAD")
    # The invariant is the ENGINE tree, not the commit: docs/test/plan commits
    # between seed launches are harmless; a moved src/townlet is not.
    src_tree = _git("rev-parse", "HEAD:src/townlet")

    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    pin_file = run_root / "PIN"
    if pin_file.exists():
        pinned = pin_file.read_text().split()[0]
        if pinned != src_tree:
            raise SystemExit(
                f"run-root pinned to src/townlet tree {pinned[:12]} but HEAD carries {src_tree[:12]} — all seeds must share one engine tree"
            )
    else:
        pin_file.write_text(f"{src_tree} src-tree (head-at-first-seed {head})\n")

    run_dir = run_root / f"seed_{args.seed}"
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists — refusing to overwrite a baseline run")
    run_dir.mkdir(parents=True)

    diff = rewrite_seed(PACK, run_dir / "pack", seed=args.seed)
    (run_dir / "pack.diff").write_text(diff)
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "episodes": args.episodes,
                "pin": head,
                "level": LEVEL,
                "world_roster": roster.to_dict(),
                "world_roster_manifest_digest": roster.manifest_digest,
            },
            indent=2,
        )
    )

    from townlet.demo.runner import DemoRunner

    with DemoRunner(
        config_dir=run_dir / "pack",
        db_path=run_dir / "demo.db",
        checkpoint_dir=run_dir / "checkpoints",
        max_episodes=args.episodes,
        level_name=LEVEL,
        world_roster=roster,
    ) as runner:
        runner.run()
    print(f"[l2_baseline] seed {args.seed}: trained to {args.episodes} episodes in {run_dir}")


# ---------------------------------------------------------------------------
# curves
# ---------------------------------------------------------------------------


def cmd_curves(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    out = run_dir / "curves.csv"
    with read_run_accounting(run_dir) as (run, rows), verified_checkpoint_counters(run_dir, run, rows) as counters:
        cumulative = 0
        lines = [
            "episode,survival_steps_agent0,batch_episode_steps,live_agent_transitions,"
            "total_live_agent_transitions_cumulative,epsilon,intrinsic_weight\n"
        ]
        for row in rows:
            cumulative += row.live_agent_transitions
            lines.append(
                f"{row.episode_id},{row.survival_steps_agent0},{row.batch_episode_steps},{row.live_agent_transitions},"
                f"{cumulative},{row.epsilon:.6f},{row.intrinsic_weight:.6f}\n"
            )
        meta = run_dir / "meta.json"
        content = meta.read_bytes() if meta.is_file() else None
        if content is not None and "realized_live_agent_steps" in (metadata := json.loads(content)):
            realized = metadata["realized_live_agent_steps"]
            if type(realized) is not int or realized != cumulative or (counters and counters[-1][1] != realized):
                raise ValueError("meta.json realized_live_agent_steps disagrees with selected episode accounting")
        if (meta.read_bytes() if meta.is_file() else None) != content:
            raise ValueError("meta.json changed during export")
    out.write_text("".join(lines))
    print(f"[l2_baseline] curves: {len(rows)} episodes, {cumulative} live-agent transitions -> {out}")


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="train one baseline seed headlessly")
    p_train.add_argument("--seed", type=int, required=True)
    p_train.add_argument("--episodes", type=int, required=True)
    p_train.add_argument("--world-roster", type=Path, required=True, help="explicit world-roster-v1 JSON declaration")
    p_train.add_argument("--run-root", type=str, default="runs/l2_baseline")
    p_train.set_defaults(fn=cmd_train)

    p_curves = sub.add_parser("curves", help="extract per-episode curves + env-step accounting")
    p_curves.add_argument("--run-dir", type=str, required=True)
    p_curves.set_defaults(fn=cmd_curves)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
