#!/usr/bin/env python3
r"""Train agents, evaluate them against baselines, and compare the two Delirium drives.

    OMP_NUM_THREADS=1 python scripts/learning_check/run.py --repo . --out path/to/results \
        --gpus "" --jobs 12

Each (arm, seed) pipeline trains, then evaluates all three policies. Up to ``--jobs`` pipelines
run at once, each using the least-loaded GPU in ``--gpus``. Pass an empty GPU list for CPU runs.

The orchestrator uses the standard library. Workers use the same Python interpreter by default
and set PYTHONPATH to <repo>/src. Each pipeline uses a copy of the default curriculum under
<out>/<arm>/seed<N>/pack with its own run seed. The treatment arm uses L0_5's drive in L0_0.
Re-running the same experiment with the same --out skips finished steps. See PROTOCOL.md for the details.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
LEARNING_CHECK_SCHEMA = "learning-check-v2"

# arm name -> (level, drive source level or None). AB_TREATMENT is L0_0's world with L0_5's drive.
ARMS = {
    "L0_0_minimal": ("L0_0_minimal", None),
    "L0_5_dual_resource": ("L0_5_dual_resource", None),
    "L1_full_observability": ("L1_full_observability", None),
    "L0_0_drive_L0_5": ("L0_0_minimal", "L0_5_dual_resource"),
}
Q1_ARMS = ("L0_0_minimal", "L0_5_dual_resource", "L1_full_observability")
AB = ("L0_0_minimal", "L0_0_drive_L0_5")  # (control: own drive, treatment: L0_5's drive)
POLICIES = ("trained", "random", "wait")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def repository_state(repo: Path) -> tuple[str, bool, str | None]:
    def git(*argv: str) -> bytes:
        return subprocess.run(["git", *argv], cwd=repo, capture_output=True, check=True).stdout

    head = git("rev-parse", "HEAD").decode().strip()
    status = git("status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames", "--", "src", "configs")
    if not status:
        return head, False, None

    # The dirty flag alone cannot distinguish successive edits to the same file.
    changes = hashlib.sha256(status)
    for entry in status.split(b"\0")[:-1]:
        path = repo / os.fsdecode(entry[3:])
        if path.is_symlink():
            changes.update(b"L" + hashlib.sha256(os.fsencode(os.readlink(path))).digest())
        elif path.is_file():
            with path.open("rb") as source:
                changes.update(b"F" + hashlib.file_digest(source, "sha256").digest())
        else:
            changes.update(b"-")
    return head, True, changes.hexdigest()


def check_experiment(out: Path, fingerprint: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "experiment.json"
    guidance = "Use a new --out directory."
    if not path.exists():
        if any((out / name).exists() for name in ("results.json", "results.md", *ARMS)) and not path.exists():
            raise SystemExit(f"{out} contains run outputs but is missing experiment.json. {guidance}")
        # Publish the complete fingerprint without replacing one another invocation has written.
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out) as staged:
            staged.write(json.dumps(fingerprint, indent=2) + "\n")
            staged.flush()
            try:
                os.link(staged.name, path)
            except FileExistsError:
                pass
            else:
                return

    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("expected a JSON object")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not read {path}: {error}. {guidance}") from error

    differences = [
        f"  {field}: {saved.get(field, '<missing>')!r} -> {fingerprint.get(field, '<missing>')!r}"
        for field in sorted(saved.keys() | fingerprint.keys())
        if field not in saved or field not in fingerprint or saved[field] != fingerprint[field]
    ]
    if differences:
        raise SystemExit(f"Experiment differs from {path} (old -> new):\n" + "\n".join(differences) + f"\n{guidance}")


def prepare_pack(repo: Path, dest: Path, level: str, seed: int, drive_from: str | None) -> int:
    """Copy the pack (no compile cache), set the level's run seed, optionally swap the drive. Returns world count."""
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(repo / "configs/default_curriculum", tmp, ignore=shutil.ignore_patterns(".compiled"))
        run_yaml = tmp / "levels" / level / "run.yaml"
        text = run_yaml.read_text()
        new, n = re.subn(r"(\n\s+seed:\s*)\d+", rf"\g<1>{seed}", text, count=1)
        if n != 1:
            raise SystemExit(f"could not set run.identity.seed in {run_yaml}")
        run_yaml.write_text(new)
        if drive_from is not None:
            shutil.copyfile(tmp / "levels" / drive_from / "drive.yaml", tmp / "levels" / level / "drive.yaml")
        tmp.rename(dest)
    m = re.search(r"\n\s+worlds:\s*(\d+)", (dest / "levels" / level / "run.yaml").read_text())
    if not m:
        raise SystemExit(f"no run.identity.worlds in {dest}")
    return int(m.group(1))


_GPU_LOCK = threading.Lock()
_GPU_LOAD: dict[str, int] = {}


def acquire_gpu(gpus: list[str]) -> str:
    with _GPU_LOCK:
        gpu = min(gpus, key=lambda g: (_GPU_LOAD.get(g, 0), gpus.index(g)))
        _GPU_LOAD[gpu] = _GPU_LOAD.get(gpu, 0) + 1
        return gpu


def release_gpu(gpu: str) -> None:
    with _GPU_LOCK:
        _GPU_LOAD[gpu] -= 1


def wait_for_memory(min_avail_gib: float, what: str) -> None:
    """Start gate only: hold a new worker until MemAvailable exceeds the floor (never kills anything)."""
    if min_avail_gib <= 0:
        return
    while True:
        with open("/proc/meminfo") as fh:
            avail = next(int(line.split()[1]) for line in fh if line.startswith("MemAvailable")) / 2**20
        if avail >= min_avail_gib:
            return
        log(f"holding {what}: MemAvailable {avail:.1f} GiB < {min_avail_gib} GiB")
        time.sleep(60)


def worker(args: argparse.Namespace, script: str, argv: list[str], logfile: Path, timeout: float, gpu: str) -> float:
    wait_for_memory(args.min_avail_gib, f"{script} {logfile}")
    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(args.repo / "src"),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=gpu,
        PYTHONUNBUFFERED="1",
    )
    t0 = time.monotonic()
    with logfile.open("w") as fh:
        proc = subprocess.run(
            [str(args.python), str(HERE / script), *argv], stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout, cwd=logfile.parent
        )
    wall = time.monotonic() - t0
    if proc.returncode != 0:
        raise SystemExit(f"{script} failed (rc={proc.returncode}); see {logfile}")
    return wall


def mean_sd(xs: list[float | None]) -> dict:
    vals = [x for x in xs if x is not None]
    return {
        "mean": statistics.fmean(vals) if vals else None,
        "sd": statistics.stdev(vals) if len(vals) > 1 else None,
        "per_seed": xs,
    }


def seed_metrics(report: dict) -> dict:
    b = report["behaviour"]
    return {
        "return": report["summary"]["mean_metric_reward"],
        "survival": report["summary"]["mean_survival_steps"],
        "success_rate": report["summary"]["success_rate"],
        "failure_rate": report["summary"]["failure_rate"],
        "low_exposure": b["low_exposure"],
        "low_use_rate": b["low_use_rate"],
        "low_steps": b["totals"]["low_steps"],
        "use_rate": b["use_rate"],
        "meter_at_use_mean": b["meter_at_use_mean"],
        "illegal_actions": b["illegal_actions"],
        "checkpoint_next_episode": report["policy"]["checkpoint"]["next_episode"],
        "training_epsilon": report["policy"]["checkpoint"]["training_epsilon"],
    }


def q1_verdict(arm: dict, metric: str) -> dict:
    trained = arm["trained"][metric]["per_seed"]
    baselines = {p: arm[p][metric]["mean"] for p in ("random", "wait")}
    best = max(baselines, key=lambda p: baselines[p])
    base = arm[best][metric]["per_seed"]
    diffs = [t - b for t, b in zip(trained, base)]
    margin = statistics.fmean(diffs)
    noise = statistics.stdev(diffs) if len(diffs) > 1 else None
    every_seed = min(trained) > max(base)
    passed = noise is not None and every_seed and margin > 2 * noise
    return {
        "metric": metric,
        "best_baseline": best,
        "paired_diffs": diffs,
        "margin": margin,
        "noise_sd_of_paired_diffs": noise,
        "every_seed_beats_best_baseline_range": every_seed,
        "pass": passed,
    }


def ab_contrast(control: dict, treatment: dict, metric: str) -> dict:
    a = [x for x in control["trained"][metric]["per_seed"] if x is not None]
    b = [x for x in treatment["trained"][metric]["per_seed"] if x is not None]
    if len(a) < 2 or len(b) < 2:
        return {"metric": metric, "defined": False, "reason": "fewer than two seeds with a defined value per arm"}
    diff = statistics.fmean(a) - statistics.fmean(b)
    pooled = ((statistics.stdev(a) ** 2 + statistics.stdev(b) ** 2) / 2) ** 0.5
    separated = min(a) > max(b) or min(b) > max(a)
    return {
        "metric": metric,
        "defined": True,
        "control_minus_treatment": diff,
        "pooled_seed_sd": pooled,
        "ranges_separate": separated,
        "contrast": separated and abs(diff) > 2 * pooled,
    }


def fmt(stat: dict | None, digits: int = 1) -> str:
    if stat is None or stat["mean"] is None:
        return "n/a"
    sd = "" if stat["sd"] is None else f" ± {stat['sd']:.{digits}f}"
    return f"{stat['mean']:.{digits}f}{sd}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--python", type=Path, default=sys.executable, help="worker Python (defaults to the orchestrator's interpreter)")
    p.add_argument(
        "--episodes",
        default="L0_0_minimal=1000,L0_5_dual_resource=1000,L1_full_observability=1000",
        help="training episodes (batch episodes) per level; the A/B arm uses its level's value",
    )
    p.add_argument(
        "--max-world-steps",
        default="L0_0_minimal=500000,L0_5_dual_resource=500000,L1_full_observability=500000",
        help="optional per-level summed live-world transition budget, e.g. L0_0_minimal=1000000 (DemoRunner max_environment_steps)",
    )
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--gpus", default="0", help="comma-separated GPUs (PCI bus order); each pipeline is pinned to the least-loaded one")
    p.add_argument("--jobs", type=int, default=1, help="(arm, seed) pipelines run concurrently; 1 = the original one-at-a-time order")
    p.add_argument("--min-avail-gib", type=float, default=0.0, help="start gate: a worker waits until MemAvailable >= this")
    p.add_argument("--train-timeout-hours", type=float, default=8.0)
    p.add_argument("--eval-timeout-hours", type=float, default=4.0)
    args = p.parse_args()
    args.repo = args.repo.resolve()
    args.out = args.out.resolve()
    args.python = Path(os.path.abspath(args.python))  # Keep the virtual environment symlink.
    budgets = {k: int(v) for k, v in (item.split("=") for item in args.episodes.split(","))}
    step_budgets = {k: int(v) for k, v in (item.split("=") for item in args.max_world_steps.split(",") if item)}
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = args.arms.split(",")
    gpus = args.gpus.split(",")

    head, dirty, changes = repository_state(args.repo)
    check_experiment(
        args.out,
        {
            "repo_head": head,
            "repo_src_or_configs_dirty": dirty,
            "repo_src_or_configs_changes_sha256": changes,
            "episodes": budgets,
            "max_world_steps": step_budgets,
            "eval_episodes": args.eval_episodes,
            "seeds": seeds,
            "arms": arms,
            "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(),
        },
    )
    results: dict = {
        "schema": LEARNING_CHECK_SCHEMA,
        "repo": str(args.repo),
        "repo_head": head,
        "repo_src_or_configs_dirty": dirty,
        "seeds": seeds,
        "episodes": budgets,
        "max_world_steps": step_budgets,
        "eval_episodes": args.eval_episodes,
        "gpus": gpus,
        "jobs": args.jobs,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "concurrency_note": (
            "(arm, seed) pipelines ran concurrently (--jobs) across --gpus; the protocol's one-process-at-a-time "
            "was a scheduling choice. Concurrency changes only timings, which are reported, never gated."
        ),
        "timings": [],
        "training_epsilon": {},
        "arms": {},
    }

    def pipeline(arm: str, seed: int) -> None:
        """Train (if not finished) then evaluate every policy (if not finished) for one (arm, seed), on one GPU."""
        level, _ = ARMS[arm]
        base = args.out / arm / f"seed{seed}"
        roster = base / "world-roster.json"
        train_dir = base / "train"
        summary_file = train_dir / "train_summary.json"
        if summary_file.exists() and all((base / f"eval_{pol}.json").exists() for pol in POLICIES):
            return
        gpu = acquire_gpu(gpus)
        try:
            (base / "gpu").write_text(f"{gpu}\n")
            if not summary_file.exists():
                if train_dir.exists():
                    shutil.rmtree(train_dir)  # a killed run is restarted, never trusted
                log(f"train {arm} seed {seed} on GPU {gpu}: {budgets[level]} episodes, world-step budget {step_budgets.get(level)}")
                extra = ["--max-world-steps", str(step_budgets[level])] if level in step_budgets else []
                worker(
                    args,
                    "train_worker.py",
                    [
                        "--pack",
                        str(base / "pack"),
                        "--level",
                        level,
                        "--episodes",
                        str(budgets[level]),
                        "--roster",
                        str(roster),
                        "--out",
                        str(train_dir),
                        *extra,
                    ],
                    base / "train.log",
                    args.train_timeout_hours * 3600,
                    gpu,
                )
                log(f"trained {arm} seed {seed}")
            summary = json.loads(summary_file.read_text())
            for pol in POLICIES:
                out = base / f"eval_{pol}.json"
                if not out.exists():
                    log(f"eval {arm} seed {seed} on GPU {gpu}: {pol}")
                    wall = worker(
                        args,
                        "eval_worker.py",
                        [
                            "--pack",
                            str(base / "pack"),
                            "--level",
                            level,
                            "--checkpoint",
                            summary["final_checkpoint"],
                            "--episodes",
                            str(args.eval_episodes),
                            "--policy",
                            pol,
                            "--out",
                            str(out),
                        ],
                        base / f"eval_{pol}.log",
                        args.eval_timeout_hours * 3600,
                        gpu,
                    )
                    (base / f"eval_{pol}.wall").write_text(f"{wall}\n")
        finally:
            release_gpu(gpu)

    # Packs and rosters are prepared serially; the pipelines then run concurrently.
    for arm in arms:
        level, drive_from = ARMS[arm]
        for seed in seeds:
            base = args.out / arm / f"seed{seed}"
            base.mkdir(parents=True, exist_ok=True)
            worlds = prepare_pack(args.repo, base / "pack", level, seed, drive_from)
            (base / "world-roster.json").write_text(
                json.dumps({"schema": "world-roster-v1", "world_ids": [f"w{i}" for i in range(worlds)]}) + "\n"
            )
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(pipeline, arm, seed): (arm, seed) for arm in arms for seed in seeds}
        for fut, (arm, seed) in futures.items():
            try:
                fut.result()
            except BaseException as error:  # Collect failures from every pipeline.
                failures.append(f"{arm} seed {seed}: {error}")
                log(f"FAILED {arm} seed {seed}: {error}")
    if failures:
        raise SystemExit("pipelines failed; no results written:\n" + "\n".join(failures))

    for arm in arms:
        level, drive_from = ARMS[arm]
        per_seed: dict[str, list[dict]] = {pol: [] for pol in POLICIES}
        for seed in seeds:
            base = args.out / arm / f"seed{seed}"
            summary_file = base / "train" / "train_summary.json"
            summary = json.loads(summary_file.read_text())
            results["timings"].append(
                {
                    "arm": arm,
                    "seed": seed,
                    "step": "train",
                    "wall_seconds": summary["wall_seconds"],
                    "episodes": summary["episodes_done"],
                    "world_steps": summary.get("world_steps"),
                    "world_steps_per_second": summary.get("world_steps_per_second"),
                    "training_view": summary.get("training_view"),
                    "gpu": (base / "gpu").read_text().strip() if (base / "gpu").exists() else None,
                }
            )
            for pol in POLICIES:
                out = base / f"eval_{pol}.json"
                report = json.loads(out.read_text())
                if report["seeds"]["training"] != seed:
                    raise SystemExit(f"{out}: evaluated level's training seed {report['seeds']['training']} != {seed}")
                if report["policy"]["checkpoint"]["next_episode"] != summary["episodes_done"]:
                    raise SystemExit(f"{out}: checkpoint next_episode != training episodes_done {summary['episodes_done']}")
                wall_file = base / f"eval_{pol}.wall"
                results["timings"].append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "step": f"eval_{pol}",
                        "wall_seconds": float(wall_file.read_text()) if wall_file.exists() else None,
                        "world_steps": report["behaviour"]["totals"]["steps"],
                    }
                )
                per_seed[pol].append(seed_metrics(report))
                results["training_epsilon"][f"{arm}/{seed}"] = report["policy"]["checkpoint"]["training_epsilon"]
        results["arms"][arm] = {pol: {k: mean_sd([row[k] for row in rows]) for k in rows[0]} for pol, rows in per_seed.items()}

    results["q1"] = {
        arm: {m: q1_verdict(results["arms"][arm], m) for m in ("return", "survival")} for arm in Q1_ARMS if arm in results["arms"]
    }
    if all(arm in results["arms"] for arm in AB):
        control, treatment = (results["arms"][arm] for arm in AB)
        results["ab"] = {
            m: ab_contrast(control, treatment, m)
            for m in ("low_exposure", "low_use_rate", "meter_at_use_mean", "survival", "success_rate", "failure_rate")
        }
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "results.md").write_text(render(results))
    log(f"wrote {args.out / 'results.json'} and results.md")
    return 0


def render(r: dict) -> str:
    gpus = r.get("gpus")
    devices = f"CPU (CUDA_VISIBLE_DEVICES empty; OMP_NUM_THREADS={r.get('omp_num_threads')})" if gpus == [""] else f"GPUs {gpus}"
    lines = [
        f"# Learning check: {r['repo_head'][:12]}",
        "",
        f"Seeds {r['seeds']}; training episodes {r['episodes']}; world-step budgets {r.get('max_world_steps') or 'none'}; "
        f"{r['eval_episodes']} evaluation episodes x worlds per seed. "
        "Values are mean ± SD across seeds of per-seed means.",
        "",
        f"Concurrency: {r.get('jobs', 1)} pipelines at once on {devices}. {r.get('concurrency_note', '')}",
        "",
        "| arm | policy | return (declared metric) | survival steps | success | failure | low-energy exposure | "
        "SLEEP rate when low | energy at SLEEP |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, pols in r["arms"].items():
        for pol, m in pols.items():
            lines.append(
                f"| {arm} | {pol} | {fmt(m['return'])} | {fmt(m['survival'])} | "
                f"{fmt(m['success_rate'], 2)} | {fmt(m['failure_rate'], 2)} | "
                f"{fmt(m['low_exposure'], 3)} | {fmt(m['low_use_rate'], 3)} | {fmt(m['meter_at_use_mean'], 2)} |"
            )
    lines += [
        "",
        "## Q1: does it learn? Per-level verdicts (pass = every seed beats the best baseline's range and mean paired margin > 2 SD)",
        "",
        "| level | metric | best baseline | margin | 2 SD | pass |",
        "|---|---|---|---|---|---|",
    ]
    for arm, ms in r.get("q1", {}).items():
        for m, v in ms.items():
            noise = "n/a" if v["noise_sd_of_paired_diffs"] is None else f"{2 * v['noise_sd_of_paired_diffs']:.1f}"
            lines.append(f"| {arm} | {m} | {v['best_baseline']} | {v['margin']:.1f} | {noise} | {'PASS' if v['pass'] else 'fail'} |")
    if "ab" in r:
        lines += [
            "",
            "## Q2: Delirium A/B, trained policy (control L0_0 own drive minus treatment L0_5 drive)",
            "",
            "| metric | control − treatment | pooled seed SD | ranges separate | contrast |",
            "|---|---|---|---|---|",
        ]
        for m, v in r["ab"].items():
            if not v["defined"]:
                lines.append(f"| {m} | n/a | n/a | n/a | undefined ({v['reason']}) |")
            else:
                lines.append(
                    f"| {m} | {v['control_minus_treatment']:.3f} | {v['pooled_seed_sd']:.3f} | {v['ranges_separate']} | "
                    f"{'yes' if v['contrast'] else 'no'} |"
                )
    lines += [
        "",
        "## Training runs (either cap may bind)",
        "",
        "| arm | seed | episodes done | world steps | final training ε | training survival, first 10% → last 10% |",
        "|---|---|---|---|---|---|",
    ]
    for t in r["timings"]:
        if t["step"] != "train":
            continue
        tv = t.get("training_view") or {}
        eps = r["training_epsilon"].get(f"{t['arm']}/{t['seed']}")
        first, last = tv.get("mean_world_survival_first_10pct"), tv.get("mean_world_survival_last_10pct")
        curve = "n/a" if first is None else f"{first:.0f} → {last:.0f}"
        lines.append(
            f"| {t['arm']} | {t['seed']} | {t['episodes']} | {t['world_steps']} | " f"{'n/a' if eps is None else f'{eps:.3f}'} | {curve} |"
        )
    lines += [
        "",
        "## Timings (concurrent runs: per-run walls include contention)",
        "",
        "| arm | seed | step | wall s | world steps | world steps/s |",
        "|---|---|---|---|---|---|",
    ]
    for t in r["timings"]:
        rate = t.get("world_steps_per_second")
        if rate is None and t.get("wall_seconds") and t.get("world_steps"):
            rate = t["world_steps"] / t["wall_seconds"]
        wall = "n/a" if t["wall_seconds"] is None else f"{t['wall_seconds']:.0f}"
        lines.append(
            f"| {t['arm']} | {t['seed']} | {t['step']} | {wall} | {t.get('world_steps')} | " f"{'n/a' if rate is None else f'{rate:.1f}'} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
