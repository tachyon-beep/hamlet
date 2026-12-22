#!/usr/bin/env python3
r"""Compare trained checkpoints with declared baselines and measure the Delirium contrast.

    OMP_NUM_THREADS=1 python scripts/learning_check/run.py --repo . --out path/to/results \
        --gpus "" --jobs 12

Each (arm, seed) pipeline trains, then evaluates all three policies. Up to ``--jobs`` pipelines
run at once, each using the least-loaded GPU in ``--gpus``. Pass an empty GPU list for CPU runs.

Workers use the same Python interpreter by default and set PYTHONPATH to <repo>/src.
Each pipeline uses a copy of the default curriculum under <out>/<arm>/seed<N>/pack
with its own run seed. The treatment swaps L0_5's drive and curiosity into L0_0.
Re-running the same experiment with the same --out skips finished steps. See PROTOCOL.md for the details.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.learning_check import evidence

HERE = Path(__file__).resolve().parent
LEARNING_CHECK_SCHEMA = "learning-check-v4"

# Arm name -> (physical level, optional source of the three Delirium reward settings).
ARMS = {
    "L0_0_minimal": ("L0_0_minimal", None),
    "L0_5_dual_resource": ("L0_5_dual_resource", None),
    "L1_full_observability": ("L1_full_observability", None),
    "L0_0_delirium_L0_5": ("L0_0_minimal", "L0_5_dual_resource"),
}
Q1_ARMS = ("L0_0_minimal", "L0_5_dual_resource", "L1_full_observability")
AB = ("L0_0_minimal", "L0_0_delirium_L0_5")
POLICIES = ("trained", "random", "wait")
BASELINES = {
    "trained": None,
    "random": {"name": "random", "kind": "uniform_legal"},
    "wait": {"name": "wait", "kind": "constant", "action": "WAIT"},
}
MEASURE = "episode_length"
DECLARATION = {
    "source": {"episode": "live_transitions", "stat": "final"},
    "aggregate": {"over": "worlds", "by": "mean"},
    "better": "higher",
    "select": "true",
    "perspective": "actor",
    "empty": None,
}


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


def swap_delirium(pack: Path, level: str, source: str) -> None:
    """The donor inherits its learner from the pack. Verify the three differences before copying."""
    control = pack / "levels" / level
    donor = pack / "levels" / source
    for family in ("drive", "learner"):
        target = control / f"{family}.yaml"
        origin = donor / target.name
        if not origin.exists():
            origin = pack / target.name
        before = yaml.safe_load(target.read_text())[family]
        after = yaml.safe_load(origin.read_text())[family]
        if family == "drive":
            old = next(term for term in before["extrinsic"] if term["id"] == "alive")
            new = next(term for term in after["extrinsic"] if term["id"] == "alive")
            changes = [(old, new, "value")]
        else:
            changes = [(before["intrinsic"], after["intrinsic"], field) for field in ("weight", "base_weight")]
        for old, new, key in changes:
            if old.pop(key) == new.pop(key):
                raise ValueError(f"Missing Delirium difference in {family}.{key}")
        if before != after:
            raise ValueError(f"Unexpected Delirium differences in {family}")
        shutil.copyfile(origin, target)


def pack_digest(pack: Path) -> str:
    files = {
        str(path.relative_to(pack)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in pack.rglob("*")
        if path.is_file() and ".compiled" not in path.parts
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def prepare_pack(repo: Path, dest: Path, level: str, seed: int, source: str | None) -> None:
    """Prepare a fresh snapshot and refuse a stale or edited snapshot on resume."""
    with TemporaryDirectory(dir=dest.parent) as staging:
        tmp = Path(staging) / "pack"
        shutil.copytree(repo / "configs/default_curriculum", tmp, ignore=shutil.ignore_patterns(".compiled"))
        run_yaml = tmp / "levels" / level / "run.yaml"
        document = yaml.safe_load(run_yaml.read_text())
        document["run"]["identity"]["seed"] = seed
        run_yaml.write_text(yaml.safe_dump(document, sort_keys=False))
        if source is not None:
            swap_delirium(tmp, level, source)
        if not dest.exists():
            tmp.rename(dest)
        elif pack_digest(dest) != pack_digest(tmp):
            raise SystemExit(f"Prepared pack differs from the requested experiment: {dest}")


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
        HAMLET_STUDY_JOBS=str(args.jobs),
    )
    t0 = time.monotonic()
    with logfile.open("w") as fh:
        proc = subprocess.run(
            [str(args.python), str(HERE / script), *argv],
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=timeout,
            cwd=logfile.parent,
            pass_fds=(args.study_lock_fd,),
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
    """Use the declared episode aggregates, keeping their paired world samples auditable."""
    if report.get("measure_declarations", {}).get(MEASURE) != DECLARATION:
        raise ValueError(f"Missing or changed {MEASURE} declaration")
    worlds = report["worlds"]
    ids = report["run"]["world_ids"]
    expected = [(ep, world, ep) for ep in range(1, report["episodes"] + 1) for world in ids]
    if [(w["episode"], w["world_id"], w["world_episode_seq"]) for w in worlds] != expected:
        raise ValueError("Evaluation did not cover the ordered held-out worlds and episodes")
    readings = []
    for ep, record in enumerate(report["episode_measures"], 1):
        batch = worlds[(ep - 1) * len(ids) : ep * len(ids)]
        samples = [row["measures"][MEASURE] for row in batch]
        reading = record["measures"][MEASURE]
        if (
            record["episode"] != ep
            or reading["samples"] != len(ids)
            or reading.get("excluded") != 0
            or samples != [row["live_transitions"] for row in batch]
            or reading["value"] != statistics.fmean(samples)
        ):
            raise ValueError(f"Inconsistent {MEASURE} samples in evaluation episode {ep}")
        readings.append(reading["value"])
    if len(readings) != report["episodes"]:
        raise ValueError(f"Incomplete {MEASURE} episode aggregates")
    b = report["behaviour"]
    steps = b["totals"]["steps"]
    if (b["meter"], b["affordance"], b["low_threshold"]) != ("energy", "SLEEP", 0.2):
        raise ValueError("Unexpected Delirium diagnostic settings")
    evidence.check_worlds(report)
    return {
        "return": report["summary"]["mean_metric_reward"],
        MEASURE: statistics.fmean(readings),
        "authored_stop_rate": sum(w["completion_reason"] == "authored_terminal" for w in worlds) / len(worlds),
        "cap_rate": sum(w["completion_reason"] == "cap" for w in worlds) / len(worlds),
        "wait_rate": sum(w["action_counts"].get("WAIT", 0) for w in worlds) / steps,
        "low_exposure": b["low_exposure"],
        "low_use_rate": b["low_use_rate"],
        "low_steps": b["totals"]["low_steps"],
        "use_rate": b["use_rate"],
        "meter_at_use_mean": b["meter_at_use_mean"],
        "illegal_actions": b["illegal_actions"],
        "checkpoint_next_episode": report["policy"]["checkpoint"]["next_episode"],
        "training_epsilon": report["policy"]["checkpoint"]["training_epsilon"],
    }


def paired_interval(diffs: list[float]) -> list[float] | None:
    """Descriptive paired t interval for the three prespecified seed pairs only (df=2)."""
    if len(diffs) != 3:
        return None
    center = statistics.fmean(diffs)
    half = 4.302652729749464 * statistics.stdev(diffs) / math.sqrt(3)
    return [center - half, center + half]


def q1_verdict(arm: dict, metric: str) -> dict:
    trained = arm["trained"][metric]["per_seed"]
    baselines = {p: arm[p][metric]["mean"] for p in ("random", "wait")}
    best = max(baselines, key=lambda p: baselines[p])
    base = arm[best][metric]["per_seed"]
    diffs = [t - b for t, b in zip(trained, base, strict=True)]
    margin = statistics.fmean(diffs)
    noise = statistics.stdev(diffs) if len(diffs) > 1 else None
    every_seed = min(trained) > max(base)
    passed = None if noise is None else every_seed and margin > 2 * noise
    return {
        "metric": metric,
        "best_baseline": best,
        "paired_diffs": diffs,
        "margin": margin,
        "paired_interval_95": paired_interval(diffs),
        "noise_sd_of_paired_diffs": noise,
        "every_seed_beats_best_baseline_range": every_seed,
        "pass": passed,
    }


def ab_contrast(control: dict, treatment: dict, metric: str) -> dict:
    paired = zip(control["trained"][metric]["per_seed"], treatment["trained"][metric]["per_seed"], strict=True)
    pairs = [(x, y) for x, y in paired if x is not None and y is not None]
    result = {"metric": metric, "pairs": len(pairs)}
    if len(pairs) < 2:
        return {**result, "defined": False, "reason": "fewer than two matched seeds with both values"}
    a, b = zip(*pairs, strict=True)
    diffs = [x - y for x, y in pairs]
    diff = statistics.fmean(diffs)
    pooled = ((statistics.stdev(a) ** 2 + statistics.stdev(b) ** 2) / 2) ** 0.5
    separated = min(a) > max(b) or min(b) > max(a)
    contrast = separated and abs(diff) > 2 * pooled
    interpretation = "present" if contrast else "not detected"
    if metric == "low_exposure" and max(a + b) == 0:
        interpretation = "untested"
    return {
        **result,
        "defined": True,
        "control_minus_treatment": diff,
        "paired_diffs": diffs,
        "paired_interval_95": paired_interval(diffs),
        "pooled_seed_sd": pooled,
        "ranges_separate": separated,
        "contrast": contrast,
        "interpretation": interpretation,
    }


def fmt(stat: dict | None, digits: int = 1) -> str:
    if stat is None or stat["mean"] is None:
        return "n/a"
    sd = "" if stat["sd"] is None else f" ± {stat['sd']:.{digits}f}"
    return f"{stat['mean']:.{digits}f}{sd}"


def verify_training(summary: dict, level: str, seed: int, episodes: int, budget: int | None, full: bool) -> None:
    if (
        summary.get("schema") != evidence.TRAINING_SUMMARY
        or summary["status"] != "completed"
        or summary["level"] != level
        or summary["seed"] != seed
        or summary["episodes_requested"] != episodes
        or summary["max_world_steps"] != budget
        or not 0 < summary["episodes_done"] <= episodes
        or (budget is not None and summary["world_steps"] > budget)
        or (
            summary["episodes_done"] < episodes
            and (budget is None or budget - summary["world_steps"] >= len(summary["training_world_ids"]))
        )
        or (full and summary["optimizer_updates"] <= 0)
    ):
        raise ValueError(f"Incomplete or different training run for {level} seed {seed}")
    train = Path(summary["pack"]).parent / "train"
    view = evidence.training_view(train / "metrics.db", len(summary["training_world_ids"]), summary.get("checkpoint_training"))
    evidence.check_receipt(summary, view)
    if (
        view != summary["training_view"]
        or view["status"] != "completed"
        or view["rows"] != summary["episodes_done"]
        or view["world_steps"] != summary["world_steps"]
        or view["optimizer_updates"] != summary["optimizer_updates"]
        or view["checkpoint_frontier"] != {"sequence": summary["checkpoint_sequence"], "next_episode": summary["episodes_done"]}
    ):
        raise ValueError(f"Committed training database disagrees with the receipt for {level} seed {seed}")
    path = Path(summary["final_checkpoint"])
    if not path.resolve().is_relative_to((train / "checkpoints").resolve()):
        raise ValueError(f"Final checkpoint is outside the requested training run for {level} seed {seed}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != summary["checkpoint_sha256"] or digest != path.with_suffix(".pt.sha256").read_text().strip():
        raise ValueError(f"Final checkpoint digest differs from the training receipt for {level} seed {seed}")


def check_report(results: dict, arm: str, policy: str, summary: dict, report: dict) -> dict:
    """Compare a policy only on the intended checkpoint, cohort and declared protocol."""
    run = report["run"]
    seed = summary["seed"]
    level = summary["level"]
    checkpoint = report["policy"]["checkpoint"]
    baseline = BASELINES[policy]
    if (
        report.get("training") != summary["checkpoint_training"]
        or checkpoint["sha256"] != summary["checkpoint_sha256"]
        or checkpoint["path"] != summary["final_checkpoint"]
        or checkpoint["training_epsilon"] != summary["training_epsilon"]
        or checkpoint["sequence"] != summary["checkpoint_sequence"]
        or checkpoint["next_episode"] != summary["episodes_done"]
        or run["source_run_id"] != summary["source_run_id"]
    ):
        raise ValueError(f"Wrong source checkpoint for {arm} seed {seed} {policy}")
    if (
        report["schema"] != "policy-evaluation-v14"
        or run["level"] != level
        or report["episodes"] != results["eval_episodes"]
        or report["seeds"] != {"training": seed, "evaluation": 1042}
        or report["overrides"]
        or report["policy"]["baseline"] != baseline
        or report["policy"]["candidate"] is not None
        or report["policy"]["mode"] != ("greedy_eval" if baseline is None else baseline["kind"])
        or report["epsilon"] != (0.01 if baseline is None else None)
        or run["training_world_ids"] != summary["training_world_ids"]
        or report["reward_metric"] != "extrinsic"
        or report["episode_cap"] != 1000
        or run["world_ids"] != ["eval0", "eval1"]
        or set(run["world_ids"]).intersection(run["training_world_ids"])
    ):
        raise ValueError(f"Unexpected held-out evaluation for {arm} seed {seed} {policy}")
    if report["behaviour"]["execution"]["versions"] != summary["execution"]["versions"]:
        raise ValueError("Evaluation software versions differ from the training worker")
    metrics = seed_metrics(report)
    if baseline is not None:
        # Physical inputs and legal-policy draws do not depend on the training
        # seed or reward treatment. Compare actions and durations, never payouts.
        trajectory = [(w["episode"], w["world_id"], w["live_transitions"], w["action_counts"]) for w in report["worlds"]]
        digest = hashlib.sha256(json.dumps(trajectory, sort_keys=True).encode()).hexdigest()
        if results.setdefault("baseline_hashes", {}).setdefault(f"{level}/{policy}", digest) != digest:
            raise ValueError(f"Fixed baseline actions or lengths changed for {level} {policy}")
    cohort = {
        "world_ids": run["world_ids"],
        "training_world_ids": run["training_world_ids"],
        "seed": report["seeds"]["evaluation"],
        "episode_cap": report["episode_cap"],
        "measure": MEASURE,
        "measure_declarations": report["measure_declarations"],
        **{key: report[key] for key in ("view_identity", "evaluation_hash", "evaluation_worlds_hash", "measures_hash")},
    }
    if results.setdefault("held_out", cohort) != cohort:
        raise ValueError("Held-out worlds, measures or evaluation declarations differ across policies")
    if results["world_identity"].setdefault(level, run["world_identity"]) != run["world_identity"]:
        raise ValueError(f"Physical worlds differ across evaluations of {level}")
    if results["reward_identity"].setdefault(arm, report["reward_identity"]) != report["reward_identity"]:
        raise ValueError(f"Reward settings differ within {arm}")
    return metrics


def preserve_incomplete(base: Path) -> None:
    """Retain interrupted evidence, and never attach its reports to a new checkpoint."""
    leftovers = [base / "train", base / "train.log", *base.glob("eval_*")]
    if any(path.exists() for path in leftovers):
        saved = Path(mkdtemp(prefix="incomplete-", dir=base))
        for path in leftovers:
            if path.exists():
                path.rename(saved / path.name)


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
    p.add_argument("--gpus", default="", help="comma-separated GPUs (PCI bus order); each pipeline is pinned to the least-loaded one")
    p.add_argument("--jobs", type=int, default=1, help="(arm, seed) pipelines run concurrently; 1 = the original one-at-a-time order")
    p.add_argument("--min-avail-gib", type=float, default=0.0, help="start gate: a worker waits until MemAvailable >= this")
    p.add_argument("--train-timeout-hours", type=float, default=8.0)
    p.add_argument("--eval-timeout-hours", type=float, default=4.0)
    args = p.parse_args()
    args.repo = args.repo.resolve()
    args.out = args.out.resolve()
    args.python = Path(os.path.abspath(args.python))  # Keep the virtual environment symlink.
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"Another learning check is active in {args.out}") from error
        # Share this open file description with every live worker. Closing the
        # last descriptor releases the flock even if the orchestrator dies first.
        args.study_lock_fd = lock.fileno()
        return execute(args)


def execute(args: argparse.Namespace) -> int:
    budgets = {k: int(v) for k, v in (item.split("=") for item in args.episodes.split(","))}
    step_budgets = {k: int(v) for k, v in (item.split("=") for item in args.max_world_steps.split(",") if item)}
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = args.arms.split(",")
    gpus = args.gpus.split(",")

    if len(set(seeds)) != len(seeds) or len(set(arms)) != len(arms):
        raise SystemExit("Each arm and each training seed must be distinct")
    if set(arms) - ARMS.keys() or any(ARMS[arm][0] not in budgets for arm in arms):
        raise SystemExit("Unknown arm or missing training episode budget")
    if min(args.eval_episodes, args.jobs, *budgets.values(), *step_budgets.values()) < 1:
        raise SystemExit("Episode counts, job count and step budgets must be positive")
    if 1042 in seeds:
        raise SystemExit("Training seeds must be distinct from evaluation seed 1042")

    full = (
        arms == list(ARMS)
        and seeds == [42, 43, 44]
        and args.eval_episodes == 10
        and budgets == dict.fromkeys(Q1_ARMS, 1000)
        and step_budgets == dict.fromkeys(Q1_ARMS, 500000)
    )
    head, dirty, changes = repository_state(args.repo)
    threads = {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    check_experiment(
        args.out,
        {
            "repo_head": head,
            "gpus": gpus,
            "threads": threads,
            "repo_src_or_configs_dirty": dirty,
            "repo_src_or_configs_changes_sha256": changes,
            "episodes": budgets,
            "max_world_steps": step_budgets,
            "eval_episodes": args.eval_episodes,
            "seeds": seeds,
            "arms": arms,
            "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(),
            "harness_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")},
        },
    )
    results: dict = {
        "schema": LEARNING_CHECK_SCHEMA,
        "full_budget": full,
        "world_identity": {},
        "reward_identity": {},
        "repo_head": head,
        "repo_src_or_configs_dirty": dirty,
        "seeds": seeds,
        "episodes": budgets,
        "max_world_steps": step_budgets,
        "eval_episodes": args.eval_episodes,
        "gpus": gpus,
        "invocation_jobs": args.jobs,
        "threads": threads,
        "timings": [],
        "training_epsilon": {},
        "arms": {},
    }

    def pipeline(arm: str, seed: int) -> None:
        """Train (if not finished) then evaluate every policy (if not finished) for one (arm, seed), on one GPU."""
        level, _ = ARMS[arm]
        base = args.out / arm / f"seed{seed}"
        train_dir = base / "train"
        summary_file = train_dir / "train_summary.json"
        if summary_file.exists() and all((base / f"eval_{pol}.json").exists() for pol in POLICIES):
            return
        gpu = acquire_gpu(gpus)
        device = f"GPU {gpu}" if gpu else "CPU"
        try:
            if not summary_file.exists():
                preserve_incomplete(base)
                log(f"train {arm} seed {seed} on {device}: {budgets[level]} episodes, world-step budget {step_budgets.get(level)}")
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
            if Path(summary["pack"]) != base / "pack":
                raise ValueError(f"Wrong pack in {summary_file}")
            verify_training(summary, level, seed, budgets[level], step_budgets.get(level), full)
            for pol in POLICIES:
                out = base / f"eval_{pol}.json"
                if not out.exists():
                    log(f"eval {arm} seed {seed} on {device}: {pol}")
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

    # Packs are prepared serially; the pipelines then run concurrently.
    for arm in arms:
        level, source = ARMS[arm]
        for seed in seeds:
            base = args.out / arm / f"seed{seed}"
            base.mkdir(parents=True, exist_ok=True)
            prepare_pack(args.repo, base / "pack", level, seed, source)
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
        level, _ = ARMS[arm]
        per_seed: dict[str, list[dict]] = {pol: [] for pol in POLICIES}
        for seed in seeds:
            base = args.out / arm / f"seed{seed}"
            summary_file = base / "train" / "train_summary.json"
            summary = json.loads(summary_file.read_text())
            if Path(summary["pack"]) != base / "pack":
                raise ValueError(f"Wrong pack in {summary_file}")
            verify_training(summary, level, seed, budgets[level], step_budgets.get(level), full)
            versions = summary["execution"]["versions"]
            if results.setdefault("versions", versions) != versions:
                raise ValueError("Training software versions differ across seeds")
            results["timings"].append(
                {
                    "arm": arm,
                    "seed": seed,
                    "step": "train",
                    "wall_seconds": summary["wall_seconds"],
                    "episodes": summary["episodes_done"],
                    "world_steps": summary["world_steps"],
                    "optimizer_updates": summary["optimizer_updates"],
                    "checkpoint_sha256": summary["checkpoint_sha256"],
                    "checkpoint_sequence": summary["checkpoint_sequence"],
                    "world_steps_per_second": summary.get("world_steps_per_second"),
                    "training_view": summary["training_view"],
                    "receipt": summary["receipt"],
                    "checkpoint_training": summary["checkpoint_training"],
                    "execution": summary["execution"],
                }
            )
            for pol in POLICIES:
                out = base / f"eval_{pol}.json"
                report = json.loads(out.read_text())
                per_seed[pol].append(check_report(results, arm, pol, summary, report))
                wall_file = base / f"eval_{pol}.wall"
                results["timings"].append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "step": f"eval_{pol}",
                        "execution": report["behaviour"]["execution"],
                        "wall_seconds": float(wall_file.read_text()) if wall_file.exists() else None,
                        "world_steps": report["behaviour"]["totals"]["steps"],
                    }
                )
                results["training_epsilon"][f"{arm}/{seed}"] = report["policy"]["checkpoint"]["training_epsilon"]
        results["arms"][arm] = {pol: {k: mean_sd([row[k] for row in rows]) for k in rows[0]} for pol, rows in per_seed.items()}

    results["q1"] = {
        arm: {m: q1_verdict(results["arms"][arm], m) for m in (MEASURE, "return")} for arm in Q1_ARMS if arm in results["arms"]
    }
    if all(arm in results["arms"] for arm in AB):
        if results["reward_identity"][AB[0]] == results["reward_identity"][AB[1]]:
            raise ValueError("Delirium treatment has the same reward identity as the control")
        control, treatment = (results["arms"][arm] for arm in AB)
        results["ab"] = {
            m: ab_contrast(control, treatment, m)
            for m in ("low_exposure", "low_use_rate", "meter_at_use_mean", MEASURE, "authored_stop_rate", "cap_rate")
        }
    for name, contents in (("results.json", json.dumps(results, indent=2, allow_nan=False) + "\n"), ("results.md", render(results))):
        staged = args.out / (name + ".tmp")
        staged.write_text(contents)
        staged.replace(args.out / name)
    log(f"wrote {args.out / 'results.json'} and results.md")
    return 0


def interval_text(bounds: list[float] | None) -> str:
    return "n/a" if bounds is None else f"[{bounds[0]:.3f}, {bounds[1]:.3f}]"


def render(r: dict) -> str:
    devices = ", ".join(sorted({t["execution"]["device"] for t in r["timings"]}))
    jobs = sorted({t["execution"]["jobs"] for t in r["timings"]})
    episodes = "episode" if r["eval_episodes"] == 1 else "episodes"
    cohort = r["held_out"]
    lines = [
        f"# Learning check at `{r['repo_head'][:12]}`",
        "",
        "Full study budget." if r["full_budget"] else "**Diagnostic run with a modified budget or sample.**",
        "",
        f"Training seeds {r['seeds']} used {len(cohort['training_world_ids'])} training worlds. "
        f"Each policy ran {r['eval_episodes']} {episodes} on each of {', '.join(cohort['world_ids'])} "
        f"with evaluation seed {cohort['seed']} and a {cohort['episode_cap']}-step cap.",
        f"The recorded workers used {devices} with job limits {jobs}. The current invocation requested {r['invocation_jobs']} jobs.",
        "",
        "The primary score is the declared mean episode length in live transitions. "
        "Extrinsic return is a separate historical comparison. Each cell shows mean ± sample SD across training seeds.",
        "",
        "| Arm | Policy | Episode length | Extrinsic return | Authored stop | Cap | WAIT share |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, pols in r["arms"].items():
        for pol, m in pols.items():
            lines.append(
                f"| {arm} | {pol} | {fmt(m[MEASURE], 2)} | {fmt(m['return'], 2)} | "
                f"{fmt(m['authored_stop_rate'], 2)} | "
                f"{fmt(m['cap_rate'], 2)} | {fmt(m['wait_rate'], 3)} |"
            )
    lines += [
        "",
        "## Trained policies against the stronger declared baseline",
        "",
        "A pass requires every trained seed to exceed the entire baseline range and the mean paired margin "
        "to exceed twice the sample SD of the differences. The 95% paired t intervals are descriptive. "
        "The small training sample and fixed evaluation worlds limit generalization.",
        "",
        "| Level | Metric | Baseline | Margin | 95% interval | 2 SD | Result |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, ms in r["q1"].items():
        for m, v in ms.items():
            noise = "n/a" if v["noise_sd_of_paired_diffs"] is None else f"{2 * v['noise_sd_of_paired_diffs']:.3f}"
            verdict = "n/a" if v["pass"] is None else "pass" if v["pass"] else "fail"
            lines.append(
                f"| {arm} | {m} | {v['best_baseline']} | {v['margin']:.3f} | {interval_text(v['paired_interval_95'])} | "
                f"{noise} | {verdict} |"
            )
    if "ab" in r:
        lines += [
            "",
            "## Delirium in the L0_0 world",
            "",
            "The treatment uses the L0_5 extrinsic reward, curiosity weight expression and base weight. "
            "Low exposure counts the fraction of live decisions with pre-action energy below 0.2. "
            "Zero exposure leaves low-energy decisions untested. Energy after an action and during training can still fall below 0.2.",
            "",
            "| Arm | Low steps by seed | Low exposure | SLEEP rate when low | Energy at SLEEP |",
            "|---|---|---|---|---|",
        ]
        for arm in AB:
            m = r["arms"][arm]["trained"]
            lines.append(
                f"| {arm} | {m['low_steps']['per_seed']} | {fmt(m['low_exposure'], 4)} | "
                f"{fmt(m['low_use_rate'], 4)} | {fmt(m['meter_at_use_mean'], 3)} |"
            )
        lines += [
            "",
            "| Metric | Pairs | Control − treatment | 95% interval | Pooled SD | Separate ranges | Contrast |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, contrast in r["ab"].items():
            if not contrast["defined"]:
                lines.append(f"| {name} | {contrast['pairs']} | n/a | n/a | n/a | n/a | {contrast['reason']} |")
            else:
                lines.append(
                    f"| {name} | {contrast['pairs']} | {contrast['control_minus_treatment']:.4f} | "
                    f"{interval_text(contrast['paired_interval_95'])} | {contrast['pooled_seed_sd']:.4f} | "
                    f"{contrast['ranges_separate']} | {contrast['interpretation']} |"
                )
    lines += [
        "",
        "## Committed training runs",
        "",
        "| Arm | Seed | Episodes | Live steps | Optimizer updates | Final ε | Steps per world, first 10% → last 10% |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in r["timings"]:
        if t["step"] != "train":
            continue
        tv = t["training_view"]
        eps = r["training_epsilon"][f"{t['arm']}/{t['seed']}"]
        first, last = tv["mean_world_live_transitions_first_10pct"], tv["mean_world_live_transitions_last_10pct"]
        lines.append(
            f"| {t['arm']} | {t['seed']} | {t['episodes']} | {t['world_steps']} | "
            f"{t['optimizer_updates']} | {eps:.3f} | {first:.0f} → {last:.0f} |"
        )
    lines += [
        "",
        "## Timings including contention from concurrent runs",
        "",
        "| Arm | Seed | Step | Device | Job limit | Wall s | Live steps | Steps/s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in r["timings"]:
        rate = t.get("world_steps_per_second")
        if rate is None and t.get("wall_seconds") and t.get("world_steps"):
            rate = t["world_steps"] / t["wall_seconds"]
        wall = "n/a" if t["wall_seconds"] is None else f"{t['wall_seconds']:.0f}"
        lines.append(
            f"| {t['arm']} | {t['seed']} | {t['step']} | {t['execution']['device']} | {t['execution']['jobs']} | "
            f"{wall} | {t.get('world_steps')} | {'n/a' if rate is None else f'{rate:.1f}'} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
