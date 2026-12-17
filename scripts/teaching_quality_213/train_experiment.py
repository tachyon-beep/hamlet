r"""Run the issue 213 exploration experiment from start to finish.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python scripts/teaching_quality_213/train_experiment.py --design declared --out DIR --gpus "" --jobs 6

For each arm and seed of the design, one pipeline: build the pack copy and train
(``train_arm.py``), run the study's three evaluations (``scripts/learning_check/eval_worker.py``),
run the long evaluations at the declared exploration and with exploration off
(``train_eval.py``), and extract the training-time behaviour (``training_behaviour.py``). Up to
``--jobs`` pipelines run at once, each on the least-loaded device of ``--gpus``. Then
``train_report.py`` writes the result files to ``DIR/report``.

Run the same command again after an interruption. Finished steps are kept, and a training run
continues from its last checkpoint. ``--design smoke`` is a wiring test with a tiny budget. Its
numbers are not results, and every file it writes says so.

``--gpus ""`` is CPU, the device the learning study's L0_5 runs record. The declared experiment
uses it for both arms.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.learning_check import run as study  # noqa: E402

HERE = Path(__file__).resolve().parent
LEVEL = "L0_5_dual_resource"
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
# What ``training_behaviour.py`` needs to know about L0_5, read from the shipped rules, affordances and terminals.
LEVEL_FACTS = [
    *("--bed", "SLEEP", "--energy-terminal", "energy_lethal_min", "--health-terminal", "health_lethal_min"),
    *("--low-energy", "0.3,0.2", "--wait-steps", "99", "--initial-energy", "1.0", "--step-drain", "0.01"),
    *("--move-cost", "0.02", "--interact-cost", "0.05", "--sleep-gain", "0.8", "--max-last-step-loss", "0.067"),
]

DESIGNS = {
    # docs/experiments/teaching-quality-213-training.md
    "declared": {
        "seeds": [42, 43, 44],
        "max_world_steps": 500000,
        "arms": {
            "control": {"episodes": 1000, "behaviour_decay": "declared"},
            "treatment": {"episodes": 100000, "behaviour_decay": "0.9995"},
        },
        "checkpoint_interval": 100,
        "recording_lane": 0,
        "study_eval_episodes": 10,
        "long_eval_episodes": 50,
        "study_cohort": [1, 10],
        "fresh_cohort": [31, 50],
        "behaviour_blocks": 10,
    },
    # A wiring test. Not a result.
    "smoke": {
        "seeds": [42, 43],
        "max_world_steps": 6000,
        "arms": {
            "control": {"episodes": 1000, "behaviour_decay": "declared"},
            "treatment": {"episodes": 100000, "behaviour_decay": "0.9995"},
        },
        "checkpoint_interval": 5,
        "recording_lane": 0,
        "study_eval_episodes": 2,
        "long_eval_episodes": 4,
        "study_cohort": [1, 2],
        "fresh_cohort": [3, 4],
        "behaviour_blocks": 2,
    },
}
LONG_EVALS = {
    "declared": ("trained", "declared"),
    "greedy": ("trained", "0"),
    "wait": ("wait", "declared"),
    "random": ("random", "declared"),
}

_LOCK = threading.Lock()
_LOAD: dict[str, int] = {}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(argv: list[str], *, gpu: str, jobs: int, logfile: Path, cwd: Path, lock_fd: int) -> None:
    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(REPO / "src"),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=gpu,
        PYTHONUNBUFFERED="1",
        HAMLET_STUDY_JOBS=str(jobs),
    )
    with logfile.open("a") as handle:
        # Every child shares the launcher's lock: it is released only when the last of them has exited.
        done = subprocess.run([sys.executable, *argv], stdout=handle, stderr=subprocess.STDOUT, env=env, cwd=cwd, pass_fds=(lock_fd,))
    if done.returncode != 0:
        raise RuntimeError(f"{Path(argv[0]).name} failed (rc={done.returncode}); see {logfile}")


def pipeline(out: Path, design: dict, arm: str, seed: int, gpus: list[str], jobs: int, lock_fd: int) -> None:
    base = out / arm / f"seed{seed}"
    base.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        gpu = min(gpus, key=lambda g: (_LOAD.get(g, 0), gpus.index(g)))
        _LOAD[gpu] = _LOAD.get(gpu, 0) + 1
    name = f"{arm} seed {seed}"
    try:
        settings = design["arms"][arm]
        if not (base / "train" / "train_summary.json").exists():
            log(f"train {name} on {'GPU ' + gpu if gpu else 'CPU'}")
        argv = [str(HERE / "train_arm.py"), "--out", str(out), "--arm", arm, "--level", LEVEL, "--seed", str(seed)]
        argv += ["--episodes", str(settings["episodes"]), "--max-world-steps", str(design["max_world_steps"])]
        argv += ["--behaviour-decay", settings["behaviour_decay"], "--recording-lane", str(design["recording_lane"])]
        argv += ["--checkpoint-interval", str(design["checkpoint_interval"]), "--on-interrupted", "resume"]
        argv += ["--gpu", gpu, "--lock-fd", str(lock_fd), "--jobs", str(jobs)]
        run(argv, gpu=gpu, jobs=jobs, logfile=base / "train_arm.log", cwd=base, lock_fd=lock_fd)
        summary = json.loads((base / "train" / "train_summary.json").read_text())
        common = ["--pack", str(base / "pack"), "--level", LEVEL, "--checkpoint", summary["final_checkpoint"]]

        for policy in study.POLICIES:  # the study's own evaluations, unchanged
            target = base / f"eval_study_{policy}.json"
            if not target.exists():
                log(f"study evaluation {name}: {policy}")
                argv = [str(REPO / "scripts" / "learning_check" / "eval_worker.py"), *common]
                argv += ["--episodes", str(design["study_eval_episodes"]), "--policy", policy, "--out", str(target)]
                run(argv, gpu=gpu, jobs=jobs, logfile=base / f"eval_study_{policy}.log", cwd=base, lock_fd=lock_fd)
        for tag, (policy, epsilon) in LONG_EVALS.items():
            target = base / f"eval_long_{tag}.json"
            if not target.exists():
                log(f"long evaluation {name}: {tag}")
                started = time.monotonic()
                argv = [str(HERE / "train_eval.py"), *common, "--episodes", str(design["long_eval_episodes"])]
                argv += ["--policy", policy, "--epsilon", epsilon, "--meter", "energy", "--bed", "SLEEP", "--out", str(target)]
                run(argv, gpu=gpu, jobs=jobs, logfile=base / f"eval_long_{tag}.log", cwd=base, lock_fd=lock_fd)
                (base / f"eval_long_{tag}.wall").write_text(f"{time.monotonic() - started}\n")

        label = f"{arm}__seed{seed}"
        if not (out / "behaviour" / f"{label}__world_episodes.csv").exists():
            log(f"training behaviour {name}")
            lanes = sorted((base / "train" / "checkpoints").glob(f"run-*/recordings/run-*/lane-{design['recording_lane']}"))
            if len(lanes) != 1:
                raise RuntimeError(f"Expected one recording folder for {name}, found {len(lanes)}")
            argv = [str(HERE / "training_behaviour.py"), "--label", label, "--level", LEVEL, "--db", str(base / "train" / "metrics.db")]
            argv += ["--tensorboard", str(base / "train" / "tensorboard"), "--recordings", str(lanes[0])]
            argv += ["--recorded-lane", str(design["recording_lane"]), *LEVEL_FACTS, "--blocks", str(design["behaviour_blocks"])]
            argv += ["--out", str(out / "behaviour")]
            run(argv, gpu=gpu, jobs=jobs, logfile=base / "behaviour.log", cwd=base, lock_fd=lock_fd)
        log(f"finished {name}")
    finally:
        with _LOCK:
            _LOAD[gpu] -= 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", choices=tuple(DESIGNS), required=True, help="'declared' is the experiment; 'smoke' is a wiring test")
    p.add_argument("--out", type=Path, required=True, help="output directory; keep it outside the checkout or under an ignored folder")
    p.add_argument("--gpus", required=True, help="comma-separated CUDA devices, or the empty string for CPU as the study used")
    p.add_argument("--jobs", type=int, required=True, help="arm-and-seed pipelines run at once")
    a = p.parse_args()
    if a.jobs < 1:
        raise SystemExit("--jobs must be positive")
    if any(os.environ.get(name) != "1" for name in THREADS):
        raise SystemExit(f"Set {', '.join(THREADS)} to 1, as the study did")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    design = DESIGNS[a.design]
    gpus = a.gpus.split(",")
    with (out / ".experiment.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"Another run of this experiment is active in {a.out}") from error
        head, dirty, changes = study.repository_state(REPO)
        fingerprint = {
            "design": a.design,
            "settings": design,
            "level": LEVEL,
            "gpus": gpus,
            "repo_head": head,
            "repo_src_or_configs_dirty": dirty,
            "repo_src_or_configs_changes_sha256": changes,
        }
        record = out / "experiment.json"
        if record.exists():
            saved = json.loads(record.read_text())
            differing = sorted(key for key in fingerprint if saved.get(key) != fingerprint[key])
            if differing:
                raise SystemExit(f"{a.out} holds another experiment (differs in {', '.join(differing)}). Use a new --out directory.")
        else:
            record.write_text(json.dumps(fingerprint, indent=2) + "\n")

        failures = []
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            # Seeds outermost, so a small --jobs still runs both arms of a seed side by side.
            futures = {
                pool.submit(pipeline, out, design, arm, seed, gpus, a.jobs, lock.fileno()): (arm, seed)
                for seed in design["seeds"]
                for arm in design["arms"]
            }
            for future, (arm, seed) in futures.items():
                try:
                    future.result()
                except BaseException as error:  # collect every pipeline's failure
                    failures.append(f"{arm} seed {seed}: {error}")
                    log(f"FAILED {arm} seed {seed}: {error}")
        if failures:
            raise SystemExit("Pipelines failed; no report written:\n" + "\n".join(failures))
        run(
            [str(HERE / "train_report.py"), "--out", str(out), "--results", str(out / "report")],
            gpu="",
            jobs=a.jobs,
            logfile=out / "report.log",
            cwd=out,
            lock_fd=lock.fileno(),
        )
        log(f"wrote the report to {a.out / 'report'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
