"""Train one arm and seed of the issue 213 exploration experiment with the learning study's own worker.

The pack copy is made by the study's ``prepare_pack`` (the shipped pack with ``run.identity.seed``
set), then given the edits named on the command line and nothing else. Training is
``scripts/learning_check/train_worker.py``, unchanged, started with the environment the study's
orchestrator gives its workers. ``train_experiment.py`` calls this once per arm and seed.
Everything is written under ``--out/<arm>/seed<N>``:

    pack/            the pack copy
    pack.diff        the copy against the shipped pack, as ``diff -ru`` prints it
    train/           the worker's metrics database, event files, checkpoint and receipt
    train.log        the worker's output

A run that already has its receipt is left alone. For a run that was interrupted,
``--on-interrupted restart`` moves it to ``incomplete-*`` and trains again from the start, as
the study's protocol does, and ``--on-interrupted resume`` starts the worker again in place,
where its runner continues from the last checkpoint it published. ``launches.txt`` lists
every launch of the worker.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.learning_check import run as study  # noqa: E402

SHIPPED = REPO / "configs" / "default_curriculum"
WORKER = REPO / "scripts" / "learning_check" / "train_worker.py"
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def edit_decay(pack: Path, decay: str) -> None:
    """Replace the one ``learner.behaviour.decay`` line of the pack-level learner, keeping every other byte."""
    path = pack / "learner.yaml"
    text = path.read_text()
    declared = yaml.safe_load(text)["learner"]["behaviour"]["decay"]
    old = f"    decay: {declared}\n"
    if text.count(old) != 1:
        raise SystemExit(f"Expected exactly one line {old!r} in {path}")
    path.write_text(text.replace(old, f"    decay: {decay}\n"))
    if yaml.safe_load(path.read_text())["learner"]["behaviour"]["decay"] != float(decay):
        raise SystemExit(f"The edit did not set learner.behaviour.decay to {decay}")


def edit_recording(pack: Path, level: str, lane: int) -> None:
    """Record every episode of one world, through the run envelope's own recording block."""
    path = pack / "levels" / level / "run.yaml"
    document = yaml.safe_load(path.read_text())
    if document["run"]["envelope"]["recording"] is not None:
        raise SystemExit(f"{path} already declares a recording")
    document["run"]["envelope"]["recording"] = {
        "output_dir": "recordings",
        "max_queue_size": 10000,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
        "lane": lane,
    }
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def edit_checkpoint_interval(pack: Path, level: str, interval: int) -> None:
    """Publish a checkpoint every ``interval`` batch episodes, through the run envelope."""
    path = pack / "levels" / level / "run.yaml"
    document = yaml.safe_load(path.read_text())
    document["run"]["envelope"]["checkpoint_interval"] = interval
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def build_pack(dest: Path, level: str, seed: int, decay: str, recording_lane: str, checkpoint_interval: str) -> None:
    with TemporaryDirectory(dir=dest.parent) as staging:
        tmp = Path(staging) / "pack"
        study.prepare_pack(REPO, tmp, level, seed, None)
        if decay != "declared":
            edit_decay(tmp, decay)
        if recording_lane != "none":
            edit_recording(tmp, level, int(recording_lane))
        if checkpoint_interval != "declared":
            edit_checkpoint_interval(tmp, level, int(checkpoint_interval))
        if not dest.exists():
            tmp.rename(dest)
        elif study.pack_digest(dest) != study.pack_digest(tmp):
            raise SystemExit(f"{dest} differs from the pack these arguments describe. Use a new --out directory.")


def pack_diff(pack: Path) -> str:
    """``diff -ru`` of the shipped pack against the copy, with both roots named relative to the checkout."""
    with TemporaryDirectory() as staging:
        shipped = Path(staging) / "shipped"
        copy = Path(staging) / "copy"
        ignore = shutil.ignore_patterns(".compiled")
        shutil.copytree(SHIPPED, shipped, ignore=ignore)
        shutil.copytree(pack, copy, ignore=ignore)
        done = subprocess.run(["diff", "-ru", "shipped", "copy"], cwd=staging, capture_output=True, text=True)
    if done.returncode not in (0, 1):
        raise SystemExit(f"diff failed: {done.stderr}")
    lines = []
    for line in done.stdout.splitlines():
        if line.startswith(("--- ", "+++ ")):
            line = line.split("\t")[0]  # drop the file times
        lines.append(line)
    return "\n".join(lines) + ("\n" if lines else "")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", required=True, help="a name for this arm; it names the output folder")
    p.add_argument("--level", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True, help="batch-episode bound; the study used 1000")
    p.add_argument("--max-world-steps", type=int, required=True, help="live-transition budget; the study used 500000")
    p.add_argument("--behaviour-decay", required=True, help="'declared', or the value for learner.behaviour.decay")
    p.add_argument("--recording-lane", required=True, help="'none', or the world index the run envelope records")
    p.add_argument("--checkpoint-interval", required=True, help="'declared', or batch episodes between checkpoints")
    p.add_argument("--on-interrupted", choices=("restart", "resume"), required=True, help="what to do with a run that has no receipt")
    p.add_argument("--gpu", required=True, help="CUDA_VISIBLE_DEVICES for the worker; the empty string is CPU, the study's device")
    p.add_argument("--lock-fd", required=True, help="'none', or an inherited lock descriptor to hand on to the worker")
    p.add_argument("--jobs", type=int, required=True, help="how many of these run at once; recorded with the run")
    a = p.parse_args()

    missing = [name for name in THREADS if os.environ.get(name) != "1"]
    if missing:
        raise SystemExit(f"Set {', '.join(THREADS)} to 1, as the study did")
    base = (a.out / a.arm / f"seed{a.seed}").resolve()
    base.mkdir(parents=True, exist_ok=True)
    build_pack(base / "pack", a.level, a.seed, a.behaviour_decay, a.recording_lane, a.checkpoint_interval)
    (base / "pack.diff").write_text(pack_diff(base / "pack"))

    train_dir = base / "train"
    receipt = train_dir / "train_summary.json"
    if not receipt.exists():
        launches = base / "launches.txt"
        interrupted = train_dir.exists()
        if interrupted and a.on_interrupted == "restart":
            study.preserve_incomplete(base)
        if interrupted and a.on_interrupted == "resume":
            # The worker's runner continues from the last checkpoint it published, if there is one.
            (train_dir / "interrupted.json").unlink(missing_ok=True)
        with launches.open("a") as record:
            record.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {a.on_interrupted if interrupted else 'first'}\n")
        env = dict(os.environ)
        env.update(
            PYTHONPATH=str(REPO / "src"),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=a.gpu,
            PYTHONUNBUFFERED="1",
            HAMLET_STUDY_JOBS=str(a.jobs),
        )
        argv = ["--pack", str(base / "pack"), "--level", a.level, "--episodes", str(a.episodes)]
        argv += ["--out", str(train_dir), "--max-world-steps", str(a.max_world_steps)]
        started = time.monotonic()
        with (base / "train.log").open("a") as log:
            # A worker that outlives its launcher keeps the launcher's lock, so a second launch waits for it.
            keep = () if a.lock_fd == "none" else (int(a.lock_fd),)
            done = subprocess.run(
                [sys.executable, str(WORKER), *argv], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=base, pass_fds=keep
            )
        if done.returncode != 0:
            raise SystemExit(f"train_worker.py failed (rc={done.returncode}); see {base / 'train.log'}")
        print(f"{a.arm} seed {a.seed}: trained in {time.monotonic() - started:.0f} s", flush=True)
    summary = json.loads(receipt.read_text())
    if Path(summary["pack"]) != base / "pack":
        raise SystemExit(f"Wrong pack in {receipt}")
    full = a.episodes == 1000 and a.max_world_steps == 500000
    study.verify_training(summary, a.level, a.seed, a.episodes, a.max_world_steps, full)
    print(
        f"{a.arm} seed {a.seed}: {summary['episodes_done']} batch episodes, {summary['world_steps']} transitions, "
        f"{summary['optimizer_updates']} optimizer updates, final epsilon {summary['training_epsilon']:.6f}, "
        f"{summary['wall_seconds']:.0f} s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
