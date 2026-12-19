"""Run the predeclared M1 regression. See docs/experiments/a44-encoder-join.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import platform
import statistics
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from pathlib import Path

import torch

from scripts.a44_encoder_join.join import SET_BRAINS, SLOT_LANES, build_model
from scripts.a44_encoder_join.rollout import (
    ACTION_SEED,
    LEVEL,
    OFFSET,
    WORLD_SEED,
    collect,
    compile_probe,
    descriptor_rank,
    member_blocks,
    verify_pair,
)

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(5)
PACKS = (1, 3)
CELLS = tuple(product(PACKS, SET_BRAINS, ("none", "learned")))
TRAIN = 1024
TEST = 256
TICKS = 8
BATCH = 64
STEPS = 3000
LR = 0.002
ARMS = {
    "primary": (("stock", "published"), ("shared", "published"), ("shared", "zeroed")),
    "redesign": (("gated", "published"), ("gated", "zeroed")),
    "production": (("coordinates", "published"), ("members", "published")),
}


@dataclass(frozen=True)
class Job:
    members: int
    brain: str
    identity: str
    seed: int
    variant: str
    slot_lanes: str

    @property
    def name(self):
        return f"{self.members}_{self.brain}_{self.identity}_{self.seed}_{self.variant}_{self.slot_lanes}"


def jobs(stage):
    return [Job(*cell, seed, *arm) for seed, cell, arm in product(SEEDS, CELLS, ARMS[stage])]


def decide(reference, stock, published_seen, published_unseen, zeroed_seen, zeroed_unseen):
    """Use unrounded mean relative MSE in each cell. Equality passes only on seen slots."""
    for values in (stock, published_seen, published_unseen, zeroed_seen, zeroed_unseen):
        if len(values) != len(SEEDS) or not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError("need five finite, non-negative errors")
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError("need a positive finite reference")
    threshold = reference / 10
    published_pass = max(published_seen) <= threshold < min(stock)
    zeroed_pass = max(zeroed_seen) <= threshold < min(stock)
    seen = [z - p for z, p in zip(zeroed_seen, published_seen, strict=True)]
    unseen = [z - p for z, p in zip(zeroed_unseen, published_unseen, strict=True)]
    return {
        "threshold": threshold,
        "stock_min_seen": min(stock),
        "published_pass": published_pass,
        "zeroed_pass": zeroed_pass,
        "published_seen": statistics.mean(published_seen),
        "published_unseen": statistics.mean(published_unseen),
        "zeroed_seen": statistics.mean(zeroed_seen),
        "zeroed_unseen": statistics.mean(zeroed_unseen),
        "zeroed_minus_published_seen": seen,
        "zeroed_minus_published_unseen": unseen,
        "remove_slots": zeroed_pass
        and statistics.mean(zeroed_seen) <= statistics.mean(published_seen)
        and statistics.mean(zeroed_unseen) < statistics.mean(published_unseen),
    }


def dataset(world, *, train=TRAIN, test=TEST, batch=32):
    """Canonical lane order. Track births, removing process-local instance numbers before hashing."""

    def split(first, count, offset=0, swapped=None):
        ticks = TICKS if swapped is None else 1
        chunks = [
            collect(world, first=first + i, count=min(batch, count - i), offset=offset, ticks=ticks, swapped=swapped)
            for i in range(0, count, batch)
        ]
        rows = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
        ids = rows.pop("ids").unflatten(0, (-1, ticks))
        born = ids >= 0
        born[:, 1:] &= ids[:, 1:] != ids[:, :-1]
        rows["births"] = born.flatten(0, 1)
        return rows

    seen = split(train, test)
    shifted = split(train, test, OFFSET)
    verify_pair(world, seen, shifted)
    data = {"train": split(0, train), "seen": seen, "unseen": shifted}
    if len(member_blocks(world.get_level(LEVEL).token_spec)) == 3:
        a, b = (split(train + test, test, swapped=flip) for flip in (False, True))
        if not (
            torch.equal(a["values"].sum(-1), b["values"].sum(-1))
            and torch.equal(a["values"][:, :2].flip(1), b["values"][:, :2])
            and torch.equal(a["reference"], b["reference"])
            and torch.equal(a["cells"], b["cells"])
            and torch.equal(a["actions"], b["actions"])
            and torch.all(a["y"] != b["y"])
        ):
            raise ValueError("equal-sum challenge is not paired")
        data.update(swap_a=a, swap_b=b)
    return data


def digest(data):
    """Digest tensor contents in split and field order, independent of Torch archive metadata."""
    result = hashlib.sha256()
    for split, rows in sorted(data.items()):
        for name, tensor in sorted(rows.items()):
            result.update(json.dumps([split, name, str(tensor.dtype), list(tensor.shape)]).encode())
            result.update(tensor.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def save_json(path, data):
    encoded = json.dumps(data, allow_nan=False, sort_keys=True, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def _errors(pred, rows, mu):
    target = rows["y"].double()
    mse = ((pred.double() - target) ** 2).mean().item()
    return {"mse": mse, "relative": mse / ((target - mu.item()) ** 2).mean().item()}


def _prepare(out, members):
    world = compile_probe(out, members=members, brain="imlp", identity="none")
    level = world.get_level(LEVEL)
    data = dataset(world)
    for name, start in (("train", 0), ("seen", 0), ("unseen", OFFSET)):
        occupied = data[name]["births"].any(0).nonzero().flatten().tolist()
        if occupied != list(range(start, start + OFFSET)):
            raise ValueError(f"{name} did not reach all expected slots")
    with (out / f"{members}.pt").open("xb") as stream:
        torch.save(data, stream)
    mu = data["train"]["y"].mean()
    return {
        "sha256": digest(data),
        "layout_hash": level.layout_hash,
        "observation_schema_hash": level.observation_schema_hash,
        "descriptor_rank": descriptor_rank(level.token_spec),
        "frames": {k: len(v["y"]) for k, v in data.items()},
        "births_by_slot": {k: v["births"].sum(0).tolist() for k, v in data.items()},
        "target_mean": mu.item(),
        "target_sd": data["train"]["y"].std().item(),
        "no_binding": _errors(data["seen"]["reference"], data["seen"], mu),
    }


@cache
def _data(out, members):
    info = json.loads((out / "manifest.json").read_text())["datasets"][str(members)]
    data = torch.load(out / f"{members}.pt", weights_only=True)
    if digest(data) != info["sha256"]:
        raise ValueError("data digest mismatch")
    return data, info


@cache
def _world(out, members, brain, identity, item_join):
    return compile_probe(out, members=members, brain=brain, identity=identity, item_join=item_join)


def _fit(net, train, seed):
    x, y = train["obs"], train["y"]
    mu, sd = y.mean(), y.std()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1 - i / STEPS)
    batches = torch.Generator().manual_seed(2000 + seed)
    net.train()
    for _ in range(STEPS):
        idx = torch.randint(len(x), (BATCH,), generator=batches)
        loss = ((net(x[idx]).squeeze(-1) - (y[idx] - mu) / sd) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    net.eval()
    return mu, sd


def _run(out, stage, job):
    data, info = _data(out, job.members)
    production = stage == "production"
    item_join = job.variant if production else "coordinates"
    world = _world(out, job.members, job.brain, job.identity, item_join)
    level = world.get_level(LEVEL)
    if level.brain.encoder.item_join != item_join:
        raise ValueError("wrong production join configuration")
    if level.observation_schema_hash != info["observation_schema_hash"] or level.layout_hash != info["layout_hash"]:
        raise ValueError("different observation contract for this brain")
    net = build_model(world, variant="stock" if production else job.variant, slot_lanes=job.slot_lanes, seed=job.seed)
    result = {**asdict(job), "params": sum(p.numel() for p in net.parameters()), "initial": digest({"net": net.state_dict()})}
    mu, sd = _fit(net, data["train"], job.seed)
    predictions = {}
    with torch.no_grad():
        for name, rows in data.items():
            pred = torch.cat([net(chunk).squeeze(-1) for chunk in rows["obs"].split(256)]) * sd + mu
            predictions[name] = pred
            result[name] = _errors(pred, rows, mu)
    if job.members == 3:
        predicted = predictions["swap_a"] - predictions["swap_b"]
        expected = data["swap_a"]["y"] - data["swap_b"]["y"]
        result["swap"] = {
            "max_abs_change": predicted.abs().max().item(),
            "right_sign_fraction": ((predicted * expected) > 0).float().mean().item(),
            "delta_mse_over_zero": ((predicted - expected).square().mean() / expected.square().mean()).item(),
        }
    result["predictions"] = digest({"predictions": predictions})
    with (out / stage / f"{job.name}.pt").open("xb") as stream:
        torch.save({"predictions": predictions, "state": net.state_dict()}, stream)
    save_json(out / stage / f"{job.name}.json", result)
    return result


def check_replay(manifest, rows):
    """Compare the production encoder with the exact M1 controls and selected treatment."""
    evidence = Path(__file__).resolve().parent / "results"
    expected = {}
    original = None
    for source, variant, target in (("primary", "stock", "coordinates"), ("redesign", "gated", "members")):
        saved = json.loads((evidence / f"m1-{source}.json").read_text())
        if original is not None and saved["manifest"] != original:
            raise ValueError("different M1 manifests")
        original = saved["manifest"]
        for row in saved["runs"]:
            if row["variant"] == variant and row["slot_lanes"] == "published":
                expected[Job(row["members"], row["brain"], row["identity"], row["seed"], target, "published")] = row
    actual = {Job(r["members"], r["brain"], r["identity"], r["seed"], r["variant"], r["slot_lanes"]): r for r in rows}
    if set(expected) != set(jobs("production")) or set(actual) != set(expected) or len(rows) != len(actual):
        raise ValueError("incomplete or duplicated production grid")
    matches = {"data": sum(manifest["datasets"][m]["sha256"] == d["sha256"] for m, d in original["datasets"].items())}
    for metric in ("initial", "predictions"):
        matches[metric] = sum(expected[j][metric] == actual[j][metric] for j in actual)
    return matches


def summarize(out, stage):
    """Compare complete paired cells. The redesign shares the primary controls and data."""
    manifest = json.loads((out / "manifest.json").read_text())
    results = {}
    rows = []
    for source in (("primary", stage) if stage == "redesign" else (stage,)):
        for job in jobs(source):
            row = json.loads((out / source / f"{job.name}.json").read_text())
            if any(row[k] != v for k, v in asdict(job).items()):
                raise ValueError(f"mislabelled result for {job.name}")
            results[job] = row
            if source == stage:
                rows.append(row)
    decisions = {}
    variant = "shared" if stage == "primary" else "gated"
    for cell in CELLS:

        def values(arm, slots, split):
            return [results[Job(*cell, i, arm, slots)][split]["relative"] for i in SEEDS]

        for seed in SEEDS:
            matched = [r for j, r in results.items() if (j.members, j.brain, j.identity, j.seed) == (*cell, seed)]
            if len({(r["initial"], r["params"]) for r in matched}) != 1:
                raise ValueError("mismatched initial weights or parameter counts")
        members, brain, identity = cell
        reference = manifest["datasets"][str(members)]["no_binding"]["relative"]
        key = f"{members}_{brain}_{identity}"
        if stage == "production":
            control = values("coordinates", "published", "seen")
            seen = values("members", "published", "seen")
            decisions[key] = {
                "threshold": reference / 10,
                "passes": max(seen) <= reference / 10 < min(control),
                "coordinates_min_seen": min(control),
                "members_max_seen": max(seen),
                "members_mean_seen": statistics.mean(seen),
                "members_mean_unseen": statistics.mean(values("members", "published", "unseen")),
            }
        else:
            decisions[key] = decide(
                reference,
                values("stock", "published", "seen"),
                *(values(variant, slots, split) for slots in SLOT_LANES for split in ("seen", "unseen")),
            )
    summary = {"stage": stage, "manifest": manifest, "decisions": decisions, "runs": rows}
    if stage == "production":
        summary["exact_matches"] = check_replay(manifest, rows)
    return summary


def _setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def clean_revision():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise ValueError("commit the protocol and source before measurement")
    return revision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new directory for primary or production, primary directory for redesign")
    p.add_argument("--stage", choices=ARMS, required=True)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    out, stage = args.out.resolve(), args.stage
    if out.is_relative_to(ROOT) or args.jobs < 1:
        p.error("use an output directory outside this checkout and a positive worker count")
    _setup()
    start = time.monotonic()
    revision = clean_revision()
    if stage != "redesign":
        out.mkdir(parents=True)
        datasets = {}
        for members in PACKS:
            datasets[str(members)] = _prepare(out, members)
            print(f"Collected {members} members in {time.monotonic()-start:.1f}s", flush=True)
        save_json(
            out / "manifest.json",
            {
                "revision": revision,
                "torch": str(torch.__version__),
                "python": platform.python_version(),
                "world_seed": WORLD_SEED,
                "policy_seed": ACTION_SEED,
                "n_train": TRAIN,
                "n_test": TEST,
                "ticks": TICKS,
                "steps": STEPS,
                "batch": BATCH,
                "lr": LR,
                "schedule": "linear",
                "optimizer": "Adam",
                "datasets": datasets,
            },
        )
    else:
        primary = json.loads((out / "primary.json").read_text())
        if primary["manifest"]["revision"] != revision or primary != summarize(out, "primary"):
            p.error("redesign requires a complete primary run at the same revision")
    (out / stage).mkdir()
    tasks = jobs(stage)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=_setup) as pool:
        pending = {pool.submit(_run, out, stage, job): job for job in tasks}
        for number, future in enumerate(as_completed(pending), 1):
            row = future.result()
            print(
                f"{number}/{len(tasks)} {time.monotonic()-start:.1f}s {pending[future].name} "
                f'{row["seen"]["relative"]:.6g} {row["unseen"]["relative"]:.6g}',
                flush=True,
            )
    summary = summarize(out, stage)
    save_json(out / f"{stage}.json", summary)
    print(json.dumps(summary["decisions"], indent=2))


if __name__ == "__main__":
    main()
