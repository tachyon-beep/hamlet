"""P3. Read four real item groups through the flat encoder's production input path."""

from __future__ import annotations

import argparse
import multiprocessing
import platform
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from scripts.a44_encoder_join.measure import BATCH, LR, ROOT, SEEDS, STEPS, _errors, _fit, _setup, clean_revision, digest, save_json
from scripts.item_identity_135.binding_common import ICAP, random_occupied_perm, sample_world, set_head
from scripts.item_identity_135.packlib import ALPHA_USE, BETA_USE, FLAT, LEVEL, compile_pack, make_pack
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.agent.network_factory import NetworkFactory

FOUR = ("alpha", "beta", "gamma", "delta")
WEIGHTS = (1.0, -1.0, 0.5, -0.5)


def _cases(total=6000, train_n=5000):
    """Generate the four-type reset task's exact legacy split and INTER placement in owner order."""

    types = torch.randint(0, 4, (total, ICAP), generator=torch.Generator().manual_seed(2718))
    split = {"train": [], "test": []}
    known = set()
    for index in range(total):
        cells, signs = sample_world(index)
        # #135 used an alpha-first reset before assigning the four type labels.
        positions = [cell for sign in (1, -1) for cell, s in zip(cells, signs, strict=True) if s == sign]
        labels = types[index, : len(positions)].tolist()
        rows = tuple(zip(labels, positions, strict=True))
        if index < train_n:
            known.add(frozenset(rows))
        elif frozenset(rows) in known:
            continue
        if max(Counter(labels).values()) <= 3:
            split["train" if index < train_n else "test"].append(rows)
    for name, seed in (("train", 777), ("test", 4242)):
        examples = split[name]
        occupied = torch.arange(ICAP).unsqueeze(0) < torch.tensor([len(row) for row in examples]).unsqueeze(1)
        perm = random_occupied_perm(occupied, torch.Generator().manual_seed(seed))
        split[name] = [
            tuple(x for _, x in sorted(zip(slots[: len(rows)], rows, strict=True)))
            for slots, rows in zip(perm.tolist(), examples, strict=True)
        ]
    return split


def _compile(out):
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        pack = make_pack(
            "flat",
            packs_dir=scratch,
            rule_grouping="per_type",
            types=FOUR,
            group_order=FOUR,
            identity="observed",
            more_use={"gamma": ALPHA_USE, "delta": BETA_USE},
            encoder={**FLAT, "hidden": [128]},
            health_initial=1.0,
        )
        set_head(pack, (64,))
        return compile_pack(pack)


def _collect(universe, examples, batch=64):
    level = universe.get_level(LEVEL)
    layout = level.token_spec.compact_layout().get_type("item")
    catalog = level.group_table.catalog("item")
    if catalog != FOUR or layout.capacity != ICAP:
        raise ValueError("the four-type confirmation requires the declared catalog and a 13-row arena")
    selector = layout.dynamic_features.index("context_index")
    targets, observations = [], []
    for first in range(0, len(examples), batch):
        chunk = examples[first : first + batch]
        worlds = tuple(f"flat-{first+i}" for i in range(len(chunk)))
        env = create_world_environment(universe, level=LEVEL, worlds=worlds, device="cpu")
        start_manual_episode(env)
        expected = torch.zeros(len(chunk), ICAP, 4)
        for lane, rows in enumerate(chunk):
            for label, cell in rows:
                if env.item_manager.spawn_item(lane, FOUR[label], cell, env.global_tick) is None:
                    raise ValueError("refused item in the four-group probe")
            target = 0.0
            live = sorted(env.item_manager.items_in_world(lane), key=lambda it: it.vfs_index)
            if len(live) != len(rows):
                raise ValueError("wrong item count")
            for slot, item in enumerate(live):
                x, y = item.position
                label = FOUR.index(item.item_type)
                if (label, (x, y)) != rows[slot] or item.vfs_index != lane * ICAP + slot:
                    raise ValueError("spawned state differs from the requested placement")
                target += WEIGHTS[label] * (0.5 + (x - y) / 4)
                expected[lane, slot] = torch.tensor([1.0, x / 4, y / 4, catalog.index(item.item_type)])
            targets.append(target)
        obs = env._get_observations().clone()
        items = obs[:, layout.start : layout.end].view(len(chunk), ICAP, layout.compact_row_width)
        if not torch.equal(items[:, :, [0, 1, 2, selector]], expected):
            raise ValueError("published item or group differs from the live state")
        observations.append(obs)
    return {"obs": torch.cat(observations), "y": torch.tensor(targets)}


def check_one_hot(net, obs, spec):
    """Inspect the production transform, leaving the compact inputs to training intact."""
    if net.flat_selector is None:
        raise ValueError("flat encoder has no selector expansion")
    layout = spec.compact_layout().get_type("item")
    lane = layout.dynamic_features.index("context_index")
    compact = obs[:, layout.start : layout.end].view(len(obs), ICAP, layout.compact_row_width)
    expanded = net.flat_selector(obs)
    width = layout.compact_row_width + len(FOUR) - 1
    if expanded.shape != (len(obs), spec.total_dims + ICAP * (len(FOUR) - 1)):
        raise ValueError("flat selector width mismatch")
    end = layout.start + width * ICAP
    items = expanded[:, layout.start : end].view(len(obs), ICAP, width)
    groups = (compact[:, :, lane : lane + 1] == torch.arange(len(FOUR))) & (compact[:, :, :1] > 0.5)
    if (
        not torch.equal(items[:, :, lane : lane + len(FOUR)], groups)
        or not torch.equal(items[:, :, :lane], compact[:, :, :lane])
        or not torch.equal(items[:, :, lane + len(FOUR) :], compact[:, :, lane + 1 :])
        or not torch.equal(expanded[:, : layout.start], obs[:, : layout.start])
        or not torch.equal(expanded[:, end:], obs[:, layout.end :])
    ):
        raise ValueError("incorrect flat selector expansion")
    return expanded.shape[1]


def _train(job):
    out, seed, expected = job
    universe = _compile(out)
    level = universe.get_level(LEVEL)
    data = torch.load(out / "data.pt", weights_only=True)
    if digest(data) != expected or data["train"]["obs"].shape[1] != level.token_spec.total_dims:
        raise ValueError("four-group input mismatch")
    torch.random.default_generator.manual_seed(1000 + seed)
    net = NetworkFactory.build(level.brain, obs_dim=level.token_spec.total_dims, action_dim=1, token_spec=level.token_spec)
    width = check_one_hot(net, torch.cat([data["train"]["obs"], data["test"]["obs"]]), level.token_spec)
    initial = digest({"net": net.state_dict()})
    mu, sd = _fit(net, data["train"], seed)
    with torch.no_grad():
        pred = net(data["test"]["obs"]).squeeze(-1) * sd + mu
    scores = _errors(pred, data["test"], mu)
    with (out / f"seed_{seed}.pt").open("xb") as stream:
        torch.save({"predictions": pred, "state": net.state_dict()}, stream)
    return {
        "seed": seed,
        "expanded_input_dim": width,
        "params": sum(p.numel() for p in net.parameters()),
        "initial": initial,
        "predictions": digest({"predictions": {"test": pred}}),
        **scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or args.jobs < 1:
        parser.error("use a fresh directory outside the checkout and a positive worker count")
    _setup()
    revision = clean_revision()
    out.mkdir(parents=True)
    universe = _compile(out)
    level = universe.get_level(LEVEL)
    data = {name: _collect(universe, examples) for name, examples in _cases().items()}
    if (len(data["train"]["y"]), len(data["test"]["y"])) != (4976, 883):
        raise ValueError("four-type reference population changed")
    with (out / "data.pt").open("xb") as stream:
        torch.save(data, stream)
    checksum = digest(data)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=_setup) as pool:
        rows = list(pool.map(_train, [(out, i, checksum) for i in SEEDS]))
    result = {
        "revision": revision,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "input_dim": level.token_spec.total_dims,
        "layout_hash": level.layout_hash,
        "observation_schema_hash": level.observation_schema_hash,
        "catalog": level.group_table.catalog("item"),
        "weights": WEIGHTS,
        "sha256": checksum,
        "n_train": 4976,
        "n_test": 883,
        "steps": STEPS,
        "batch": BATCH,
        "lr": LR,
        "schedule": "linear",
        "optimizer": "Adam",
        "threshold": 0.01,
        "runs": rows,
        "passes": all(r["relative"] <= 0.01 for r in rows),
    }
    save_json(out / "flat.json", result)
    print([row["relative"] for row in rows], result["passes"])


if __name__ == "__main__":
    main()
