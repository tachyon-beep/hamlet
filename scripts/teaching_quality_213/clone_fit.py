"""Fit the declared brain to the teacher's labels for one level, seed and round, and measure agreement.

Round 0 fits to the teacher's own rollouts on the fit cohort. Round ``r`` adds the states the
networks of rounds 0 to ``r - 1`` visited on their correction cohorts, labelled by the teacher
(``clone_rollout.py`` writes them), and refits from the same seed.

Writes ``fit__<level>__<tag>__s<seed>__r<round>.pt`` (the weights) and a ``.json`` beside it:
the loss curve, agreement on the fit, validation and held-out teacher-visited states, the
money pairs and the size of the first-layer weights on the money input.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clone  # noqa: E402
import clone_data  # noqa: E402
import harness  # noqa: E402


def span(text: str) -> tuple[int, int]:
    first, last = text.split("-")
    return int(first), int(last)


def spans(text: str) -> list[tuple[int, int]]:
    return [span(part) for part in text.split(",")]


def fit_stem(level: str, tag: str, seed: int, round_: int) -> str:
    return f"fit__{level}__{tag}__s{seed}__r{round_}"


def rollout_stem(level: str, tag: str, seed: int, round_: int, cohort: str, first: int, last: int, epsilon: float) -> str:
    return f"rollout__{level}__{tag}__s{seed}__r{round_}__{cohort}__{first}-{last}__eps{epsilon:g}"


def _teacher_data(folder: Path, level: str, cohort: str, episodes: tuple[int, int]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    name = clone_data.stem(level, cohort, *episodes)
    return torch.load(folder / f"{name}.pt", weights_only=True), json.loads((folder / f"{name}.json").read_text())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", choices=harness.LEVELS, required=True)
    p.add_argument("--tag", required=True, help="names the run in its file names, for example main or wait_labels")
    p.add_argument("--labels", choices=("teacher", "wait", "shuffled"), required=True, help="what the round-0 fit set is labelled with")
    p.add_argument("--seed", type=int, required=True, help="initial weights and batch order")
    p.add_argument("--round", type=int, required=True, help="0 is the plain fit; r adds the correction states of rounds 0 to r-1")
    p.add_argument("--phases", required=True, help="steps:learning-rate in order, for example 20000:1e-3,10000:1e-4")
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--log-every", type=int, required=True, help="steps per point of the loss curve")
    p.add_argument(
        "--fit-episodes", type=spans, required=True, help="first-last on the training roster; several, comma-separated, are joined"
    )
    p.add_argument("--validation-episodes", type=span, required=True, help="first-last on the training roster")
    p.add_argument("--heldout-episodes", type=span, required=True, help="first-last on the evaluation roster")
    p.add_argument("--correction-episodes", type=spans, required=True, help="first-last on the training roster, one per earlier round")
    p.add_argument(
        "--money-factor", type=float, required=True, help="multiplies the money input at the network; 1.0 outside the diagnostic"
    )
    p.add_argument("--data", type=Path, required=True, help="where clone_data.py wrote")
    p.add_argument("--out", type=Path, required=True, help="where fits and rollouts are written")
    a = p.parse_args()
    torch.set_num_threads(1)
    started = time.perf_counter()

    world = harness.build_world(a.level, "dev")
    static = world.static
    index = clone.money_index(static)
    wait = static.action_names.index("WAIT")
    chunks = [_teacher_data(a.data, a.level, "dev", episodes) for episodes in a.fit_episodes]
    fit_set = {key: torch.cat([chunk[key] for chunk, _ in chunks]) for key in chunks[0][0]}
    fit_meta = {"teacher": chunks[0][1]["teacher"], "starts": [start for _, meta in chunks for start in meta["starts"]]}
    del chunks  # the joined copy is the one in use
    validation, _ = _teacher_data(a.data, a.level, "dev", a.validation_episodes)
    heldout, heldout_meta = _teacher_data(a.data, a.level, "heldout", a.heldout_episodes)
    teacher = clone.Traced(static, fit_meta["teacher"])

    if a.labels == "teacher":
        trained = fit_set["label"]
    elif a.labels == "wait":
        trained = torch.full_like(fit_set["label"], wait)
    else:
        trained = clone.shuffle_within_masks(fit_set["mask"], fit_set["label"], a.seed)
    obs, mask = fit_set["obs"], fit_set["mask"]
    correction_states = []
    if len(a.correction_episodes) < a.round:
        raise SystemExit("Give one correction range for each earlier round")
    for earlier in range(a.round):
        name = rollout_stem(a.level, a.tag, a.seed, earlier, "dev", *a.correction_episodes[earlier], 0.0)
        extra = torch.load(a.out / f"{name}.pt", weights_only=True)
        correction_states.append(int(extra["label"].shape[0]))
        obs = torch.cat([obs, extra["obs"]])
        mask = torch.cat([mask, extra["mask"]])
        trained = torch.cat([trained, extra["label"]])

    phases = [(int(steps), float(rate)) for steps, rate in (phase.split(":") for phase in a.phases.split(","))]
    network = clone.build_network(world, a.seed)
    shapes = {key: list(value.shape) for key, value in network.state_dict().items()}
    fit_started = time.perf_counter()
    curve = clone.fit(
        network,
        obs,
        mask,
        trained,
        optimizer=world.learner["optimizer"],
        phases=phases,
        batch=a.batch,
        seed=a.seed,
        log_every=a.log_every,
        index=index,
        factor=a.money_factor,
    )
    fit_seconds = time.perf_counter() - fit_started

    def measured(data: dict[str, torch.Tensor]) -> dict[str, Any]:
        chosen = clone.greedy(network, data["obs"], data["mask"], index, a.money_factor)
        return clone.agreement(chosen, data, static.action_names)

    aggregate = {"obs": obs, "mask": mask, "label": trained, "kind": torch.zeros_like(trained)}
    on_trained = clone.agreement(clone.greedy(network, obs, mask, index, a.money_factor), aggregate, static.action_names)
    pairs = clone.money_pairs(teacher, heldout, index)
    fit_starts = {clone.starts_key(start) for start in fit_meta["starts"]}
    heldout_starts = [clone.starts_key(start) for start in heldout_meta["starts"]]
    result = {
        "level": a.level,
        "tag": a.tag,
        "labels": a.labels,
        "teacher": fit_meta["teacher"],
        "seed": a.seed,
        "round": a.round,
        "phases": phases,
        "batch": a.batch,
        "optimizer": {key: world.learner["optimizer"][key] for key in ("type", "adam_beta1", "adam_beta2", "adam_eps", "weight_decay")},
        "money_factor": a.money_factor,
        "money_scale": static.money_scale,
        "brain": world.brain.model_dump(mode="json"),
        "state_shapes": shapes,
        "parameters": sum(parameter.numel() for parameter in network.parameters()),
        "observation_dim": world.env.observation_dim,
        "action_names": list(static.action_names),
        "episodes": {
            "fit": [list(episodes) for episodes in a.fit_episodes],
            "validation": list(a.validation_episodes),
            "heldout": list(a.heldout_episodes),
            "correction": [list(episodes) for episodes in a.correction_episodes[: a.round]],
        },
        "states": {
            "fit": int(fit_set["label"].shape[0]),
            "correction_by_round": correction_states,
            "trained_on": int(trained.shape[0]),
            "validation": int(validation["label"].shape[0]),
            "heldout": int(heldout["label"].shape[0]),
        },
        "starts_shared_by_fit_and_heldout": sum(key in fit_starts for key in heldout_starts),
        "loss_curve": curve,
        "agreement": {
            "trained_labels": on_trained["overall"],
            "fit": measured(fit_set),
            "validation": measured(validation),
            "heldout": measured(heldout),
        },
        "mask_only_rule_on_heldout": clone.agreement(clone.mask_only_rule(fit_set, heldout, wait), heldout, static.action_names)["overall"],
        "money_pairs": clone.money_pair_result(network, pairs, index, a.money_factor),
        "money_weights": clone.money_weights(network, fit_set, index, a.money_factor, static.money_scale),
        "fit_seconds": round(fit_seconds, 1),
        "seconds": round(time.perf_counter() - started, 1),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    name = fit_stem(a.level, a.tag, a.seed, a.round)
    torch.save(network.state_dict(), a.out / f"{name}.pt")
    (a.out / f"{name}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    shares = {key: result["agreement"][key]["overall"]["share"] for key in ("fit", "validation", "heldout")}
    money = result["money_pairs"]["all"]
    print(
        f"{name}: loss {curve[-1]['loss']:.4f}, agreement fit {shares['fit']:.4f} validation {shares['validation']:.4f} "
        f"held-out {shares['heldout']:.4f}, money pairs {money['both_right']}/{money['pairs']}, fit {result['fit_seconds']} s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
