"""Fit the declared brain to a scripted teacher's actions. No reinforcement learning.

The network is the one ``VectorizedPopulation`` builds for its Q-network: ``NetworkFactory.build``
with the level's compiled brain declaration and the world's observation and action sizes. It
reads the observation rows the world returns and chooses by the population's greedy rule,
``q.masked_fill(~legal, -inf).argmax()``. The fit minimises cross-entropy between a softmax over
the legal outputs and the teacher's action, so it asks only that the teacher's action be the
largest legal output.

The teacher is ``priority`` from ``policies.py``, unchanged. ``Traced`` adds a note of which
affordance each choice heads for, so a decision can be given a type.
"""

from __future__ import annotations

from typing import Any

import harness
import policies
import torch
from torch import nn

from townlet.agent.network_factory import NetworkFactory

DECISION_TYPES = (
    "idle",
    "to_bed",
    "sleep_low",
    "sleep_other",
    "to_work",
    "work",
    "to_doctor",
    "doctor",
    "to_eat",
    "eat",
    "other",
)
MONEY_GATED = ("to_work", "work", "to_doctor", "doctor", "to_eat", "eat")
SLEEP_LOW_ENERGY = 0.3  # INTERACT on the bed below this energy is ``sleep_low``
WAGE = 22.5  # affordances.yaml: what one WORK pays at full mood
_TARGETS = {"SLEEP": ("to_bed", "sleep"), "WORK": ("to_work", "work"), "DOCTOR": ("to_doctor", "doctor"), "EAT": ("to_eat", "eat")}


class Traced(policies.NeedsPolicy):
    """A needs policy that also notes the affordance its last choice headed for."""

    def __init__(self, static: harness.Static, name: str) -> None:
        super().__init__(static, name, policies.VARIANTS[name])
        self.target: str | None = None

    def act(self, lane: int, obs: torch.Tensor, mask: torch.Tensor) -> int:
        self.target = None
        return super().act(lane, obs, mask)

    def go(self, view: policies.View, target: str, mask: torch.Tensor, use: bool) -> int:
        self.target = target
        return super().go(view, target, mask, use)

    def label(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[int, str]:
        """The teacher's action and the type of the decision behind it."""
        action = self.act(0, obs, mask)
        if self.target is None:
            return action, "idle" if action == self.wait else "other"
        move, use = _TARGETS[self.target]
        if action in self.moves:
            return action, move
        if action != self.interact:
            return action, "other"
        if use != "sleep":
            return action, use
        energy = policies.View(self.static, obs).meter("energy")
        return action, "sleep_low" if energy < SLEEP_LOW_ENERGY else "sleep_other"


class NetworkPolicy:
    """The fitted network under the population's greedy rule. ``money_factor`` is 1.0 except in the money diagnostic."""

    def __init__(self, name: str, network: nn.Module, money_index: int, money_factor: float) -> None:
        self.name = name
        self.network = network.eval()
        self.money_index = money_index
        self.money_factor = money_factor

    def reset(self, worlds: int) -> None:
        pass

    def act(self, lane: int, obs: torch.Tensor, mask: torch.Tensor) -> int:
        return int(greedy(self.network, obs[None], mask[None], self.money_index, self.money_factor)[0])


class Recorder:
    """Play ``actor`` (the teacher itself when ``None``) and label every state it meets with the teacher."""

    def __init__(self, name: str, actor: harness.Policy | None, teacher: Traced, first_episode: int) -> None:
        self.name = name
        self.actor = actor
        self.teacher = teacher
        self.episode = first_episode - 1
        self.rows: dict[str, list[Any]] = {key: [] for key in ("obs", "mask", "label", "kind", "action", "episode", "lane", "step")}
        self._steps: list[int] = []

    def reset(self, worlds: int) -> None:
        self.episode += 1
        self._steps = [0] * worlds
        if self.actor is not None:
            self.actor.reset(worlds)

    def act(self, lane: int, obs: torch.Tensor, mask: torch.Tensor) -> int:
        label, kind = self.teacher.label(obs, mask)
        action = label if self.actor is None else self.actor.act(lane, obs, mask)
        rows = self.rows
        rows["obs"].append(obs.detach().clone())
        rows["mask"].append(mask.detach().clone())
        rows["label"].append(label)
        rows["kind"].append(DECISION_TYPES.index(kind))
        rows["action"].append(action)
        rows["episode"].append(self.episode)
        rows["lane"].append(lane)
        rows["step"].append(self._steps[lane])
        self._steps[lane] += 1
        return action

    def tensors(self) -> dict[str, torch.Tensor]:
        rows = self.rows
        data = {"obs": torch.stack(rows["obs"]), "mask": torch.stack(rows["mask"])}
        for key in ("label", "kind", "action", "episode", "lane", "step"):
            data[key] = torch.tensor(rows[key], dtype=torch.long)
        return data


def build_network(world: harness.World, seed: int) -> nn.Module:
    """The declared brain, through the factory the population uses. ``seed`` sets the initial weights."""
    env = world.env
    torch.manual_seed(seed)
    return NetworkFactory.build(world.brain, obs_dim=env.observation_dim, action_dim=env.action_dim, token_spec=env.token_spec)


def money_index(static: harness.Static) -> int:
    return static.variables["money"] + 1


def _inputs(obs: torch.Tensor, index: int, factor: float) -> torch.Tensor:
    if factor == 1.0:
        return obs
    scaled = obs.clone()
    scaled[:, index] *= factor
    return scaled


def scores(network: nn.Module, obs: torch.Tensor, mask: torch.Tensor, index: int, factor: float) -> torch.Tensor:
    return network(_inputs(obs, index, factor)).masked_fill(~mask, -torch.inf)


@torch.no_grad()
def greedy(network: nn.Module, obs: torch.Tensor, mask: torch.Tensor, index: int, factor: float) -> torch.Tensor:
    """The population's greedy choice for every row, worked out 65,536 rows at a time to bound memory."""
    chosen = [
        scores(network, rows, legal, index, factor).argmax(dim=1) for rows, legal in zip(obs.split(65536), mask.split(65536), strict=True)
    ]
    return torch.cat(chosen) if chosen else torch.zeros(0, dtype=torch.long)


def fit(
    network: nn.Module,
    obs: torch.Tensor,
    mask: torch.Tensor,
    label: torch.Tensor,
    *,
    optimizer: dict[str, Any],
    phases: list[tuple[int, float]],
    batch: int,
    seed: int,
    log_every: int,
    index: int,
    factor: float,
) -> list[dict[str, float]]:
    """Masked cross-entropy to the labels. ``phases`` is (steps, learning rate) in order. Returns the loss curve."""
    if not bool(mask.gather(1, label[:, None]).all()):
        raise ValueError("A label is not legal in its own state")
    if optimizer["type"] != "adam":
        raise ValueError(f"The fit expects the declared optimiser to be adam, got {optimizer['type']!r}")
    adam = torch.optim.Adam(
        network.parameters(),
        lr=phases[0][1],
        betas=(optimizer["adam_beta1"], optimizer["adam_beta2"]),
        eps=optimizer["adam_eps"],
        weight_decay=optimizer["weight_decay"],
    )
    draw = torch.Generator().manual_seed(seed)
    inputs = _inputs(obs, index, factor)
    network.train()
    curve: list[dict[str, float]] = []
    step, total, hits = 0, 0.0, 0
    for steps, rate in phases:
        for group in adam.param_groups:
            group["lr"] = rate
        for _ in range(steps):
            rows = torch.randint(0, inputs.shape[0], (batch,), generator=draw)
            logits = network(inputs[rows]).masked_fill(~mask[rows], -torch.inf)
            loss = nn.functional.cross_entropy(logits, label[rows])
            adam.zero_grad()
            loss.backward()
            adam.step()
            step += 1
            total += loss.item()
            hits += int((logits.argmax(dim=1) == label[rows]).sum())
            if step % log_every == 0:
                point = {"step": step, "learning_rate": rate, "loss": total / log_every, "batch_agreement": hits / (log_every * batch)}
                curve.append(point)
                total, hits = 0.0, 0
    network.eval()
    return curve


def agreement(chosen: torch.Tensor, data: dict[str, torch.Tensor], action_names: tuple[str, ...]) -> dict[str, Any]:
    """Share of states where ``chosen`` equals the teacher's label: overall, by teacher action and by decision type."""
    right = chosen == data["label"]

    def cell(rows: torch.Tensor) -> dict[str, Any]:
        count = int(rows.sum())
        hit = int((right & rows).sum())
        return {"states": count, "agree": hit, "share": None if count == 0 else hit / count}

    return {
        "overall": cell(torch.ones_like(right)),
        "by_action": {name: cell(data["label"] == number) for number, name in enumerate(action_names)},
        "by_type": {name: cell(data["kind"] == number) for number, name in enumerate(DECISION_TYPES)},
    }


def money_pairs(teacher: Traced, data: dict[str, torch.Tensor], index: int) -> dict[str, torch.Tensor]:
    """Each money-gated state beside a copy whose money input alone differs, kept where the teacher's action differs.

    The copy holds no money if the teacher was heading for DOCTOR or EAT, and one wage if it
    was heading for WORK.
    """
    scale = teacher.static.money_scale
    rows, copies, labels, kinds = [], [], [], []
    for row in range(data["obs"].shape[0]):
        kind = DECISION_TYPES[int(data["kind"][row])]
        if kind not in MONEY_GATED:
            continue
        copy = data["obs"][row].clone()
        copy[index] = WAGE / scale if kind in ("to_work", "work") else 0.0
        label, copy_kind = teacher.label(copy, data["mask"][row])
        if label == int(data["label"][row]):
            continue
        rows.append(row)
        copies.append(copy)
        labels.append(label)
        kinds.append(DECISION_TYPES.index(copy_kind))
    picked = torch.tensor(rows, dtype=torch.long)
    return {
        "row": picked,
        "obs": data["obs"][picked],
        "mask": data["mask"][picked],
        "label": data["label"][picked],
        "kind": data["kind"][picked],
        "copy_obs": torch.stack(copies) if copies else data["obs"][:0],
        "copy_label": torch.tensor(labels, dtype=torch.long),
        "copy_kind": torch.tensor(kinds, dtype=torch.long),
    }


def money_pair_result(network: nn.Module, pairs: dict[str, torch.Tensor], index: int, factor: float) -> dict[str, Any]:
    first = greedy(network, pairs["obs"], pairs["mask"], index, factor)
    second = greedy(network, pairs["copy_obs"], pairs["mask"], index, factor)
    first_right = first == pairs["label"]
    second_right = second == pairs["copy_label"]

    def cell(rows: torch.Tensor) -> dict[str, int]:
        return {
            "pairs": int(rows.sum()),
            "both_right": int((first_right & second_right & rows).sum()),
            "same_action_on_both": int(((first == second) & rows).sum()),
            "only_visited_right": int((first_right & ~second_right & rows).sum()),
            "only_copy_right": int((~first_right & second_right & rows).sum()),
            "neither_right": int((~first_right & ~second_right & rows).sum()),
        }

    every = torch.ones_like(first_right)
    by_type = {name: cell(pairs["kind"] == DECISION_TYPES.index(name)) for name in MONEY_GATED}
    return {"all": cell(every), "by_type": by_type}


def money_weights(network: nn.Module, data: dict[str, torch.Tensor], index: int, factor: float, scale: float) -> dict[str, float]:
    """How far the money input can move a first-layer unit, beside one tick of energy drain for scale."""
    weight = network.state_dict()["0.weight"].abs()
    varying = data["obs"].std(dim=0) > 0
    varying[index] = False
    return {
        "money_column_max": float(weight[:, index].max()),
        "money_column_mean": float(weight[:, index].mean()),
        "other_varying_columns_mean": float(weight[:, varying].mean()),
        "other_varying_columns_max": float(weight[:, varying].max()),
        "largest_unit_shift_for_one_wage": float(weight[:, index].max()) * WAGE / scale * factor,
        "largest_money_input_in_fit_set": float(data["obs"][:, index].max()) * factor,
    }


def mask_only_rule(fit_data: dict[str, torch.Tensor], test: dict[str, torch.Tensor], wait: int) -> torch.Tensor:
    """The best rule that sees only the legal mask: the fit set's most common label for that mask, else WAIT."""
    weights = 2 ** torch.arange(fit_data["mask"].shape[1])
    fit_keys = (fit_data["mask"].long() * weights).sum(dim=1)
    choice = {int(key): int(fit_data["label"][fit_keys == key].mode().values) for key in fit_keys.unique()}
    test_keys = (test["mask"].long() * weights).sum(dim=1)
    return torch.tensor([choice.get(int(key), wait) for key in test_keys], dtype=torch.long)


def shuffle_within_masks(mask: torch.Tensor, label: torch.Tensor, seed: int) -> torch.Tensor:
    """Permute labels among states with the same legal mask, so every label stays legal."""
    draw = torch.Generator().manual_seed(seed)
    weights = 2 ** torch.arange(mask.shape[1])
    keys = (mask.long() * weights).sum(dim=1)
    shuffled = label.clone()
    for key in keys.unique():
        rows = (keys == key).nonzero().flatten()
        shuffled[rows] = label[rows[torch.randperm(rows.shape[0], generator=draw)]]
    return shuffled


def band(steps: int, cap: int) -> str:
    """The reference marks of the first step: WAIT lasts 99, sleeping alone ends at 175 to 178."""
    if steps >= cap:
        return "cap"
    if steps <= 99:
        return "wait"
    return "energy" if steps <= 180 else "partial"


def starts_key(start: dict[str, Any]) -> str:
    return repr((start["spawn"], sorted(start["layout"].items())))
