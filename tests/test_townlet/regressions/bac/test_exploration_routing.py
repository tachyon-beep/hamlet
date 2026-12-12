"""Exercise actual authored exploration, canonical replay, and completion through DemoRunner."""

import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.helpers.checkpoint_publication import episode_publication
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from townlet.config.exploration_policy import ExplorationRuntime
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.exploration import scoped_curiosity
from townlet.exploration.epsilon_greedy import EpsilonGreedyExploration
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.checkpoint_utils import load_verified_demo_checkpoint

IDS = ("short-world", "continuing-world")
CLASSES = {
    "none": "NoneExploration",
    "count_based": "CountExploration",
    "rnd": "RNDExploration",
    "adaptive_rnd": "AdaptiveIntrinsicExploration",
    "icm": "ICMExploration",
}
PHASES = {
    ("townlet.exploration.rnd", "compute_intrinsic_rewards"): "raw",
    ("townlet.exploration.rnd", "admit_and_service_at"): "service",
    ("townlet.exploration.icm", "compute_transition_novelty"): "raw",
    ("townlet.exploration.icm", "admit_and_service_at"): "service",
    ("townlet.exploration.count_based", "compute_intrinsic_rewards"): "raw",
}


def _pack(tmp_path: Path, architecture: str, family: str, weight: float, base: float, *, adaptive_pressure: bool, episodes: int) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/bac_remediation") / architecture, pack, ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels/L0_0_minimal"
    drive_path = level / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    level_dir = level
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = 2
    batch = 2 if adaptive_pressure else 5
    document["learner"]["replay"].update(capacity=64, batch_size=batch, min_size=batch)
    document["run"]["identity"]["episodes"] = episodes
    document["curriculum"]["episode"]["time_limit"] = 3
    document["learner"]["update"]["train_frequency"] = 1
    document["run"]["envelope"]["checkpoint_interval"] = 1
    drive["drive"]["intrinsic"] = declare_intrinsic(
        family,
        scope="shared",
        initial_weight=weight,
        base_weight=base,
        predictor_batch_size=batch,
        min_weight=0.0,
        min_survival_fraction=0.1,
        survival_window=10,
        threshold=100.0,
        decay_rate=0.5,
    ).model_dump()
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    write_level_documents(level_dir, document)
    return pack


def _run(pack: Path, output: Path, *, budget: int | None, episodes: int) -> Any:
    with DemoRunner(
        config_dir=pack,
        db_path=output / "run.db",
        checkpoint_dir=output / "checkpoints",
        world_roster=WorldRosterDeclaration(IDS),
        level_name="L0_0_minimal",
        max_episodes=episodes,
        max_environment_steps=budget,
    ) as runner:
        runner.run()
        return runner


def _checkpoint(output: Path, episode: int) -> dict[str, Any]:
    return load_verified_demo_checkpoint(episode_publication(output, episode))


def _replay_fields(values: dict[str, Any]) -> list[torch.Tensor]:
    return [torch.as_tensor(values[key]) for key in ("observations", "actions", "next_observations", "rewards")]


def _row_keys(fields: list[torch.Tensor]) -> list[bytes]:
    return [
        hashlib.sha256(b"".join(value.detach().cpu().contiguous().numpy().tobytes() for value in row)).digest()
        for row in zip(*fields, strict=True)
    ]


def _capture_population(monkeypatch: pytest.MonkeyPatch, family: str, base: float) -> tuple[list[bytes], list[int], list[float]]:
    step = VectorizedPopulation.step_population
    reward = ExplorationRuntime.reward
    service = ExplorationRuntime.admit_and_service
    rows: list[bytes] = []
    eligible_counts: list[int] = []
    positive_intrinsic: list[float] = []
    rewards: list[tuple[Any, Any, Any]] = []
    admissions: list[tuple[Any, Any, Any]] = []

    def on_reward(runtime: Any, *, context: Any, stamp: Any, accepted: Any, update_stats: bool) -> Any:
        assert update_stats is True
        output = reward(runtime, context=context, stamp=stamp, accepted=accepted, update_stats=update_stats)
        rewards.append((context, stamp, output))
        return output

    def on_service(runtime: Any, *, context: Any, stamp: Any, accepted: Any) -> Any:
        output = service(runtime, context=context, stamp=stamp, accepted=accepted)
        admissions.append((context, stamp, output))
        return output

    def observe(pop: VectorizedPopulation, env: VectorizedHamletEnv) -> Any:
        rewards.clear()
        admissions.clear()
        native: dict[str, list[tuple[torch.Tensor, ...]]] = {"raw": [], "service": []}

        def profile(frame: Any, event: str, arg: Any) -> None:
            if event != "call":
                return
            kind = PHASES.get((frame.f_globals.get("__name__"), frame.f_code.co_name))
            if kind is None:
                return
            values = frame.f_locals
            if "context" in values:
                ctx = values["context"]
                eligible = ctx.active_on_entry
                tensors = (ctx.predecessor[eligible], ctx.actions[eligible], ctx.successor[eligible])
            else:
                tensors = (values["observations"],)
            native[kind].append(tuple(t.detach().clone() for t in tensors))

        previous = sys.getprofile()
        sys.setprofile(profile)
        try:
            state = step(pop, env)
        finally:
            sys.setprofile(previous)
        [(context, stamp, raw)] = rewards
        [(service_context, service_stamp, receipts)] = admissions
        assert service_context is context and service_stamp is stamp
        assert state.info["intrinsic_transition"].context is context
        active = state.info["active_on_entry"]
        eligible_counts.append(int(active.sum()))
        torch.testing.assert_close(context.successor, state.observations, rtol=0, atol=0)
        assert context.active_on_entry.tolist() == active.tolist()
        assert not torch.equal(context.predecessor[active], context.successor[active])
        if family == "icm":
            expected = (context.predecessor[active], context.actions[active], context.successor[active])
            for phase in ("raw", "service"):
                [observed] = native[phase]
                for item, target in zip(observed, expected, strict=True):
                    torch.testing.assert_close(item, target, rtol=0, atol=0)
        elif family != "none":
            [(observed,)] = native["raw"]
            torch.testing.assert_close(observed, context.successor[active], rtol=0, atol=0)
            if family in {"rnd", "adaptive_rnd"}:
                [(observed,)] = native["service"]
                torch.testing.assert_close(observed, context.predecessor[active], rtol=0, atol=0)
        else:
            assert not any(native.values())
        assert sum(item.admitted_rows for item in receipts) == (int(active.sum()) if family in {"icm", "rnd", "adaptive_rnd"} else 0)
        values = state.info["reward_components"]
        torch.testing.assert_close(values["provider_intrinsic_raw"][active], raw.raw[active], rtol=0, atol=0)
        terminal = state.info["newly_terminal"]
        expected_reward = torch.where(active & ~terminal, raw.raw * raw.scales * base, 0)
        torch.testing.assert_close(values["intrinsic"], expected_reward.double())
        torch.testing.assert_close(state.rewards.double(), sum(values[key] for key in ("extrinsic", "intrinsic", "shaping", "composition")))
        rows.extend(
            _row_keys(
                [
                    context.predecessor[active],
                    state.actions[active],
                    state.observations[active],
                    state.rewards[active],
                ]
            )
        )
        positive_intrinsic.extend(values["intrinsic"][active].tolist())
        return state

    monkeypatch.setattr(ExplorationRuntime, "reward", on_reward)
    monkeypatch.setattr(ExplorationRuntime, "admit_and_service", on_service)
    monkeypatch.setattr(VectorizedPopulation, "step_population", observe)
    return rows, eligible_counts, positive_intrinsic


@pytest.mark.parametrize(
    ("architecture", "family", "weight", "base"),
    [("feedforward", family, 0.75, 0.25) for family in CLASSES]
    + [("feedforward", "adaptive_rnd", 0.0, 0.25)]
    + [
        (arch, family, scale, 0.5)
        for arch, family in (("recurrent", "rnd"), ("dueling", "icm"), ("token_set", "count_based"))
        for scale in (0.0, 0.75)
    ],
)
def test_authored_runner_strategy_reward_contrasts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    family: str,
    weight: float,
    base: float,
) -> None:
    pack = _pack(tmp_path, architecture, family, weight, base, adaptive_pressure=False, episodes=3)
    produced: list[str] = []
    factory = scoped_curiosity.make_backend

    def observe_factory(*args: Any, **kwargs: Any) -> Any:
        provider = factory(*args, **kwargs)
        produced.append(type(provider).__name__)
        return provider

    monkeypatch.setattr(scoped_curiosity, "make_backend", observe_factory)
    actual, counts, novelty = _capture_population(monkeypatch, family, base)
    output = tmp_path / "run"
    runner = _run(pack, output, budget=None, episodes=3)
    final = _checkpoint(output, 3)["population_state"]
    policy = runner.compiled.exploration_policy_for_level(runner.level_name)
    assert policy.strategy == family and produced == [CLASSES[family]]
    assert final["exploration_state"]["bank"]["descriptor"]["provider_kind"] == family
    assert bool(any(n > 0 for n in novelty)) is (family != "none" and weight > 0)
    if family == "none" or weight == 0:
        assert not any(novelty)
    assert sum(counts) == 18 and final["training_step_counter"] > 0
    replay = final["replay_buffer"]
    stored = [key for chunk in replay.get("episodes", [replay]) for key in _row_keys(_replay_fields(chunk))]
    assert Counter(stored) == Counter(actual)


@pytest.mark.parametrize("episodes", (2, 6), ids=("seven-eligible", "earned-annealing"))
def test_epsilon_and_adaptive_completion_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, episodes: int) -> None:
    pack = _pack(tmp_path, "feedforward", "adaptive_rnd", 0.8, 0.25, adaptive_pressure=True, episodes=episodes)
    reset = VectorizedHamletEnv._reset_world_state
    select = EpsilonGreedyExploration.select_actions
    runtime_select = ExplorationRuntime.select_actions
    complete = ExplorationRuntime.commit_completion
    batch_commit = ExplorationRuntime.commit_batch_episode
    selection: list[tuple[float, list[float]]] = []
    scalar: list[float] = []
    decay: list[tuple[int, float, float]] = []
    completions = []

    def short_world(env: VectorizedHamletEnv) -> torch.Tensor:
        reset(env)
        env.vfs_registry.agent_state()[env.world_ids.index(IDS[0]), env.vfs_registry.agent_state_columns["health"]] = 0.001
        return env._get_observations()

    def before_select(runtime: ExplorationRuntime, *args: Any, **kwargs: Any) -> Any:
        scalar.append(runtime.epsilon)
        return runtime_select(runtime, *args, **kwargs)

    def on_select(selector: EpsilonGreedyExploration, q_values: Any, agent_states: Any, action_masks: Any, *, draws: Any) -> Any:
        selection.append((scalar[-1], agent_states.epsilons.tolist()))
        return select(selector, q_values, agent_states, action_masks, draws=draws)

    def on_complete(runtime: ExplorationRuntime, *, prepared: Any) -> Any:
        receipt = complete(runtime, prepared=prepared)
        assert complete(runtime, prepared=prepared) is receipt
        completions.append(receipt)
        return receipt

    def on_batch(runtime: ExplorationRuntime, *, batch_episode: int, outcomes: tuple[Any, ...]) -> None:
        before = runtime.epsilon
        batch_commit(runtime, batch_episode=batch_episode, outcomes=outcomes)
        after = runtime.epsilon
        batch_commit(runtime, batch_episode=batch_episode, outcomes=outcomes)
        assert runtime.epsilon == after
        decay.append((batch_episode, before, after))

    monkeypatch.setattr(VectorizedHamletEnv, "_reset_world_state", short_world)
    monkeypatch.setattr(ExplorationRuntime, "select_actions", before_select)
    monkeypatch.setattr(EpsilonGreedyExploration, "select_actions", on_select)
    monkeypatch.setattr(ExplorationRuntime, "commit_completion", on_complete)
    monkeypatch.setattr(ExplorationRuntime, "commit_batch_episode", on_batch)
    observed, counts, _ = _capture_population(monkeypatch, "adaptive_rnd", 0.25)
    output = tmp_path / "run"
    budget = 7 if episodes == 2 else None
    runner = _run(pack, output, budget=budget, episodes=episodes)
    expected_counts = [2, 1, 1, 2, 1] if budget == 7 else [2, 1, 1] * episodes
    assert counts == expected_counts and runner.completed_live_agent_steps == sum(expected_counts)
    policy = runner.compiled.exploration_policy_for_level(runner.level_name)
    epsilons = [policy.epsilon_start]
    for _ in range(episodes):
        epsilons.append(max(policy.epsilon_end, epsilons[-1] * policy.epsilon_decay))
    assert decay == [(batch, epsilons[batch], epsilons[batch + 1]) for batch in range(episodes)]
    expected_scalar = [epsilons[i] for i in range(episodes) for _ in range(2 if budget == 7 and i == 1 else 3)]
    assert scalar == [item[0] for item in selection] == expected_scalar
    for (amount, tensor), rows in zip(selection, counts, strict=True):
        assert tensor == torch.full((rows,), amount, dtype=torch.float32).tolist()
    assert len(completions) == episodes and len({id(x) for x in completions}) == episodes
    checkpoints = [_checkpoint(output, episode) for episode in range(1, episodes + 1)]
    for generation, checkpoint in enumerate(checkpoints, start=1):
        journal = checkpoint["curriculum_state"]["completion"]
        assert journal["generation"] == generation
        assert len(journal["last_commit"]) == len(IDS)
    records = [checkpoint["population_state"] for checkpoint in checkpoints]
    runtimes = [record["exploration_state"] for record in records]
    natives = [v["bank"]["shared_backend"]["native"] for v in runtimes]
    assert [state["selector"]["epsilon"] for state in runtimes] == epsilons[1:]
    for i, native in enumerate(natives, start=1):
        survival = [1.0, 3.0] * i
        if budget == 7 and i == 2:
            survival.pop()  # the budget-cut lane (2 of 3 steps) is no survival reading
        assert native["survival_history"] == survival[-10:]
    weights = [native["current_intrinsic_weight"] for native in natives]
    if budget == 7:
        assert weights == [0.8, 0.8]
    else:
        assert weights == [0.8, 0.8, 0.8, 0.8, 0.4, 0.1]
    service_prior, service_final = [v["rnd_state"]["predictor_service"] for v in (natives[0], natives[-1])]
    assert service_final["admitted_rows"] == sum(counts) and service_final["optimizer_updates"] > service_prior["optimizer_updates"] > 0
    prior, final = records[0], records[-1]
    assert final["training_step_counter"] > prior["training_step_counter"] > 0
    assert any(not torch.equal(value, final["q_network"][name]) for name, value in prior["q_network"].items())
    old_predictor, new_predictor = [v["rnd_state"]["predictor_network"] for v in (natives[0], natives[-1])]
    assert any(not torch.equal(value, new_predictor[name]) for name, value in old_predictor.items())
    moments = natives[-1]["rnd_state"]["optimizer"]["state"]
    assert moments and any(torch.count_nonzero(item["exp_avg"]) for item in moments.values())
    assert final["clock_ledger"]["eligible_transitions"] == sum(counts)
    assert final["clock_ledger"]["completed_batch_episodes"] == episodes
    assert _row_keys(_replay_fields(final["replay_buffer"])) == observed
