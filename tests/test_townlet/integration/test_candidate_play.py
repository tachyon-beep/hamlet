"""A saved candidate can be played and scored on its own. The run still resumes its latest learner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from scripts import evaluate_policy as evaluate_script
from scripts.teaching_quality_213 import train_report
from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, copy_counters
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.transfer import parameter_digest

type Weights = dict[str, torch.Tensor]


def _set(pack: Path, name: str, change: Any) -> None:
    edit_yaml(pack / LEVEL_FILES / f"{name}.yaml", lambda doc: change(doc[name]))


def _weights(population: VectorizedPopulation) -> Weights:
    return {name: value.detach().cpu().clone() for name, value in population.q_network.state_dict().items()}


def _same(a: Weights, b: Weights) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


class Run:
    """Ordinary training with the weights the learner held as each batch was accepted."""

    def __init__(self, pack: Path, root: Path, *, episodes: int) -> None:
        self.pack, self.accepted = pack, {}
        select = DemoRunner._select_candidate

        def keep(runner: DemoRunner, work: dict[str, Any]) -> None:
            self.accepted[work["batch_episode"]] = _weights(runner.population)
            select(runner, work)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.cuda, "is_available", lambda: False)
            patch.setattr(DemoRunner, "_select_candidate", keep)
            with DemoRunner(pack, root / "metrics.db", root / "models", level_name=LEVEL, max_episodes=episodes) as runner:
                runner.run()
        checkpoint = runner._last_native_checkpoint
        self.held = {entry["stage"]: entry for entry in checkpoint["candidate_state"]["held"]}
        self.learner = checkpoint["population_state"]["q_network"]
        self.updates = checkpoint["population_state"]["clock_ledger"]["optimizer_updates"]
        self.checkpoint = Path(runner.result.checkpoint["path"])

    def play(self, stage: str | None, **given: Any) -> tuple[dict[str, Any], list[Weights]]:
        """The report, and the weights in force at every decision."""
        used: list[Weights] = []
        choose = VectorizedPopulation.select_epsilon_greedy_actions

        def observe(population: VectorizedPopulation, *args: Any, **options: Any) -> torch.Tensor:
            used.append(_weights(population))
            return choose(population, *args, **options)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.cuda, "is_available", lambda: False)
            patch.setattr(VectorizedPopulation, "select_epsilon_greedy_actions", observe)
            report = evaluate_policy(
                config=self.pack,
                level=LEVEL,
                checkpoint=self.checkpoint,
                episodes=1,
                overrides={"episode_cap": 4},
                practice_stage=stage,
                **given,
            )
        return report, used


def _pack(root: Path, compare_within: str) -> Path:
    """Ten worlds that move both ways on ordinary play. The first model scored is the one kept."""
    pack = copy_counters(root)
    rules = ["window_count >= 5 and window_sum >= 2.0", "batches_at_stage >= 2"]
    _set(pack, "practice", lambda plan: [entry.update(when=rule) for entry, rule in zip(plan["transitions"], rules, strict=True)])
    _set(pack, "run", lambda run: run["identity"].update(worlds=10, episodes=60))
    _set(pack, "candidate", lambda rule: rule.update(compare_within=compare_within, replace="false"))
    return pack


@pytest.fixture(scope="module")
def by_stage(tmp_path_factory) -> Run:
    root = tmp_path_factory.mktemp("stage")
    return Run(_pack(root, "stage"), root, episodes=10)


@pytest.fixture(scope="module")
def by_run(tmp_path_factory) -> Run:
    root = tmp_path_factory.mktemp("run")
    return Run(_pack(root, "run"), root, episodes=6)


def test_each_stage_plays_its_own_saved_model_and_not_the_newest(by_stage: Run) -> None:
    assert by_stage.held.keys() == {0, 1}
    reports = {}
    for index, stage in enumerate(("near", "far")):
        chosen = by_stage.held[index]
        report, used = by_stage.play(stage, candidate=True)
        assert used and all(_same(weights, by_stage.accepted[chosen["batch_episode"]]) for weights in used)
        assert not _same(used[0], by_stage.learner)
        assert report["policy"]["candidate"] == {
            **{name: value for name, value in chosen.items() if name != "weights"},
            "stage": stage,
            "evidence": "in_sample",
        }
        assert chosen["optimizer_updates"] < by_stage.updates == report["training"]["lifetime"]["optimizer_updates"]
        assert report["policy"]["parameter_digest"] == parameter_digest(chosen["weights"])
        assert report["policy"]["checkpoint"]["path"] == str(by_stage.checkpoint)
        reports[stage] = report
    assert reports["near"]["policy"]["parameter_digest"] != reports["far"]["policy"]["parameter_digest"]


def test_the_resumable_learner_plays_unless_the_candidate_is_named(by_stage: Run) -> None:
    learner, used = by_stage.play("near")
    assert used and all(_same(weights, by_stage.learner) for weights in used)
    assert learner["policy"]["candidate"] is None
    candidate, _ = by_stage.play("near", candidate=True)
    assert candidate["evaluation_identity"] != learner["evaluation_identity"]
    assert candidate["run"]["world_identity"] == learner["run"]["world_identity"]
    assert candidate["reward_identity"] == learner["reward_identity"]
    # The study's report reader derives the same identities from real reports.
    for report in (learner, candidate):
        assert train_report.evaluation_identity(report) == report["evaluation_identity"]


def test_a_rule_over_the_whole_run_has_one_model_for_every_stage(by_run: Run) -> None:
    ((origin, chosen),) = by_run.held.items()
    for stage in ("near", "far"):
        report, used = by_run.play(stage, candidate=True)
        assert all(_same(weights, chosen["weights"]) for weights in used)
        assert report["practice_stage"] == stage
        # The candidate reports the stage it was scored on, whatever stage it plays now.
        assert report["policy"]["candidate"]["stage"] == ("near", "far")[origin]


def test_playing_a_candidate_leaves_the_run_and_its_latest_learner_alone(by_run: Run) -> None:
    def files() -> dict[str, str]:
        root = by_run.checkpoint.parents[2]
        return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob("*") if path.is_file()}

    before = files()
    by_run.play("near", candidate=True)
    assert files() == before


def test_a_checkpoint_without_the_candidate_says_why(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "stage")
    fresh = Run(pack, tmp_path / "fresh", episodes=0)
    with pytest.raises(ValueError, match="holds no candidate: no accepted batch had given an eligible score"):
        fresh.play("near", candidate=True)
    first = Run(pack, tmp_path / "first", episodes=1)
    with pytest.raises(ValueError, match=r"holds no candidate for stage 'far', only for \['near'\]"):
        first.play("far", candidate=True)
    with pytest.raises(ValueError, match="Choose the candidate or the baseline"):
        first.play("near", candidate=True, baseline="random")
    _set(pack, "candidate", lambda rule: rule.update(replace="score > best_score"))
    with pytest.raises(ValueError, match="another candidate rule or measure"):
        first.play("near", candidate=True)
    (pack / LEVEL_FILES / "candidate.yaml").unlink()
    with pytest.raises(ValueError, match="declares no candidate"):
        first.play("near", candidate=True)
    # The candidate never gates the learner itself.
    assert first.play("near")[0]["policy"]["candidate"] is None


def test_the_script_plays_the_candidate_when_asked(by_run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    arguments = ["--config", str(by_run.pack), "--level", LEVEL, "--checkpoint", str(by_run.checkpoint), "--episodes", "1"]
    output = tmp_path / "report.json"
    assert evaluate_script.main([*arguments, "--practice-stage", "near", "--candidate", "--output", str(output)]) == 0
    (chosen,) = by_run.held.values()
    policy = json.loads(output.read_text())["policy"]
    assert policy["candidate"]["batch_episode"] == chosen["batch_episode"]
    assert policy["parameter_digest"] == parameter_digest(chosen["weights"])
