"""Unit contracts for the M4 equal-step token engineering harness."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.test_townlet.helpers.reporting_run import REPORTING_ROSTER, publish_reporting_boundary
from tests.test_townlet.helpers.run_declaration import declare_training_run
from tests.test_townlet.unit.scripts.test_l2_baseline import _write_duration_event
from townlet.demo.run_identity import training_event_directory

_SCRIPT = Path(__file__).parents[4] / "scripts" / "l2_token_regression.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("l2_token_regression", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def regression():
    return _load_module()


_BENCHMARK = _SCRIPT.parents[1] / "configs" / "benchmarks" / "l2_token_regression"
_BRAIN_TEMPLATES = sorted((_BENCHMARK / "brain_templates").glob("*.yaml"))


def _learner_template_sha256(architecture: str) -> str | None:
    if architecture != "token_recurrent":
        return None
    return hashlib.sha256((_BENCHMARK / "learner_templates" / "token_recurrent.yaml").read_bytes()).hexdigest()


def _write_brain_template(path: Path, *, architecture: str, aggregator: str) -> None:
    heads = "      num_heads: 4\n" if aggregator == "attention" else ""
    memory = "{type: lstm, hidden_size: 16, num_layers: 1, dropout: 0.0}" if architecture == "recurrent" else "{type: none}"
    path.write_text(
        "brain:\n"
        "  reward: reward\n"
        "  description: test template\n"
        "  encoder:\n"
        "    type: token_set\n"
        "    item_join: coordinates\n"
        "    row_encoder: {mode: linear}\n"
        "    token_embed_dim: 16\n"
        "    aggregator:\n"
        f"      type: {aggregator}\n"
        f"{heads}"
        "    slot_identity: none\n"
        f"  memory: {memory}\n"
        "  head: {type: q, hidden: [64], activation: relu, layer_norm: true, dropout: 0.0}\n"
    )


class TestFrozenContract:
    def test_exact_per_seed_budgets_and_raw_threshold(self, regression):
        assert regression.BASELINE_ENV_STEP_BUDGETS == {
            42: 3_322_056,
            43: 3_112_832,
            44: 3_314_536,
            45: 2_278_640,
            46: 2_286_816,
        }
        assert regression.BASELINE_SEED_MEANS == {
            42: 98.9975,
            43: 98.9975,
            44: 98.985,
            45: 98.83,
            46: 99.91125,
        }
        assert regression.BASELINE_IQM == 98.99333333333334
        assert regression.ACCEPTANCE_THRESHOLD == 79.19466666666668
        assert regression.REPRESENTATIVE_SEED == 45
        assert regression.SEEDS == (45,)

    @pytest.mark.parametrize(
        ("label", "dto_type"),
        [("token_feedforward", "token_set"), ("token_recurrent", "recurrent")],
    )
    @pytest.mark.parametrize("aggregator", ["mean", "attention"])
    def test_template_must_match_declared_cell(self, regression, tmp_path, label, dto_type, aggregator):
        template = tmp_path / "brain.yaml"
        _write_brain_template(template, architecture=dto_type, aggregator=aggregator)

        data = regression.validate_brain_template(template, architecture=label, aggregator=aggregator)

        assert data["encoder"]["type"] == "token_set"
        assert data["encoder"]["item_join"] == "coordinates"
        assert data["memory"]["type"] == ("lstm" if dto_type == "recurrent" else "none")

    def test_template_mismatch_refuses(self, regression, tmp_path):
        template = tmp_path / "brain.yaml"
        _write_brain_template(template, architecture="token_set", aggregator="mean")

        with pytest.raises(ValueError, match="token_recurrent.*memory.type=lstm"):
            regression.validate_brain_template(template, architecture="token_recurrent", aggregator="mean")
        with pytest.raises(ValueError, match="aggregator"):
            regression.validate_brain_template(template, architecture="token_feedforward", aggregator="attention")


def _write_cell_result(
    root: Path,
    *,
    architecture: str,
    aggregator: str,
    seed: int,
    mean: float,
    budget_shortfall: int = 0,
    degraded: tuple[str, ...] = (),
) -> None:
    run_dir = root / f"{architecture}-{aggregator}" / f"seed_{seed}"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "architecture": architecture,
                "aggregator": aggregator,
                "seed": seed,
                "requested_live_agent_steps": {42: 3_322_056, 43: 3_112_832, 44: 3_314_536, 45: 2_278_640, 46: 2_286_816}[seed],
                "realized_live_agent_steps": (
                    {42: 3_322_056, 43: 3_112_832, 44: 3_314_536, 45: 2_278_640, 46: 2_286_816}[seed] - budget_shortfall
                ),
                "budget_exact": budget_shortfall == 0,
                "budget_stop_rule": "stop_before_vector_step",
                "git_sha": "git-sha",
                "src_tree": "src-tree",
                "harness_blob": "harness-blob",
                "brain_templates_tree": "templates-tree",
                "brain_template_sha256": f"template-{architecture}-{aggregator}",
                "learner_template_sha256": _learner_template_sha256(architecture),
                "parameter_count": 1_000 + (100 if architecture == "token_recurrent" else 0) + (10 if aggregator == "attention" else 0),
                "compiled_brain_hash": f"brain-{architecture}-{aggregator}",
                "compiled_pack_brain_hash": "pack-brain",
                "compiled_token_type_schema_hash": "token-schema",
                "compiled_token_layout_hash": "token-layout",
                "compiled_observation_schema_hash": "observation-schema",
                "degraded": list(degraded),
            }
        )
    )
    realized = {42: 3_322_056, 43: 3_112_832, 44: 3_314_536, 45: 2_278_640, 46: 2_286_816}[seed] - budget_shortfall
    (run_dir / "transitions.csv").write_text(f"episode,completed_live_agent_steps\n0,{realized // 2}\n1,{realized}\n")
    total_live_transitions = round(mean * 800)
    base, remainder = divmod(total_live_transitions, 800)
    live_transitions = [base + (1 if index < remainder else 0) for index in range(800)]
    (run_dir / "greedy_eval.json").write_text(
        json.dumps(
            {
                "train_seed": seed,
                "eval_seed": 12345,
                "eval_episodes": 100,
                "num_agents": 8,
                "episode_cap": 1000,
                "mean_live_transitions": mean,
                "episodes": [
                    {"episode": episode, "live_transitions": live_transitions[episode * 8 : (episode + 1) * 8]} for episode in range(100)
                ],
            }
        )
    )


class TestSummary:
    def test_four_cells_representative_seed_and_raw_score(self, regression, tmp_path):
        for architecture in regression.ARCHITECTURES:
            for aggregator in regression.AGGREGATORS:
                _write_cell_result(
                    tmp_path,
                    architecture=architecture,
                    aggregator=aggregator,
                    seed=regression.REPRESENTATIVE_SEED,
                    mean=regression.BASELINE_SEED_MEANS[regression.REPRESENTATIVE_SEED],
                )

        summary = regression.summarize_results(tmp_path)

        assert summary["acceptance_threshold"] == regression.ACCEPTANCE_THRESHOLD
        assert summary["representative_seed"] == 45
        assert summary["all_cells_passed"] is True
        assert len(summary["cells"]) == 4
        for cell in summary["cells"]:
            assert cell["greedy_mean_live_transitions"] == regression.BASELINE_SEED_MEANS[45]
            assert cell["budget_exact"] is True
            assert cell["budget_compliant"] is True
            assert cell["passed"] is True
            assert [row["seed"] for row in cell["seeds"]] == [45]
            assert cell["model_identity"]["parameter_count"] >= 1_000
        assert summary["cohort_identity"] == {
            "git_sha": "git-sha",
            "src_tree": "src-tree",
            "harness_blob": "harness-blob",
            "brain_templates_tree": "templates-tree",
            "compiled_pack_brain_hash": "pack-brain",
            "compiled_token_type_schema_hash": "token-schema",
            "compiled_token_layout_hash": "token-layout",
            "compiled_observation_schema_hash": "observation-schema",
        }

    def test_each_cell_carries_and_prints_what_its_brain_cannot_bind(self, regression, tmp_path, capsys):
        line = "degraded: a linear row encoder under aggregator mean reads sums: it cannot tell which affordance token holds which value"
        for architecture in regression.ARCHITECTURES:
            for aggregator in regression.AGGREGATORS:
                _write_cell_result(
                    tmp_path,
                    architecture=architecture,
                    aggregator=aggregator,
                    seed=regression.REPRESENTATIVE_SEED,
                    mean=regression.BASELINE_SEED_MEANS[regression.REPRESENTATIVE_SEED],
                    degraded=(line,) if (architecture, aggregator) == ("token_feedforward", "mean") else (),
                )
        regression.cmd_summarize(Namespace(run_root=str(tmp_path), output=None))
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert {(cell["architecture"], cell["aggregator"]): cell["degraded"] for cell in summary["cells"]} == {
            ("token_feedforward", "mean"): [line],
            ("token_feedforward", "attention"): [],
            ("token_recurrent", "mean"): [],
            ("token_recurrent", "attention"): [],
        }
        assert capsys.readouterr().err.splitlines()[:-1] == [f"[l2_token_regression] token_feedforward/mean {line}"]

    def test_a_meta_without_degraded_lines_is_refused(self, regression, tmp_path):
        for architecture in regression.ARCHITECTURES:
            for aggregator in regression.AGGREGATORS:
                _write_cell_result(
                    tmp_path,
                    architecture=architecture,
                    aggregator=aggregator,
                    seed=regression.REPRESENTATIVE_SEED,
                    mean=regression.BASELINE_SEED_MEANS[regression.REPRESENTATIVE_SEED],
                )
        meta_path = tmp_path / "token_feedforward-mean" / f"seed_{regression.REPRESENTATIVE_SEED}" / "meta.json"
        metadata = json.loads(meta_path.read_text())
        del metadata["degraded"]
        meta_path.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="degraded must be a list"):
            regression.summarize_results(tmp_path)

    def test_sub_vector_shortfall_is_compliant_and_recorded(self, regression, tmp_path):
        for architecture in regression.ARCHITECTURES:
            for aggregator in regression.AGGREGATORS:
                _write_cell_result(
                    tmp_path,
                    architecture=architecture,
                    aggregator=aggregator,
                    seed=regression.REPRESENTATIVE_SEED,
                    mean=regression.BASELINE_SEED_MEANS[regression.REPRESENTATIVE_SEED],
                    budget_shortfall=(1 if architecture == "token_recurrent" and aggregator == "attention" else 0),
                )

        summary = regression.summarize_results(tmp_path)

        failing = next(cell for cell in summary["cells"] if cell["architecture"] == "token_recurrent" and cell["aggregator"] == "attention")
        assert failing["budget_exact"] is False
        assert failing["budget_compliant"] is True
        assert failing["score_passed"] is True
        assert failing["passed"] is True
        assert summary["all_cells_passed"] is True

    def test_oversized_shortfall_fails_cell(self, regression, tmp_path):
        for architecture in regression.ARCHITECTURES:
            for aggregator in regression.AGGREGATORS:
                _write_cell_result(
                    tmp_path,
                    architecture=architecture,
                    aggregator=aggregator,
                    seed=regression.REPRESENTATIVE_SEED,
                    mean=regression.BASELINE_SEED_MEANS[regression.REPRESENTATIVE_SEED],
                    budget_shortfall=(8 if architecture == "token_recurrent" and aggregator == "attention" else 0),
                )

        summary = regression.summarize_results(tmp_path)

        failing = next(cell for cell in summary["cells"] if cell["architecture"] == "token_recurrent" and cell["aggregator"] == "attention")
        assert failing["budget_compliant"] is False
        assert failing["passed"] is False
        assert summary["all_cells_passed"] is False

    def test_raw_score_below_threshold_fails_cell(self, regression, tmp_path):
        for architecture in regression.ARCHITECTURES:
            for aggregator in regression.AGGREGATORS:
                _write_cell_result(
                    tmp_path,
                    architecture=architecture,
                    aggregator=aggregator,
                    seed=regression.REPRESENTATIVE_SEED,
                    mean=(
                        10.0
                        if architecture == "token_recurrent" and aggregator == "attention"
                        else regression.BASELINE_SEED_MEANS[regression.REPRESENTATIVE_SEED]
                    ),
                )

        summary = regression.summarize_results(tmp_path)

        failing = next(cell for cell in summary["cells"] if cell["architecture"] == "token_recurrent" and cell["aggregator"] == "attention")
        assert failing["score_passed"] is False
        assert failing["passed"] is False
        assert summary["all_cells_passed"] is False

    def test_missing_cell_artifact_refuses(self, regression, tmp_path):
        with pytest.raises(FileNotFoundError, match="token_feedforward-mean.*seed_45"):
            regression.summarize_results(tmp_path)

    def test_cross_cell_cohort_identity_drift_refuses(self, regression, tmp_path):
        for architecture in regression.ARCHITECTURES:
            for aggregator in regression.AGGREGATORS:
                _write_cell_result(
                    tmp_path,
                    architecture=architecture,
                    aggregator=aggregator,
                    seed=regression.REPRESENTATIVE_SEED,
                    mean=regression.BASELINE_SEED_MEANS[regression.REPRESENTATIVE_SEED],
                )
        meta_path = tmp_path / "token_feedforward-mean" / "seed_45" / "meta.json"
        metadata = json.loads(meta_path.read_text())
        metadata["src_tree"] = "different-src-tree"
        meta_path.write_text(json.dumps(metadata))

        with pytest.raises(ValueError, match="src_tree differs across the M4 cohort"):
            regression.summarize_results(tmp_path)


class TestDirtySourceGuard:
    def test_dirty_acceptance_input_refuses_and_scans_all_protocol_paths(self, regression, monkeypatch):
        calls: list[tuple[str, ...]] = []

        def fake_git(*args):
            calls.append(args)
            return " M scripts/l2_token_regression.py"

        monkeypatch.setattr(regression, "_git", fake_git)
        with pytest.raises(SystemExit, match="acceptance inputs are dirty"):
            regression.require_clean_acceptance_inputs()

        assert calls == [
            (
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                "src/townlet",
                "scripts/l2_token_regression.py",
                "configs/benchmarks/l2_token_regression",
            )
        ]

    def test_clean_identity_binds_engine_harness_and_templates(self, regression, monkeypatch):
        responses = iter(["", "head-sha", "src-tree", "harness-blob", "templates-tree"])
        monkeypatch.setattr(regression, "_git", lambda *args: next(responses))

        assert regression.require_clean_acceptance_inputs() == {
            "git_sha": "head-sha",
            "src_tree": "src-tree",
            "harness_blob": "harness-blob",
            "brain_templates_tree": "templates-tree",
        }


class TestRuntimeIdentity:
    def test_runtime_metadata_captures_model_and_compiled_token_identity(self, regression):
        network = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(numel=lambda: 7), SimpleNamespace(numel=lambda: 11)]))
        runner = SimpleNamespace(
            population=SimpleNamespace(q_network=network),
            # The universe carries no brain stamp of its own: each level carries its brain_hash.
            compiled=SimpleNamespace(pack_brain_hash="pack-brain"),
            level_name=regression.LEVEL,
        )
        runner.compiled.get_level = lambda _level: SimpleNamespace(
            brain_hash="brain",
            token_type_schema_hash="token-schema",
            layout_hash="token-layout",
            observation_schema_hash="observation-schema",
            binding_degradations=(SimpleNamespace(line="degraded: a line"),),
        )

        assert regression.runtime_model_metadata(runner) == {
            "parameter_count": 18,
            "compiled_brain_hash": "brain",
            "compiled_pack_brain_hash": "pack-brain",
            "compiled_token_type_schema_hash": "token-schema",
            "compiled_token_layout_hash": "token-layout",
            "compiled_observation_schema_hash": "observation-schema",
            "degraded": ["degraded: a line"],
        }


class TestInvocationTiming:
    def test_normalized_command_and_resumed_timing_preserve_original_start(self, regression, tmp_path):
        args = Namespace(
            architecture="token_recurrent",
            aggregator="attention",
            brain_template=str(tmp_path / "brain.yaml"),
            seed=45,
            env_step_budget=regression.BASELINE_ENV_STEP_BUDGETS[45],
            run_root=str(tmp_path / "runs"),
            resume=True,
        )
        metadata: dict[str, object] = {}

        expected_command = [
            "uv",
            "run",
            "python",
            str(regression.REPO_ROOT / "scripts" / "l2_token_regression.py"),
            "train",
            "--architecture",
            "token_recurrent",
            "--aggregator",
            "attention",
            "--brain-template",
            str((tmp_path / "brain.yaml").resolve()),
            "--seed",
            "45",
            "--env-step-budget",
            str(regression.BASELINE_ENV_STEP_BUDGETS[45]),
            "--run-root",
            str((tmp_path / "runs").resolve()),
            "--resume",
        ]
        first = regression.begin_training_attempt(metadata, args, argv=["first"], started_at="2026-08-31T01:00:00+00:00")
        regression.finish_training_attempt(
            metadata,
            first,
            finished_at="2026-08-31T02:00:00+00:00",
            duration_seconds=3600.0,
            completed=False,
        )
        second = regression.begin_training_attempt(metadata, args, argv=["second"], started_at="2026-08-31T03:00:00+00:00")
        regression.finish_training_attempt(
            metadata,
            second,
            finished_at="2026-08-31T05:00:00+00:00",
            duration_seconds=7200.0,
            completed=True,
        )

        assert metadata["training_started_at"] == "2026-08-31T01:00:00+00:00"
        assert metadata["training_finished_at"] == "2026-08-31T05:00:00+00:00"
        assert metadata["duration_seconds"] == 10_800.0
        assert metadata["normalized_train_command"] == expected_command
        assert metadata["train_argv"] == ["second"]
        assert metadata["training_attempts"] == [
            {
                "started_at": "2026-08-31T01:00:00+00:00",
                "finished_at": "2026-08-31T02:00:00+00:00",
                "duration_seconds": 3600.0,
                "resume": True,
                "argv": ["first"],
                "normalized_command": expected_command,
            },
            {
                "started_at": "2026-08-31T03:00:00+00:00",
                "finished_at": "2026-08-31T05:00:00+00:00",
                "duration_seconds": 7200.0,
                "resume": True,
                "argv": ["second"],
                "normalized_command": expected_command,
            },
        ]

    @pytest.mark.parametrize("realized", [0, 2_278_632, 2_278_641])
    def test_eval_refuses_partial_large_shortfall_or_overshoot(self, regression, realized):
        metadata = {
            "requested_live_agent_steps": regression.BASELINE_ENV_STEP_BUDGETS[45],
            "realized_live_agent_steps": realized,
        }

        with pytest.raises(SystemExit, match="resume training first"):
            regression.require_budget_complete_for_eval(metadata, Path("run"))

    def test_eval_accepts_conservative_sub_vector_shortfall(self, regression):
        requested = regression.BASELINE_ENV_STEP_BUDGETS[45]
        regression.require_budget_complete_for_eval(
            {"requested_live_agent_steps": requested, "realized_live_agent_steps": requested - 7},
            Path("run"),
        )


def test_train_stamps_the_compiled_roster_and_detects_a_changed_count_before_resume(regression, tmp_path, monkeypatch):

    from townlet.demo.run_identity import read_training_run

    # One real vector tick with a local test identity, outside the benchmark cohort.
    monkeypatch.setattr(regression, "require_clean_acceptance_inputs", lambda: {"git_sha": "test-run"})
    monkeypatch.setitem(regression.BASELINE_ENV_STEP_BUDGETS, 45, 8)
    args = Namespace(
        architecture="token_feedforward",
        aggregator="mean",
        brain_template=_BENCHMARK / "brain_templates/token_feedforward_mean.yaml",
        seed=45,
        env_step_budget=8,
        run_root=tmp_path,
        resume=False,
    )
    regression.cmd_train(args)
    run_dir = regression.run_directory(tmp_path, args.architecture, args.aggregator, args.seed)
    metadata = (run_dir / "meta.json").read_bytes()
    recorded = read_training_run(run_dir / "demo.db").world_roster
    assert recorded.world_ids == tuple(f"w{i}" for i in range(8))
    assert json.loads(metadata)["world_roster"] == recorded.to_dict()
    assert json.loads(metadata)["world_roster_manifest_digest"] == recorded.manifest_digest

    declaration = run_dir / "pack/levels" / regression.LEVEL / "run.yaml"
    document = yaml.safe_load(declaration.read_text())
    document["run"]["identity"]["worlds"] = 7
    declaration.write_text(yaml.safe_dump(document))
    args.resume = True
    with pytest.raises(ValueError, match="world roster"):
        regression.cmd_train(args)
    assert (run_dir / "meta.json").read_bytes() == metadata


class TestResume:
    def _metadata(self, regression, template: Path) -> dict[str, object]:
        return {
            "format": "l2-token-regression-2",
            "architecture": "token_feedforward",
            "aggregator": "mean",
            "seed": 45,
            "level": regression.LEVEL,
            "requested_live_agent_steps": regression.BASELINE_ENV_STEP_BUDGETS[45],
            "budget_stop_rule": regression.BUDGET_STOP_RULE,
            "git_sha": "head-sha",
            "src_tree": "src-tree",
            "harness_blob": "harness-blob",
            "brain_templates_tree": "templates-tree",
            "brain_template": str(template.resolve()),
            "brain_template_sha256": regression.hashlib.sha256(template.read_bytes()).hexdigest(),
            "learner_template_sha256": None,
            "world_roster": REPORTING_ROSTER.to_dict(),
            "world_roster_manifest_digest": REPORTING_ROSTER.manifest_digest,
        }

    def test_resume_accepts_only_matching_unfinished_run(self, regression, tmp_path):
        template = tmp_path / "template.yaml"
        template.write_text("template")
        run_dir = tmp_path / "run"
        (run_dir / "pack").mkdir(parents=True)
        (run_dir / "checkpoints").mkdir()
        publish_reporting_boundary(run_dir, ((2, 5),))
        metadata = self._metadata(regression, template)
        (run_dir / "meta.json").write_text(json.dumps(metadata))

        resumed = regression.validate_resume_run(
            run_dir,
            identity={
                "git_sha": "head-sha",
                "src_tree": "src-tree",
                "harness_blob": "harness-blob",
                "brain_templates_tree": "templates-tree",
            },
            brain_template=template,
            architecture="token_feedforward",
            aggregator="mean",
            seed=45,
            budget=regression.BASELINE_ENV_STEP_BUDGETS[45],
        )

        assert resumed == metadata

    @pytest.mark.parametrize(
        ("mutation", "message"),
        [
            ({"world_roster": {"schema": "world-roster-v1", "world_ids": ["w1", "w0"]}}, "world roster"),
            ({"world_roster_manifest_digest": "wrong"}, "world roster"),
            ({"harness_blob": "other-harness"}, "harness_blob"),
            ({"architecture": "token_recurrent"}, "architecture"),
            ({"requested_live_agent_steps": 1}, "requested_live_agent_steps"),
            ({"brain_template_sha256": "wrong"}, "brain_template_sha256"),
            ({"learner_template_sha256": "wrong"}, "learner_template_sha256"),
        ],
    )
    def test_resume_refuses_identity_cell_budget_or_template_mismatch(self, regression, tmp_path, mutation, message):
        template = tmp_path / "template.yaml"
        template.write_text("template")
        run_dir = tmp_path / "run"
        (run_dir / "pack").mkdir(parents=True)
        (run_dir / "checkpoints").mkdir()
        publish_reporting_boundary(run_dir, ((2, 5),))
        metadata = self._metadata(regression, template)
        metadata.update(mutation)
        (run_dir / "meta.json").write_text(json.dumps(metadata))

        with pytest.raises(ValueError, match=message):
            regression.validate_resume_run(
                run_dir,
                identity={
                    "git_sha": "head-sha",
                    "src_tree": "src-tree",
                    "harness_blob": "harness-blob",
                    "brain_templates_tree": "templates-tree",
                },
                brain_template=template,
                architecture="token_feedforward",
                aggregator="mean",
                seed=45,
                budget=regression.BASELINE_ENV_STEP_BUDGETS[45],
            )

    def test_resume_refuses_evaluated_or_checkpointless_run(self, regression, tmp_path):
        template = tmp_path / "template.yaml"
        template.write_text("template")
        run_dir = tmp_path / "run"
        (run_dir / "pack").mkdir(parents=True)
        (run_dir / "checkpoints").mkdir()
        metadata = self._metadata(regression, template)
        declare_training_run(run_dir / "demo.db", world_roster=REPORTING_ROSTER)
        (run_dir / "meta.json").write_text(json.dumps(metadata))
        kwargs = {
            "identity": {
                "git_sha": "head-sha",
                "src_tree": "src-tree",
                "harness_blob": "harness-blob",
                "brain_templates_tree": "templates-tree",
            },
            "brain_template": template,
            "architecture": "token_feedforward",
            "aggregator": "mean",
            "seed": 45,
            "budget": regression.BASELINE_ENV_STEP_BUDGETS[45],
        }

        with pytest.raises(FileNotFoundError, match="checkpoint"):
            regression.validate_resume_run(run_dir, **kwargs)

        publish_reporting_boundary(run_dir, ((2, 5),))
        (run_dir / "greedy_eval.json").write_text("{}")
        with pytest.raises(ValueError, match="greedy_eval"):
            regression.validate_resume_run(run_dir, **kwargs)


def _write_run_database(run_dir: Path, rows: list[tuple[int, int, int, int, float, float]]) -> None:
    from torch.utils.tensorboard import SummaryWriter

    from townlet.demo.database import DemoDatabase

    run_dir.mkdir(parents=True, exist_ok=True)
    selected = declare_training_run(run_dir / "demo.db", world_roster=REPORTING_ROSTER)
    with DemoDatabase(run_dir / "demo.db") as database:
        for episode, duration, batch, live, epsilon, weight in rows:
            database.insert_episode(
                episode_id=episode,
                timestamp=1.0,
                live_transitions=duration,
                batch_episode_steps=batch,
                live_agent_transitions=live,
                terminal_id="test_terminal",
                completion_reason="authored_terminal",
                total_reward=0.0,
                extrinsic_reward=0.0,
                intrinsic_reward=0.0,
                shaping_reward=0.0,
                adjustment_reward=0.0,
                composition_reward=0.0,
                intrinsic_weight=weight,
                curriculum_stage=0,
                epsilon=epsilon,
                observation_schema_hash="accounting-test",
            )
    writer = SummaryWriter(str(training_event_directory(run_dir / "demo.db", run_id=selected.run_id)), filename_suffix=".seg00000")
    try:
        for episode, duration, batch, live, _, _ in rows:
            assert duration + batch == live
            _write_duration_event(writer, "agent_0/Episode/Live_Transitions", duration, episode)
            _write_duration_event(writer, "agent_1/Episode/Live_Transitions", batch, episode)
    finally:
        writer.close()


class TestTrainingCurves:
    def test_harness_owns_its_curves_without_the_baseline_script(self):
        # Direct script execution puts scripts/ (not the repo root) on sys.path, so
        # `from scripts.l2_baseline import ...` fails after a completed train — and the
        # baseline extractor's all-agent accounting overstates the persisted counter.
        assert "l2_baseline" not in _SCRIPT.read_text()

    def test_curves_and_transitions_come_from_database_and_verified_checkpoints(self, regression, tmp_path):
        run_dir = tmp_path / "run"
        _write_run_database(run_dir, [(0, 2, 5, 7, 1.0, 0.1), (1, 2, 4, 6, 0.99, 0.1), (2, 2, 5, 7, 0.98, 0.1)])
        publish_reporting_boundary(run_dir, ((2, 5),))
        publish_reporting_boundary(run_dir, ((2, 5), (2, 4), (2, 5)))
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": 20}))

        regression.write_training_curves(run_dir)

        assert (run_dir / "curves.csv").read_text() == (
            "episode,live_transitions_agent0,batch_episode_steps,live_agent_transitions,total_live_agent_transitions_cumulative,epsilon,intrinsic_weight\n"
            "0,2,5,7,7,1.000000,0.100000\n"
            "1,2,4,6,13,0.990000,0.100000\n"
            "2,2,5,7,20,0.980000,0.100000\n"
        )
        assert (run_dir / "transitions.csv").read_text() == "episode,completed_live_agent_steps\n1,7\n3,20\n"

    def test_transitions_refuse_counter_regression_or_final_mismatch(self, regression, tmp_path):
        run_dir = tmp_path / "run"
        _write_run_database(run_dir, [(0, 2, 5, 7, 1.0, 0.1)])
        publish_reporting_boundary(run_dir, ((2, 5),))
        regressed = publish_reporting_boundary(run_dir, ((1, 2), (1, 2)))
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": 6}))
        with pytest.raises(ValueError, match="monotone"):
            regression.write_training_curves(run_dir)

        regressed.unlink()
        regressed.with_suffix(".pt.sha256").unlink()
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": 8}))
        with pytest.raises(ValueError, match="realized_live_agent_steps"):
            regression.write_training_curves(run_dir)

    def test_transitions_refuse_checkpoint_without_digest(self, regression, tmp_path):
        run_dir = tmp_path / "run"
        _write_run_database(run_dir, [(0, 2, 5, 7, 1.0, 0.1)])
        path = publish_reporting_boundary(run_dir, ((2, 5),))
        path.with_suffix(".pt.sha256").unlink()
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": 7}))
        with pytest.raises(FileNotFoundError, match="checksum"):
            regression.write_training_curves(run_dir)


class TestEpisodeAccountingCurves:
    @pytest.mark.parametrize(
        ("field", "value"),
        [("episode", 1.9), ("episode", "1"), ("episode", True), ("completed", 14.9), ("completed", "14"), ("realized", 14.0)],
    )
    def test_noninteger_checkpoint_or_metadata_units_refuse_before_export(self, regression, tmp_path, field, value):
        from tests.test_townlet.unit.scripts.test_l2_baseline import _write_accounting_run

        run_dir = tmp_path / "run"
        _write_accounting_run(run_dir, duplicate=False, wrong_duration=False, old_columns=False)
        checkpoint_path = publish_reporting_boundary(run_dir, ((2, 5), (2, 5)))
        if field in {"episode", "completed"}:
            from townlet.training.checkpoint_utils import persist_checkpoint_digest

            torch = pytest.importorskip("torch")
            payload = torch.load(checkpoint_path, weights_only=False)
            if field == "episode":
                payload["checkpoint_boundary"]["next_episode"] = value
            else:
                payload["completed_live_agent_steps"] = value
            torch.save(payload, checkpoint_path)
            persist_checkpoint_digest(checkpoint_path)
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": value if field == "realized" else 14}))
        before = {path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
        with pytest.raises(ValueError):
            regression.write_training_curves(run_dir)
        assert all(path.read_bytes() == data for path, data in before.items())
        assert not (run_dir / "curves.csv").exists() and not (run_dir / "transitions.csv").exists()

    def test_lane_batch_and_live_units_reconcile_real_events_and_checkpoints(self, regression, tmp_path):
        from tests.test_townlet.unit.scripts.test_l2_baseline import _write_accounting_run

        run_dir = tmp_path / "run"
        _write_accounting_run(run_dir, duplicate=False, wrong_duration=False, old_columns=False)
        publish_reporting_boundary(run_dir, ((2, 5),))
        publish_reporting_boundary(run_dir, ((2, 5), (2, 5)))
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": 14}))
        regression.write_training_curves(run_dir)
        with (run_dir / "curves.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert [row["live_transitions_agent0"] for row in rows] == ["2", "2"]
        assert [row["batch_episode_steps"] for row in rows] == ["5", "5"]
        assert [row["live_agent_transitions"] for row in rows] == ["7", "7"]
        assert [row["total_live_agent_transitions_cumulative"] for row in rows] == ["7", "14"]
        assert regression.read_transition_artifact(run_dir) == [(1, 7), (2, 14)]

    @pytest.mark.parametrize("duration", [16_777_217, 2**53 + 1])
    def test_curves_preserve_exact_duration_counts(self, regression, tmp_path, duration):
        import torch

        from townlet.training.checkpoint_utils import persist_checkpoint_digest

        run_dir = tmp_path / "run"
        batch = duration + 2
        live = duration + batch
        _write_run_database(run_dir, [(0, duration, batch, live, 1.0, 0.0)])
        path = publish_reporting_boundary(run_dir, ((2, 5),))
        # Supply a verified large counter without simulating millions of actions.
        payload = torch.load(path, weights_only=False)
        payload["completed_live_agent_steps"] = live
        evidence = payload["training_evidence"]
        for counters in (payload["population_state"]["clock_ledger"], evidence["lifetime"], evidence["attempted"], evidence["retained"]):
            counters.update(eligible_transitions=live, vector_ticks=batch)
        torch.save(payload, path)
        persist_checkpoint_digest(path)
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": live}))
        regression.write_training_curves(run_dir)
        with (run_dir / "curves.csv").open() as stream:
            row = next(csv.DictReader(stream))
        assert (row["live_transitions_agent0"], row["batch_episode_steps"], row["live_agent_transitions"]) == tuple(
            map(str, (duration, batch, live))
        )
        assert regression.read_transition_artifact(run_dir) == [(1, live)]

    def test_final_checkpoint_cursor_follows_last_published_episode(self, regression, tmp_path):
        from tests.test_townlet.unit.scripts.test_l2_baseline import _write_accounting_run

        run_dir = tmp_path / "run"
        _write_accounting_run(run_dir, duplicate=False, wrong_duration=False, old_columns=False)
        publish_reporting_boundary(run_dir, ((2, 5),))
        publish_reporting_boundary(run_dir, ((2, 5), (2, 5)))
        # Another final save at the same boundary contributes no additional transitions.
        publish_reporting_boundary(run_dir, ((2, 5), (2, 5)))
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": 14}))
        regression.write_training_curves(run_dir)
        assert regression.read_transition_artifact(run_dir) == [(1, 7), (2, 14)]

    @pytest.mark.parametrize("control", ["duplicate", "wrong_duration", "old_columns", "checkpoint_disagreement"])
    def test_inconsistent_or_incompatible_input_refuses_preserving_artifacts(self, regression, tmp_path, control):
        import sqlite3

        from tests.test_townlet.unit.scripts.test_l2_baseline import _write_accounting_run

        run_dir = tmp_path / "run"
        _write_accounting_run(
            run_dir, duplicate=control == "duplicate", wrong_duration=control == "wrong_duration", old_columns=control == "old_columns"
        )
        completed = 15 if control == "checkpoint_disagreement" else 14
        publish_reporting_boundary(run_dir, ((2, 5), (3 if control == "checkpoint_disagreement" else 2, 5)))
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": completed}))
        inputs = {path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
        with pytest.raises((ValueError, sqlite3.OperationalError)):
            regression.write_training_curves(run_dir)
        assert all(path.read_bytes() == value for path, value in inputs.items())


class TestSummaryTransitionArtifact:
    def test_summary_refuses_missing_or_inconsistent_transition_artifact(self, regression, tmp_path):
        root = tmp_path / "runs"
        for architecture in regression.ARCHITECTURES:
            for aggregator in regression.AGGREGATORS:
                _write_cell_result(root, architecture=architecture, aggregator=aggregator, seed=45, mean=99.0)
        broken = root / "token_recurrent-attention" / "seed_45" / "transitions.csv"
        broken.unlink()
        with pytest.raises(FileNotFoundError, match="transitions.csv"):
            regression.summarize_results(root)

        broken.write_text("episode,completed_live_agent_steps\n0,1\n")
        with pytest.raises(ValueError, match="transitions.csv"):
            regression.summarize_results(root)


def _cell(template: Path) -> tuple[str, str]:
    """The cell a committed template declares: its memory picks the architecture."""

    brain = yaml.safe_load(template.read_text())["brain"]
    architecture = "token_recurrent" if brain["memory"]["type"] == "lstm" else "token_feedforward"
    return architecture, brain["encoder"]["aggregator"]["type"]


class TestCommittedTemplates:
    def test_the_directory_holds_every_cell(self, regression):
        cells = {_cell(template) for template in _BRAIN_TEMPLATES}
        assert cells == {(architecture, aggregator) for architecture in regression.ARCHITECTURES for aggregator in regression.AGGREGATORS}

    @pytest.mark.parametrize("template", _BRAIN_TEMPLATES, ids=[template.stem for template in _BRAIN_TEMPLATES])
    def test_every_brain_template_compiles_installed_by_the_harness(self, regression, tmp_path, template):
        """Every file in brain_templates, installed by the harness's own path into its level, compiles."""
        import shutil

        from townlet.universe.compiler import UniverseCompiler

        architecture, aggregator = _cell(template)
        regression.validate_brain_template(template, architecture=architecture, aggregator=aggregator)
        pack = tmp_path / "pack"
        shutil.copytree(regression.PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
        diff, learner = regression.install_templates(pack, template, architecture)
        assert "levels/L2_partial_observability/brain.yaml" in diff
        assert (learner is not None) == (architecture == "token_recurrent")
        level = UniverseCompiler().compile(pack, use_cache=False, write_cache=False).get_level(regression.LEVEL)
        assert level.brain.encoder.type == "token_set"
        assert level.brain.encoder.item_join == "coordinates"
        assert (level.brain.memory.type == "lstm") == (architecture == "token_recurrent")
        if architecture == "token_recurrent":
            assert level.learner.replay.type.startswith("sequential_")

    @pytest.mark.parametrize("template", _BRAIN_TEMPLATES, ids=[template.stem for template in _BRAIN_TEMPLATES])
    def test_every_brain_template_tells_l2s_declarations_apart(self, regression, tmp_path, template):
        """L2's meters are declared alike. Each template binds tokens and gives each declaration its
        own learned embedding, so its level compiles with nothing degraded: no sums-only stamp, and
        no recurrent brain left to tell twins apart from history alone."""
        import shutil

        from townlet.universe.compiler import UniverseCompiler

        architecture, _aggregator = _cell(template)
        pack = tmp_path / "pack"
        shutil.copytree(regression.PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
        regression.install_templates(pack, template, architecture)
        level = UniverseCompiler().compile(pack, use_cache=False, write_cache=False).get_level(regression.LEVEL)
        assert level.brain.encoder.slot_identity == "learned"
        assert level.binding_degradations == ()
        base = yaml.safe_load((regression.PACK / "learner.yaml").read_text())["learner"]
        for key in ("intrinsic", "reward_transform"):
            assert level.learner.model_dump(mode="json")[key] == base[key]

    @pytest.mark.parametrize("architecture", ["token_feedforward", "token_recurrent"])
    def test_the_harness_installs_the_learner_template_for_recurrent_cells_only(self, regression, tmp_path, architecture):
        import shutil

        template = next(t for t in _BRAIN_TEMPLATES if _cell(t)[0] == architecture)
        pack = tmp_path / "pack"
        shutil.copytree(regression.PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
        diff, learner = regression.install_templates(pack, template, architecture)
        installed = pack / "levels" / regression.LEVEL / "learner.yaml"
        assert "levels/L2_partial_observability/brain.yaml" in diff
        if architecture == "token_recurrent":
            assert learner == regression.LEARNER_TEMPLATES["token_recurrent"]
            assert installed.read_bytes() == learner.read_bytes()
            assert "levels/L2_partial_observability/learner.yaml" in diff
            assert regression.LearnerConfig.model_validate(regression.yaml.safe_load(installed.read_text())["learner"]).replay.type == (
                "sequential_uniform"
            )
        else:
            assert learner is None and not installed.exists()

    def test_a_recurrent_cell_without_its_learner_template_refuses(self, regression, tmp_path, monkeypatch):
        monkeypatch.setattr(regression, "LEARNER_TEMPLATES", {"token_recurrent": tmp_path / "missing.yaml"})
        with pytest.raises(FileNotFoundError, match="token_recurrent cells install the learner template"):
            regression.learner_template_for("token_recurrent")
        monkeypatch.setattr(regression, "LEARNER_TEMPLATES", {})
        with pytest.raises(ValueError, match="need a learner template with sequential replay"):
            regression.learner_template_for("token_recurrent")
        assert regression.learner_template_for("token_feedforward") is None

    def test_a_recurrent_learner_template_with_flat_replay_refuses(self, regression, tmp_path, monkeypatch):
        flat = tmp_path / "flat.yaml"
        flat.write_text((regression.PACK / "learner.yaml").read_text())
        monkeypatch.setattr(regression, "LEARNER_TEMPLATES", {"token_recurrent": flat})
        with pytest.raises(ValueError, match="needs sequential replay"):
            regression.learner_template_for("token_recurrent")
