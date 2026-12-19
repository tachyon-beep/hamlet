"""#213 rebuilds training measures after restart using the run's own committed recordings."""

import csv
import io
import json
import sys

import pytest
import torch
import yaml

from scripts.learning_check import train_worker
from scripts.teaching_quality_213 import train_arm, train_experiment, train_report
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation


def test_resumed_lane_evidence_is_complete_and_bound_to_the_training_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = tmp_path / "pack"
    train = tmp_path / "train"
    level = train_experiment.LEVEL
    train_arm.build_pack(pack, level, 42, "declared", "0", "1")
    level_file = pack / "levels" / level / "level.yaml"
    settings = yaml.safe_load(level_file.read_text())
    settings["level"]["episode"]["time_limit"] = 3
    level_file.write_text(yaml.safe_dump(settings))
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_worker.py", "--pack", str(pack), "--level", level, "--episodes", "5", "--max-world-steps", "36", "--out", str(train)],
    )

    original = DemoRunner._run_training
    step = VectorizedPopulation.step_population
    with monkeypatch.context() as interrupt:

        def during_second_batch(runner):
            def shutdown(population, env):
                outcome = step(population, env)
                if runner.current_episode == 1:
                    runner.should_shutdown = True
                return outcome

            interrupt.setattr(VectorizedPopulation, "step_population", shutdown)
            original(runner)

        interrupt.setattr(DemoRunner, "_run_training", during_second_batch)
        assert train_worker.main() == 2
    interrupted = json.loads((train / "interrupted.json").read_text())
    assert interrupted["episodes_done"] == 1
    assert train_worker.main() == 0
    summary = json.loads((train / "train_summary.json").read_text())
    assert summary["source_run_id"] == interrupted["source_run_id"]
    assert summary["world_steps"] == 32
    design = train_experiment.DESIGNS["smoke"]

    def collect(receipt):
        return train_report.training_measures(tmp_path, design, "control__seed42", receipt)

    with pytest.raises(ValueError, match="run identity"):
        collect({**summary, "source_run_id": "other"})
    # A stale CSV left by an interruption is never a completion marker.
    (tmp_path / "behaviour").mkdir()
    (tmp_path / "behaviour" / "control__seed42__world_episodes.csv").write_text("batch_episode,epsilon\n")
    result, table = collect(summary)
    assert result["recorded_world"][-1]["episodes"] == 2
    assert result["all_worlds"][-1]["world_episodes"] == 8
    assert result["all_worlds"][-1]["cut_short"] == 8
    assert len(list(csv.DictReader(io.StringIO(table)))) == 16

    paths = sorted((train / "checkpoints").glob("run-*/recordings/run-*/lane-0/episode_*.msgpack*"))
    assert len(paths) == 2
    first, second = paths
    duplicate = first.with_name("episode_999999.msgpack.lz4")
    duplicate.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="recording"):
        collect(summary)
    duplicate.unlink()
    first.unlink()
    with pytest.raises(ValueError, match="recording"):
        collect(summary)
    first.write_bytes(second.read_bytes())
    with pytest.raises(ValueError, match="Recording bytes"):
        collect(summary)
