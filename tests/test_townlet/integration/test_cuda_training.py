"""Training runs on CUDA, and two seeded runs end with bit-identical weights.

Each case trains in a fresh process exactly as shipped (no deterministic-algorithms flag), twice, and compares
the final network. CI has no GPU, so these skip there; the per-merge gate runs them on a CUDA machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.replay_config import author_recurrent_pack

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

REPO = Path(__file__).resolve().parents[3]
# The work is bounded, not the clock: EPISODES batch episodes of at most 40 ticks over 8 worlds. On an idle GPU a
# child takes about 15 s and performs 38 (flat) or 31 (recurrent) optimizer updates; a busy GPU only makes it
# slower. The pass condition is the child's exit status and its result, never its speed.
EPISODES = 4
# Enough optimizer updates that equal digests are not trivially equal.
MIN_UPDATES = 20
# Only so a deadlocked child cannot wedge the gate: two orders of magnitude above the idle run, not a speed bound.
HANG_GUARD_SECONDS = 3600
RECURRENT_SLOTS = {
    "encoder": {
        "type": "token_set",
        "row_encoder": {"mode": "interaction_mlp", "hidden_width": 16},
        "token_embed_dim": 32,
        "aggregator": {"type": "mean"},
        "slot_identity": "learned",
    },
    "memory": {"type": "lstm", "hidden_size": 64, "num_layers": 1, "dropout": 0.0},
    "head": {"type": "q", "hidden": [64], "activation": "relu", "layer_norm": True, "dropout": 0.0},
}


def _author(tmp_path: Path, *, recurrent: bool) -> tuple[Path, str]:
    level = "L2_partial_observability" if recurrent else "L1_full_observability"
    target = tmp_path / ("recurrent" if recurrent else "flat")
    shutil.copytree(REPO / "configs" / "default_curriculum", target)
    shutil.rmtree(target / ".compiled", ignore_errors=True)
    if recurrent:
        brain_path = target / "brain.yaml"
        brain = yaml.safe_load(brain_path.read_text())["brain"]
        brain.update(RECURRENT_SLOTS)
        brain_path.write_text(yaml.safe_dump({"brain": brain}, sort_keys=False))
        author_recurrent_pack(target, length=8, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
    level_dir = target / "levels" / level
    documents = read_level_documents(level_dir)
    documents["run"]["identity"]["worlds"] = 8
    documents["run"]["identity"]["episodes"] = EPISODES
    documents["curriculum"]["episode"]["time_limit"] = 40
    documents["learner"]["replay"]["batch_size"] = 12
    documents["learner"]["replay"]["min_size"] = 16
    documents["learner"]["update"]["train_frequency"] = 4
    if recurrent:
        documents["learner"]["update"]["sequence_length"] = 8
    write_level_documents(level_dir, documents)
    return target, level


def _train(pack: str, level: str, output: str, recurrent: bool) -> None:
    """Runs in the child process: a short real training run on CUDA."""
    from unittest.mock import patch

    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.runner import DemoRunner
    from townlet.population.vectorized import VectorizedPopulation

    captured = {}
    original = VectorizedPopulation._initialize

    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        captured["population"] = self

    with patch.object(VectorizedPopulation, "_initialize", new=initialize):
        with DemoRunner(
            world_roster=WorldRosterDeclaration(tuple(f"gpu-{i}" for i in range(8))),
            config_dir=Path(pack),
            db_path=Path(output).with_suffix(".sqlite"),
            checkpoint_dir=Path(output),
            level_name=level,
        ) as runner:
            runner.run()
    population = captured["population"]
    assert population.device.type == "cuda", population.device
    assert population.is_recurrent == recurrent
    assert population.training_step_counter > 0, "the run performed no optimizer update"
    digest = hashlib.sha256()
    for name, value in population.q_network.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    print("RESULT " + json.dumps({"digest": digest.hexdigest(), "updates": population.training_step_counter}))


def _run_child(pack: Path, level: str, output: Path, recurrent: bool) -> dict[str, object]:
    env = {**os.environ, "PYTHONPATH": f"{REPO / 'src'}{os.pathsep}{REPO}"}
    code = f"from {__name__} import _train; _train({str(pack)!r}, {level!r}, {str(output)!r}, {recurrent!r})"
    try:
        child = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=HANG_GUARD_SECONDS)
    except subprocess.TimeoutExpired as hang:
        stderr = hang.stderr.decode(errors="replace") if isinstance(hang.stderr, bytes) else hang.stderr or ""
        pytest.fail(f"hang guard: the {EPISODES}-episode child did not exit within {HANG_GUARD_SECONDS} s\n{stderr[-4000:]}")
    assert child.returncode == 0, child.stderr[-4000:]
    line = next((line for line in child.stdout.splitlines() if line.startswith("RESULT ")), None)
    assert line is not None, f"child printed no RESULT line\n{child.stdout[-4000:]}\n{child.stderr[-4000:]}"
    result: dict[str, object] = json.loads(line.removeprefix("RESULT "))
    return result


@pytest.mark.parametrize("recurrent", [False, True], ids=["flat", "recurrent"])
def test_cuda_training_runs_and_repeats(tmp_path: Path, recurrent: bool) -> None:
    pack, level = _author(tmp_path, recurrent=recurrent)
    first = _run_child(pack, level, tmp_path / "first", recurrent)
    second = _run_child(pack, level, tmp_path / "second", recurrent)
    assert first["updates"] >= MIN_UPDATES, first
    assert first == second
