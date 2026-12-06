"""Configuration, learning and checkpoint contracts of independently selected brain slots."""

import copy
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.replay_config import with_sequences
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.training.checkpoint_utils import assert_checkpoint_dimensions, attach_universe_metadata
from townlet.training.transfer import TransferIdentity
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

_LEVEL = "L0_test"
_WORLDS = ("one", "two")


def _pack(root, *, encoder, memory, head, sequential):
    pack = root / "pack"
    shutil.copytree(Path("configs/test/episode_lanes"), pack, ignore=shutil.ignore_patterns(".compiled"))
    brain = {
        "description": "Slot composition",
        "encoder": (
            {"type": "flat_mlp", "hidden": [8, 4], "activation": "relu", "dropout": 0.0, "layer_norm": False}
            if encoder == "flat_mlp"
            else {"type": "token_set", "row_encoder": {"mode": "linear"}, "token_embed_dim": 8, "aggregator": {"type": "mean"}}
        ),
        "memory": {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0} if memory == "lstm" else {"type": "none"},
        "head": (
            {"type": "q", "hidden": [4]}
            if head == "q"
            else {
                "type": "dueling_q",
                "value_stream": {"hidden": [4], "activation": "relu"},
                "advantage_stream": {"hidden": [4], "activation": "relu"},
                "layer_norm": False,
            }
        ),
    }
    (pack / "brain.yaml").write_text(yaml.safe_dump({"brain": brain}, sort_keys=False))
    level = pack / "levels" / _LEVEL
    docs = read_level_documents(level)
    docs["run"]["identity"].update(worlds=len(_WORLDS), episodes=6)
    docs["run"]["envelope"]["checkpoint_interval"] = 2
    docs["curriculum"]["episode"]["time_limit"] = 8
    docs["learner"]["replay"].update(batch_size=2, min_size=2)
    docs["learner"]["update"]["train_frequency"] = 1
    if sequential:
        with_sequences(
            docs["learner"], length=2, sequence_mode="adaptive_prefix", retention_mode="transition_tail", objective="anchor_transition"
        )
    write_level_documents(level, docs)
    return pack


def _compile(pack):
    return UniverseCompiler().compile(pack, primary_level=_LEVEL, use_cache=False)


@pytest.mark.parametrize(
    "encoder,memory,head",
    [
        ("flat_mlp", "lstm", "q"),
        ("flat_mlp", "lstm", "dueling_q"),
        ("token_set", "none", "dueling_q"),
        ("token_set", "lstm", "dueling_q"),
    ],
)
def test_new_slot_combinations_train_and_resume(tmp_path, monkeypatch, encoder, memory, head):
    pack = _pack(tmp_path, encoder=encoder, memory=memory, head=head, sequential=memory == "lstm")

    def run(output, *, stop):
        with DemoRunner(
            config_dir=pack,
            db_path=output / "run.db",
            checkpoint_dir=output / "checkpoints",
            level_name=_LEVEL,
            world_roster=WorldRosterDeclaration(_WORLDS),
        ) as runner:
            if stop:
                complete = runner._complete_training_episode

                def stop_at_boundary():
                    result = complete()
                    if runner.population.clock_ledger.completed_batch_episodes == 3:
                        runner.should_shutdown = True
                    return result

                monkeypatch.setattr(runner, "_complete_training_episode", stop_at_boundary)
            runner.run()
            population = runner.population
            loaded = runner._loaded_model
            return population.training_step_counter, population.q_network.state_dict(), runner.current_episode, loaded

    cut, _, cut_episode, _ = run(tmp_path / "resume", stop=True)
    resumed, weights, episode, loaded = run(tmp_path / "resume", stop=False)
    continuous, expected, _, _ = run(tmp_path / "continuous", stop=False)

    assert loaded is not None and loaded.checkpoint.next_episode == cut_episode and loaded.optimizer_baseline == cut
    assert 0 < cut < resumed == continuous
    assert (cut_episode, episode) == (3, 6)
    assert weights.keys() == expected.keys()
    assert all(torch.equal(value, expected[key]) for key, value in weights.items())


@pytest.mark.parametrize("memory,sequential", [("none", True), ("lstm", False)])
def test_replay_kind_and_sequence_length_must_match_memory_slot(tmp_path, memory, sequential):
    pack = _pack(tmp_path, encoder="flat_mlp", memory=memory, head="dueling_q", sequential=sequential)
    with pytest.raises(CompilationError) as exc:
        _compile(pack)
    message = str(exc.value)
    for field in ("brain.memory.type", "learner.replay.type", "learner.update.sequence_length"):
        assert field in message
    assert "brain.yaml:" in message and "learner.yaml:" in message


@pytest.mark.parametrize("memory", ["none", "lstm"])
def test_token_identity_refuses_under_dueling_head_regardless_of_memory(tmp_path, memory):
    pack = _pack(tmp_path, encoder="token_set", memory=memory, head="dueling_q", sequential=memory == "lstm")
    variables = pack / "variables.yaml"
    doc = yaml.safe_load(variables.read_text())
    declarations = doc["variables"]["declarations"]
    twin = copy.deepcopy(next(d for d in declarations if d["id"] == "deficit_energy"))
    declarations.append({**twin, "id": "duplicate_deficit"})
    variables.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(CompilationError, match=r"\[TOKEN-IDENTITY\]"):
        _compile(pack)


@pytest.mark.parametrize("encoder", ["flat_mlp", "token_set"])
def test_checkpoint_observation_and_transfer_require_the_right_encoder(tmp_path, encoder):
    pack = _pack(tmp_path, encoder=encoder, memory="lstm", head="dueling_q", sequential=True)
    universe = _compile(pack)
    checkpoint = {}
    attach_universe_metadata(checkpoint, universe)
    required = "layout_hash" if encoder == "flat_mlp" else "token_type_schema_hash"
    checkpoint[required] = "unrelated geometry"
    with pytest.raises(ValueError, match=required):
        assert_checkpoint_dimensions(checkpoint, universe)
    if encoder == "flat_mlp":
        with pytest.raises(ValueError, match=r"encoder.type.*flat_mlp"):
            TransferIdentity.from_universe(universe)
    else:
        TransferIdentity.from_universe(universe)
