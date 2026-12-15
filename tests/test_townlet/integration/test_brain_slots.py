"""Configuration, learning and checkpoint contracts of independently selected brain slots."""

import copy
import math
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from tests.test_townlet.regressions.fixtures.replay_config import with_sequences
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.training.checkpoint_utils import assert_checkpoint_dimensions, attach_universe_metadata
from townlet.training.transfer import TransferIdentity
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


def _last_update_loss(population) -> float:
    """The loss of the population's last optimizer update in this batch episode (episode telemetry)."""
    learner = population.episode_telemetry.learner
    assert learner.last is not None, "the batch episode made no optimizer update"
    return float(learner.last[learner.fields.index("loss")])


_LEVEL = "L0_test"
_WORLDS = ("one", "two")


def _pack(root, *, encoder, memory, head, sequential, slot_identity="none", aggregator=None, row_encoder=None):
    pack = root / "pack"
    shutil.copytree(Path("configs/test/episode_lanes"), pack, ignore=shutil.ignore_patterns(".compiled"))
    # Six of the pack's meters are declared identical (bounds [0, 1], initial 1.0). A token_set brain
    # with slot_identity: none refuses twins, and this test enumerates that brain, so each twin gets
    # its own initial value.
    for offset, meter in enumerate(("health", "satiation", "hygiene", "mood", "social"), start=1):
        edit_meter_variable(pack, meter, initial_value=1.0 - 0.01 * offset)
    brain = {
        "description": "Slot composition",
        "encoder": (
            {"type": "flat_mlp", "hidden": [8, 4], "activation": "relu", "dropout": 0.0, "layer_norm": False}
            if encoder == "flat_mlp"
            else {
                "type": "token_set",
                "row_encoder": {"mode": "linear"} if row_encoder is None else row_encoder,
                "token_embed_dim": 8,
                "aggregator": {"type": "mean"} if aggregator is None else aggregator,
                "slot_identity": slot_identity,
            }
        ),
        "memory": {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0} if memory == "lstm" else {"type": "none"},
        "head": (
            {"type": "q", "hidden": [4], "activation": "tanh", "layer_norm": False, "dropout": 0.25}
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
    return UniverseCompiler().compile(pack, use_cache=False)


@pytest.mark.parametrize(
    "encoder,memory,head,slot_identity",
    [
        ("flat_mlp", "lstm", "q", "none"),
        ("flat_mlp", "lstm", "dueling_q", "none"),
        ("token_set", "none", "dueling_q", "none"),
        ("token_set", "lstm", "dueling_q", "none"),
        ("token_set", "lstm", "dueling_q", "learned"),
    ],
)
def test_new_slot_combinations_train_and_resume(tmp_path, monkeypatch, encoder, memory, head, slot_identity):
    pack = _pack(
        tmp_path,
        encoder=encoder,
        memory=memory,
        head=head,
        sequential=memory == "lstm",
        slot_identity=slot_identity,
        aggregator={"type": "attention", "num_heads": 2} if slot_identity == "learned" else None,
    )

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
    slot_keys = [key for key in weights if key.startswith("encoder.slot_embeddings.")]
    if slot_identity == "learned":
        # The checkpoint carries the slot tables like any other parameter: resume equals continuous, and they trained.
        assert slot_keys and all(bool(weights[key].abs().sum() > 0) for key in slot_keys)
    else:
        assert not slot_keys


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
def test_token_identity_under_a_dueling_head_follows_the_memory(tmp_path, memory):
    """A binding brain reads twins as one token in every frame: without memory it refuses them;
    with memory it compiles them, stamped as telling them apart only from history."""
    pack = _pack(tmp_path, encoder="token_set", memory=memory, head="dueling_q", sequential=memory == "lstm", row_encoder=_MLP)
    variables = pack / "variables.yaml"
    doc = yaml.safe_load(variables.read_text())
    declarations = doc["variables"]["declarations"]
    twin = copy.deepcopy(next(d for d in declarations if d["id"] == "deficit_energy"))
    declarations.append({**twin, "id": "duplicate_deficit"})
    variables.write_text(yaml.safe_dump(doc, sort_keys=False))
    if memory == "none":
        with pytest.raises(CompilationError, match=r"\[TOKEN-IDENTITY\]"):
            _compile(pack)
        return
    level = _compile(pack).get_level(_LEVEL)
    assert [(d.kind, d.members) for d in level.binding_degradations] == [("history_only", ("deficit_energy", "duplicate_deficit"))]


def _twin_deficit(pack):
    variables = pack / "variables.yaml"
    doc = yaml.safe_load(variables.read_text())
    declarations = doc["variables"]["declarations"]
    twin = copy.deepcopy(next(d for d in declarations if d["id"] == "deficit_energy"))
    declarations.append({**twin, "id": "duplicate_deficit"})
    variables.write_text(yaml.safe_dump(doc, sort_keys=False))


_ATTENTION = {"type": "attention", "num_heads": 2}
_MEAN = {"type": "mean"}
_LINEAR = {"mode": "linear"}
_MLP = {"mode": "interaction_mlp", "hidden_width": 8}


@pytest.mark.parametrize(
    "row_encoder,aggregator,memory",
    [(_LINEAR, _ATTENTION, "none"), (_MLP, _MEAN, "none"), (_MLP, _ATTENTION, "none"), (_MLP, _ATTENTION, "lstm")],
    ids=["linear-attention", "mlp-mean", "mlp-attention", "mlp-attention-lstm"],
)
def test_learned_slot_identity_compiles_twin_variables_and_trains(tmp_path, row_encoder, aggregator, memory):
    """(b) Every combination in which the slot-swap test shows `learned` binding: the twin-variable
    level refuses under `none` (a recurrent brain compiles it stamped history_only), compiles
    under `learned`, and trains with a finite loss while the zero-initialised slot embedding moves."""
    common = dict(encoder="token_set", memory=memory, head="q", sequential=memory == "lstm", aggregator=aggregator, row_encoder=row_encoder)
    refused = _pack(tmp_path / "none", **common)
    _twin_deficit(refused)
    if memory == "none":
        with pytest.raises(CompilationError, match=r"\[TOKEN-IDENTITY\]"):
            _compile(refused)
    else:
        degradations = _compile(refused).get_level(_LEVEL).binding_degradations
        assert [d.kind for d in degradations] == ["history_only"]

    pack = _pack(tmp_path / "learned", slot_identity="learned", **common)
    _twin_deficit(pack)
    spec = _compile(pack).get_level(_LEVEL).token_spec
    refs = [binding.filler_ref for binding in spec.get_type("variable_element").slot_bindings]
    assert "deficit_energy" in refs and "duplicate_deficit" in refs
    output = tmp_path / "run"
    with DemoRunner(
        config_dir=pack,
        db_path=output / "run.db",
        checkpoint_dir=output / "checkpoints",
        level_name=_LEVEL,
        world_roster=WorldRosterDeclaration(_WORLDS),
    ) as runner:
        runner.run()
        population = runner.population
        assert population.training_step_counter > 0
        assert math.isfinite(_last_update_loss(population))
        tables = population.q_network.token_set_encoder.slot_embeddings
        assert tables is not None
        table = tables["variable_element"]
        assert table.shape[0] == len(refs)
        # Zero-initialised and moved by the optimizer: the slot embedding received a nonzero gradient.
        assert bool(table.detach().abs().sum() > 0)


@pytest.mark.parametrize("encoder", ["flat_mlp", "token_set"])
def test_checkpoint_observation_and_transfer_require_the_right_encoder(tmp_path, encoder):
    pack = _pack(tmp_path, encoder=encoder, memory="lstm", head="dueling_q", sequential=True)
    universe = _compile(pack)
    checkpoint = {}
    attach_universe_metadata(checkpoint, universe, _LEVEL)
    required = "layout_hash" if encoder == "flat_mlp" else "token_type_schema_hash"
    checkpoint[required] = "unrelated geometry"
    with pytest.raises(ValueError, match=required):
        assert_checkpoint_dimensions(checkpoint, universe, _LEVEL)
    if encoder == "flat_mlp":
        with pytest.raises(ValueError, match=r"encoder.type.*flat_mlp"):
            TransferIdentity.from_universe(universe, _LEVEL)
    else:
        TransferIdentity.from_universe(universe, _LEVEL)


def test_compiler_names_missing_q_head_fields_on_old_pack(tmp_path):
    pack = _pack(tmp_path, encoder="flat_mlp", memory="none", head="q", sequential=False)
    path = pack / "brain.yaml"
    data = yaml.safe_load(path.read_text())
    data["brain"]["head"] = {"type": "q", "hidden": []}
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(CompilationError) as exc:
        _compile(pack)
    message = str(exc.value)
    assert "brain.yaml:" in message
    for field in ("activation", "layer_norm", "dropout"):
        assert f"head.{field}" in message
