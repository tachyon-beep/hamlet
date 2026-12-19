"""`[TOKEN-IDENTITY]` for the rows of an exposed affordance-scope variable.

Each deployed row is one identity: the variable's declared parameters with that row's own
declared initial value. The owner lanes carry no slot index, so two rows equal in every
declared parameter (a uniform initial value, or equal mapped values) alias under a
permutation-invariant encoder with nothing per slot:

- ``token_set`` with ``slot_identity: none`` refuses them where their presence varies (this
  pack's level is partially observed), with the brain-dependent way out;
- rows that differ in a declared parameter (distinct initial values) compile under ``none``;
- ``slot_identity: learned``, on a brain where it binds, compiles them and gives each row
  its own slot embedding, which a train step moves;
- a flat MLP reads slots by position and compiles them unchanged.

The pack's four meters are exposed agent variables too, and their rows lead the
``variable_element`` type. Two of them (energy and money) are declared identical, so every
pack here gives money a distinct initial value: the only twins left are the rows under test.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.agent.network_factory import NetworkFactory
from townlet.config.brain_config import BrainConfig
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

PACK = Path(__file__).resolve().parents[4] / "configs" / "test" / "affordance_yield"
LEVEL = "L1_partial"
_LINEAR = {"mode": "linear"}
_MLP = {"mode": "interaction_mlp", "hidden_width": 8}
_MEAN = {"type": "mean"}
_ATTENTION = {"type": "attention", "num_heads": 2}
_FLAT = {"type": "flat_mlp", "hidden": [16], "activation": "relu", "dropout": 0.0, "layer_norm": False}


def _edit(path: Path, edit: Any) -> None:
    document = yaml.safe_load(path.read_text())
    edit(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _pack(tmp_path: Path, *, initial: Any, encoder: dict[str, Any]) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))

    def edit_members(doc: dict) -> None:
        for group in doc["groups"]["groups"]:
            for member in group["members"]:
                if member["id"] == "yield_amount":
                    member["initial_value"] = initial[group["name"]] if isinstance(initial, dict) else initial
                if member["id"] == "money":
                    member["initial_value"] = 0.7

    _edit(pack / "groups.yaml", edit_members)
    _edit(pack / "brain.yaml", lambda doc: doc["brain"].update(encoder=encoder))
    return pack


def _set(row_encoder: dict[str, Any], aggregator: dict[str, Any], slot_identity: str) -> dict[str, Any]:
    return {
        "type": "token_set",
        "slot_identity": slot_identity,
        "item_join": "coordinates",
        "row_encoder": row_encoder,
        "token_embed_dim": 16,
        "aggregator": aggregator,
    }


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _yield_slots(level: Any) -> list[int]:
    """The variable_element slots of yield_amount's rows, in affordance order (the meters' rows lead)."""
    bindings = level.token_spec.get_type("variable_element").slot_bindings
    return [binding.slot_index for binding in bindings if binding.filler_ref.startswith("yield_amount[")]


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as refused:
        _compile(pack)
    return str(refused.value)


DISTINCT = {"SLEEP": 0.2, "WORK": 0.4, "DOCTOR": 0.6, "COOK": 0.0}
EQUAL_PAIR = {"SLEEP": 0.3, "WORK": 0.3, "DOCTOR": 0.6, "COOK": 0.0}


def test_uniform_rows_refuse_under_none_on_linear_mean_naming_only_ways_out_that_work(tmp_path: Path) -> None:
    message = _refusal(_pack(tmp_path, initial=0.5, encoder=_set(_LINEAR, _MEAN, "none")))
    assert "[TOKEN-IDENTITY]" in message
    assert "Variable 'yield_amount' (the row of affordance 'SLEEP') and Variable 'yield_amount' (the row of affordance 'WORK')" in message
    # On this brain learned says which row is present, not which holds which value; it names both ways out.
    assert (
        "Declare `encoder.slot_identity: learned`, or give one of them a trait the other lacks. On this brain (a linear "
        "row encoder under aggregator mean) either tells the agent which of the two is present, not which holds which "
        "value; for that, also declare `row_encoder: {mode: "
        "interaction_mlp, hidden_width: <n>}` or `aggregator: {type: attention, num_heads: <n>}`." in message
    )
    assert "Do not change a declared parameter to make them differ" in message
    assert "groups.yaml" in message


@pytest.mark.parametrize(("row_encoder", "aggregator"), [(_MLP, _MEAN), (_LINEAR, _ATTENTION)])
def test_equal_mapped_rows_refuse_under_none_and_name_learned_where_it_binds(tmp_path: Path, row_encoder, aggregator) -> None:
    message = _refusal(_pack(tmp_path, initial=EQUAL_PAIR, encoder=_set(row_encoder, aggregator, "none")))
    assert "[TOKEN-IDENTITY]" in message
    assert "(the row of affordance 'SLEEP') and Variable 'yield_amount' (the row of affordance 'WORK')" in message
    assert (
        "Either declare `encoder.slot_identity: learned`: each declaration then gets its own learned embedding, carried to "
        "another pack wherever the declaration has the same id. Or give one of them a trait the other lacks, if they play "
        "different roles." in message
    )


def test_rows_that_clip_to_one_declared_initial_are_one_identity(tmp_path: Path) -> None:
    # Normalization is minmax over [0, 1] with clip: 1.5 and 2.0 both read as 1.0.
    message = _refusal(_pack(tmp_path, initial={"SLEEP": 1.5, "WORK": 2.0, "DOCTOR": 0.6, "COOK": 0.0}, encoder=_set(_MLP, _MEAN, "none")))
    assert "(the row of affordance 'SLEEP') and Variable 'yield_amount' (the row of affordance 'WORK')" in message


@pytest.mark.parametrize(("row_encoder", "aggregator"), [(_LINEAR, _MEAN), (_MLP, _MEAN), (_LINEAR, _ATTENTION)])
def test_distinct_rows_compile_under_none(tmp_path: Path, row_encoder, aggregator) -> None:
    level = _compile(_pack(tmp_path, initial=DISTINCT, encoder=_set(row_encoder, aggregator, "none"))).get_level(LEVEL)
    element = level.token_spec.get_type("variable_element")
    initial = element.payload_features.index("declared_initial")
    assert [round(element.slot_context_payloads[slot][initial], 6) for slot in _yield_slots(level)] == [0.2, 0.4, 0.6, 0.0]


def test_an_undeployed_row_is_padding_not_a_twin(tmp_path: Path) -> None:
    # COOK is deployed nowhere, so its padding row never aliases a deployed one.
    _compile(_pack(tmp_path, initial={"SLEEP": 0.0, "WORK": 0.4, "DOCTOR": 0.6, "COOK": 0.0}, encoder=_set(_MLP, _MEAN, "none")))


def test_a_flat_mlp_compiles_uniform_rows_unchanged(tmp_path: Path) -> None:
    level = _compile(_pack(tmp_path, initial=0.5, encoder=_FLAT)).get_level(LEVEL)
    assert len(_yield_slots(level)) == 4
    assert level.token_spec.census["variable_element"] == 4 + 4  # the four meters' rows, then yield_amount's


@pytest.mark.parametrize(("row_encoder", "aggregator"), [(_MLP, _MEAN), (_LINEAR, _ATTENTION)])
def test_uniform_rows_compile_under_learned_and_a_train_step_moves_their_slot_embeddings(tmp_path: Path, row_encoder, aggregator) -> None:
    pack = _pack(tmp_path, initial=0.5, encoder=_set(row_encoder, aggregator, "learned"))
    universe = _compile(pack)
    level = universe.get_level(LEVEL)
    brain = BrainConfig.model_validate(yaml.safe_load((pack / "brain.yaml").read_text())["brain"])
    torch.manual_seed(3)
    net = NetworkFactory.build(
        brain, obs_dim=level.token_spec.total_dims, action_dim=universe.level_summary(LEVEL).action_count, token_spec=level.token_spec
    )

    # Real observations from the level: walk world 0 onto SLEEP, so its row is present.
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("a", "b"))
    left, wait = env.action_ids["LEFT"], env.action_ids["WAIT"]
    obs = torch.cat([step(torch.tensor([left, wait])).observations, step(torch.tensor([wait, wait])).observations])

    assert net.encoder is not None and net.encoder.slot_embeddings is not None
    rows = net.encoder.slot_embeddings["variable_element"]
    assert rows.shape[0] == level.token_spec.census["variable_element"] == 8
    before = rows.detach().clone()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    q_values = net(obs)
    loss = torch.nn.functional.mse_loss(q_values, torch.rand_like(q_values))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    sleep = _yield_slots(level)[universe.level_summary(LEVEL).affordance_id_to_index["SLEEP"]]
    assert not torch.equal(rows[sleep], before[sleep]), "the present SLEEP row's slot embedding must train"
