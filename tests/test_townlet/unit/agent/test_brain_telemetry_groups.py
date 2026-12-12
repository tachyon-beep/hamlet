"""Brain telemetry surfaces on the network: parameter groups by slot, and token presence.

The per-type gradient norms, presence flips, pooled-embedding norm and online/target cosine
used to live in ``agent/token_diagnostics.py``, which no training path called. They are now
read from these surfaces by the learner and population (``Brain/*`` tags).
"""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet._fixtures.brain_configs import flat_brain, token_brain
from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import QNetwork
from townlet.universe.dto.token_spec import PAYLOAD_SCHEMAS, TOKEN_TRANSPORT_VERSION, SlotBinding, TokenSpec, build_token_type

SLOTS = ("Encoder", "Memory", "Head")


def _static(count: int, prefix: str) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="static", filler_ref=f"{prefix}:{i}", scope=None) for i in range(count))


def _dynamic(count: int, prefix: str) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="dynamic", filler_ref=f"{prefix}:{i}", scope=None) for i in range(count))


def _type(type_name: str, bindings: tuple[SlotBinding, ...]):
    return build_token_type(
        type_name,
        bindings,
        slot_context_payloads=tuple((0.0,) * len(PAYLOAD_SCHEMAS[type_name]) for _ in bindings),
        effect_catalog_contexts=(),
    )


@pytest.fixture()
def spec() -> TokenSpec:
    return TokenSpec(
        types=(
            _type("self", _static(1, "self")),
            _type("item", _dynamic(2, "item")),
            _type("structure", _static(2, "cell")),
        ),
        position_rank=2,
        transport_version=TOKEN_TRANSPORT_VERSION,
        traits={},
    )


def obs_with(spec: TokenSpec, batch_size: int, present: set[tuple[str, int]], *, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    obs = torch.zeros(batch_size, spec.total_dims)
    for name, slot, start, end in spec.row_layout():
        if (name, slot) in present:
            obs[:, start] = 1.0
            obs[:, start + 1 : end] = torch.rand(batch_size, end - start - 1, generator=generator)
    return obs


PRESENT = {("self", 0), ("structure", 0), ("structure", 1)}

_DUELING = {
    "type": "dueling_q",
    "value_stream": {"hidden": [4], "activation": "relu"},
    "advantage_stream": {"hidden": [4], "activation": "relu"},
    "layer_norm": False,
}
_LSTM = {"type": "lstm", "hidden_size": 6, "num_layers": 2, "dropout": 0.0}
_MLP_ROWS = {"mode": "interaction_mlp", "hidden_width": 5}


def _token_net(spec: TokenSpec, **brain) -> QNetwork:
    torch.manual_seed(13)
    return NetworkFactory.build(token_brain(embed_dim=8, head_width=16, **brain), obs_dim=spec.total_dims, action_dim=4, token_spec=spec)


def _networks(spec: TokenSpec) -> dict[str, QNetwork]:
    flat = dict(hidden=[8], activation="relu", dropout=0.0, layer_norm=False)
    return {
        "flat_q": NetworkFactory.build(flat_brain(**flat), obs_dim=7, action_dim=3, token_spec=None),
        "flat_dueling": NetworkFactory.build(flat_brain(**flat, head=_DUELING), obs_dim=7, action_dim=3, token_spec=None),
        "token_mean": _token_net(spec, aggregator={"type": "mean"}),
        "token_attention_lstm": _token_net(spec, aggregator={"type": "attention", "num_heads": 2}, memory=_LSTM),
        "token_mlp_slots": _token_net(
            spec, aggregator={"type": "attention", "num_heads": 2}, row_encoder=_MLP_ROWS, slot_identity="learned"
        ),
    }


def test_slots_partition_every_parameter_once(spec):
    for name, network in _networks(spec).items():
        groups = dict(network.telemetry_groups())
        slot_members = [id(parameter) for slot in SLOTS for parameter in groups.get(slot, ())]
        assert sorted(slot_members) == sorted(id(parameter) for parameter in network.parameters()), name
        assert len(set(slot_members)) == len(slot_members), name


def test_finer_groups_refine_their_slot(spec):
    for name, network in _networks(spec).items():
        groups = dict(network.telemetry_groups())
        for group, members in groups.items():
            if "/" in group:
                slot = {id(parameter) for parameter in groups[group.split("/")[0]]}
                assert {id(parameter) for parameter in members} <= slot, (name, group)
        if network.encoder is not None:
            types = [f"Encoder/{type_name}" for type_name in network.token_type_names]
            covered = {id(parameter) for group in (*types, "Encoder/Aggregator") for parameter in groups.get(group, ())}
            assert covered == {id(parameter) for parameter in groups["Encoder"]}, name


def test_dueling_head_splits_value_and_advantage(spec):
    groups = dict(_networks(spec)["flat_dueling"].telemetry_groups())
    assert {id(p) for p in groups["Head"]} == {id(p) for p in (*groups["Head/Value"], *groups["Head/Advantage"])}


@pytest.mark.parametrize("row_encoder", [None, _MLP_ROWS], ids=["linear", "interaction_mlp"])
def test_absent_type_gradient_is_exactly_zero_and_present_types_are_not(spec, row_encoder):
    """The deleted per-type norm asserted ``nn.Linear`` and failed on an interaction MLP row encoder."""
    network = _token_net(spec, aggregator={"type": "mean"}, row_encoder=row_encoder)
    network(obs_with(spec, 3, PRESENT)).sum().backward()  # items absent
    groups = dict(network.telemetry_groups())

    def norm(group: str) -> float:
        return float(torch.stack([p.grad.norm() for p in groups[group] if p.grad is not None]).norm()) if groups[group] else 0.0

    assert norm("Encoder/item") == 0.0
    assert norm("Encoder/structure") > 0.0
    assert norm("Encoder/self") > 0.0


def test_slot_embeddings_join_their_type_group(spec):
    network = _networks(spec)["token_mlp_slots"]
    groups = dict(network.telemetry_groups())
    assert network.encoder is not None and network.encoder.slot_embeddings is not None
    for type_name, slots in network.encoder.slot_embeddings.items():
        assert any(parameter is slots for parameter in groups[f"Encoder/{type_name}"])


class TestPresence:
    def test_counts_flips_both_directions(self, spec):
        encoder = _token_net(spec, aggregator={"type": "mean"}).token_set_encoder
        before = obs_with(spec, 2, PRESENT)
        after = obs_with(spec, 2, {("self", 0), ("structure", 0), ("item", 1)})
        # structure[1] present to absent and item[1] absent to present: 2 flips per sample.
        assert (encoder.presence(before) ^ encoder.presence(after)).sum(dim=1).tolist() == [2, 2]

    def test_payload_change_is_not_a_flip(self, spec):
        encoder = _token_net(spec, aggregator={"type": "mean"}).token_set_encoder
        before = obs_with(spec, 1, PRESENT, seed=1)
        after = obs_with(spec, 1, PRESENT, seed=2)
        assert (encoder.presence(before) ^ encoder.presence(after)).sum(dim=1).tolist() == [0]

    def test_presence_matches_the_encoder_mask(self, spec):
        encoder = _token_net(spec, aggregator={"type": "mean"}).token_set_encoder
        obs = obs_with(spec, 2, PRESENT)
        _, expected = encoder._embed_tokens(obs)
        assert torch.equal(encoder.presence(obs), expected)
