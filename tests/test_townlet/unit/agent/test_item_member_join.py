"""A44 B3 fixes the owner address independently of any learned row identity."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from townlet.agent.networks import TokenSetEncoder
from townlet.config.brain_config import TokenSetConfig
from townlet.universe.dto.token_spec import PAYLOAD_SCHEMAS, TOKEN_TRANSPORT_VERSION, SlotBinding, TokenSpec, build_token_type
from townlet.vfs.schema import VariableScope


def _spec(*, cyclic=False, members=True):
    item = build_token_type(
        "item",
        tuple(SlotBinding(i, "dynamic", f"item:{i}", None) for i in range(2)),
        slot_context_payloads=((0.0,) * len(PAYLOAD_SCHEMAS["item"]),) * 2,
        catalog_contexts=(),
    )
    variables, contexts = [], []
    fields = PAYLOAD_SCHEMAS["variable_element"]
    if members:
        for name, initial in (("charge", 1.0), ("wear", 0.0)):
            for owner in range(2):
                variables.append(SlotBinding(len(variables), "static", f"alpha.{name}[{owner}]", VariableScope.ITEM))
                payload = [0.0] * len(fields)
                payload[fields.index("owner_slot")] = owner / 2
                payload[fields.index("owner_slot_applicable")] = 1
                payload[fields.index("declared_initial")] = initial
                payload[fields.index("value_width_used")] = 1.0 if cyclic else 0.5
                contexts.append(tuple(payload))
    elements = build_token_type("variable_element", variables, slot_context_payloads=contexts, catalog_contexts=())
    return TokenSpec(types=(item, elements), position_rank=2, transport_version=TOKEN_TRANSPORT_VERSION, traits={})


def _encoder(spec, *, mode="linear", join="members", identity="none", width=2):
    row = {"mode": mode}
    if mode == "interaction_mlp":
        row["hidden_width"] = 3
    config = TokenSetConfig.model_validate(
        {
            "type": "token_set",
            "row_encoder": row,
            "slot_identity": identity,
            "item_join": join,
            "token_embed_dim": width,
            "aggregator": {"type": "mean"},
        }
    )
    return TokenSetEncoder(spec, config)


def _obs(spec):
    obs = torch.zeros(2, spec.total_dims)
    for kind, i, start, end in spec.row_layout():
        obs[:, start] = 1
        if kind == "item":
            obs[:, start + 1] = [0.5, 0.125][i]
            obs[:, start + 6] = i / 2
        else:
            obs[:, start + 1] = torch.tensor([0.75, 0.25]) if i in (0, 3) else torch.tensor([0.25, 0.75])
    return obs


@pytest.mark.parametrize("identity", ["none", "learned"])
def test_swaps_bind_each_members_value_to_the_correct_item_before_relu(identity):
    spec = _spec()
    obs = _obs(spec)
    joined = _encoder(spec, mode="interaction_mlp", identity=identity)
    with torch.no_grad():
        for p in joined.parameters():
            p.zero_()
        item = joined.encoders["item"]
        item[0].weight[0, PAYLOAD_SCHEMAS["item"].index("position_0")] = 1
        item[0].bias[0] = -1
        item[2].weight[0, 0] = 1
        if identity == "learned":
            joined.slot_embeddings["variable_element"][0, 0] = 1
        else:
            elements = joined.encoders["variable_element"]
            elements[0].weight[0, PAYLOAD_SCHEMAS["variable_element"].index("declared_initial")] = 1
    baseline = _encoder(spec, mode="interaction_mlp", identity=identity, join="coordinates")
    baseline.load_state_dict(joined.state_dict(), strict=True)
    # The member rows have the same marginal values and per-item sums in both frames.
    a, b = baseline(obs)
    assert torch.equal(a, b)
    # Only charge on item zero in frame zero clears the ReLU threshold.
    torch.testing.assert_close(joined(obs)[:, 0], torch.tensor([0.25 / 6, 0.0]))


def test_missing_member_and_item_have_zero_contribution_and_gradient():
    spec = _spec()
    net = _encoder(spec)
    obs = _obs(spec)
    _, _, item_start, item_end = spec.row_layout()[1]
    _, _, member_start, member_end = spec.row_layout()[2]
    obs[:, item_start] = 0
    obs[:, member_start] = 0
    obs[:, member_start + 1] = 100
    obs[:, item_start + 1] = 100
    obs.requires_grad_()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.encoders["item"].weight[0, 0] = 1
        net.encoders["variable_element"].bias.fill_(1)
    y = net(obs)
    # One item (position 0.5) and three member rows. Only wear on item 0 enters its row.
    torch.testing.assert_close(y[:, 0], (3.5 + torch.tensor([0.25, 0.75])) / 4)
    y.sum().backward()
    assert obs.grad[:, item_start:item_end].count_nonzero() == 0
    assert obs.grad[:, member_start:member_end].count_nonzero() == 0


@pytest.mark.parametrize("width", [1, 3])
def test_cyclical_second_lane_has_a_distinct_contribution_even_at_width_one(width):
    spec = _spec(cyclic=True)
    net = _encoder(spec, width=width)
    obs = _obs(spec)
    for _, _, start, end in spec.row_layout()[2:]:
        obs[:, start:end] = 0
    _, _, start, end = spec.row_layout()[2]
    obs[:, start:end] = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    p = torch.arange(1, width + 1, dtype=torch.float32)
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.encoders["variable_element"].bias.copy_(p)
    tokens, _ = net._embed_tokens(obs)
    torch.testing.assert_close(tokens[0, 0], p)
    torch.testing.assert_close(tokens[1, 0], p.tanh() if width == 1 else p.roll(1))
    assert not torch.equal(tokens[0, 0], tokens[1, 0])


def test_no_exposed_member_preserves_coordinates_forward_and_parameters():
    spec = _spec(members=False)
    stock = _encoder(spec, join="coordinates")
    members = _encoder(spec)
    members.load_state_dict(stock.state_dict(), strict=True)
    obs = _obs(spec)
    assert torch.equal(stock(obs), members(obs))


def test_join_keeps_both_owner_and_item_coordinates():
    spec = _spec()
    net = _encoder(spec)
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.encoders["item"].weight[0, PAYLOAD_SCHEMAS["item"].index("item_slot")] = 1
        net.encoders["variable_element"].weight[0, PAYLOAD_SCHEMAS["variable_element"].index("owner_slot")] = 1
    tokens, _ = net._embed_tokens(_obs(spec))
    # item_slot + owner_slot * (charge + wear) is 0 for slot 0 and 1 for slot 1.
    torch.testing.assert_close(tokens[:, :2, 0], torch.tensor([[0.0, 1.0], [0.0, 1.0]]))


def test_malformed_owner_order_is_rejected_before_gathering_wrong_members():
    spec = _spec()
    items, members = spec.types
    contexts = list(members.slot_context_payloads)
    contexts[0], contexts[1] = contexts[1], contexts[0]
    broken = replace(spec, types=(items, replace(members, slot_context_payloads=tuple(contexts))))
    with pytest.raises(ValueError, match="ordered by owner"):
        _encoder(broken)
