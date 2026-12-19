"""QNetwork — the token-native Q-network (token-obs spec §4).

Pins the load-bearing contracts:
- per-type projection encoders in an ``nn.ModuleDict`` keyed by token type NAME;
  capacity-0 types get no encoder (the ModuleDict key set IS the live roster);
- learned per-type embedding added post-projection;
- ONE mixed pooled set; aggregator ``mean`` | ``attention`` (explicit QKV +
  ``F.scaled_dot_product_attention`` — never ``nn.MultiheadAttention``);
- output-side masking: exact-zero contribution AND exact-zero gradient for absent
  tokens, per aggregator type (the grad-through tests);
- the all-empty unmask guard;
- permutation invariance re-pinned on the MIXED-TYPE set.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend

from tests.test_townlet._fixtures.brain_configs import token_brain
from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import QNetwork
from townlet.config.brain_config import TokenSetConfig
from townlet.universe.dto.token_spec import (
    PAYLOAD_SCHEMAS,
    TOKEN_TRANSPORT_VERSION,
    SlotBinding,
    TokenSpec,
    build_token_type,
)


def _static(count: int, type_name: str) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="static", filler_ref=f"{type_name}:{i}", scope=None) for i in range(count))


def _variables(count: int) -> tuple[SlotBinding, ...]:
    """Agent-scope variable rows (where former meters publish)."""
    return tuple(SlotBinding(slot_index=i, filler_kind="static", filler_ref=f"variable:{i}", scope="agent") for i in range(count))


def _dynamic(count: int, prefix: str) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="dynamic", filler_ref=f"{prefix}:{i}", scope=None) for i in range(count))


def _type(type_name: str, bindings: tuple[SlotBinding, ...]):
    return build_token_type(
        type_name,
        bindings,
        slot_context_payloads=tuple((0.0,) * len(PAYLOAD_SCHEMAS[type_name]) for _ in bindings),
        catalog_contexts=(),
    )


def make_spec(*, variables: int = 3, affordances: int = 2, items: int = 2) -> TokenSpec:
    """A mixed-type spec: self + affordances + agent(0) + items + agent-scope variables."""
    return TokenSpec(
        types=(
            _type("self", _static(1, "self")),
            _type("affordance", _static(affordances, "affordance")),
            _type("agent", ()),
            _type("item", _dynamic(items, "item")),
            _type("variable_element", _variables(variables)),
        ),
        position_rank=2,
        transport_version=TOKEN_TRANSPORT_VERSION,
        traits={},
    )


def make_network(spec: TokenSpec, *, aggregator: str = "mean", num_heads: int | None = None) -> QNetwork:
    config = token_brain(
        embed_dim=16,
        head_width=32,
        aggregator={"type": aggregator, "num_heads": num_heads} if aggregator == "attention" else {"type": aggregator},
    )
    return NetworkFactory.build(config, obs_dim=spec.total_dims, action_dim=5, token_spec=spec)


def row_layout_slices(spec: TokenSpec) -> dict[tuple[str, int], tuple[int, int]]:
    """(type_name, slot) -> (start, end) flat slice, presence at start."""
    return {(name, slot): (start, end) for name, slot, start, end in spec.row_layout()}


def make_obs(spec: TokenSpec, batch_size: int, *, present: set[tuple[str, int]], seed: int = 0) -> torch.Tensor:
    """A flat observation with the given rows present (random payloads), rest absent-zero."""
    generator = torch.Generator().manual_seed(seed)
    obs = torch.zeros(batch_size, spec.total_dims)
    for (name, slot), (start, end) in row_layout_slices(spec).items():
        if (name, slot) in present:
            obs[:, start] = 1.0
            obs[:, start + 1 : end] = torch.rand(batch_size, end - start - 1, generator=generator)
    return obs


def present_rows(spec: TokenSpec) -> set[tuple[str, int]]:
    """self + all variables + first affordance + first item present; rest absent."""
    rows = {("self", 0), ("affordance", 0), ("item", 0)}
    variable_type = spec.get_type("variable_element")
    assert variable_type is not None
    rows |= {("variable_element", i) for i in range(variable_type.capacity)}
    return rows


class TestConstruction:
    def test_moduledict_keys_are_the_live_roster(self):
        net = make_network(make_spec())
        assert set(net.encoder.encoders.keys()) == {"self", "affordance", "item", "variable_element"}
        assert set(net.encoder.type_embeddings.keys()) == {"self", "affordance", "item", "variable_element"}
        assert net.token_type_names == ("self", "affordance", "item", "variable_element")

    def test_capacity_zero_type_gets_no_encoder(self):
        net = make_network(make_spec())
        assert "agent" not in net.encoder.encoders

    def test_encoder_widths_match_payload_schemas(self):
        net = make_network(make_spec())
        for name, encoder in net.encoder.encoders.items():
            assert isinstance(encoder, nn.Linear)
            assert encoder.in_features == len(PAYLOAD_SCHEMAS[name])
            assert encoder.out_features == 16

    def test_compiled_assembler_buffers_are_not_checkpoint_state(self):
        net = make_network(make_spec())
        assert any(name.startswith("encoder.input_assembler.") for name, _buffer in net.named_buffers())
        assert not any(name.startswith("encoder.input_assembler.") for name in net.state_dict())

    def test_empty_roster_refuses(self):
        empty = TokenSpec(
            types=(_type("agent", ()),),
            position_rank=2,
            transport_version=TOKEN_TRANSPORT_VERSION,
            traits={},
        )
        with pytest.raises(ValueError, match="capacity > 0"):
            make_network(empty)

    def test_no_multihead_attention_module_anywhere(self):
        net = make_network(make_spec(), aggregator="attention", num_heads=4)
        assert not any(isinstance(m, nn.MultiheadAttention) for m in net.modules())

    def test_no_layer_over_concatenated_set_width(self):
        """No Linear/LayerNorm sees the concatenated set width (Global Constraints)."""
        spec = make_spec()
        n_tokens = sum(t.capacity for t in spec.types)
        set_width = n_tokens * 16
        for aggregator, heads in (("mean", None), ("attention", 4)):
            net = make_network(spec, aggregator=aggregator, num_heads=heads)
            for module in net.modules():
                if isinstance(module, nn.Linear):
                    assert module.in_features != set_width
                if isinstance(module, nn.LayerNorm):
                    assert module.normalized_shape[0] != set_width


@pytest.mark.parametrize(("aggregator", "num_heads"), [("mean", None), ("attention", 4)])
class TestForward:
    def test_forward_shape(self, aggregator, num_heads):
        spec = make_spec()
        net = make_network(spec, aggregator=aggregator, num_heads=num_heads)
        obs = make_obs(spec, 3, present=present_rows(spec))
        assert net(obs).shape == (3, 5)

    def test_wrong_width_refuses(self, aggregator, num_heads):
        spec = make_spec()
        net = make_network(spec, aggregator=aggregator, num_heads=num_heads)
        with pytest.raises(ValueError, match="Expected observations"):
            net(torch.zeros(2, spec.total_dims + 1))

    def test_absent_token_payload_contributes_exactly_zero(self, aggregator, num_heads):
        """Two observations differing only in an ABSENT row's payload produce
        byte-identical Q-values — exact-zero contribution, not approximately-zero."""
        spec = make_spec()
        net = make_network(spec, aggregator=aggregator, num_heads=num_heads)
        present = present_rows(spec)
        obs_a = make_obs(spec, 2, present=present)
        obs_b = obs_a.clone()
        # ("item", 1) is absent: garbage its payload lanes, keep presence 0.
        start, end = row_layout_slices(spec)[("item", 1)]
        obs_b[:, start + 1 : end] = 123.456
        assert torch.equal(net(obs_a), net(obs_b))

    def test_absent_token_gets_exact_zero_gradient(self, aggregator, num_heads):
        """The grad-through test: backward through the Q-values leaves EXACTLY zero
        gradient on every absent row's payload lanes, and nonzero gradient on at
        least one present row's payload."""
        spec = make_spec()
        net = make_network(spec, aggregator=aggregator, num_heads=num_heads)
        present = present_rows(spec)
        obs = make_obs(spec, 2, present=present)
        obs.requires_grad_(True)
        net(obs).sum().backward()
        assert obs.grad is not None
        slices = row_layout_slices(spec)
        for (name, slot), (start, end) in slices.items():
            if (name, slot) in present:
                continue
            payload_grad = obs.grad[:, start + 1 : end]
            assert torch.equal(payload_grad, torch.zeros_like(payload_grad)), f"absent row {name}[{slot}] leaked gradient"
        # Present rows must carry real gradient (the test would pass vacuously otherwise).
        variable_start, variable_end = slices[("variable_element", 0)]
        assert obs.grad[:, variable_start + 1 : variable_end].abs().sum() > 0

    def test_fully_absent_type_encoder_gets_exact_zero_weight_grad(self, aggregator, num_heads):
        """A type with no present token in the batch contributes exact-zero gradient
        to its projection encoder and type embedding."""
        spec = make_spec()
        net = make_network(spec, aggregator=aggregator, num_heads=num_heads)
        # Items entirely absent from the batch.
        present = present_rows(spec) - {("item", 0)}
        obs = make_obs(spec, 2, present=present)
        net(obs).sum().backward()
        item_encoder = net.encoder.encoders["item"]
        assert isinstance(item_encoder, nn.Linear)
        assert item_encoder.weight.grad is not None
        assert torch.equal(item_encoder.weight.grad, torch.zeros_like(item_encoder.weight.grad))
        assert item_encoder.bias.grad is not None
        assert torch.equal(item_encoder.bias.grad, torch.zeros_like(item_encoder.bias.grad))
        embedding_grad = net.encoder.type_embeddings["item"].grad
        assert embedding_grad is not None
        assert torch.equal(embedding_grad, torch.zeros_like(embedding_grad))
        # A present type's encoder DID learn something.
        variable_encoder = net.encoder.encoders["variable_element"]
        assert isinstance(variable_encoder, nn.Linear)
        assert variable_encoder.weight.grad is not None
        assert variable_encoder.weight.grad.abs().sum() > 0

    def test_all_empty_set_survives_the_unmask_guard(self, aggregator, num_heads):
        """A batch row with zero present tokens forwards finite (no softmax NaN) and
        pools to an exact-zero embedding."""
        spec = make_spec()
        net = make_network(spec, aggregator=aggregator, num_heads=num_heads)
        obs = torch.zeros(2, spec.total_dims)
        # Row 0 all-empty; row 1 has content (the mixed batch is the hard case).
        obs[1] = make_obs(spec, 1, present=present_rows(spec))[0]
        q_values = net(obs)
        assert torch.isfinite(q_values).all()
        pooled = net.pooled_embedding(obs)
        assert torch.equal(pooled[0], torch.zeros_like(pooled[0]))
        assert pooled[1].abs().sum() > 0

    def test_permutation_invariance_on_the_mixed_type_set(self, aggregator, num_heads):
        """Permuting whole rows (presence + payload) within each type's block leaves
        the Q-values unchanged — the set reading, re-pinned on the MIXED-TYPE set."""
        torch.manual_seed(7)
        spec = make_spec(variables=4, affordances=3, items=3)
        net = make_network(spec, aggregator=aggregator, num_heads=num_heads)
        slices = row_layout_slices(spec)
        obs = make_obs(
            spec,
            3,
            present={("self", 0), ("variable_element", 0), ("variable_element", 2), ("affordance", 1), ("item", 0), ("item", 2)},
            seed=11,
        )
        permuted = obs.clone()
        permutations = {"variable_element": [2, 0, 3, 1], "affordance": [1, 2, 0], "item": [2, 1, 0]}
        for type_name, order in permutations.items():
            blocks = [obs[:, slice(*slices[(type_name, s)])] for s in range(len(order))]
            for dst, src in enumerate(order):
                start, end = slices[(type_name, dst)]
                permuted[:, start:end] = blocks[src]
        torch.testing.assert_close(net(obs), net(permuted), rtol=1e-5, atol=1e-6)


class TestTokenSetConfig:
    @pytest.mark.parametrize("aggregator", [{"type": "attention"}, {"type": "mean", "num_heads": 2}])
    def test_aggregator_declaration_requires_only_selected_fields(self, aggregator):
        with pytest.raises(ValueError, match="num_heads"):
            TokenSetConfig(
                type="token_set",
                slot_identity="none",
                item_join="coordinates",
                row_encoder={"mode": "linear"},
                token_embed_dim=16,
                aggregator=aggregator,
            )

    def test_unknown_aggregator_refuses(self):
        with pytest.raises(ValueError, match="aggregator"):
            TokenSetConfig(
                type="token_set",
                slot_identity="none",
                item_join="coordinates",
                row_encoder={"mode": "linear"},
                token_embed_dim=16,
                aggregator={"type": "max"},
            )

    def test_all_fields_required(self):
        with pytest.raises(ValueError, match="token_embed_dim"):
            TokenSetConfig(
                type="token_set", slot_identity="none", item_join="coordinates", row_encoder={"mode": "linear"}, aggregator={"type": "mean"}
            )

    def test_item_join_requires_an_explicit_supported_mode(self):
        base = dict(type="token_set", slot_identity="none", row_encoder={"mode": "linear"}, token_embed_dim=16, aggregator={"type": "mean"})
        with pytest.raises(ValueError, match="item_join"):
            TokenSetConfig.model_validate(base)
        with pytest.raises(ValueError, match="item_join"):
            TokenSetConfig.model_validate({**base, "item_join": "implicit"})
        for setting in ("coordinates", "members"):
            assert TokenSetConfig.model_validate({**base, "item_join": setting}).item_join == setting

    def test_attention_geometry_validated_at_config(self):
        with pytest.raises(ValueError, match="divisible"):
            TokenSetConfig(
                type="token_set",
                row_encoder={"mode": "linear"},
                token_embed_dim=16,
                aggregator={"type": "attention", "num_heads": 3},
                slot_identity="none",
                item_join="coordinates",
            )

    def test_legacy_set_encoder_network_is_deleted(self):
        import townlet.agent.networks as networks

        assert not hasattr(networks, "SetEncoderQNetwork")

    def test_legacy_set_encoder_vfs_layout_is_deleted(self):
        import townlet.vfs as vfs

        for name in ("DynamicNeedTokenLayout", "dynamic_need_token_layout"):
            assert not hasattr(vfs, name)


class TestReviewRound1Pins:
    """Pins: the present-count denominator and bitwise replay."""

    def test_mean_divides_by_present_count_not_capacity(self):
        """One present token ⇒ pooled mean IS that token's embedding. A capacity
        denominator would scale it by 1/n_tokens."""
        spec = make_spec()
        net = make_network(spec)
        obs = make_obs(spec, 1, present={("variable_element", 0)}, seed=5)
        layout = spec.compact_layout().get_type("variable_element")
        assert layout is not None
        dynamic_rows = obs[:, layout.start : layout.end].view(1, layout.capacity, layout.compact_row_width)
        with torch.no_grad():
            payload = net.encoder.input_assembler.expand_type("variable_element", dynamic_rows)[:, 0, 1:]
            expected = net.encoder.encoders["variable_element"](payload) + net.encoder.type_embeddings["variable_element"]
            pooled = net.pooled_embedding(obs)
        assert torch.allclose(pooled, expected, atol=1e-6)

    def test_attention_runs_under_the_pinned_math_backend(self, monkeypatch):
        """Spec §6 byte-exact replay: the SDPA call runs under the MATH backend
        (task-9 review I2).

        The MECHANISM is pinned, not the outcome: on this platform default dispatch
        happens to agree with MATH bitwise, so an output-equality test would pass with
        the pin deleted (re-review M8). Deleting the ``sdpa_kernel`` wrapper fails
        this test.
        """
        import townlet.agent.networks as networks_module

        entered: list[list[SDPBackend]] = []
        real_sdpa_kernel = networks_module.sdpa_kernel

        def recording_sdpa_kernel(backends, *args, **kwargs):
            entered.append(list(backends))
            return real_sdpa_kernel(backends, *args, **kwargs)

        monkeypatch.setattr(networks_module, "sdpa_kernel", recording_sdpa_kernel)

        spec = make_spec()
        net = make_network(spec, aggregator="attention", num_heads=2)
        with torch.no_grad():
            net(make_obs(spec, 3, present=present_rows(spec), seed=9))

        assert entered == [[SDPBackend.MATH]]

    def test_mean_aggregator_takes_no_sdpa_backend(self, monkeypatch):
        """The pin belongs to the attention path only — the mean path never enters it."""
        import townlet.agent.networks as networks_module

        entered: list[object] = []
        real_sdpa_kernel = networks_module.sdpa_kernel

        def recording_sdpa_kernel(backends, *args, **kwargs):
            entered.append(backends)
            return real_sdpa_kernel(backends, *args, **kwargs)

        monkeypatch.setattr(networks_module, "sdpa_kernel", recording_sdpa_kernel)

        spec = make_spec()
        net = make_network(spec)
        with torch.no_grad():
            net(make_obs(spec, 3, present=present_rows(spec), seed=9))

        assert entered == []
