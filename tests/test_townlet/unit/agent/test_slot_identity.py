"""`encoder.slot_identity`: `none` is the network as it was before slot identity existed; `learned` adds one
learned embedding per static slot at the token's first nonlinearity before pooling. Slot
embeddings transfer only between identical slot bindings."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from functools import cache
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.brain_configs import token_brain
from tests.test_townlet.unit.agent.test_token_set_qnetwork import make_spec, row_layout_slices
from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import QNetwork
from townlet.config.brain_config import (
    AttentionAggregatorConfig,
    BrainConfig,
    InteractionMLPRowEncoderConfig,
    LinearRowEncoderConfig,
    MeanAggregatorConfig,
    NoMemoryConfig,
    QHeadConfig,
    TokenSetConfig,
)
from townlet.training.checkpoint_utils import load_token_network_state_by_type_with_policy
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import TOKEN_TYPE_FILLER_KIND, TokenSpec

_TOKEN_SET = Path("configs/test/bac_remediation/token_set")
_RECURRENT = Path("configs/test/bac_remediation/recurrent")
_LEVEL = "L1_full_observability"


@cache
def _compiled(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, primary_level=_LEVEL, use_cache=False, write_cache=False)


def _with_slot_identity(brain: BrainConfig, slot_identity: str) -> BrainConfig:
    payload = brain.model_dump()
    payload["encoder"]["slot_identity"] = slot_identity
    return BrainConfig.model_validate(payload)


def _seeded(brain: BrainConfig, spec: TokenSpec, action_dim: int, *, seed: int = 31) -> QNetwork:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return NetworkFactory.build(brain, obs_dim=spec.total_dims, action_dim=action_dim, token_spec=spec).eval()


def _q(net: QNetwork, obs: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        if net.lstm is not None:
            q, _ = net(obs.reshape(2, 3, -1), net.initial_hidden(2, torch.device("cpu")))
            return q
        return net(obs)


def _state_digest(net: QNetwork) -> str:
    entries = [[key, list(value.shape), hashlib.sha256(value.numpy().tobytes()).hexdigest()] for key, value in net.state_dict().items()]
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


# --------------------------------------------------------------------------- parity under `none`

# Captured on 5ff9aa9a766 (before `slot_identity` existed), CPU, torch.manual_seed(31): the
# state-dict keys in order, a digest of every parameter's shape and exact float32 bytes, and the
# Q-values for a fixed batch (torch.rand(6, total_dims) from Generator seed 7; the recurrent case
# unrolls it as [2, 3, total_dims]). A parameter added under `none` moves the keys and the digest.
# The recurrent memory is now a stack of single-layer LSTMs, so its four keys read
# `lstm.layers.0.*` where the capture read `lstm.*`; with that rename mapped back, the keys and
# the byte digest equal the 5ff9aa9a766 capture and the Q-values are unchanged (measured on
# fa01adbc474). The recurrent digest below is the same bytes under the new names.
_BEFORE_SLOT_IDENTITY = {
    "token_set": (
        (
            "encoder.encoders.self.weight",
            "encoder.encoders.self.bias",
            "encoder.encoders.meter.weight",
            "encoder.encoders.meter.bias",
            "encoder.encoders.affordance.weight",
            "encoder.encoders.affordance.bias",
            "encoder.encoders.variable_element.weight",
            "encoder.encoders.variable_element.bias",
            "encoder.type_embeddings.affordance",
            "encoder.type_embeddings.meter",
            "encoder.type_embeddings.self",
            "encoder.type_embeddings.variable_element",
            "q_head.0.weight",
            "q_head.0.bias",
            "q_head.1.weight",
            "q_head.1.bias",
            "q_head.3.weight",
            "q_head.3.bias",
        ),
        "bc678be88d1755998af21ee5f62fdf6233d465e59e2c60c93515511a1fb5c228",
        [
            [
                0.11484954,
                -0.32799226,
                0.15717000,
                -0.38120219,
                -0.19578755,
                -0.19141258,
                -0.05265103,
                -0.07295452,
                0.42790535,
                -0.48397243,
                0.47139004,
                0.34373289,
            ],
            [
                0.12828664,
                -0.35458949,
                0.19939348,
                -0.32792103,
                -0.19083613,
                -0.20576441,
                -0.02263418,
                -0.08490965,
                0.36359987,
                -0.53969157,
                0.50529742,
                0.33633339,
            ],
            [
                0.14072183,
                -0.32754239,
                0.17647165,
                -0.32611156,
                -0.19203767,
                -0.21003251,
                -0.03665955,
                -0.05688093,
                0.38951868,
                -0.53508425,
                0.51603305,
                0.36074623,
            ],
            [
                0.11632812,
                -0.44525760,
                0.25938225,
                -0.28591514,
                -0.19273752,
                -0.22369406,
                -0.01682033,
                -0.07275844,
                0.31080654,
                -0.56602043,
                0.51607668,
                0.33046880,
            ],
            [
                0.15189104,
                -0.40539297,
                0.21730030,
                -0.25890240,
                -0.23522779,
                -0.25724241,
                -0.06139223,
                -0.03291128,
                0.37792671,
                -0.52252072,
                0.50271082,
                0.35936236,
            ],
            [
                0.14738993,
                -0.40241075,
                0.27104786,
                -0.32900330,
                -0.21601769,
                -0.20047063,
                -0.08535268,
                -0.06776994,
                0.39763629,
                -0.53271991,
                0.47887310,
                0.33344704,
            ],
        ],
    ),
    "recurrent": (
        (
            "encoder.encoders.self.0.weight",
            "encoder.encoders.self.0.bias",
            "encoder.encoders.self.2.weight",
            "encoder.encoders.self.2.bias",
            "encoder.encoders.meter.0.weight",
            "encoder.encoders.meter.0.bias",
            "encoder.encoders.meter.2.weight",
            "encoder.encoders.meter.2.bias",
            "encoder.encoders.affordance.0.weight",
            "encoder.encoders.affordance.0.bias",
            "encoder.encoders.affordance.2.weight",
            "encoder.encoders.affordance.2.bias",
            "encoder.encoders.variable_element.0.weight",
            "encoder.encoders.variable_element.0.bias",
            "encoder.encoders.variable_element.2.weight",
            "encoder.encoders.variable_element.2.bias",
            "encoder.type_embeddings.affordance",
            "encoder.type_embeddings.meter",
            "encoder.type_embeddings.self",
            "encoder.type_embeddings.variable_element",
            "encoder.q_proj.weight",
            "encoder.q_proj.bias",
            "encoder.k_proj.weight",
            "encoder.k_proj.bias",
            "encoder.v_proj.weight",
            "encoder.v_proj.bias",
            "encoder.out_proj.weight",
            "encoder.out_proj.bias",
            "lstm.layers.0.weight_ih_l0",
            "lstm.layers.0.weight_hh_l0",
            "lstm.layers.0.bias_ih_l0",
            "lstm.layers.0.bias_hh_l0",
            "q_head.0.weight",
            "q_head.0.bias",
            "q_head.1.weight",
            "q_head.1.bias",
            "q_head.3.weight",
            "q_head.3.bias",
        ),
        "42c468857bf1c659ed70fd990ad6ec953485085fc9db5d933d864f72ff68913e",
        [
            [
                [
                    0.29734662,
                    -0.17814809,
                    -0.40340149,
                    -0.28060621,
                    -0.15130916,
                    0.63440675,
                    0.32917944,
                    -0.13257864,
                    -0.34895712,
                    0.56719977,
                    -0.38774887,
                    -0.69065118,
                ],
                [
                    0.30523145,
                    -0.17169924,
                    -0.50482762,
                    -0.26683488,
                    -0.16955505,
                    0.73840612,
                    0.25355673,
                    -0.04970318,
                    -0.36952037,
                    0.63026106,
                    -0.41602129,
                    -0.75528347,
                ],
                [
                    0.31996700,
                    -0.17737812,
                    -0.53526270,
                    -0.27380985,
                    -0.17554307,
                    0.78365737,
                    0.22436932,
                    -0.02515699,
                    -0.37469792,
                    0.65759957,
                    -0.42642927,
                    -0.77987945,
                ],
            ],
            [
                [
                    0.29912859,
                    -0.17968045,
                    -0.40472519,
                    -0.28173593,
                    -0.15188558,
                    0.63581407,
                    0.32784161,
                    -0.13329399,
                    -0.34707251,
                    0.56713855,
                    -0.38607273,
                    -0.69171250,
                ],
                [
                    0.30699584,
                    -0.17275453,
                    -0.50660229,
                    -0.26774251,
                    -0.17012951,
                    0.73940563,
                    0.25146911,
                    -0.04966341,
                    -0.37033838,
                    0.63104993,
                    -0.41573378,
                    -0.75678837,
                ],
                [
                    0.32132521,
                    -0.17807212,
                    -0.53607988,
                    -0.27454466,
                    -0.17613351,
                    0.78357869,
                    0.22268122,
                    -0.02567399,
                    -0.37573490,
                    0.65769809,
                    -0.42667341,
                    -0.78070354,
                ],
            ],
        ],
    ),
}


@pytest.mark.parametrize(("case", "pack"), [("token_set", _TOKEN_SET), ("recurrent", _RECURRENT)])
def test_none_is_the_network_before_slot_identity_on_a_compiled_level(case: str, pack: Path) -> None:
    level = _compiled(pack).get_level(_LEVEL)
    assert isinstance(level.brain.encoder, TokenSetConfig) and level.brain.encoder.slot_identity == "none"
    spec = level.token_spec
    net = _seeded(level.brain, spec, level.action_metadata.total_actions)
    obs = torch.rand(6, spec.total_dims, generator=torch.Generator().manual_seed(7))

    keys, digest, expected_q = _BEFORE_SLOT_IDENTITY[case]
    assert tuple(net.state_dict()) == keys
    assert _state_digest(net) == digest
    # Parameters are bitwise portable; a matmul's last bit depends on the CPU kernel path (see
    # test_brain_slot_parity), so Q-values match to float32 tolerance across machines.
    torch.testing.assert_close(_q(net, obs), torch.tensor(expected_q), rtol=1.3e-6, atol=1e-6)


# --------------------------------------------------------------------------- `learned` wiring

_ROW_ENCODERS = {"linear": {"mode": "linear"}, "interaction_mlp": {"mode": "interaction_mlp", "hidden_width": 12}}
_AGGREGATORS = {"mean": {"type": "mean"}, "attention": {"type": "attention", "num_heads": 2}}
#: The combinations in which a static slot embedding can bind to its slot's content, measured
#: by the slot-swap test below. The brain declaration refuses `learned` everywhere else.
_BINDS = {("linear", "attention"), ("interaction_mlp", "mean"), ("interaction_mlp", "attention")}
_COMBINATIONS = [(row, aggregator) for row in _ROW_ENCODERS for aggregator in _AGGREGATORS]


def _brain(row: str, aggregator: str, slot_identity: str) -> BrainConfig:
    return token_brain(
        embed_dim=8, head_width=8, aggregator=_AGGREGATORS[aggregator], row_encoder=_ROW_ENCODERS[row], slot_identity=slot_identity
    )


def _unvalidated_brain(row: str, aggregator: str, slot_identity: str) -> BrainConfig:
    """The declaration as written, past the brain DTO's refusal, so the swap test can measure the
    combination the refusal names."""
    row_encoder = (
        LinearRowEncoderConfig(mode="linear")
        if row == "linear"
        else InteractionMLPRowEncoderConfig(mode="interaction_mlp", hidden_width=12)
    )
    pool = MeanAggregatorConfig(type="mean") if aggregator == "mean" else AttentionAggregatorConfig(type="attention", num_heads=2)
    encoder = TokenSetConfig.model_construct(
        type="token_set", row_encoder=row_encoder, token_embed_dim=8, aggregator=pool, slot_identity=slot_identity
    )
    return BrainConfig.model_construct(
        description="swap probe", encoder=encoder, memory=NoMemoryConfig(type="none"), head=QHeadConfig(type="q", hidden=[8])
    )


@pytest.mark.parametrize(("case", "pack"), [("token_set", _TOKEN_SET), ("recurrent", _RECURRENT)])
def test_learned_adds_only_a_zero_init_embedding_per_static_slot(case: str, pack: Path) -> None:
    level = _compiled(pack).get_level(_LEVEL)
    spec = level.token_spec
    action_dim = level.action_metadata.total_actions
    none = level.brain
    assert isinstance(none.encoder, TokenSetConfig)
    if none.encoder.row_encoder.mode == "linear" and none.encoder.aggregator.type == "mean":
        # The shipped token_set brain is linear under mean, which refuses `learned`; use attention.
        payload = none.model_dump()
        payload["encoder"]["aggregator"] = {"type": "attention", "num_heads": 2}
        none = BrainConfig.model_validate(payload)
    none_net = _seeded(none, spec, action_dim)
    learned = _seeded(_with_slot_identity(none, "learned"), spec, action_dim)
    assert isinstance(none.encoder, TokenSetConfig)
    row_encoder = none.encoder.row_encoder
    width = row_encoder.hidden_width if isinstance(row_encoder, InteractionMLPRowEncoderConfig) else none.encoder.token_embed_dim

    live = {t.type_name: t for t in spec.types if t.capacity > 0}
    static = {name: t for name, t in live.items() if t.slot_bindings[0].filler_kind == "static"}
    assert static, case
    slot_keys = {f"encoder.slot_embeddings.{name}" for name in static}
    learned_state, none_state = learned.state_dict(), none_net.state_dict()
    # One table per live static type, [capacity, width at the injection point], from the compiled spec.
    assert set(learned_state) - set(none_state) == slot_keys
    assert set(none_state) <= set(learned_state)
    for name, token_type in static.items():
        assert learned_state[f"encoder.slot_embeddings.{name}"].shape == (token_type.capacity, width)
        assert not learned_state[f"encoder.slot_embeddings.{name}"].any()
    # Zero-init draws no RNG: every shared parameter is seeded bit for bit as under `none`,
    # and the forward pass at initialization is the `none` forward pass.
    assert all(torch.equal(none_state[key], learned_state[key]) for key in none_state)
    obs = torch.rand(6, spec.total_dims, generator=torch.Generator().manual_seed(7))
    assert torch.equal(_q(none_net, obs), _q(learned, obs))


def test_dynamic_types_get_no_slot_embedding() -> None:
    spec = make_spec(meters=2, affordances=1, items=3)
    net = NetworkFactory.build(_brain("linear", "attention", "learned"), obs_dim=spec.total_dims, action_dim=3, token_spec=spec)
    assert net.token_set_encoder.slot_embeddings is not None
    assert set(net.token_set_encoder.slot_embeddings) == {"self", "meter", "affordance"}
    assert TOKEN_TYPE_FILLER_KIND["item"] == "dynamic" and "item" in net.token_type_names


def _twin_meter_obs(spec: TokenSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Two present meter rows with different content, and the same observation with them swapped."""
    slices = row_layout_slices(spec)
    (a0, a1), (b0, b1) = slices[("meter", 0)], slices[("meter", 1)]
    obs = torch.zeros(1, spec.total_dims)
    obs[0, slices[("self", 0)][0]] = 1.0
    obs[0, a0], obs[0, b0] = 1.0, 1.0
    generator = torch.Generator().manual_seed(3)
    obs[0, a0 + 1 : a1] = torch.rand(a1 - a0 - 1, generator=generator)
    obs[0, b0 + 1 : b1] = torch.rand(b1 - b0 - 1, generator=generator)
    swapped = obs.clone()
    swapped[0, a0:a1], swapped[0, b0:b1] = obs[0, b0:b1], obs[0, a0:a1]
    return obs, swapped


@pytest.mark.parametrize("slot_identity", ["none", "learned"])
@pytest.mark.parametrize(("row", "aggregator"), _COMBINATIONS)
def test_slot_swap_moves_the_pool_exactly_where_learned_can_bind(row: str, aggregator: str, slot_identity: str) -> None:
    """(a) Swap the contents of two static slots of one type. Under `none` the pooled output never
    moves; under `learned` it moves in every combination but a linear row encoder under mean,
    where the embedding is a constant beside an affine token: the one combination refused."""
    spec = make_spec(meters=2, affordances=0, items=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        net = NetworkFactory.build(
            _unvalidated_brain(row, aggregator, slot_identity), obs_dim=spec.total_dims, action_dim=3, token_spec=spec
        )
    if slot_identity == "learned":
        assert net.token_set_encoder.slot_embeddings is not None
        with torch.no_grad():
            net.token_set_encoder.slot_embeddings["meter"].normal_(generator=torch.Generator().manual_seed(5))
    obs, swapped = _twin_meter_obs(spec)
    with torch.no_grad():
        moved = (net.pooled_embedding(obs) - net.pooled_embedding(swapped)).abs().max().item()
    if slot_identity == "learned" and (row, aggregator) in _BINDS:
        assert moved > 1e-4, "learned slot embeddings must bind each static slot's content to that slot"
    else:
        assert moved < 1e-6, "the pooled output must not see which static slot holds which content"


#: Under `none`, whether swapping only the VALUES of two non-twin static slots (their declared
#: descriptors left in place) can move the pooled output, i.e. whether the encoder can bind a
#: value to the declaration it belongs to. A linear row encoder under mean cannot, for any
#: weights: every value contribution is additive, so the pool sees only the sum of values.
_BINDS_VALUE_TO_DESCRIPTOR = {("linear", "attention"), ("interaction_mlp", "mean"), ("interaction_mlp", "attention")}


@pytest.mark.parametrize(("row", "aggregator"), _COMBINATIONS)
def test_none_binds_a_value_to_its_descriptor_exactly_where_learned_can_bind(row: str, aggregator: str) -> None:
    """The premise of refusing `learned` on linear x mean: there, even two differently declared
    static slots cannot be told apart by value. Measured in float64 over several seeds so a
    structural zero is distinguishable from an unlucky draw (a ReLU whose active set happens to
    coincide for both rows is affine on them)."""
    spec = _compiled(_TOKEN_SET).get_level(_LEVEL).token_spec
    meter = spec.get_type("meter")
    assert meter is not None and meter.slot_context_payloads[0] != meter.slot_context_payloads[1], "non-twin slots"
    layout = spec.compact_layout().get_type("meter")
    assert layout is not None and layout.dynamic_features[0] == "presence"
    width = layout.compact_row_width
    (a0, a1), (b0, b1) = ((layout.start + slot * width, layout.start + (slot + 1) * width) for slot in (0, 1))
    obs = torch.rand(16, spec.total_dims, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    obs[:, a0], obs[:, b0] = 1.0, 1.0
    swapped = obs.clone()
    swapped[:, a0 + 1 : a1], swapped[:, b0 + 1 : b1] = obs[:, b0 + 1 : b1], obs[:, a0 + 1 : a1]

    moved = []
    for seed in range(5):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = NetworkFactory.build(_brain(row, aggregator, "none"), obs_dim=spec.total_dims, action_dim=3, token_spec=spec).double()
        with torch.no_grad():
            moved.append((net.pooled_embedding(obs) - net.pooled_embedding(swapped)).abs().max().item())
    if (row, aggregator) in _BINDS_VALUE_TO_DESCRIPTOR:
        assert max(moved) > 1e-9, moved
    else:
        assert max(moved) < 1e-12, moved
    assert _BINDS_VALUE_TO_DESCRIPTOR == _BINDS


@pytest.mark.parametrize(("row", "aggregator"), _COMBINATIONS)
def test_learned_is_refused_exactly_where_it_cannot_bind(row: str, aggregator: str) -> None:
    """(c) The brain declaration refuses `learned` where the swap test shows it cannot work,
    naming what would; `none` is accepted everywhere."""
    assert _brain(row, aggregator, "none").encoder.type == "token_set"
    if (row, aggregator) in _BINDS:
        assert _brain(row, aggregator, "learned").encoder.type == "token_set"
        return
    with pytest.raises(ValueError, match="slot_identity: learned cannot work") as refusal:
        _brain(row, aggregator, "learned")
    message = str(refusal.value)
    assert "interaction_mlp" in message and "attention" in message and "slot_identity: none" in message


# --------------------------------------------------------------------------- transfer


def _learned_net(meters: int, *, seed: int) -> QNetwork:
    spec = make_spec(meters=meters, affordances=1, items=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = NetworkFactory.build(_brain("interaction_mlp", "mean", "learned"), obs_dim=spec.total_dims, action_dim=3, token_spec=spec)
    assert net.token_set_encoder.slot_embeddings is not None
    with torch.no_grad():
        for table in net.token_set_encoder.slot_embeddings.values():
            table.normal_(generator=torch.Generator().manual_seed(seed))
    return net


@pytest.mark.parametrize("target_meters", [2, 3], ids=["equal_capacity", "different_capacity"])
def test_partial_transfer_across_bindings_keeps_per_type_weights_and_cold_starts_slot_embeddings(target_meters: int, caplog) -> None:
    # Equal capacities give equal shapes: slot i of the source would load silently onto whatever
    # slot i names in the target. It must not.
    source, target = _learned_net(2, seed=1), _learned_net(target_meters, seed=2)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with caplog.at_level(logging.WARNING):
        report = load_token_network_state_by_type_with_policy(
            target, source.state_dict(), parameter_policy="partial", same_slot_bindings=False
        )

    slot_keys = {key for key in before if key.startswith("encoder.slot_embeddings.")}
    assert slot_keys == {f"encoder.slot_embeddings.{name}" for name in ("self", "meter", "affordance")}
    after = target.state_dict()
    for key in slot_keys:
        assert torch.equal(after[key], before[key]), key
        assert key in report.cold_started_parameters and key in report.dropped_parameters
        assert key not in report.loaded_parameters
    for key in ("encoder.encoders.meter.0.weight", "encoder.type_embeddings.meter", "encoder.encoders.self.2.weight"):
        assert key in report.loaded_parameters
        assert torch.equal(after[key], source.state_dict()[key])
    assert not report.is_clean


def test_strict_transfer_across_bindings_refuses_slot_embeddings() -> None:
    source, target = _learned_net(2, seed=1), _learned_net(2, seed=2)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ValueError, match=r"slot embeddings .* do not transfer; per-type weights do"):
        load_token_network_state_by_type_with_policy(
            target, source.state_dict(), parameter_policy="strict_complete", same_slot_bindings=False
        )
    assert all(torch.equal(value, before[key]) for key, value in target.state_dict().items())


def test_strict_transfer_between_identical_bindings_carries_slot_embeddings() -> None:
    source, target = _learned_net(2, seed=1), _learned_net(2, seed=2)
    report = load_token_network_state_by_type_with_policy(
        target, source.state_dict(), parameter_policy="strict_complete", same_slot_bindings=True
    )
    assert report.is_clean
    assert all(torch.equal(value, source.state_dict()[key]) for key, value in target.state_dict().items())


def test_slot_identity_moves_the_brain_hash_that_transfer_compares(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/token_set_smoke"), pack, ignore=shutil.ignore_patterns(".compiled"))
    level = "L1_attention"
    none = UniverseCompiler().compile(pack, primary_level=level, use_cache=False, write_cache=False)
    brain_yaml = pack / "levels" / level / "brain.yaml"
    payload = yaml.safe_load(brain_yaml.read_text())
    payload["brain"]["encoder"]["slot_identity"] = "learned"
    brain_yaml.write_text(yaml.safe_dump(payload, sort_keys=False))
    learned = UniverseCompiler().compile(pack, primary_level=level, use_cache=False, write_cache=False)
    assert none.authored_brain_hash != learned.authored_brain_hash
    assert none.get_level(level).token_type_schema_hash == learned.get_level(level).token_type_schema_hash
    assert none.get_level(level).layout_hash == learned.get_level(level).layout_hash
