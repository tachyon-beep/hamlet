"""`encoder.slot_identity`: `none` is the network as it was before slot identity existed; `learned` adds one
learned embedding per declaration at the token's first nonlinearity before pooling. Transfer
carries each embedding row by the declaration it stands for."""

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
from tests.test_townlet.helpers.transfer_identities import transfer_identities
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
from townlet.universe.dto.token_spec import TOKEN_TYPE_FILLER_KIND, TokenSpec, identity_table_keys

_TOKEN_SET = Path("configs/test/bac_remediation/token_set")
_RECURRENT = Path("configs/test/bac_remediation/recurrent")
_LEVEL = "L1_full_observability"


@cache
def _compiled(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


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
# The Q-values also read the level's affordance static context, which a token_set encoder adds to
# each affordance row. They were re-captured when affordance prices became commands and acting
# costs became rules, and again when modulation stopped scaling costs, each of which moved that
# context; the keys and digest did not move, and with the previous context swapped back in the
# network reproduces the previous Q-values within the tolerance below (measured both times).
# Meters becoming variables (token-2.0) removed the meter token type and narrowed the affordance
# and widened the variable rows, so the keys lost exactly the `meter` entries (measured: the new
# keys equal the old keys without them) and the digest and Q-values were re-captured.
# The day_phase clock now has an integer descriptor. Restoring only its dtype_float and
# dtype_int flags reproduces the previous Q-values within 1.8e-7 in both networks.
# The Q-values below use the integer clock. The keys and parameter digests are unchanged.
_BEFORE_SLOT_IDENTITY = {
    "token_set": (
        (
            "encoder.encoders.self.weight",
            "encoder.encoders.self.bias",
            "encoder.encoders.affordance.weight",
            "encoder.encoders.affordance.bias",
            "encoder.encoders.variable_element.weight",
            "encoder.encoders.variable_element.bias",
            "encoder.type_embeddings.affordance",
            "encoder.type_embeddings.self",
            "encoder.type_embeddings.variable_element",
            "q_head.0.weight",
            "q_head.0.bias",
            "q_head.1.weight",
            "q_head.1.bias",
            "q_head.3.weight",
            "q_head.3.bias",
        ),
        "53224a225bdfab260b6d9284c6acf31ff21cd5b421a36c5fd33f8160b1646697",
        [
            [
                -0.51825953,
                0.38533327,
                -0.17290144,
                0.08979657,
                0.68935424,
                0.51224136,
                0.11211818,
                -0.00746564,
                0.7560125,
                0.55122077,
                -0.0539339,
                0.36055997,
            ],
            [
                -0.44723839,
                0.34098551,
                -0.09093326,
                0.05266763,
                0.55486524,
                0.59129095,
                0.09369858,
                0.01375265,
                0.84202063,
                0.49401513,
                0.06142806,
                0.28404772,
            ],
            [
                -0.49391383,
                0.32487538,
                -0.1508792,
                0.03586504,
                0.59314859,
                0.50615096,
                0.09008783,
                0.02071339,
                0.76681864,
                0.52946162,
                0.02887873,
                0.32318059,
            ],
            [
                -0.4756093,
                0.29656842,
                -0.13764201,
                0.04397176,
                0.58864725,
                0.5333401,
                0.08253506,
                0.01141696,
                0.77356327,
                0.52578473,
                0.05457415,
                0.3074449,
            ],
            [
                -0.51328468,
                0.44806454,
                -0.13448223,
                0.10667669,
                0.64487225,
                0.56186962,
                0.07547638,
                -0.0240749,
                0.76376683,
                0.5519942,
                -0.05030432,
                0.40027037,
            ],
            [
                -0.52274942,
                0.37354437,
                -0.16571301,
                0.09010442,
                0.67635059,
                0.54162991,
                0.08515488,
                -0.02938911,
                0.74402863,
                0.57934773,
                -0.04664433,
                0.3676427,
            ],
        ],
    ),
    "recurrent": (
        (
            "encoder.encoders.self.0.weight",
            "encoder.encoders.self.0.bias",
            "encoder.encoders.self.2.weight",
            "encoder.encoders.self.2.bias",
            "encoder.encoders.affordance.0.weight",
            "encoder.encoders.affordance.0.bias",
            "encoder.encoders.affordance.2.weight",
            "encoder.encoders.affordance.2.bias",
            "encoder.encoders.variable_element.0.weight",
            "encoder.encoders.variable_element.0.bias",
            "encoder.encoders.variable_element.2.weight",
            "encoder.encoders.variable_element.2.bias",
            "encoder.type_embeddings.affordance",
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
        "93b2db77994bf0a1c1cb50ec7afeae96f68405ea8ccd886e4fb603d5a2c3000d",
        [
            [
                [
                    -0.07516395,
                    -0.15994358,
                    0.42695409,
                    0.11482886,
                    -0.8109206,
                    0.35482156,
                    0.46825153,
                    0.3010087,
                    0.57327461,
                    0.95201766,
                    0.47664186,
                    -0.8114326,
                ],
                [
                    -0.10579744,
                    -0.2597025,
                    0.51876843,
                    0.17914571,
                    -0.90626025,
                    0.40271991,
                    0.40387133,
                    0.33810908,
                    0.62983775,
                    0.95461226,
                    0.55194628,
                    -0.85890937,
                ],
                [
                    -0.12105195,
                    -0.30801272,
                    0.55183089,
                    0.2076076,
                    -0.94405657,
                    0.41781569,
                    0.36964536,
                    0.35166651,
                    0.64493549,
                    0.94391108,
                    0.57473695,
                    -0.87012267,
                ],
            ],
            [
                [
                    -0.07761212,
                    -0.16057356,
                    0.42947802,
                    0.11516346,
                    -0.81305712,
                    0.3573111,
                    0.46406159,
                    0.29995209,
                    0.57310641,
                    0.95428401,
                    0.47889403,
                    -0.81348884,
                ],
                [
                    -0.10508566,
                    -0.25919455,
                    0.51835454,
                    0.17948541,
                    -0.90571398,
                    0.40197387,
                    0.40494454,
                    0.33857238,
                    0.62990046,
                    0.95392293,
                    0.55138338,
                    -0.85866475,
                ],
                [
                    -0.11744016,
                    -0.30868247,
                    0.54753268,
                    0.20773491,
                    -0.94243294,
                    0.41389793,
                    0.37500048,
                    0.3532601,
                    0.64562559,
                    0.94002396,
                    0.57141745,
                    -0.86691129,
                ],
            ],
        ],
    ),
}


#: The brains these packs declared before meters became variables, when each used `none`. The
#: packs now declare `learned` (energy and health became twins); the parity pin keeps measuring
#: the `none` network these declarations build.
_NONE_ENCODERS = {
    "token_set": {"slot_identity": "none", "row_encoder": {"mode": "linear"}},
    "recurrent": {"slot_identity": "none"},
}


def _none_brain(case: str, brain: BrainConfig) -> BrainConfig:
    payload = brain.model_dump()
    payload["encoder"].update(_NONE_ENCODERS[case])
    return BrainConfig.model_validate(payload)


@pytest.mark.parametrize(("case", "pack"), [("token_set", _TOKEN_SET), ("recurrent", _RECURRENT)])
def test_none_is_the_network_before_slot_identity_on_a_compiled_level(case: str, pack: Path) -> None:
    level = _compiled(pack).get_level(_LEVEL)
    brain = _none_brain(case, level.brain)
    assert isinstance(brain.encoder, TokenSetConfig) and brain.encoder.slot_identity == "none"
    spec = level.token_spec
    net = _seeded(brain, spec, level.action_metadata.total_actions)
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
#: by the slot-swap test below. Elsewhere (a linear row encoder under mean) the embedding is read
#: only through which tokens are present: the compiler refuses `learned` there as inert unless
#: some embedded slot's presence varies.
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
        type="token_set", row_encoder=row_encoder, token_embed_dim=8, aggregator=pool, slot_identity=slot_identity, item_join="coordinates"
    )
    return BrainConfig.model_construct(
        description="swap probe",
        encoder=encoder,
        memory=NoMemoryConfig(type="none"),
        head=QHeadConfig(type="q", hidden=[8], activation="relu", layer_norm=True, dropout=0.0),
    )


@pytest.mark.parametrize(("case", "pack"), [("token_set", _TOKEN_SET), ("recurrent", _RECURRENT)])
def test_learned_adds_only_a_zero_init_embedding_per_static_slot(case: str, pack: Path) -> None:
    level = _compiled(pack).get_level(_LEVEL)
    spec = level.token_spec
    action_dim = level.action_metadata.total_actions
    none = _none_brain(case, level.brain)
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
    spec = make_spec(variables=2, affordances=1, items=3)
    net = NetworkFactory.build(_brain("linear", "attention", "learned"), obs_dim=spec.total_dims, action_dim=3, token_spec=spec)
    assert net.token_set_encoder.slot_embeddings is not None
    assert set(net.token_set_encoder.slot_embeddings) == {"self", "affordance", "variable_element"}
    assert TOKEN_TYPE_FILLER_KIND["item"] == "dynamic" and "item" in net.token_type_names


def _twin_variable_obs(spec: TokenSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Two present variable rows with different content, and the same observation with them swapped."""
    slices = row_layout_slices(spec)
    (a0, a1), (b0, b1) = slices[("variable_element", 0)], slices[("variable_element", 1)]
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
    spec = make_spec(variables=2, affordances=0, items=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        net = NetworkFactory.build(
            _unvalidated_brain(row, aggregator, slot_identity), obs_dim=spec.total_dims, action_dim=3, token_spec=spec
        )
    if slot_identity == "learned":
        assert net.token_set_encoder.slot_embeddings is not None
        with torch.no_grad():
            net.token_set_encoder.slot_embeddings["variable_element"].normal_(generator=torch.Generator().manual_seed(5))
    obs, swapped = _twin_variable_obs(spec)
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
    variables = spec.get_type("variable_element")
    assert variables is not None
    # Two differently declared static slots (the pack's energy and health are twins; pick the
    # first pair whose declared descriptors differ).
    first, second = next(
        (i, j)
        for i in range(variables.capacity)
        for j in range(i + 1, variables.capacity)
        if variables.slot_context_payloads[i] != variables.slot_context_payloads[j]
    )
    layout = spec.compact_layout().get_type("variable_element")
    assert layout is not None and layout.dynamic_features[0] == "presence"
    width = layout.compact_row_width
    (a0, a1), (b0, b1) = ((layout.start + slot * width, layout.start + (slot + 1) * width) for slot in (first, second))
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
def test_the_declaration_accepts_every_slot_identity(row: str, aggregator: str) -> None:
    """(c) Whether `learned` does anything depends on the level (which slots' presence varies), so
    the brain declaration accepts it everywhere; the compiler refuses it where it is inert
    (test_binding_findings)."""
    assert _brain(row, aggregator, "none").encoder.type == "token_set"
    assert _brain(row, aggregator, "learned").encoder.type == "token_set"


# --------------------------------------------------------------------------- transfer


def _learned_net(variables: int, *, seed: int) -> QNetwork:
    spec = make_spec(variables=variables, affordances=1, items=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = NetworkFactory.build(_brain("interaction_mlp", "mean", "learned"), obs_dim=spec.total_dims, action_dim=3, token_spec=spec)
    assert net.token_set_encoder.slot_embeddings is not None
    with torch.no_grad():
        for table in net.token_set_encoder.slot_embeddings.values():
            table.normal_(generator=torch.Generator().manual_seed(seed))
    return net


def _specs(source_variables: int, target_variables: int):
    return make_spec(variables=source_variables, affordances=1, items=0), make_spec(variables=target_variables, affordances=1, items=0)


@pytest.mark.parametrize("target_variables", [2, 3], ids=["equal_capacity", "different_capacity"])
def test_partial_transfer_keeps_per_type_weights_and_carries_slot_rows_by_key(target_variables: int, caplog) -> None:
    # Equal capacities give equal shapes; what decides a row is the declaration it stands for.
    source, target = _learned_net(2, seed=1), _learned_net(target_variables, seed=2)
    source_spec, target_spec = _specs(2, target_variables)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with caplog.at_level(logging.WARNING):
        report = load_token_network_state_by_type_with_policy(
            target, source.state_dict(), parameter_policy="partial", **transfer_identities(source_spec, target_spec)
        )

    slot_keys = {key for key in target.state_dict() if key.startswith("encoder.slot_embeddings.")}
    assert slot_keys == {f"encoder.slot_embeddings.{name}" for name in ("self", "affordance", "variable_element")}
    after = target.state_dict()
    source_rows = {t: list(keys) for t, keys in identity_table_keys(source_spec).items()}
    for type_name, keys in identity_table_keys(target_spec).items():
        table = after[f"encoder.slot_embeddings.{type_name}"]
        for row, key in enumerate(keys):
            if key in source_rows[type_name]:
                expected = source.state_dict()[f"encoder.slot_embeddings.{type_name}"][source_rows[type_name].index(key)]
                assert torch.equal(table[row], expected), key.label
            else:
                # A row the source lacks keeps the target's own value.
                assert torch.equal(table[row], before[f"encoder.slot_embeddings.{type_name}"][row]), key.label
        # A table whose keys match row for row loads whole; otherwise it is written by key.
        whole = list(keys) == source_rows[type_name]
        assert (f"encoder.slot_embeddings.{type_name}" in report.loaded_parameters) == whole
        assert (f"encoder.slot_embeddings.{type_name}" in report.keyed_parameters) == (not whole)
    for key in ("encoder.encoders.variable_element.0.weight", "encoder.type_embeddings.variable_element", "encoder.encoders.self.2.weight"):
        assert key in report.loaded_parameters
        assert torch.equal(after[key], source.state_dict()[key])
    assert report.is_clean == (target_variables == 2)
    assert bool(report.cold_keys["variable_element"]) == (target_variables == 3)


def test_strict_transfer_refuses_unequal_key_sets() -> None:
    source, target = _learned_net(2, seed=1), _learned_net(3, seed=2)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(
        ValueError, match=r"strict_complete.*different `variable_element` identities\. Only in the source: \[\]\. Only in the target: \['"
    ):
        load_token_network_state_by_type_with_policy(
            target, source.state_dict(), parameter_policy="strict_complete", **transfer_identities(*_specs(2, 3))
        )
    assert all(torch.equal(value, before[key]) for key, value in target.state_dict().items())


def test_strict_transfer_between_equal_key_sets_carries_slot_embeddings() -> None:
    source, target = _learned_net(2, seed=1), _learned_net(2, seed=2)
    report = load_token_network_state_by_type_with_policy(
        target, source.state_dict(), parameter_policy="strict_complete", **transfer_identities(*_specs(2, 2))
    )
    assert report.is_clean
    assert all(torch.equal(value, source.state_dict()[key]) for key, value in target.state_dict().items())


def test_slot_identity_moves_the_brain_hash_that_transfer_compares(tmp_path: Path) -> None:
    # A pack whose variables a `none` token_set brain can tell apart, on a brain that binds
    # (an interaction MLP under mean) and so also accepts `learned`: only slot_identity differs
    # between the two compiles.
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/token_none_distinct"), pack, ignore=shutil.ignore_patterns(".compiled"))
    level = "L0_distinct"
    brain_yaml = pack / "brain.yaml"

    def compile_with(slot_identity: str):
        payload = yaml.safe_load(brain_yaml.read_text())
        payload["brain"]["encoder"]["slot_identity"] = slot_identity
        brain_yaml.write_text(yaml.safe_dump(payload, sort_keys=False))
        return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)

    none = compile_with("none")
    learned = compile_with("learned")
    assert none.get_level(level).brain_hash != learned.get_level(level).brain_hash
    assert none.get_level(level).token_type_schema_hash == learned.get_level(level).token_type_schema_hash
    assert none.get_level(level).layout_hash == learned.get_level(level).layout_hash
