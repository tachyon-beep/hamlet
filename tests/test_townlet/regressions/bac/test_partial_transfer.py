"""Weight transfer dispositions for current token-native networks."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest
import torch
import yaml
from torch import nn

from tests.test_townlet._fixtures.brain_configs import token_brain
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.helpers.transfer_identities import NO_IDENTITIES
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, copy_authored_config, step_named_actions
from tests.test_townlet.regressions.fixtures.replay_config import with_sequences
from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import QNetwork
from townlet.exploration.curiosity_checkpoint import same
from townlet.training import checkpoint_utils
from townlet.training.checkpoint_utils import load_token_network_state_by_type
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import TokenSpec


@pytest.fixture(scope="module")
def token_spec() -> TokenSpec:
    level = "L0_simple"
    universe = UniverseCompiler().compile(Path("configs/simple"), use_cache=False)
    spec = universe.get_level(level).token_spec
    assert spec is not None
    return spec


@pytest.fixture(params=[False, True], ids=["token-set", "recurrent"])
def network_factory(request: pytest.FixtureRequest, token_spec: TokenSpec) -> Callable[[Literal["linear", "interaction_mlp"]], QNetwork]:
    def build(mode: Literal["linear", "interaction_mlp"]) -> QNetwork:
        row = {"mode": mode, **({"hidden_width": 7} if mode == "interaction_mlp" else {})}
        memory = {"type": "lstm", "hidden_size": 6, "num_layers": 1, "dropout": 0.0} if request.param else {"type": "none"}
        config = token_brain(embed_dim=4, head_width=5, aggregator={"type": "mean"}, memory=memory, row_encoder=row)
        return NetworkFactory.build(config, obs_dim=token_spec.total_dims, action_dim=3, token_spec=token_spec)

    return build


@pytest.fixture(params=["linear", "interaction_mlp"])
def transfer_case(request: pytest.FixtureRequest, network_factory: Callable[[Literal["linear", "interaction_mlp"]], QNetwork]):
    mode = request.param
    target = network_factory(mode)
    source = network_factory(mode)
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(2.0)
        for parameter in target.parameters():
            parameter.fill_(-3.0)
    layer = "encoder.encoders.variable_element.0" if mode == "interaction_mlp" else "encoder.encoders.variable_element"
    return target, source.state_dict(), f"{layer}.weight", f"{layer}.bias"


def _snapshot(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in tensors.items()}


def _assert_same(tensors: dict[str, torch.Tensor], before: dict[str, torch.Tensor]) -> None:
    assert tensors.keys() == before.keys()
    for name, expected in before.items():
        actual = tensors[name]
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)), name


def test_raw_transfer_refuses_flat_source_with_matching_lstm(tmp_path):
    worlds = ("left", "right")
    memory = {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0}

    def parent(encoder):
        pack = copy_authored_config(tmp_path / encoder["type"], lifespan=8, num_agents=len(worlds))
        brain = {
            "reward": "reward",
            "description": "Raw transfer encoder mismatch",
            "encoder": encoder,
            "memory": memory,
            "head": {"type": "q", "hidden": [], "activation": "relu", "layer_norm": True, "dropout": 0.0},
        }
        (pack / "brain.yaml").write_text(yaml.safe_dump({"brain": brain}))
        level = pack / "levels/L0_test"
        docs = read_level_documents(level)
        docs["learner"]["replay"].update(batch_size=2, min_size=2)
        docs["learner"]["update"]["train_frequency"] = 1
        with_sequences(
            docs["learner"], length=2, sequence_mode="adaptive_prefix", retention_mode="transition_tail", objective="anchor_transition"
        )
        write_level_documents(level, docs)
        return build_authored_parent(pack, worlds)

    flat = parent({"type": "flat_mlp", "hidden": [8], "activation": "relu", "dropout": 0.0, "layer_norm": False})
    # The pack's energy and health are twins, so a token_set brain needs slot identity to compile.
    token = parent(
        {
            "type": "token_set",
            "row_encoder": {"mode": "interaction_mlp", "hidden_width": 8},
            "token_embed_dim": 8,
            "aggregator": {"type": "mean"},
            "slot_identity": "learned",
            "item_join": "coordinates",
        }
    )
    for batch in range(2):
        token.enter(batch=batch)
        for _ in range(3):
            step_named_actions(token, ("WAIT", "WAIT"))
        token.complete()

    source = flat.population.q_network.state_dict()
    destination = token.population
    before = token.completed_transport()["population_state"]
    assert before["optimizer"]["state"] and before["training_step_counter"] > 0 and before["total_steps"] > 0
    lstm_keys = {key for key in source if key.startswith("lstm.")}
    assert lstm_keys == {key for key in before["q_network"] if key.startswith("lstm.")} and lstm_keys
    for key in lstm_keys:
        assert source[key].shape == before["q_network"][key].shape
    assert any(not torch.equal(source[key], before["q_network"][key]) for key in lstm_keys)

    with pytest.raises(ValueError, match=r"token_set source encoder.*flat_mlp"):
        destination.load_token_network_cross_universe(source)

    assert same(token.completed_transport()["population_state"], before)


def test_missing_variable_bias_is_partial_not_clean(transfer_case):
    target, source, weight, bias = transfer_case
    before = _snapshot(target.state_dict())
    buffers = _snapshot(dict(target.named_buffers()))
    assert buffers
    assert bias in source
    del source[bias]

    report = load_token_network_state_by_type(target, source)

    assert not report.is_clean
    assert "variable_element" not in report.loaded_types
    assert report.partial_types == ("variable_element",)
    assert report.loaded_parameters == tuple(sorted(source))
    assert report.missing_parameters == (bias,)
    assert report.cold_started_parameters == (bias,)
    assert report.dropped_parameters == ()
    assert torch.equal(target.state_dict()[weight], source[weight])
    _assert_same(target.state_dict(), {**source, bias: before[bias]})
    _assert_same(dict(target.named_buffers()), buffers)


def test_strict_partial_refuses_atomically(transfer_case):
    target, source, weight, bias = transfer_case
    before = _snapshot(target.state_dict())
    buffers = _snapshot(dict(target.named_buffers()))
    assert buffers
    assert bias in source
    assert list(source).index(weight) < list(source).index(bias)
    assert not torch.equal(before[weight], source[weight])
    del source[bias]

    with pytest.raises(ValueError, match=r"strict_complete.*variable_element.*bias"):
        checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy="strict_complete", **NO_IDENTITIES)

    _assert_same(target.state_dict(), before)
    _assert_same(dict(target.named_buffers()), buffers)


@pytest.mark.parametrize("policy", ["partial", "strict_complete"])
def test_complete_current_dictionary_is_clean(transfer_case, policy):
    target, source, _, _ = transfer_case
    buffers = _snapshot(dict(target.named_buffers()))

    report = checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy=policy, **NO_IDENTITIES)

    assert report.is_clean
    assert report.loaded_types == tuple(sorted(target.token_type_names))
    assert report.loaded_parameters == tuple(sorted(source))
    assert report.missing_parameters == report.cold_started_parameters == report.dropped_parameters == report.partial_types == ()
    assert report.dropped_types == report.cold_started_types == report.cold_started_modules == ()
    _assert_same(target.state_dict(), source)
    _assert_same(dict(target.named_buffers()), buffers)


def test_partial_reports_target_only_and_source_only_dispositions(network_factory):
    target = network_factory("linear")
    before = _snapshot(target.state_dict())
    buffers = _snapshot(dict(target.named_buffers()))
    source = {key: torch.full_like(value, 2.0) for key, value in before.items()}
    variable_keys = {
        key for key in source if key.startswith("encoder.encoders.variable_element.") or key == "encoder.type_embeddings.variable_element"
    }
    source_only_keys = {key.replace("variable_element", "source_only") for key in variable_keys}
    for key in variable_keys:
        source[key.replace("variable_element", "source_only")] = source.pop(key)
    missing_module = "q_head.1.bias"
    differently_shaped = "q_head.3.weight"
    extra_module = "encoder.q_proj.weight"
    static_context = next(iter(buffers))
    del source[missing_module]
    source[differently_shaped] = source[differently_shaped][:-1]
    source[extra_module] = torch.ones(4, 4)
    source[static_context] = torch.full_like(buffers[static_context], 42)

    report = checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy="partial", **NO_IDENTITIES)

    missing = variable_keys | {missing_module}
    cold = missing | {differently_shaped}
    dropped = source_only_keys | {extra_module, static_context, differently_shaped}
    loaded = set(before) - cold
    assert report.loaded_parameters == tuple(sorted(loaded))
    assert report.missing_parameters == tuple(sorted(missing))
    assert report.cold_started_parameters == tuple(sorted(cold))
    assert report.dropped_parameters == tuple(sorted(dropped))
    assert report.loaded_types == tuple(sorted(set(target.token_type_names) - {"variable_element"}))
    assert report.partial_types == ()
    assert report.cold_started_types == ("variable_element",)
    assert report.dropped_types == ("source_only",)
    assert report.cold_started_modules == tuple(sorted({missing_module, differently_shaped}))
    assert not report.is_clean
    _assert_same(target.state_dict(), {key: source[key] if key in loaded else before[key] for key in before})
    _assert_same(dict(target.named_buffers()), buffers)

    after = _snapshot(target.state_dict())
    with pytest.raises(ValueError, match="strict_complete"):
        checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy="strict_complete", **NO_IDENTITIES)
    _assert_same(target.state_dict(), after)
    _assert_same(dict(target.named_buffers()), buffers)


@pytest.mark.parametrize("missing", [True, False], ids=["missing-embedding", "unexpected-encoder-parameter"])
def test_partial_transfer_reports_shared_key_disagreement(transfer_case, missing: bool):
    target, source, _, _ = transfer_case
    before = _snapshot(target.state_dict())
    if missing:
        key = "encoder.type_embeddings.variable_element"
        del source[key]
    else:
        key = "encoder.encoders.variable_element.extra"
        assert key not in source
        source[key] = torch.ones(1)

    report = checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy="partial", **NO_IDENTITIES)

    assert not report.is_clean
    assert report.partial_types == ("variable_element",)
    assert "variable_element" not in report.loaded_types
    assert report.cold_started_types == report.dropped_types == ()
    assert report.missing_parameters == report.cold_started_parameters == ((key,) if missing else ())
    assert report.dropped_parameters == (() if missing else (key,))
    assert report.loaded_parameters == tuple(sorted(source.keys() & before.keys()))
    _assert_same(target.state_dict(), {name: source.get(name, value) for name, value in before.items()})


@pytest.mark.parametrize("policy", ["partial", "strict_complete"])
def test_shared_parameter_shape_mismatch_refuses_before_mutation(transfer_case, policy):
    target, source, _, bias = transfer_case
    before = _snapshot(target.state_dict())
    buffers = _snapshot(dict(target.named_buffers()))
    source[bias] = source[bias][:-1]

    with pytest.raises(ValueError, match=r"payload-schema mismatch on shared type 'variable_element'"):
        checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy=policy, **NO_IDENTITIES)

    _assert_same(target.state_dict(), before)
    _assert_same(dict(target.named_buffers()), buffers)


def test_strict_uncopyable_tensor_refuses_before_mutation(transfer_case):
    target, source, _, _ = transfer_case
    before = _snapshot(target.state_dict())
    buffers = _snapshot(dict(target.named_buffers()))
    last = next(reversed(source))
    source[last] = torch.empty_like(source[last], device="meta")

    with pytest.raises(ValueError, match=r"q_head.*cannot be copied"):
        checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy="strict_complete", **NO_IDENTITIES)

    _assert_same(target.state_dict(), before)
    _assert_same(dict(target.named_buffers()), buffers)


def test_unknown_parameter_policy_refuses_before_mutation(transfer_case):
    target, source, _, _ = transfer_case
    before = _snapshot(target.state_dict())
    with pytest.raises(ValueError, match="parameter policy"):
        checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy="typo", **NO_IDENTITIES)
    _assert_same(target.state_dict(), before)


def test_non_token_network_is_refused(network_factory):
    target = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="requires a token-native Q-network"):
        load_token_network_state_by_type(target, network_factory("linear").state_dict())


@pytest.mark.parametrize("policy", ["partial", "strict_complete"])
@pytest.mark.parametrize("layout", ["overlap", "irregular-overlap", "inference"])
def test_invalid_destination_refuses_before_mutation(transfer_case, policy, layout):
    target, source, earlier_key, _ = transfer_case
    head = target.q_head[3]
    if layout == "overlap":
        head.weight = nn.Parameter(head.weight[:1].expand_as(head.weight))
        assert head.weight.stride(0) == 0
    elif layout == "irregular-overlap":
        head.weight = nn.Parameter(head.weight.as_strided(head.weight.shape, (2, 1)))
    else:
        with torch.inference_mode():
            head.weight = nn.Parameter(head.weight.clone())
        assert head.weight.is_inference()
    before = _snapshot(target.state_dict())
    buffers = _snapshot(dict(target.named_buffers()))
    assert earlier_key < "q_head.3.weight"
    assert not torch.equal(before[earlier_key], source[earlier_key])

    with pytest.raises((RuntimeError, ValueError)) as exc:
        checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy=policy, **NO_IDENTITIES)

    _assert_same(target.state_dict(), before)
    _assert_same(dict(target.named_buffers()), buffers)
    assert isinstance(exc.value, ValueError)
    assert "q_head.3.weight" in str(exc.value)
    assert layout.split("-")[-1] in str(exc.value)


@pytest.mark.parametrize("alias", ["loaded", "cold-started", "static-buffer"])
def test_destination_alias_refuses_before_mutation(transfer_case, alias):
    target, source, earlier_key, _ = transfer_case
    head = target.q_head[3]
    alias_name = "q_head.3.bias"
    if alias == "static-buffer":
        alias_name = "q_head.3.static_context"
        head.register_buffer("static_context", head.weight[:, 0].detach(), persistent=False)
    else:
        head.bias = nn.Parameter(head.weight[:, 0])
        if alias == "cold-started":
            del source[alias_name]
        else:
            source[alias_name] = torch.full_like(source[alias_name], 9.0)
    before = _snapshot(target.state_dict())
    buffers = _snapshot(dict(target.named_buffers()))
    assert not torch.equal(before[earlier_key], source[earlier_key])
    policy = "partial" if alias == "cold-started" else "strict_complete"

    with pytest.raises(ValueError, match="overlap") as exc:
        checkpoint_utils.load_token_network_state_by_type_with_policy(target, source, parameter_policy=policy, **NO_IDENTITIES)

    assert "q_head.3.weight" in str(exc.value)
    assert alias_name in str(exc.value)
    _assert_same(target.state_dict(), before)
    _assert_same(dict(target.named_buffers()), buffers)


@pytest.mark.parametrize("layout", ["transpose", "strided-slice", "shared-disjoint", "shared-interleaved", "irregular", "shared-ambiguous"])
def test_noncontiguous_destination_transfers_in_place(transfer_case, layout):
    target, source, _, _ = transfer_case
    head = target.q_head[3]
    rows, cols = head.weight.shape
    pitch = 2 * (cols + 1)
    backing = torch.full((rows * pitch + rows,), -3.0)
    padded = backing[: rows * pitch].view(rows, pitch)
    if layout == "transpose":
        backing_view = backing[: rows * cols].view(cols, rows).t()
    elif layout == "irregular":
        backing_view = backing.as_strided((rows, cols), (5, 2))
    elif layout == "shared-ambiguous":
        backing_view = backing.as_strided((rows, cols), (cols + 2, 1))
    else:
        backing_view = padded[:, : 2 * cols : 2]
    head.weight = nn.Parameter(backing_view)
    if layout == "shared-disjoint":
        head.bias = nn.Parameter(backing[-rows:])
    if layout == "shared-interleaved":
        head.bias = nn.Parameter(padded[:, 1])
    if layout == "shared-ambiguous":
        head.bias = nn.Parameter(backing.as_strided((rows,), (cols + 2,), cols))
    assert not head.weight.is_contiguous()
    installed = head.weight
    stride = installed.stride()
    buffers = _snapshot(dict(target.named_buffers()))

    report = checkpoint_utils.load_token_network_state_by_type_with_policy(
        target, source, parameter_policy="strict_complete", **NO_IDENTITIES
    )

    assert report.is_clean
    assert head.weight is installed
    assert head.weight.stride() == stride
    _assert_same(target.state_dict(), source)
    _assert_same(dict(target.named_buffers()), buffers)
    if layout in {"strided-slice", "shared-disjoint", "shared-interleaved"}:
        first_unwritten_column = 3 if layout == "shared-interleaved" else 1
        assert torch.all(padded[:, first_unwritten_column::2] == -3)
