"""Pin initialization order and inference against the pre-slot builders."""

import pytest
import torch

from tests.test_townlet.unit.agent.test_token_set_qnetwork import make_obs, make_spec
from townlet.agent.network_factory import NetworkFactory
from townlet.config.brain_config import BrainConfig

# cec989fd052, CPU, torch.manual_seed(31). Each value is (shape, exact float32 bytes)
# in state-dict order, followed by the old Q-values for the fixed batch below.
_BASE = {
    "flat_q": (
        (
            ((3, 3), "99c19fbedecfb8bdaa0185be1c51a33c154cb1be2061023d9306243e2fc993bccbe177be"),
            ((3,), "8f5f6cbea8cb04bff0f2fdbd"),
            ((3,), "0000803f0000803f0000803f"),
            ((3,), "000000000000000000000000"),
            ((2, 3), "53a74e3d9a040cbf5cfda83d0a823e3ea3027ebe67f2d4be"),
            ((2,), "b5f2d1bea49f7f3e"),
            ((2,), "0000803f0000803f"),
            ((2,), "0000000000000000"),
            ((2, 2), "81dd0b3f8a91a93ef6290e3fc8be0c3f"),
            ((2,), "455cfcbe7641483e"),
        ),
        [
            [-0.3978284001350403, 0.44792789220809937],
            [-0.4017408490180969, 0.4410461187362671],
            [-0.2675403952598572, 0.3713468611240387],
            [-0.5061262845993042, 0.2104557752609253],
        ],
    ),
    "flat_dueling": (
        (
            ((3, 3), "99c19fbedecfb8bdaa0185be1c51a33c154cb1be2061023d9306243e2fc993bccbe177be"),
            ((3,), "8f5f6cbea8cb04bff0f2fdbd"),
            ((3,), "0000803f0000803f0000803f"),
            ((3,), "000000000000000000000000"),
            ((2, 3), "53a74e3d9a040cbf5cfda83d0a823e3ea3027ebe67f2d4be"),
            ((2,), "b5f2d1bea49f7f3e"),
            ((2,), "0000803f0000803f"),
            ((2,), "0000000000000000"),
            ((2, 2), "81dd0b3f8a91a93ef6290e3fc8be0c3f"),
            ((2,), "455cfcbe7641483e"),
            ((2,), "0000803f0000803f"),
            ((2,), "0000000000000000"),
            ((1, 2), "54f7043fafd8073f"),
            ((1,), "2cfbb2be"),
            ((2, 2), "86f3003fb7c2ab3e0f6c2f3f2fb660be"),
            ((2,), "4d4d0d3f553a2ebf"),
            ((2,), "0000803f0000803f"),
            ((2,), "0000000000000000"),
            ((2, 2), "8c70fbbddeb6e9be315b173fd952c93d"),
            ((2,), "535307bf465711be"),
        ),
        [
            [-0.7906959056854248, 0.10868820548057556],
            [-0.7906959056854248, 0.10868814587593079],
            [-0.790690541267395, 0.10868263244628906],
            [-0.7906941771507263, 0.10868638753890991],
        ],
    ),
    "token_q": (
        (
            (
                (2, 17),
                "db3806beec451bbde17edfbdad36093c9ef514bec9145b3c24cf893d7854f8bb3643d0bde197c6bd20245fbe1d5c55bdaf9fad3cfa466bbed0fa0d3d070fa03d4d69d5bd43e932be446430be4bc4d63dc0e43f3e65a5e83d1b0c433ed319413e2a1e2dbed15f893d936d363e37613a3e628ff5bd6feb303e53a7eb3d59ad703ea3269abd5cdd413e",
            ),
            ((2,), "e6096fbe767c2cbd"),
            ((2,), "0000000000000000"),
            ((2, 2), "deb6e9be315b173fd952c93d535307bf"),
            ((2,), "465711be4d25a23e"),
            ((2, 2), "0c282b3d15054ebe966bb6be34494b3d"),
            ((2,), "568d86bd994a203f"),
            ((2, 2), "b4f19b3e6a53ecbe65d72f3fe36252be"),
            ((2,), "421615bfb6fbeb3d"),
            ((2, 2), "24f14bbd8d19e8befc46e6be63c9103e"),
            ((2,), "fe2b2dbf66f3adbe"),
            ((2, 2), "f182ba3e3cfdd2bcc0ea99be6853f43e"),
            ((2,), "433806bfadcc15be"),
            ((2,), "0000803f0000803f"),
            ((2,), "0000000000000000"),
            ((2, 2), "c576013ff19023beefd7213f2b8ba03b"),
            ((2,), "59ce133f487477bb"),
        ),
        [
            [0.41764071583747864, 0.0011233682744204998],
            [0.4176408052444458, 0.0011233659461140633],
            [0.41764122247695923, 0.001123353373259306],
            [0.41764092445373535, 0.0011233626864850521],
        ],
    ),
    "token_lstm_q": (
        (
            (
                (2, 17),
                "db3806beec451bbde17edfbdad36093c9ef514bec9145b3c24cf893d7854f8bb3643d0bde197c6bd20245fbe1d5c55bdaf9fad3cfa466bbed0fa0d3d070fa03d4d69d5bd43e932be446430be4bc4d63dc0e43f3e65a5e83d1b0c433ed319413e2a1e2dbed15f893d936d363e37613a3e628ff5bd6feb303e53a7eb3d59ad703ea3269abd5cdd413e",
            ),
            ((2,), "e6096fbe767c2cbd"),
            ((2,), "0000000000000000"),
            ((2, 2), "deb6e9be315b173fd952c93d535307bf"),
            ((2,), "465711be4d25a23e"),
            ((2, 2), "0c282b3d15054ebe966bb6be34494b3d"),
            ((2,), "568d86bd994a203f"),
            ((2, 2), "b4f19b3e6a53ecbe65d72f3fe36252be"),
            ((2,), "421615bfb6fbeb3d"),
            ((2, 2), "24f14bbd8d19e8befc46e6be63c9103e"),
            ((2,), "fe2b2dbf66f3adbe"),
            (
                (8, 2),
                "f182ba3e3cfdd2bcc0ea99be6853f43e433806bfadcc15bec576013ff19023beefd7213f2b8ba03b59ce133f487477bb31a3b43e5709de3e51608c3ecd8ec2be",
            ),
            (
                (8, 2),
                "b19910bfbb3b2cbe4ee3c3bb6c803a3e0350463e1e1ae13e4d8bdfbe6cb1b43e9832313fa261ecbe7d942dbfbde2b93d485306bf3ba10f3f675528bfa52f2d3f",
            ),
            ((8,), "2ad154bbdcad4ebe6065103f8513c4be4f92dabe5285ec3e7c6a683e98830a3f"),
            ((8,), "2c34b53e9216813eda56b3bee2744cbe4e930d3fd23c333ec6e863be0fdb8bbe"),
            ((2, 2), "8ffc0c3f6d2fcdbbc82caebeab2279be"),
            ((2,), "16749e3ef5c8a5be"),
            ((2,), "0000803f0000803f"),
            ((2,), "0000000000000000"),
            ((2, 2), "921bf53e9a90c0bed37f043e08c5ae3d"),
            ((2,), "80c9073e4f49163f"),
        ),
        [
            [[0.611304521560669, 0.7164429426193237], [0.6113007068634033, 0.7164418697357178]],
            [[0.6113048791885376, 0.7164430022239685], [0.6113014221191406, 0.7164421081542969]],
        ],
    ),
}

_BASE_KEYS = {
    "flat_q": ("0.weight", "0.bias", "1.weight", "1.bias", "3.weight", "3.bias", "4.weight", "4.bias", "6.weight", "6.bias"),
    "flat_dueling": (
        "shared.0.weight",
        "shared.0.bias",
        "shared.1.weight",
        "shared.1.bias",
        "shared.3.weight",
        "shared.3.bias",
        "shared.4.weight",
        "shared.4.bias",
        "value_stream.0.weight",
        "value_stream.0.bias",
        "value_stream.1.weight",
        "value_stream.1.bias",
        "value_stream.3.weight",
        "value_stream.3.bias",
        "advantage_stream.0.weight",
        "advantage_stream.0.bias",
        "advantage_stream.1.weight",
        "advantage_stream.1.bias",
        "advantage_stream.3.weight",
        "advantage_stream.3.bias",
    ),
    "token_q": (
        "encoder.encoders.self.weight",
        "encoder.encoders.self.bias",
        "encoder.type_embeddings.self",
        "encoder.q_proj.weight",
        "encoder.q_proj.bias",
        "encoder.k_proj.weight",
        "encoder.k_proj.bias",
        "encoder.v_proj.weight",
        "encoder.v_proj.bias",
        "encoder.out_proj.weight",
        "encoder.out_proj.bias",
        "q_head.0.weight",
        "q_head.0.bias",
        "q_head.1.weight",
        "q_head.1.bias",
        "q_head.3.weight",
        "q_head.3.bias",
    ),
    "token_lstm_q": (
        "encoder.encoders.self.weight",
        "encoder.encoders.self.bias",
        "encoder.type_embeddings.self",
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
}

_FLAT = {"type": "flat_mlp", "hidden": [3, 2], "activation": "swish", "dropout": 0.0, "layer_norm": True}
_TOKEN = {
    "type": "token_set",
    "row_encoder": {"mode": "linear"},
    "token_embed_dim": 2,
    "aggregator": {"type": "attention", "num_heads": 1},
    "slot_identity": "none",
    "item_join": "coordinates",
}
_NONE = {"type": "none"}
_LSTM = {"type": "lstm", "hidden_size": 2, "num_layers": 1, "dropout": 0.0}
_DUELING = {
    "type": "dueling_q",
    "value_stream": {"hidden": [2], "activation": "tanh"},
    "advantage_stream": {"hidden": [2], "activation": "gelu"},
    "layer_norm": True,
}


@pytest.mark.parametrize(
    "case,encoder,memory,head",
    [
        ("flat_q", _FLAT, _NONE, {"type": "q", "hidden": [], "activation": "relu", "layer_norm": True, "dropout": 0.0}),
        ("flat_dueling", _FLAT, _NONE, _DUELING),
        ("token_q", _TOKEN, _NONE, {"type": "q", "hidden": [2], "activation": "relu", "layer_norm": True, "dropout": 0.0}),
        ("token_lstm_q", _TOKEN, _LSTM, {"type": "q", "hidden": [2], "activation": "relu", "layer_norm": True, "dropout": 0.0}),
    ],
)
def test_brain_slots_preserve_seeded_parameters_and_q_values(case, encoder, memory, head):
    config = BrainConfig.model_validate(dict(reward="reward", description="Parity", encoder=encoder, memory=memory, head=head))
    spec = make_spec(variables=0, affordances=0, items=0)
    obs = (
        make_obs(spec, 4, present={("self", 0)}, seed=11)
        if encoder["type"] == "token_set"
        else torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(31)
        net = NetworkFactory.build(config, obs_dim=obs.shape[-1], action_dim=2, token_spec=spec).eval()
        if memory["type"] == "lstm":
            q, _ = net(obs.reshape(2, 2, -1), net.initial_hidden(2, torch.device("cpu")))
        else:
            q = net(obs)
    assert tuple(net.state_dict()) == _BASE_KEYS[case]
    state, expected_q = _BASE[case]
    assert tuple((tuple(value.shape), value.numpy().tobytes().hex()) for value in net.state_dict().values()) == state
    # Seeded parameters are bitwise portable; a matmul's last bit depends on the CPU's kernel path, so the
    # pinned Q-values match to float32 tolerance across machines (CI differs from local by one ULP).
    torch.testing.assert_close(q, torch.tensor(expected_q), rtol=1.3e-6, atol=1e-6)


@pytest.mark.parametrize("encoder", [_FLAT, _TOKEN], ids=["flat", "token"])
@pytest.mark.parametrize("memory", [_NONE, _LSTM], ids=["none", "lstm"])
@pytest.mark.parametrize("layer_norm", [False, True])
def test_declared_q_head_transforms_each_hidden_layer_in_forward(encoder, memory, layer_norm):
    """Probe the head through the whole network, isolating it with a constant first projection."""
    head = {"type": "q", "hidden": [2, 2], "activation": "tanh", "layer_norm": layer_norm, "dropout": 0.5}
    config = BrainConfig.model_validate(dict(reward="reward", description="Head probe", encoder=encoder, memory=memory, head=head))
    spec = make_spec(variables=0, affordances=0, items=0)
    obs = make_obs(spec, 8, present={("self", 0)}) if config.encoder.type == "token_set" else torch.ones(8, 3)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        net = NetworkFactory.build(config, obs_dim=obs.shape[-1], action_dim=2, token_spec=spec)
        if config.memory.type == "lstm":
            obs = obs.reshape(4, 2, -1)
        first, second, output = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-3:]
        first.weight.zero_()
        first.bias.copy_(torch.tensor([-1.0, 2.0]))
        for layer in (second, output):
            layer.weight.copy_(torch.eye(2))
            layer.bias.zero_()

        for training in (False, True):
            net.train(training)
            expected = torch.tensor([-1.0, 2.0]).expand(*obs.shape[:-1], 2)
            torch.random.default_generator.manual_seed(31)
            for _ in range(2):
                if layer_norm:
                    expected = torch.nn.functional.layer_norm(expected, (2,))
                expected = torch.nn.functional.dropout(expected.tanh(), p=0.5, training=training)
            torch.random.default_generator.manual_seed(31)
            if config.memory.type == "lstm":
                actual, _ = net(obs, net.initial_hidden(4, obs.device))
            else:
                actual = net(obs)
            torch.testing.assert_close(actual, expected)
