"""Tests for brain configuration DTOs."""

import pytest
from pydantic import ValidationError

from tests.test_townlet._fixtures.brain_configs import flat_brain
from tests.test_townlet._fixtures.declaration_docs import yaml_document
from townlet.config.brain_config import BrainConfig, DuelingStreamConfig, FlatMLPConfig, QHeadConfig
from townlet.config.learner_config import (
    AdamConfig,
    ConstantScheduleConfig,
    CosineScheduleConfig,
    ExponentialScheduleConfig,
    HuberLossConfig,
    MSELossConfig,
    RMSpropConfig,
    SGDConfig,
    StepDecayScheduleConfig,
)
from townlet.identity import identity


def _brain(**slots):
    declaration = flat_brain(hidden=[8], activation="relu", dropout=0.0, layer_norm=False).model_dump()
    return BrainConfig.model_validate({**declaration, **slots})


def test_feedforward_config_valid():
    """FlatMLPConfig accepts valid parameters."""
    config = FlatMLPConfig(
        type="flat_mlp",
        hidden=[256, 128],
        activation="relu",
        dropout=0.0,
        layer_norm=True,
    )
    assert config.hidden == [256, 128]
    assert config.activation == "relu"
    assert config.dropout == 0.0
    assert config.layer_norm is True


def test_feedforward_config_accepts_empty_layers():
    """With no hidden layer the head reads the observation itself."""
    config = _brain(encoder={"type": "flat_mlp", "hidden": []}).encoder
    assert config.model_dump() == {"type": "flat_mlp", "hidden": []}


def test_feedforward_config_rejects_invalid_activation():
    """FlatMLPConfig rejects unsupported activation functions."""
    with pytest.raises(ValidationError) as exc_info:
        FlatMLPConfig(
            type="flat_mlp",
            hidden=[128],
            activation="invalid",
            dropout=0.0,
            layer_norm=False,
        )
    assert "activation" in str(exc_info.value)


def test_feedforward_config_rejects_negative_dropout():
    """FlatMLPConfig rejects dropout < 0."""
    with pytest.raises(ValidationError) as exc_info:
        FlatMLPConfig(
            type="flat_mlp",
            hidden=[128],
            activation="relu",
            dropout=-0.1,
            layer_norm=False,
        )
    assert "dropout" in str(exc_info.value)


def test_feedforward_config_rejects_dropout_gte_1():
    """FlatMLPConfig rejects dropout >= 1.0."""
    with pytest.raises(ValidationError) as exc_info:
        FlatMLPConfig(
            type="flat_mlp",
            hidden=[128],
            activation="relu",
            dropout=1.0,
            layer_norm=False,
        )
    assert "dropout" in str(exc_info.value)


_STACKS = pytest.mark.parametrize("slot,kind", [("encoder", "flat_mlp"), ("head", "q")])
_SETTINGS = {"activation": "gelu", "layer_norm": False, "dropout": 0.0}


def _stack_errors(slot, kind, **fields):
    with pytest.raises(ValidationError) as exc:
        _brain(**{slot: {"type": kind, **fields}})
    errors = exc.value.errors()
    assert all(error["loc"][:2] == (slot, kind) for error in errors)
    return {(error["loc"][3:], error["type"]) for error in errors}


@_STACKS
def test_a_stack_with_layers_requires_every_setting(slot, kind):
    assert _stack_errors(slot, kind, hidden=[8]) == {((name,), "missing") for name in _SETTINGS}


@_STACKS
@pytest.mark.parametrize("given", [["activation"], ["layer_norm"], ["dropout"], list(_SETTINGS)], ids=",".join)
def test_a_stack_without_layers_refuses_every_setting(slot, kind, given):
    errors = _stack_errors(slot, kind, hidden=[], **{name: _SETTINGS[name] for name in given})
    assert errors == {((name,), "extra_forbidden") for name in given}


@_STACKS
@pytest.mark.parametrize(
    "fields,expected",
    [
        ({}, (("hidden",), "missing")),
        (_SETTINGS, (("hidden",), "missing")),
        ({"hidden": 64}, (("hidden",), "list_type")),
        ({"hidden": None}, (("hidden",), "list_type")),
        ({"hidden": 64, **_SETTINGS}, (("hidden",), "list_type")),
        ({"hidden": ["64"], **_SETTINGS}, (("hidden", 0), "int_type")),
        ({"hidden": [], "width": 8}, (("width",), "extra_forbidden")),
        ({"hidden": [8], "width": 8, **_SETTINGS}, (("width",), "extra_forbidden")),
    ],
)
def test_a_malformed_stack_gives_one_error(slot, kind, fields, expected):
    assert _stack_errors(slot, kind, **fields) == {expected}


@pytest.mark.parametrize(
    "field,value",
    [
        ("activation", "sigmoid"),
        ("layer_norm", "sometimes"),
        ("dropout", -0.1),
        ("dropout", 1.0),
        ("dropout", float("nan")),
        ("dropout", float("inf")),
    ],
)
def test_q_head_refuses_invalid_layer_settings(field, value):
    data = {"type": "q", "hidden": [8], "activation": "gelu", "layer_norm": False, "dropout": 0.25}
    data[field] = value
    with pytest.raises(ValidationError) as exc:
        QHeadConfig.model_validate(data)
    assert [error["loc"] for error in exc.value.errors()] == [(field,)]


def test_optimizer_config_adam():
    """OptimizerConfig accepts Adam configuration."""
    config = AdamConfig(
        type="adam",
        learning_rate=0.001,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.0,
        schedule=ConstantScheduleConfig(type="constant"),
    )
    assert config.type == "adam"


def test_optimizer_config_sgd():
    """OptimizerConfig accepts SGD configuration."""
    config = SGDConfig(
        type="sgd",
        learning_rate=0.001,
        sgd_momentum=0.9,
        sgd_nesterov=True,
        weight_decay=0.0,
        schedule=ConstantScheduleConfig(type="constant"),
    )
    assert config.type == "sgd"
    assert config.sgd_momentum == 0.9


def test_loss_config_mse():
    """LossConfig accepts MSE loss."""
    config = MSELossConfig(type="mse")
    assert config.type == "mse"


def test_loss_config_huber():
    """LossConfig accepts Huber loss with delta."""
    config = HuberLossConfig(type="huber", huber_delta=1.0)
    assert config.type == "huber"
    assert config.huber_delta == 1.0


def test_loss_config_rejects_negative_huber_delta():
    """LossConfig rejects negative huber_delta."""
    with pytest.raises(ValidationError) as exc_info:
        HuberLossConfig(type="huber", huber_delta=-1.0)
    assert "huber_delta" in str(exc_info.value)


@pytest.mark.parametrize("slot", ["reward", "encoder", "memory", "head"])
def test_brain_requires_each_slot(slot):
    declaration = flat_brain(hidden=[8], activation="relu", dropout=0.0, layer_norm=False).model_dump()
    del declaration[slot]
    with pytest.raises(ValidationError) as exc:
        BrainConfig.model_validate(declaration)
    assert [(error["loc"], error["type"]) for error in exc.value.errors()] == [((slot,), "missing")]


def test_removed_architecture_and_unselected_slot_fields_refuse():
    declaration = flat_brain(hidden=[8], activation="relu", dropout=0.0, layer_norm=False).model_dump()
    for mutation, expected in (
        ({"architecture": {"type": "feedforward"}}, ("architecture",)),
        ({"memory": {"type": "none", "hidden_size": 32}}, ("memory", "none", "hidden_size")),
    ):
        with pytest.raises(ValidationError) as exc:
            BrainConfig.model_validate({**declaration, **mutation})
        assert exc.value.errors()[0]["loc"] == expected


def test_load_brain_config_valid(tmp_path):
    """load_brain_config loads valid brain.yaml."""
    brain_yaml = tmp_path / "brain.yaml"
    brain_yaml.write_text("""
brain:
  reward: reward
  description: "Test feedforward network"

  encoder:
    type: flat_mlp
    hidden:
    - 128
    - 64
    activation: relu
    dropout: 0.0
    layer_norm: true
  memory:
    type: none
  head:
    type: q
    hidden: []


""")

    config = BrainConfig.model_validate(yaml_document(tmp_path / "brain.yaml")["brain"])
    assert "version" not in config.model_dump()
    assert config.encoder.hidden == [128, 64]


def test_brain_identity_tracks_slots_but_not_prose():
    head = {"type": "q", "hidden": [8], "activation": "relu", "layer_norm": True, "dropout": 0.0}
    config = flat_brain(hidden=[128, 64], activation="relu", dropout=0.0, layer_norm=True, head=head)
    digest = identity(config)
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    assert digest == identity(config.model_copy(update={"description": "different"}))
    for setting in ({"hidden": [9]}, {"activation": "elu"}, {"layer_norm": False}, {"dropout": 0.25}):
        assert digest != identity(config.model_copy(update={"head": config.head.model_copy(update=setting)}))


def test_brain_refuses_parameters_declared_in_learner(tmp_path):
    """gamma, target cadence, Double DQN, learning rate and capacity have one home: learner.yaml."""
    import yaml

    base = {
        "reward": "reward",
        "description": "one declared home",
        "encoder": {"type": "flat_mlp", "hidden": [8], "activation": "relu", "dropout": 0.0, "layer_norm": False},
        "memory": {"type": "none"},
        "head": {"type": "q", "hidden": []},
    }
    BrainConfig.model_validate(base)
    for section, extra in (
        ("algorithm", {"type": "dqn", "gamma": 0.99, "target_sync_updates": 100, "double": True}),
        ("optimizer", {"type": "adam", "learning_rate": 0.001}),
        ("loss", {"type": "mse"}),
        ("replay", {"prioritized": False, "capacity": 1000}),
    ):
        (tmp_path / "brain.yaml").write_text(yaml.safe_dump({"brain": {**base, section: extra}}))
        with pytest.raises(ValueError, match="Extra inputs are not permitted"):
            BrainConfig.model_validate(yaml_document(tmp_path / "brain.yaml")["brain"])


def test_zero_width_hidden_layer_is_refused():
    with pytest.raises(ValidationError, match="hidden"):
        FlatMLPConfig(type="flat_mlp", hidden=[8, 0], activation="relu", dropout=0.0, layer_norm=False)
    with pytest.raises(ValidationError, match="hidden"):
        DuelingStreamConfig(hidden=[0], activation="relu")
    with pytest.raises(ValidationError, match="hidden"):
        QHeadConfig(type="q", hidden=[0], activation="relu", layer_norm=True, dropout=0.0)


def test_optimizer_config_adam_requires_adam_params():
    """OptimizerConfig type=adam requires adam_beta1, adam_beta2, adam_eps."""
    with pytest.raises(ValidationError) as exc_info:
        AdamConfig(
            type="adam",
            learning_rate=0.001,
            weight_decay=0.0,
            schedule=ConstantScheduleConfig(type="constant"),
            # Missing adam_beta1, adam_beta2, adam_eps!
        )
    error_str = str(exc_info.value)
    assert "adam_beta1" in error_str or "adam parameters required" in error_str.lower()


def test_optimizer_config_sgd_requires_sgd_params():
    """OptimizerConfig type=sgd requires sgd_momentum and sgd_nesterov."""
    with pytest.raises(ValidationError) as exc_info:
        SGDConfig(
            type="sgd",
            learning_rate=0.001,
            weight_decay=0.0,
            schedule=ConstantScheduleConfig(type="constant"),
            # Missing sgd_momentum and sgd_nesterov!
        )
    error_str = str(exc_info.value)
    assert "sgd_momentum" in error_str or "sgd parameters required" in error_str.lower()


def test_optimizer_config_rmsprop_requires_rmsprop_params():
    """OptimizerConfig type=rmsprop requires rmsprop_alpha and rmsprop_eps."""
    with pytest.raises(ValidationError) as exc_info:
        RMSpropConfig(
            type="rmsprop",
            learning_rate=0.001,
            weight_decay=0.0,
            schedule=ConstantScheduleConfig(type="constant"),
            # Missing rmsprop_alpha and rmsprop_eps!
        )
    error_str = str(exc_info.value)
    assert "rmsprop_alpha" in error_str or "rmsprop parameters required" in error_str.lower()


# TASK-005 Phase 2: Recurrent network configuration tests


def test_lstm_config_valid():
    """LSTMConfig accepts valid LSTM parameters."""
    from townlet.config.brain_config import LSTMConfig

    config = LSTMConfig(
        type="lstm",
        hidden_size=256,
        num_layers=1,
        dropout=0.0,
    )
    assert config.hidden_size == 256
    assert config.num_layers == 1


def test_lstm_config_rejects_zero_hidden_size():
    """LSTMConfig rejects hidden_size=0."""
    from townlet.config.brain_config import LSTMConfig

    with pytest.raises(ValidationError) as exc_info:
        LSTMConfig(
            type="lstm",
            hidden_size=0,
            num_layers=1,
            dropout=0.0,
        )
    assert "hidden_size" in str(exc_info.value)


# TASK-005 Phase 2: Learning rate schedule configuration tests


def test_schedule_config_constant():
    """ScheduleConfig accepts constant (no schedule)."""
    config = ConstantScheduleConfig(type="constant")
    assert config.type == "constant"


def test_schedule_config_step_decay():
    """ScheduleConfig accepts StepLR parameters."""
    config = StepDecayScheduleConfig(
        type="step_decay",
        step_size=1000,
        gamma=0.1,
    )
    assert config.type == "step_decay"
    assert config.step_size == 1000
    assert config.gamma == 0.1


def test_schedule_config_cosine():
    """ScheduleConfig accepts CosineAnnealingLR parameters."""
    config = CosineScheduleConfig(
        type="cosine",
        t_max=5000,
        eta_min=0.00001,
    )
    assert config.type == "cosine"
    assert config.t_max == 5000


def test_schedule_config_exponential():
    """ScheduleConfig accepts ExponentialLR parameters."""
    config = ExponentialScheduleConfig(
        type="exponential",
        gamma=0.9999,
    )
    assert config.type == "exponential"
    assert config.gamma == 0.9999


def test_schedule_config_requires_params_for_step_decay():
    """ScheduleConfig validates step_decay requires step_size and gamma."""
    # Valid step_decay needs both params (will validate in model_validator)
    config = StepDecayScheduleConfig(
        type="step_decay",
        step_size=100,
        gamma=0.1,
    )
    assert config.step_size is not None


def test_schedule_config_rejects_step_decay_without_params():
    """ScheduleConfig rejects step_decay without required parameters."""
    with pytest.raises(ValidationError) as exc_info:
        StepDecayScheduleConfig(type="step_decay")
    assert "step_size" in str(exc_info.value) or "gamma" in str(exc_info.value)


def test_schedule_config_rejects_cosine_without_params():
    """ScheduleConfig rejects cosine without required parameters."""
    with pytest.raises(ValidationError) as exc_info:
        CosineScheduleConfig(type="cosine")
    assert "t_max" in str(exc_info.value) or "eta_min" in str(exc_info.value)


def test_schedule_config_rejects_exponential_without_params():
    """ScheduleConfig rejects exponential without required parameters."""
    with pytest.raises(ValidationError) as exc_info:
        ExponentialScheduleConfig(type="exponential")
    assert "gamma" in str(exc_info.value)
