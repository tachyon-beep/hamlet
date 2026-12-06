import pytest
from pydantic import TypeAdapter, ValidationError

from townlet.config.drive_as_code import IntrinsicStrategyConfig


@pytest.mark.parametrize("field", ["base_weight", "apply_modifiers", "scope", "initial_weight"])
def test_none_refuses_curiosity_fields(field):
    with pytest.raises(ValidationError, match="Extra inputs"):
        TypeAdapter(IntrinsicStrategyConfig).validate_python({"strategy": "none", field: 0})


@pytest.mark.parametrize("field", ["scope", "initial_weight", "rnd_config"])
def test_rnd_requires_each_selected_parameter(field):
    payload = {
        "strategy": "rnd",
        "base_weight": 0.2,
        "apply_modifiers": [],
        "scope": "shared",
        "initial_weight": 0.3,
        "rnd_config": {"feature_dim": 3, "learning_rate": 0.002, "predictor_batch_size": 2},
    }
    del payload[field]
    with pytest.raises(ValidationError, match=f"{field}.*\\n.*Field required"):
        TypeAdapter(IntrinsicStrategyConfig).validate_python(payload)


@pytest.mark.parametrize(
    "field,value",
    [("threshold", 0.0), ("decay_rate", 1.0), ("survival_window", 1), ("min_survival_fraction", 1.0), ("min_weight", 1.01)],
)
def test_adaptive_declaration_uses_live_annealing_bounds(field, value):
    from tests.test_townlet._fixtures.curiosity import declare_intrinsic

    declaration = declare_intrinsic("adaptive_rnd", scope="shared").model_dump()
    declaration["adaptive_config"][field] = value
    with pytest.raises(ValidationError, match=field):
        TypeAdapter(IntrinsicStrategyConfig).validate_python(declaration)


@pytest.mark.parametrize("strategy,unselected", [("rnd", "adaptive_config"), ("icm", "rnd_config"), ("count_based", "icm_config")])
def test_intrinsic_variant_refuses_unselected_provider_block(strategy, unselected):
    from tests.test_townlet._fixtures.curiosity import declare_intrinsic

    declaration = declare_intrinsic(strategy, scope="shared").model_dump()
    declaration[unselected] = {}
    with pytest.raises(ValidationError, match=unselected):
        TypeAdapter(IntrinsicStrategyConfig).validate_python(declaration)
