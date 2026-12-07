"""The drive declaration: authored extrinsic and shaping terms plus the intrinsic strategy.

Parse-time contract only; every name, type and terminal reference is checked when the compiler
lowers the drive (``tests/test_townlet/integration/test_drive_refusals.py``).
"""

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from townlet.config.drive_config import (
    AdaptiveAnnealingConfig,
    DriveConfig,
    IntrinsicStrategyConfig,
    PotentialTerm,
    RndProviderConfig,
    StepTerm,
    TerminalTerm,
)
from townlet.universe.declarations import DeclarationLoader

_NONE = {"strategy": "none"}
_ALIVE = {"id": "alive", "kind": "step", "when": "true", "value": "0.01 + 0.5 * bar.energy"}


@pytest.mark.parametrize(
    ("model", "values"),
    [
        (RndProviderConfig, {"feature_dim": 128, "learning_rate": 0.001, "predictor_batch_size": 32}),
        (
            AdaptiveAnnealingConfig,
            {"threshold": 100.0, "decay_rate": 0.99, "min_weight": 0.01, "min_survival_fraction": 0.4, "survival_window": 10},
        ),
    ],
)
def test_provider_block_requires_every_field(model, values):
    assert model.model_validate(values).model_dump() == values
    for missing in values:
        with pytest.raises(ValidationError, match=missing):
            model.model_validate({key: value for key, value in values.items() if key != missing})


@pytest.mark.parametrize("strategy", ["none", "rnd", "adaptive_rnd", "count_based", "icm"])
def test_selected_intrinsic_declaration_round_trips(strategy):
    original = declare_intrinsic(strategy, scope="shared")
    assert TypeAdapter(IntrinsicStrategyConfig).validate_python(original.model_dump()) == original


class TestTerms:
    def test_step_and_terminal_terms_parse_by_kind(self):
        drive = DriveConfig.model_validate(
            {
                "extrinsic": [_ALIVE, {"id": "arrived", "kind": "terminal", "terminal": "goal", "when": "true", "value": "1.0"}],
                "shaping": [{"id": "slept", "kind": "step", "when": 'completed("SLEEP")', "value": "0.1"}],
                "intrinsic": _NONE,
            }
        )
        assert [type(term) for term in drive.extrinsic] == [StepTerm, TerminalTerm]
        assert drive.extrinsic[1].terminal == "goal"
        assert isinstance(drive.shaping[0], StepTerm)

    def test_lists_may_be_empty(self):
        assert DriveConfig.model_validate({"extrinsic": [], "shaping": [], "intrinsic": _NONE}).extrinsic == []

    @pytest.mark.parametrize("section", ["extrinsic", "shaping", "intrinsic"])
    def test_every_section_is_required(self, section):
        document = {"extrinsic": [_ALIVE], "shaping": [], "intrinsic": _NONE}
        del document[section]
        with pytest.raises(ValidationError, match=f"{section}\\n\\s+Field required"):
            DriveConfig.model_validate(document)

    @pytest.mark.parametrize("field", ["id", "kind", "when", "value"])
    def test_every_step_field_is_required(self, field):
        term = {key: value for key, value in _ALIVE.items() if key != field}
        with pytest.raises(ValidationError):
            DriveConfig.model_validate({"extrinsic": [term], "shaping": [], "intrinsic": _NONE})

    def test_terminal_term_requires_its_terminal(self):
        term = {"id": "arrived", "kind": "terminal", "when": "true", "value": "1.0"}
        with pytest.raises(ValidationError, match="terminal\\n\\s+Field required"):
            DriveConfig.model_validate({"extrinsic": [term], "shaping": [], "intrinsic": _NONE})

    def test_step_term_refuses_a_terminal(self):
        with pytest.raises(ValidationError, match="Extra inputs"):
            DriveConfig.model_validate({"extrinsic": [{**_ALIVE, "terminal": "goal"}], "shaping": [], "intrinsic": _NONE})

    @pytest.mark.parametrize("kind", ["on_step", "terminal_reward", "Potential"])
    def test_unknown_kind_refuses(self, kind):
        term = {"id": "toward_goal", "kind": kind, "value": '-distance_to_affordance("GOAL")'}
        with pytest.raises(ValidationError, match="does not match any of the expected tags: 'step', 'terminal', 'potential'"):
            DriveConfig.model_validate({"extrinsic": [], "shaping": [term], "intrinsic": _NONE})


class TestPotentialTerm:
    _PHI = {"id": "toward_goal", "kind": "potential", "value": '-distance_to_affordance("GOAL")'}

    def test_potential_is_a_shaping_term(self):
        drive = DriveConfig.model_validate({"extrinsic": [_ALIVE], "shaping": [self._PHI], "intrinsic": _NONE})
        assert drive.shaping == [PotentialTerm(kind="potential", id="toward_goal", value='-distance_to_affordance("GOAL")')]

    def test_potential_in_extrinsic_is_refused_by_the_union(self):
        with pytest.raises(
            ValidationError, match="Input tag 'potential' found using 'kind' does not match any of the expected tags: 'step', 'terminal'"
        ):
            DriveConfig.model_validate({"extrinsic": [self._PHI], "shaping": [], "intrinsic": _NONE})

    @pytest.mark.parametrize("when", ["true", "bar.energy > 0.5"])
    def test_potential_has_no_when(self, when):
        """Even `when: 'true'`: a gate belongs inside Phi, which stays a function of state."""
        with pytest.raises(ValidationError, match="a potential term has no `when`"):
            DriveConfig.model_validate({"extrinsic": [], "shaping": [{**self._PHI, "when": when}], "intrinsic": _NONE})

    @pytest.mark.parametrize("field", ["id", "value"])
    def test_every_potential_field_is_required(self, field):
        term = {key: value for key, value in self._PHI.items() if key != field}
        with pytest.raises(ValidationError, match=f"{field}\\n\\s+Field required"):
            DriveConfig.model_validate({"extrinsic": [], "shaping": [term], "intrinsic": _NONE})

    @pytest.mark.parametrize("extra", [{"terminal": "goal"}, {"gamma": 0.9}])
    def test_potential_refuses_other_fields(self, extra):
        """The drive never names gamma: the compiler binds the level learner's."""
        with pytest.raises(ValidationError, match="Extra inputs"):
            DriveConfig.model_validate({"extrinsic": [], "shaping": [{**self._PHI, **extra}], "intrinsic": _NONE})

    def test_potential_value_is_text(self):
        with pytest.raises(ValidationError, match="valid string"):
            DriveConfig.model_validate({"extrinsic": [], "shaping": [{**self._PHI, "value": 1.0}], "intrinsic": _NONE})

    @pytest.mark.parametrize("term_id", ["1st", "has-dash", "has space", ""])
    def test_term_id_is_an_identifier(self, term_id):
        with pytest.raises(ValidationError, match="pattern"):
            DriveConfig.model_validate({"extrinsic": [{**_ALIVE, "id": term_id}], "shaping": [], "intrinsic": _NONE})

    @pytest.mark.parametrize("field", ["when", "value"])
    def test_expression_fields_are_text(self, field):
        """A bare YAML number or boolean is not an expression: quote it."""
        with pytest.raises(ValidationError, match="valid string"):
            DriveConfig.model_validate({"extrinsic": [{**_ALIVE, field: 1.0}], "shaping": [], "intrinsic": _NONE})

    def test_bare_on_key_cannot_reach_the_declaration(self):
        """The discriminator is `kind`: YAML 1.1 loads a bare `on:` key as the boolean True."""
        loaded = yaml.load("{id: a, on: step, when: 'true', value: '1.0'}", Loader=DeclarationLoader)
        assert True in loaded and "on" not in loaded
        with pytest.raises(ValidationError):
            DriveConfig.model_validate({"extrinsic": [loaded], "shaping": [], "intrinsic": _NONE})


class TestOldShapeRefuses:
    def test_strategy_mapping_extrinsic_refuses(self):
        old = {
            "modifiers": {},
            "extrinsic": {"type": "multiplicative", "base": 1.0, "bars": ["energy"], "apply_modifiers": []},
            "intrinsic": _NONE,
            "shaping": [],
        }
        with pytest.raises(ValidationError) as excinfo:
            DriveConfig.model_validate(old)
        text = str(excinfo.value)
        assert "modifiers\n  Extra inputs are not permitted" in text
        assert "extrinsic\n  Input should be a valid list" in text

    @pytest.mark.parametrize(
        "field,value",
        [("terminal_rewards", [{"terminal": "goal", "value": "1.0"}]), ("composition", {"normalize": False, "clip": None})],
    )
    def test_deleted_drive_fields_refuse(self, field, value):
        with pytest.raises(ValidationError, match=f"{field}\\n\\s+Extra inputs"):
            DriveConfig.model_validate({"extrinsic": [], "shaping": [], "intrinsic": _NONE, field: value})

    def test_old_shaping_type_refuses(self):
        old = {"type": "completion_bonus", "weight": 0.1, "affordance": "SLEEP"}
        with pytest.raises(ValidationError, match="Unable to extract tag using discriminator 'kind'"):
            DriveConfig.model_validate({"extrinsic": [], "shaping": [old], "intrinsic": _NONE})

    def test_apply_modifiers_refuses_on_curiosity(self):
        declaration = declare_intrinsic("rnd", scope="shared").model_dump()
        declaration["apply_modifiers"] = []
        with pytest.raises(ValidationError, match="apply_modifiers\\n\\s+Extra inputs"):
            TypeAdapter(IntrinsicStrategyConfig).validate_python(declaration)


def test_curiosity_requires_its_weight():
    declaration = declare_intrinsic("rnd", scope="shared").model_dump()
    del declaration["weight"]
    with pytest.raises(ValidationError, match="weight\\n\\s+Field required"):
        TypeAdapter(IntrinsicStrategyConfig).validate_python(declaration)


def test_count_provider_options_are_not_limited_by_reward_arithmetic():
    drive = DriveConfig.model_validate(
        {
            "extrinsic": [_ALIVE],
            "intrinsic": {
                "strategy": "count_based",
                "scope": "shared",
                "initial_weight": 0.4,
                "base_weight": 0.1,
                "weight": "1.0",
                "count_config": {"quantization_width": 1e40, "max_entries": 10**40},
            },
            "shaping": [],
        }
    )
    assert drive.intrinsic.count_config.quantization_width == 1e40
    assert drive.intrinsic.count_config.max_entries == 10**40
