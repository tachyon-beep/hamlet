"""Refusals and identity that moved home with the deletion of the ``bac_options`` layer.

Curiosity scope, provider parameters and annealing live in ``drive.intrinsic``; replay is a
tagged union under ``learner.replay``; evaluation and the token encoder are declared.
Each case asserts the baseline is accepted first, so a refusal cannot pass for the wrong reason.

Already covered elsewhere, so not repeated here:
- non-finite ``rnd_config.learning_rate``, ``adaptive_config.threshold`` and ``initial_weight``
  through compile: ``test_numerics.py::test_other_unbounded_behavioral_floats_are_finite``;
- an unselected provider block on a curiosity variant:
  ``unit/config/test_intrinsic_drive_variants.py::test_intrinsic_variant_refuses_unselected_provider_block``;
- each provider-parameter key moving identity: ``test_exploration_policy.py::test_each_selected_provider_parameter_changes_identity``.
"""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet._fixtures.declaration_docs import evaluation_dto, learner_dto, run_dto, yaml_document
from tests.test_townlet.helpers.config_builder import terminal_pay_terms
from townlet.config.brain_config import BrainConfig
from townlet.config.drive_config import INTRINSIC_CONFIG_ADAPTER, DriveConfig
from townlet.config.evaluation_config import EvaluationConfig
from townlet.config.exploration_policy import resolve_exploration_policy
from townlet.config.learner_config import LearnerConfig
from townlet.curriculum.static import StaticCurriculum

ROOT = Path(__file__).resolve().parents[4]
LEVEL = ROOT / "configs/test/token_set_smoke/levels/L0_test"
CURIOSITY = ("rnd", "adaptive_rnd", "icm", "count_based")
STRATEGIES = ("none", *CURIOSITY)
NON_FINITE = pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])


def _intrinsic(strategy: str, **fields) -> dict:
    return declare_intrinsic(strategy, scope="per_world", **fields).model_dump()


def _drive(intrinsic: dict) -> dict:
    return {
        "extrinsic": [{"id": "alive", "kind": "step", "when": "true", "value": "1.0 * energy"}, *terminal_pay_terms(LEVEL)],
        "intrinsic": intrinsic,
        "shaping": [],
    }


def _training(**exploration) -> dict:
    data = learner_dto(LEVEL).model_dump()
    data["behaviour"].update(exploration)
    return data


# --- 1. non-finite provider parameters --------------------------------------------------------


@NON_FINITE
@pytest.mark.parametrize(
    "strategy,block,field",
    [
        ("rnd", "rnd_config", "learning_rate"),
        ("adaptive_rnd", "rnd_config", "learning_rate"),
        ("adaptive_rnd", "adaptive_config", "decay_rate"),
        ("adaptive_rnd", "adaptive_config", "min_weight"),
        ("adaptive_rnd", "adaptive_config", "min_survival_fraction"),
        ("icm", "icm_config", "learning_rate"),
        ("icm", "icm_config", "inverse_weight"),
        ("icm", "icm_config", "forward_weight"),
        ("count_based", "count_config", "quantization_width"),
    ],
)
def test_drive_refuses_non_finite_provider_parameter(strategy, block, field, value):
    document = _drive(_intrinsic(strategy))
    DriveConfig.model_validate(document)
    document["intrinsic"][block][field] = value
    with pytest.raises(ValidationError, match=rf"{block}\.{field}\n\s+Input should be a finite number"):
        DriveConfig.model_validate(document)


# --- 2. unknown key inside the selected provider block ----------------------------------------


@pytest.mark.parametrize(
    "strategy,block",
    [
        ("rnd", "rnd_config"),
        ("adaptive_rnd", "rnd_config"),
        ("adaptive_rnd", "adaptive_config"),
        ("icm", "icm_config"),
        ("count_based", "count_config"),
    ],
)
def test_drive_refuses_unknown_key_in_selected_provider_block(strategy, block):
    document = _drive(_intrinsic(strategy))
    DriveConfig.model_validate(document)
    document["intrinsic"][block]["max_pending_rows"] = 32
    with pytest.raises(ValidationError, match=rf"{block}\.max_pending_rows\n\s+Extra inputs are not permitted"):
        DriveConfig.model_validate(document)


# --- 3. intrinsic DTO -------------------------------------------------------------------------


@pytest.mark.parametrize("base_weight", [-0.1, 1.5])
@pytest.mark.parametrize("strategy", CURIOSITY)
def test_base_weight_outside_unit_interval_refused(strategy, base_weight):
    document = _intrinsic(strategy)
    document["base_weight"] = base_weight
    bound = "greater than or equal to 0" if base_weight < 0 else "less than or equal to 1"
    with pytest.raises(ValidationError, match=rf"base_weight\n\s+Input should be {bound}"):
        INTRINSIC_CONFIG_ADAPTER.validate_python(document)


@pytest.mark.parametrize("strategy", ["random_network", "adaptive", "RND", ""])
def test_unknown_intrinsic_strategy_refused(strategy):
    document = _intrinsic("rnd")
    document["strategy"] = strategy
    with pytest.raises(ValidationError, match=rf"Input tag '{strategy}' found using 'strategy' does not match"):
        INTRINSIC_CONFIG_ADAPTER.validate_python(document)


@pytest.mark.parametrize("strategy", CURIOSITY)
def test_curiosity_variant_requires_weight(strategy):
    document = _intrinsic(strategy)
    del document["weight"]
    with pytest.raises(ValidationError, match=r"weight\n\s+Field required"):
        INTRINSIC_CONFIG_ADAPTER.validate_python(document)


@pytest.mark.parametrize("extra", ["provider_parameter_source", "max_steps_per_episode", "apply_modifiers"])
@pytest.mark.parametrize("strategy", CURIOSITY)
def test_curiosity_variant_refuses_extra_top_level_field(strategy, extra):
    document = _intrinsic(strategy)
    INTRINSIC_CONFIG_ADAPTER.validate_python(document)
    document[extra] = 1
    with pytest.raises(ValidationError, match=rf"{strategy}\.{extra}\n\s+Extra inputs are not permitted"):
        INTRINSIC_CONFIG_ADAPTER.validate_python(document)


# --- 4. exploration policy identity -----------------------------------------------------------

BASE_EPSILON = {"start": 0.9, "end": 0.05, "decay": 0.99}


def _policy(intrinsic: dict, training: dict, *, time_limit: int | None = None):
    return resolve_exploration_policy(
        INTRINSIC_CONFIG_ADAPTER.validate_python(intrinsic),
        behaviour=LearnerConfig.model_validate(training).behaviour,
        worlds=run_dto(LEVEL).identity.worlds,
        max_episode_length=(
            yaml_document(LEVEL / "curriculum.yaml")["curriculum"]["episode"]["time_limit"] if time_limit is None else time_limit
        ),
    )


@pytest.mark.parametrize("field,value", [("start", 0.8), ("end", 0.1), ("decay", 0.98)])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_epsilon_schedule_moves_identity(strategy, field, value):
    intrinsic = _intrinsic(strategy)
    before = _policy(intrinsic, _training(**BASE_EPSILON))
    after = _policy(intrinsic, _training(**{**BASE_EPSILON, field: value}))
    assert getattr(after, f"epsilon_{field}") == value != getattr(before, f"epsilon_{field}")
    assert after.policy_identity != before.policy_identity


@pytest.mark.parametrize(
    "field,value",
    [("initial_weight", 0.7), ("base_weight", 0.2), ("weight", "where(energy >= 0.2, 1.0, 0.0)")],
)
@pytest.mark.parametrize("strategy", CURIOSITY)
def test_drive_weights_and_modifiers_move_identity(strategy, field, value):
    training = _training(**BASE_EPSILON)
    intrinsic = _intrinsic(strategy)
    changed = {**deepcopy(intrinsic), field: value}
    before, after = _policy(intrinsic, training), _policy(changed, training)
    assert after.to_dict()["authored_parameters"]["drive_intrinsic"][field] == value
    assert before.to_dict()["authored_parameters"]["drive_intrinsic"][field] != value
    assert after.policy_identity != before.policy_identity


@pytest.mark.parametrize(
    "strategy,moves",
    [("adaptive_rnd", True), ("rnd", False), ("icm", False), ("count_based", False), ("none", False)],
)
def test_episode_horizon_moves_identity_only_for_adaptive_annealing(strategy, moves):
    intrinsic = _intrinsic(strategy)
    learner = _training(**BASE_EPSILON)
    before = _policy(intrinsic, learner, time_limit=500)
    after = _policy(intrinsic, learner, time_limit=1000)
    assert (before.max_episode_length, after.max_episode_length) == (500, 1000)
    assert (after.policy_identity != before.policy_identity) is moves


def test_zero_initial_weight_adaptive_rnd_is_not_none():
    training = _training(**BASE_EPSILON)
    silent = _policy(_intrinsic("adaptive_rnd", initial_weight=0.0), training)
    none = _policy(_intrinsic("none"), training)
    assert silent.initial_intrinsic_weight == none.initial_intrinsic_weight == 0.0
    assert silent.policy_identity != none.policy_identity


# --- 5. replay priority exponent --------------------------------------------------------------


def _prioritized(kind: str, alpha: float) -> dict:
    replay = dict(
        type=kind,
        capacity=64,
        batch_size=4,
        min_size=8,
        priority_alpha=alpha,
        priority_beta=0.4,
        priority_beta_annealing=True,
        sampling_mode="successive_without_replacement",
    )
    if kind == "sequential_prioritized":
        replay.update(
            sequence_mode="fixed_full",
            retention_mode="whole_episode",
            sequence_objective={"type": "anchor_transition"},
        )
    return replay


@pytest.mark.parametrize("alpha", [-0.1, 1.5, float("nan"), float("inf")])
@pytest.mark.parametrize("kind", ["prioritized", "sequential_prioritized"])
def test_priority_alpha_out_of_range_refused(kind, alpha):
    training = _training()
    training["replay"] = _prioritized(kind, 0.6)
    LearnerConfig.model_validate(training)
    training["replay"] = _prioritized(kind, alpha)
    with pytest.raises(ValidationError, match=rf"replay\.{kind}\.priority_alpha\n\s+Input should be"):
        LearnerConfig.model_validate(training)


# --- 6. curriculum population size ------------------------------------------------------------


@pytest.mark.parametrize("receiver_size", [1, 3])
def test_curriculum_load_state_refuses_population_size_mismatch(receiver_size):
    source = StaticCurriculum()
    source.initialize_population(2)
    state = source.checkpoint_state()
    same = StaticCurriculum()
    same.initialize_population(2)
    same.load_state(deepcopy(state))
    receiver = StaticCurriculum()
    receiver.initialize_population(receiver_size)
    before = receiver.checkpoint_state()
    with pytest.raises(ValueError, match="population mismatch"):
        receiver.load_state(deepcopy(state))
    assert receiver.checkpoint_state() == before
    assert receiver.num_agents == receiver_size


# --- 7. token encoder declaration -------------------------------------------------------------

TOKEN_BRAINS = pytest.mark.parametrize(
    "pack,family",
    [("test/token_set_smoke", "token_set"), ("test/bac_remediation/recurrent", "recurrent")],
)


def _brain(pack: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / pack / "brain.yaml").read_text())["brain"]


@TOKEN_BRAINS
def test_interaction_mlp_hidden_width_zero_refused(pack, family):
    declaration = _brain(pack)
    declaration["encoder"]["row_encoder"] = {"mode": "interaction_mlp", "hidden_width": 1}
    BrainConfig.model_validate(declaration)
    declaration["encoder"]["row_encoder"]["hidden_width"] = 0
    with pytest.raises(ValidationError, match=r"interaction_mlp\.hidden_width\n\s+Input should be greater than 0"):
        BrainConfig.model_validate(declaration)


@pytest.mark.parametrize("key", ["obs_dim", "action_dim", "token_types", "capacity", "hidden_dim", "type"])
@pytest.mark.parametrize("mode", ["linear", "interaction_mlp"])
@TOKEN_BRAINS
def test_encoder_geometry_is_compiler_owned(pack, family, mode, key):
    declaration = _brain(pack)
    encoder = {"mode": mode, **({"hidden_width": 4} if mode == "interaction_mlp" else {})}
    declaration["encoder"]["row_encoder"] = encoder
    if mode == "linear" and declaration["encoder"]["aggregator"]["type"] == "mean":
        # A learned slot identity is refused under linear + mean; this test is about the row encoder's keys.
        declaration["encoder"]["slot_identity"] = "none"
    BrainConfig.model_validate(declaration)
    encoder[key] = 4
    with pytest.raises(ValidationError, match=rf"row_encoder\.{mode}\.{key}\n\s+Extra inputs are not permitted"):
        BrainConfig.model_validate(declaration)


# --- 8. evaluation declaration ----------------------------------------------------------------


def _evaluation() -> dict:
    return evaluation_dto(LEVEL).model_dump()


@pytest.mark.parametrize(
    "epsilon,reason",
    [
        (float("nan"), "finite number"),
        (float("inf"), "finite number"),
        (-0.1, "greater than or equal to 0"),
        (1.5, "less than or equal to 1"),
    ],
    ids=["nan", "inf", "negative", "above-one"],
)
def test_evaluation_epsilon_must_be_a_finite_probability(epsilon, reason):
    declaration = _evaluation()
    EvaluationConfig.model_validate(declaration)
    declaration["epsilon"] = epsilon
    with pytest.raises(ValidationError, match=rf"epsilon\n\s+Input should be (a )?{reason}"):
        EvaluationConfig.model_validate(declaration)


@pytest.mark.parametrize("field", sorted(EvaluationConfig.model_fields))
def test_evaluation_requires_every_field(field):
    declaration = _evaluation()
    EvaluationConfig.model_validate(declaration)
    del declaration[field]
    with pytest.raises(ValidationError, match=rf"{field}\n\s+Field required"):
        EvaluationConfig.model_validate(declaration)
    with pytest.raises(ValidationError, match=rf"{field}\n\s+Field required"):
        EvaluationConfig.model_validate(declaration)
