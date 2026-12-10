"""TokenSpec — the compiled token artifact and its pure derivations (unit 3, Task 6).

Spec: docs/design/2026-08-22-token-observation-representation-design.md §§1–2.
Most inputs are synthetic declarations; the presence-layout proof also reads a shipped level's
reset observation, because "an absent row reads 0" is a property of the live publishers.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from tests.test_townlet.helpers.token_widths import fixed_width_for
from townlet.config.effects_config import EffectScope, ReapplyPolicy
from townlet.config.interaction_type import InteractionType
from townlet.effects.affordance_identity import AffordanceMeterWrite
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import (
    _VARIABLE_TYPE_DTYPE,
    AFFORDANCE_EFFECT_ENTRY_WIDTH,
    AFFORDANCE_EFFECT_MAGNITUDE_OFFSET,
    AFFORDANCE_EFFECT_METER_OFFSET,
    AFFORDANCE_SIGNATURE_WIDTH,
    DESCRIPTOR_BLOCK_WIDTH,
    DTYPE_FLAG_WIDTH,
    DTYPE_VOCABULARY,
    EFFECT_STATIC_FEATURES,
    EFFECT_SUMMARY_K,
    LIFETIME_ONE_HOT_WIDTH,
    LIFETIME_VOCABULARY,
    MAX_POSITION_RANK,
    MEAN_CENSUS_ADVISORY,
    METER_SIGNATURE_WIDTH,
    NORMALIZATION_KIND_ONE_HOT_WIDTH,
    NORMALIZATION_PARAM_SLOTS,
    NORMALIZATION_PARAM_VECTOR_WIDTH,
    OWNER_SLOT_COORDINATE_WIDTH,
    PAYLOAD_SCHEMAS,
    RESERVED_TOKEN_TYPE_NAMES,
    SCOPE_ONE_HOT_WIDTH,
    SEMANTIC_TYPE_ONE_HOT_WIDTH,
    TOKEN_TRANSPORT_VERSION,
    TOKEN_TYPE_ROSTER,
    VALUE_BLOCK_WIDTH,
    VARIABLE_TYPE_VOCABULARY,
    EffectDeclaration,
    ExposedVariable,
    MeterDeclaration,
    SlotBinding,
    TokenContext,
    TokenIdentity,
    TokenSpec,
    TokenSpecRefusalError,
    TokenSubject,
    TokenTypeSchema,
    affordance_capacity,
    agent_capacity,
    check_indistinguishability,
    describe_variable,
    effect_capacity,
    effect_static_payload,
    effect_summary,
    item_capacity,
    mean_census_advisory,
    meter_capacity,
    meter_signature,
    normalize_declared_scalar,
    require_exposure_normalization,
    require_position_rank,
    saturate,
    self_capacity,
    static_payload_signature,
    value_block_width_used,
    variable_element_bindings,
    variable_element_capacity,
)
from townlet.universe.dto.token_spec import build_token_type as _build_token_type
from townlet.vfs.schema import NormalizationSpec, VariableDef, VariableScope
from townlet.vfs.semantic_type import SemanticType

# --------------------------------------------------------------------------- fixtures


def _minmax(lo: float = 0.0, hi: float = 1.0, clip: bool = True) -> NormalizationSpec:
    return NormalizationSpec(kind="minmax", min=lo, max=hi, clip=clip)


def _var(
    var_id: str = "world_temp",
    *,
    scope: str = "global",
    semantic_type: str = "custom",
    normalization: NormalizationSpec | None = None,
    var_type: str = "scalar",
    lifetime: str = "episode",
    default: object = 0.0,
    shape: tuple[int, ...] = (),
    owner_slot: int | None = None,
) -> ExposedVariable:
    return ExposedVariable(
        id=var_id,
        scope=scope,
        semantic_type=semantic_type,
        type=var_type,
        lifetime=lifetime,
        default=default,
        shape=shape,
        normalization=normalization if normalization is not None else _minmax(),
        owner_slot=owner_slot,
    )


def _subject(var_id: str) -> TokenSubject:
    return TokenSubject("variable", var_id, None)


def _identity(var: ExposedVariable) -> TokenIdentity:
    return TokenIdentity(var.subject, ("variable", *static_payload_signature(var, owner_capacity=None)))


def _meter(name: str = "energy", initial: float = 1.0, lo: float = 0.0, hi: float = 1.0) -> MeterDeclaration:
    return MeterDeclaration(
        name=name,
        normalization=NormalizationSpec(kind="minmax", min=lo, max=hi, clip=True),
        initial=initial,
        min=lo,
        max=hi,
        lethal_min=True,
        lethal_max=False,
        passive_depletion=0.01,
        move_depletion=0.02,
        interact_depletion=0.05,
        natural_recovery=0.0,
    )


def _static_bindings(n: int, prefix: str, *, signature_width: int | None = None) -> tuple[SlotBinding, ...]:
    del signature_width
    return tuple(SlotBinding(slot_index=i, filler_kind="static", filler_ref=f"{prefix}:{i}", scope=None) for i in range(n))


def _dynamic_bindings(n: int, prefix: str) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="dynamic", filler_ref=f"{prefix}:{i}", scope=None) for i in range(n))


def build_token_type(type_name: str, bindings: tuple[SlotBinding, ...]) -> TokenTypeSchema:
    contexts = () if type_name == "effect" else tuple((0.0,) * len(PAYLOAD_SCHEMAS[type_name]) for _ in bindings)
    return _build_token_type(
        type_name,
        bindings,
        slot_context_payloads=contexts,
        effect_catalog_contexts=(),
    )


def _token_spec(types: tuple[TokenTypeSchema, ...], *, encoding_version: str = "token-1.1") -> TokenSpec:
    return TokenSpec(
        types=types,
        position_rank=2,
        transport_version=TOKEN_TRANSPORT_VERSION,
        encoding_version=encoding_version,
    )


@dataclass(frozen=True)
class _LevelObservation:
    spec: TokenSpec
    tensor: torch.Tensor
    deployed_affordance_slots: frozenset[int]


@functools.cache
def _l0_0_reset_observation() -> _LevelObservation:
    """The reset observation of the shipped L0_0 level, two worlds, published by the live encoder."""
    level_name = "L0_0_minimal"
    universe = UniverseCompiler().compile(Path("configs/default_curriculum"), primary_level=level_name, use_cache=False)
    level = universe.get_level(level_name)
    affordance_type = level.token_spec.get_type("affordance")
    assert affordance_type is not None
    enabled = set(level.curriculum.curriculum.enabled_affordances)
    deployed = frozenset(binding.slot_index for binding in affordance_type.slot_bindings if binding.filler_ref in enabled)
    env = create_world_environment(universe, level=level_name, worlds=("w0", "w1"), device="cpu")
    observation, _ = start_manual_episode(env)
    return _LevelObservation(spec=level.token_spec, tensor=observation, deployed_affordance_slots=deployed)


def _write(meter_name: str, form: int, delta: float | None) -> AffordanceMeterWrite:
    return AffordanceMeterWrite(
        meter_name=meter_name,
        form=form,  # type: ignore[arg-type]
        delta=delta,
        stage="on_start",
        source="interaction",
        target="target",
        spawned_effect=None,
    )


# --------------------------------------------------------------------------- roster


class TestRoster:
    def test_roster_order_is_stable_and_seven_live(self):
        assert TOKEN_TYPE_ROSTER == ("self", "meter", "affordance", "agent", "item", "effect", "variable_element")
        assert set(PAYLOAD_SCHEMAS) == set(TOKEN_TYPE_ROSTER)

    def test_reserved_names_are_three_and_disjoint(self):
        assert RESERVED_TOKEN_TYPE_NAMES == frozenset({"relation", "message", "group"})
        assert not RESERVED_TOKEN_TYPE_NAMES & set(TOKEN_TYPE_ROSTER)

    @pytest.mark.parametrize("name", sorted(RESERVED_TOKEN_TYPE_NAMES))
    def test_reserved_name_refuses_instantiation(self, name: str):
        with pytest.raises(ValueError, match="reserved"):
            TokenTypeSchema(
                type_name=name,
                payload_features=("x",),
                capacity=0,
                slot_bindings=(),
                slot_context_payloads=(),
                effect_catalog_contexts=(),
            )

    def test_unknown_name_refuses(self):
        with pytest.raises(ValueError, match="closed roster"):
            TokenTypeSchema(
                type_name="raster",
                payload_features=("x",),
                capacity=0,
                slot_bindings=(),
                slot_context_payloads=(),
                effect_catalog_contexts=(),
            )

    def test_engine_constants(self):
        assert MAX_POSITION_RANK == 8
        assert VALUE_BLOCK_WIDTH == 2
        assert EFFECT_SUMMARY_K == 5
        assert MEAN_CENSUS_ADVISORY == 64


# --------------------------------------------------------------------------- descriptor block


class TestDescriptorBlock:
    def test_widths_derive_from_enums(self):
        # Per-component sizes come from the enums, never from literals; the one literal pin is
        # DESCRIPTOR_BLOCK_WIDTH below.
        assert SCOPE_ONE_HOT_WIDTH == len(VariableScope)
        assert SEMANTIC_TYPE_ONE_HOT_WIDTH == len(get_args(SemanticType)) == 2
        assert NORMALIZATION_KIND_ONE_HOT_WIDTH == len(get_args(NormalizationSpec.model_fields["kind"].annotation))
        assert NORMALIZATION_PARAM_VECTOR_WIDTH == len(NORMALIZATION_PARAM_SLOTS) + 1  # + params-absent flag
        assert DTYPE_FLAG_WIDTH == len(DTYPE_VOCABULARY)
        assert LIFETIME_ONE_HOT_WIDTH == len(get_args(VariableDef.model_fields["lifetime"].annotation))
        assert OWNER_SLOT_COORDINATE_WIDTH == 2

    def test_lifetime_and_type_vocabularies_derive_from_variable_def(self):
        assert LIFETIME_VOCABULARY == get_args(VariableDef.model_fields["lifetime"].annotation)
        assert VARIABLE_TYPE_VOCABULARY == get_args(VariableDef.model_fields["type"].annotation)
        # dtype map covers exactly VariableDef's type vocabulary and lands in DTYPE_VOCABULARY.
        assert set(_VARIABLE_TYPE_DTYPE) == set(VARIABLE_TYPE_VOCABULARY)
        assert set(_VARIABLE_TYPE_DTYPE.values()) <= set(DTYPE_VOCABULARY)

    def test_per_axis_param_list_against_multi_axis_shape_is_named_refusal(self):
        var = _var(
            "grid",
            var_type="tensor2d",
            shape=(2, 3),
            default=[[0.0] * 3] * 2,
            normalization=NormalizationSpec(kind="minmax", min=[0.0, 0.0], max=[1.0, 1.0], clip=True),
        )
        with pytest.raises(ValueError, match="normalization.min lists 2 values but the variable has 6 elements"):
            describe_variable(var, element_index=0, owner_capacity=None)

    def test_descriptor_block_width_is_pinned(self):
        # Single pin so drift is loud: 4 (scope) + 2 (semantic) + 9 + 5 + 3 + 3 + 1 (initial) + 1 (log count) + 2.
        # The scope one-hot fell 7 -> 4 when pair/message/agent_private were deleted (VFS WP15).
        assert DESCRIPTOR_BLOCK_WIDTH == 30
        assert len(PAYLOAD_SCHEMAS["variable_element"]) == (MAX_POSITION_RANK + 1) + (VALUE_BLOCK_WIDTH + 1) + DESCRIPTOR_BLOCK_WIDTH

    def test_describe_variable_has_descriptor_width_and_marks_declaration(self):
        var = _var(normalization=_minmax(0.0, 10.0), default=5.0)
        block = describe_variable(var, element_index=0, owner_capacity=None)
        assert len(block) == DESCRIPTOR_BLOCK_WIDTH
        scope_hot = block[:SCOPE_ONE_HOT_WIDTH]
        assert scope_hot[list(VariableScope).index(VariableScope.GLOBAL)] == 1.0 and sum(scope_hot) == 1.0
        # normalized declared initial = (5 - 0) / (10 - 0)
        assert block[-4] == pytest.approx(0.5)
        # element count log-scaled: log1p(1)
        assert block[-3] == pytest.approx(saturate(math.log1p(1)))
        # no owner slot -> (0, applicable 0)
        assert block[-2:] == (0.0, 0.0)

    def test_owner_slot_coordinate_applies_to_item_profile_state(self):
        var = _var("durability", scope="item", owner_slot=3)
        block = describe_variable(var, element_index=0, owner_capacity=4)
        assert block[-2:] == (pytest.approx(3 / 4), 1.0)

    def test_tensor_elements_get_per_element_initial(self):
        var = _var(
            "temps",
            var_type="tensor1d",
            shape=(3,),
            default=[0.0, 5.0, 10.0],
            normalization=NormalizationSpec(kind="minmax", min=[0.0, 0.0, 0.0], max=[10.0, 10.0, 10.0], clip=True),
        )
        initials = [describe_variable(var, element_index=i, owner_capacity=None)[-4] for i in range(3)]
        assert initials == pytest.approx([0.0, 0.5, 1.0])


# --------------------------------------------------------------------------- width rules


class TestWidthRules:
    def test_cyclical_sin_cos_is_one_token_both_lanes(self):
        spec = NormalizationSpec(kind="cyclical_sin_cos", period=24.0)
        require_exposure_normalization(_subject("day_phase"), spec)
        assert value_block_width_used(spec) == 2 == VALUE_BLOCK_WIDTH
        var = _var("day_phase", normalization=spec, default=6.0)
        assert variable_element_capacity([var]) == 1

    def test_scalar_kinds_use_lane_zero_only(self):
        assert value_block_width_used(_minmax()) == 1
        assert value_block_width_used(NormalizationSpec(kind="binary", threshold=0.5)) == 1

    def test_binary_normalization_threshold_equality_is_zero(self):
        spec = NormalizationSpec(kind="binary", threshold=0.5)

        assert normalize_declared_scalar(0.5, spec, element_index=0, element_count=1) == 0.0
        assert normalize_declared_scalar(0.5001, spec, element_index=0, element_count=1) == 1.0

    def test_one_hot_exposure_refuses(self):
        spec = NormalizationSpec(kind="one_hot", categories=4)
        with pytest.raises(ValueError, match="one_hot"):
            require_exposure_normalization(_subject("weather"), spec)

    @pytest.mark.parametrize(
        "spec",
        [
            NormalizationSpec(kind="none"),
            NormalizationSpec(kind="zscore", mean=0.0, std=1.0),
            NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=False),
            NormalizationSpec(kind="log_scaled", min=0.0, max=100.0, clip=False),
            NormalizationSpec(kind="masked_value", mask_value=-1.0, fill_value=0.0),
        ],
        ids=["none", "zscore", "unclipped_minmax", "unclipped_log", "masked_value"],
    )
    def test_unbounded_exposure_refuses(self, spec: NormalizationSpec):
        with pytest.raises(ValueError, match="bounded"):
            require_exposure_normalization(_subject("odometer"), spec)

    def test_rank_scaled_exposure_refuses_naming_the_ruling(self):
        with pytest.raises(ValueError, match="rank_scaled.*hamlet-6a6e104523"):
            require_exposure_normalization(_subject("rank"), NormalizationSpec(kind="rank_scaled"))

    def test_missing_normalization_at_exposure_refuses(self):
        with pytest.raises(ValueError, match="required at exposure"):
            require_exposure_normalization(_subject("raw"), None)

    def test_bounded_kinds_pass(self):
        require_exposure_normalization(_subject("a"), NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=True))
        require_exposure_normalization(_subject("b"), NormalizationSpec(kind="log_scaled", min=0.0, max=100.0, clip=True))
        require_exposure_normalization(_subject("c"), NormalizationSpec(kind="binary", threshold=0.5))


# --------------------------------------------------------------------------- indistinguishability


class TestIndistinguishability:
    def test_identical_signatures_refuse_naming_both_with_code_and_pair(self):
        a = _var("world_temp", default=0.3)
        b = _var("season_clock", default=0.3)
        with pytest.raises(TokenSpecRefusalError, match="world_temp.*season_clock.*permutation-invariant") as excinfo:
            check_indistinguishability([_identity(a), _identity(b)], learned_binds=True)
        refusal = excinfo.value
        assert refusal.code == "TOKEN-IDENTITY"
        assert refusal.subject == TokenSubject("variable", "season_clock", None)
        assert refusal.related == TokenSubject("variable", "world_temp", None)
        # The message names what the descriptor carries and never prescribes a behavioural change.
        message = str(refusal)
        assert "scope, semantic type, normalization kind and bounds" in message
        assert "Add a distinguishing" not in message and "initial value." not in message

    def test_one_distinguishing_parameter_passes(self):
        a = _var("world_temp", default=0.3)
        b = _var("season_clock", default=0.3, lifetime="tick")
        check_indistinguishability([_identity(a), _identity(b)], learned_binds=True)
        c = _var("season_clock", default=0.3, semantic_type="temporal")
        check_indistinguishability([_identity(a), _identity(c)], learned_binds=True)
        d = _var("season_clock", default=0.3, normalization=_minmax(0.0, 24.0))
        check_indistinguishability([_identity(a), _identity(d)], learned_binds=True)

    def test_different_declared_initial_distinguishes(self):
        a = _var("world_temp", default=0.3)
        b = _var("season_clock", default=0.7)
        check_indistinguishability([_identity(a), _identity(b)], learned_binds=True)
        assert static_payload_signature(a, owner_capacity=None) != static_payload_signature(b, owner_capacity=None)

    def test_scope_is_part_of_coordinate_space(self):
        a = _var("x", scope="global")
        b = _var("y", scope="agent")
        check_indistinguishability([_identity(a), _identity(b)], learned_binds=True)

    def test_identities_of_different_kinds_never_collide(self):
        # The kind leads the signature: an affordance and an effect cannot alias a variable.
        shared = ("payload", 1.0, 0.0)
        check_indistinguishability(
            [
                TokenIdentity(TokenSubject("affordance", "BED", None), ("affordance", *shared)),
                TokenIdentity(TokenSubject("effect", "rest", None), ("effect", *shared)),
            ],
            learned_binds=True,
        )

    def test_item_variable_subject_is_profile_qualified(self):
        var = _var("medical.durability", scope="item")
        qualified = ExposedVariable(
            var.id, var.scope, var.semantic_type, var.type, var.lifetime, var.default, var.shape, var.normalization, profile="medical"
        )
        assert qualified.subject == TokenSubject("variable", "durability", "medical")
        assert qualified.subject.display == "Item variable 'medical.durability'"
        with pytest.raises(ValueError, match="qualified by its profile"):
            ExposedVariable(
                "durability",
                var.scope,
                var.semantic_type,
                var.type,
                var.lifetime,
                var.default,
                var.shape,
                var.normalization,
                profile="medical",
            )


# --------------------------------------------------------------------------- capacity


class TestCapacity:
    def test_self_and_meter(self):
        assert self_capacity() == 1
        assert meter_capacity([_meter("energy"), _meter("health")]) == 2

    def test_affordance_from_metadata_count(self):
        assert affordance_capacity(affordance_count=14) == 14

    def test_agent_capacity_zero_without_shared_world_declaration(self):
        assert agent_capacity(declared_agents_per_world=None) == 0
        assert agent_capacity(declared_agents_per_world=1) == 0
        assert agent_capacity(declared_agents_per_world=4) == 3

    def test_item_capacity_arithmetic(self):
        assert item_capacity(max_items_in_world=1, max_items_per_agent=1, declared_agents_per_world=None) == 2
        assert item_capacity(max_items_in_world=10, max_items_per_agent=3, declared_agents_per_world=4) == 22

    def test_effect_capacity_per_scope_budget_times_denominator(self):
        budgets = {"global": 2, "agent": 3, "item": 1, "affordance": 1}
        total = effect_capacity(
            max_active_effects=budgets,
            declared_effect_count=5,
            declared_agents_per_world=None,
            item_capacity_value=2,
            affordance_capacity_value=14,
        )
        assert total == 2 * 1 + 3 * 1 + 1 * 2 + 1 * 14

    def test_effect_capacity_budget_required_when_effects_declared(self):
        with pytest.raises(ValueError, match="max_active_effects"):
            effect_capacity(
                max_active_effects=None,
                declared_effect_count=1,
                declared_agents_per_world=None,
                item_capacity_value=0,
                affordance_capacity_value=0,
            )

    def test_effect_capacity_zero_when_no_effects_declared(self):
        assert (
            effect_capacity(
                max_active_effects=None,
                declared_effect_count=0,
                declared_agents_per_world=None,
                item_capacity_value=0,
                affordance_capacity_value=0,
            )
            == 0
        )

    def test_effect_budget_must_cover_every_scope(self):
        with pytest.raises(ValueError, match="item"):
            effect_capacity(
                max_active_effects={"global": 1, "agent": 1, "affordance": 1},
                declared_effect_count=1,
                declared_agents_per_world=None,
                item_capacity_value=0,
                affordance_capacity_value=0,
            )

    def test_variable_element_capacity_sums_elements(self):
        scalar = _var("a")
        tensor = _var(
            "b",
            var_type="tensor2d",
            shape=(2, 3),
            default=[[0.0] * 3] * 2,
            normalization=NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=True),
        )
        assert variable_element_capacity([scalar, tensor]) == 1 + 6


# --------------------------------------------------------------------------- rank


class TestPositionRank:
    def test_rank_eight_accepted(self):
        require_position_rank(8, substrate_type="gridnd")

    def test_rank_nine_refuses_loudly(self):
        with pytest.raises(ValueError, match="MAX_POSITION_RANK"):
            require_position_rank(9, substrate_type="gridnd")

    def test_aspatial_rank_zero_accepted(self):
        require_position_rank(0, substrate_type="aspatial")


# --------------------------------------------------------------------------- payload schemas


class TestPayloadSchemas:
    def test_affordance_payload_layout(self):
        features = PAYLOAD_SCHEMAS["affordance"]
        n_interaction = len(get_args(InteractionType))
        assert n_interaction >= 1  # size derives from the enum; the layout below is the contract
        assert [f for f in features if f.startswith("interaction_type_")] == [f"interaction_type_{t}" for t in get_args(InteractionType)]
        assert "duration_applicable" in features
        assert "duration_ticks" in features
        assert sum(f.startswith("position_") for f in features) == MAX_POSITION_RANK + 1
        assert sum(f.startswith("egocentric_") for f in features) == MAX_POSITION_RANK
        assert sum(f.startswith("effect_") for f in features) == EFFECT_SUMMARY_K * AFFORDANCE_EFFECT_ENTRY_WIDTH + 1
        assert features[-1] == "effect_count"
        assert (
            len(features)
            == n_interaction + 2 + 24 + (MAX_POSITION_RANK + 1) + MAX_POSITION_RANK + EFFECT_SUMMARY_K * AFFORDANCE_EFFECT_ENTRY_WIDTH + 1
        )

    def test_meter_payload_carries_value_block_and_signature(self):
        features = PAYLOAD_SCHEMAS["meter"]
        assert len(features) == (VALUE_BLOCK_WIDTH + 1) + METER_SIGNATURE_WIDTH
        sig = meter_signature(_meter("energy", initial=0.5, lo=0.0, hi=1.0))
        assert len(sig) == METER_SIGNATURE_WIDTH
        assert sig[0] == pytest.approx(0.5)

    def test_meter_signature_identifies_the_declared_normalization(self):
        linear = _meter("linear", initial=0.5)
        binary = MeterDeclaration(**{**linear.__dict__, "name": "binary", "normalization": NormalizationSpec(kind="binary", threshold=0.5)})
        assert meter_signature(linear) != meter_signature(binary)

    def test_meter_signature_is_bounded_and_scale_free(self):
        money = MeterDeclaration(
            name="money",
            normalization=NormalizationSpec(kind="minmax", min=0.0, max=999999.0, clip=True),
            initial=0.0,
            min=0.0,
            max=999999.0,
            lethal_min=False,
            lethal_max=False,
            passive_depletion=100.0,
            move_depletion=0.0,
            interact_depletion=0.0,
            natural_recovery=5000.0,
        )
        sig = meter_signature(money)
        assert all(0.0 <= f <= 1.0 for f in sig)
        # Same meter declared in other units → the scale-free behavioral portion is
        # unchanged. Absolute range/normalization bounds deliberately carry unit identity.
        scaled = MeterDeclaration(
            name="money_k",
            normalization=NormalizationSpec(kind="minmax", min=0.0, max=999.999, clip=True),
            initial=0.0,
            min=0.0,
            max=999.999,
            lethal_min=False,
            lethal_max=False,
            passive_depletion=0.1,
            move_depletion=0.0,
            interact_depletion=0.0,
            natural_recovery=5.0,
        )
        scaled_sig = meter_signature(scaled)
        assert scaled_sig[:7] == pytest.approx(sig[:7])
        assert scaled_sig[7] != sig[7]  # declared range
        assert scaled_sig[8:12] == sig[8:12]  # normalization-kind one-hot
        assert scaled_sig[12] == sig[12]  # min = 0 in both declarations
        assert scaled_sig[13] != sig[13]  # absolute normalization max
        assert scaled_sig[14] == sig[14] == 0.0  # no separate scale parameter on minmax

    def test_effect_summary_ranks_by_target_relative_magnitude(self):
        meters = {
            "energy": _meter("energy", lo=0.0, hi=1.0),
            "money": MeterDeclaration(
                name="money",
                normalization=NormalizationSpec(kind="minmax", min=0.0, max=1000.0, clip=True),
                initial=0.0,
                min=0.0,
                max=1000.0,
                lethal_min=False,
                lethal_max=False,
                passive_depletion=0.0,
                move_depletion=0.0,
                interact_depletion=0.0,
                natural_recovery=0.0,
            ),
        }
        # +800 on a 0–1000 meter (0.8 of range) outranks +0.3 on a 0–1 meter, despite the ranges.
        block = effect_summary(
            (
                _write("energy", 1, 0.3),
                _write("money", 1, 800.0),
            ),
            meters,
        )
        entry = AFFORDANCE_EFFECT_ENTRY_WIDTH
        first, second = block[:entry], block[entry : 2 * entry]
        assert (first[0], first[AFFORDANCE_EFFECT_MAGNITUDE_OFFSET], first[AFFORDANCE_EFFECT_MAGNITUDE_OFFSET + 1]) == (
            1.0,
            pytest.approx(0.8),
            1.0,
        )
        assert (second[0], second[AFFORDANCE_EFFECT_MAGNITUDE_OFFSET], second[AFFORDANCE_EFFECT_MAGNITUDE_OFFSET + 1]) == (
            1.0,
            pytest.approx(0.3),
            1.0,
        )
        assert first[AFFORDANCE_EFFECT_METER_OFFSET:] == pytest.approx(meter_signature(meters["money"]))
        # Absent entries are zero-marked; every feature stays bounded.
        assert block[2 * entry :] == (0.0,) * ((EFFECT_SUMMARY_K - 2) * entry)
        assert all(-1.0 <= f <= 1.0 for f in block)

    @pytest.mark.parametrize("delta", (float("nan"), float("inf"), float("-inf")))
    def test_effect_summary_rejects_non_finite_declared_deltas(self, delta: float):
        with pytest.raises(ValueError, match="finite"):
            effect_summary(
                (_write("energy", 1, delta),),
                {"energy": _meter("energy", lo=0.0, hi=1.0)},
            )

    def test_effect_summary_ranks_only_unknown_magnitudes_first_then_all_known_by_magnitude(self):
        meters = {"energy": _meter("energy"), "mood": _meter("mood")}
        block = effect_summary(
            (
                _write("energy", -1, 0.1),
                _write("mood", -1, None),
                _write("energy", 1, 0.9),
            ),
            meters,
        )
        entry = AFFORDANCE_EFFECT_ENTRY_WIDTH

        def values(index: int) -> tuple[float, float, float]:
            start = index * entry
            return (
                block[start],
                block[start + AFFORDANCE_EFFECT_MAGNITUDE_OFFSET],
                block[start + AFFORDANCE_EFFECT_MAGNITUDE_OFFSET + 1],
            )

        assert values(0) == (-1.0, 0.0, 0.0)
        assert values(1) == (1.0, pytest.approx(0.9), 1.0)
        assert values(2) == (-1.0, pytest.approx(0.1), 1.0)

    def test_effect_summary_keeps_unknown_magnitudes_then_ranks_all_known_writes(self):
        meters = {"energy": _meter("energy")}
        block = effect_summary(
            (
                _write("energy", -1, None),
                _write("energy", 1, 0.9),
                _write("energy", 1, 0.8),
                _write("energy", 1, 0.7),
                _write("energy", 1, 0.6),
            ),
            meters,
        )
        entry = AFFORDANCE_EFFECT_ENTRY_WIDTH

        def values(index: int) -> tuple[float, float, float]:
            start = index * entry
            return (
                block[start],
                block[start + AFFORDANCE_EFFECT_MAGNITUDE_OFFSET],
                block[start + AFFORDANCE_EFFECT_MAGNITUDE_OFFSET + 1],
            )

        assert values(0) == (-1.0, 0.0, 0.0)
        assert values(1) == (1.0, pytest.approx(0.9), 1.0)
        assert values(2) == (1.0, pytest.approx(0.8), 1.0)
        assert values(3) == (1.0, pytest.approx(0.7), 1.0)
        assert values(4) == (1.0, pytest.approx(0.6), 1.0)

    def test_effect_summary_refuses_more_than_fixed_k_reachable_writes(self):
        writes = tuple(_write("energy", 1, float(index)) for index in range(6))

        with pytest.raises(ValueError, match=rf"EFFECT_SUMMARY_K|at most {EFFECT_SUMMARY_K}|{EFFECT_SUMMARY_K}.*writes"):
            effect_summary(writes, {"energy": _meter("energy")})

    def test_effect_payload_carries_declared_duration_and_reapply_policy(self):
        features = PAYLOAD_SCHEMAS["effect"]
        assert features[: len(EFFECT_STATIC_FEATURES)] == EFFECT_STATIC_FEATURES
        assert [f for f in features if f.startswith("reapply_")] == [f"reapply_{p.value}" for p in ReapplyPolicy]
        a = EffectDeclaration(id="a", scope="agent", duration=5, reapply_policy="renew")
        b = EffectDeclaration(id="b", scope="agent", duration=50, reapply_policy="renew")
        c = EffectDeclaration(id="c", scope="agent", duration=5, reapply_policy="stack")
        pa, pb, pc = (effect_static_payload(e) for e in (a, b, c))
        assert len(pa) == len(EFFECT_STATIC_FEATURES)
        assert pa != pb and pa != pc
        assert all(-1.0 <= f <= 1.0 for f in pa + pb + pc)

    def test_variable_element_payload_is_position_value_descriptor(self):
        features = PAYLOAD_SCHEMAS["variable_element"]
        assert features[: MAX_POSITION_RANK + 1] == tuple(f"position_{i}" for i in range(MAX_POSITION_RANK)) + ("position_rank",)
        assert features[MAX_POSITION_RANK + 1 : MAX_POSITION_RANK + 1 + VALUE_BLOCK_WIDTH + 1] == ("value_0", "value_1", "value_width_used")
        assert "presence" not in features

    def test_effect_payload_scope_one_hot_from_enum(self):
        features = PAYLOAD_SCHEMAS["effect"]
        assert [f for f in features if f.startswith("scope_")] == [f"scope_{s.value}" for s in EffectScope]

    def test_every_payload_is_unique_and_nonempty(self):
        for name, features in PAYLOAD_SCHEMAS.items():
            assert features, name
            assert len(set(features)) == len(features), name


# --------------------------------------------------------------------------- artifact + serialization


class TestTokenSpecArtifact:
    def _spec(self) -> TokenSpec:
        return _token_spec(
            (
                build_token_type("self", _static_bindings(1, "self")),
                build_token_type("meter", _static_bindings(8, "meter", signature_width=METER_SIGNATURE_WIDTH)),
                build_token_type(
                    "affordance",
                    _static_bindings(14, "aff", signature_width=AFFORDANCE_SIGNATURE_WIDTH),
                ),
                build_token_type("agent", ()),
                build_token_type("item", _dynamic_bindings(2, "item")),
                build_token_type("effect", ()),
                build_token_type("variable_element", ()),
            )
        )

    def test_total_dims_equals_sum_formula(self):
        spec = self._spec()
        compact = spec.compact_layout()
        assert spec.total_dims == sum(
            compact.get_type(t.type_name).capacity * compact.get_type(t.type_name).compact_row_width for t in spec.types
        )
        assert spec.total_dims == 1 * 5 + 8 * 3 + 14 * 5 + 2 * 8 == 115
        assert spec.fixed_total_dims == sum(t.capacity * t.fixed_row_width for t in spec.types) == fixed_width_for(spec.census)

    def test_width_names_are_explicit_and_compact_layout_is_per_type(self):
        spec = self._spec()
        token_type = spec.types[0]

        assert not hasattr(token_type, "row_width")
        assert token_type.fixed_row_width == 1 + token_type.payload_width

        layout = spec.compact_layout()
        assert not hasattr(layout, "row_widths")
        self_layout = layout.get_type("self")
        assert self_layout is not None
        assert self_layout.start == 0
        assert self_layout.end == self_layout.capacity * self_layout.compact_row_width
        assert self_layout.fixed_row_width == token_type.fixed_row_width
        assert self_layout.dynamic_features == ("presence", "position_0", "position_1", "velocity_0", "velocity_1")
        assert isinstance(self_layout.fixed_scatter_indices, tuple)

    def test_census_counts(self):
        spec = self._spec()
        assert spec.census == {"self": 1, "meter": 8, "affordance": 14, "agent": 0, "item": 2, "effect": 0, "variable_element": 0}

    def test_row_layout_presence_leads_each_row(self):
        spec = self._spec()
        compact = spec.compact_layout()
        # Every type, including the zero-capacity ones `row_layout()` never yields, leads its
        # compact row with presence, and presence scatters to column 0 of the fixed row.
        assert [t.type_name for t in compact.types] == list(TOKEN_TYPE_ROSTER)
        for type_layout in compact.types:
            assert type_layout.dynamic_features[0] == "presence", type_layout.type_name
            assert type_layout.dynamic_features.count("presence") == 1, type_layout.type_name
            assert type_layout.fixed_scatter_indices[0] == 0, type_layout.type_name

        layout = spec.row_layout()
        offset = 0
        for type_name, slot, start, end in layout:
            assert start == offset
            type_layout = compact.get_type(type_name)
            assert type_layout is not None
            assert end - start == type_layout.compact_row_width
            offset = end
            assert slot >= 0
        assert offset == spec.total_dims

        # A real observation: column 0 of every row is presence, and an absent row reads 0.
        observation = _l0_0_reset_observation()
        level_spec = observation.spec
        assert observation.tensor.shape[1] == level_spec.total_dims
        present_rows = absent_rows = 0
        for type_name, slot, start, end in level_spec.row_layout():
            rows = observation.tensor[:, start:end]
            presence = rows[:, 0]
            assert bool(((presence == 0.0) | (presence == 1.0)).all()), (type_name, slot, presence.tolist())
            absent = presence == 0.0
            assert bool((rows[absent] == 0.0).all()), (type_name, slot, rows[absent].tolist())
            present_rows += int((~absent).sum())
            absent_rows += int(absent.sum())
        assert present_rows > 0 and absent_rows > 0

        # L0_0 deploys SLEEP only; the pack's other affordances keep a slot whose row is absent.
        affordance_rows = {slot: (start, end) for type_name, slot, start, end in level_spec.row_layout() if type_name == "affordance"}
        deployed = observation.deployed_affordance_slots
        assert deployed and set(affordance_rows) - deployed
        for slot, (start, end) in affordance_rows.items():
            expected = 1.0 if slot in deployed else 0.0
            assert observation.tensor[:, start].tolist() == [expected] * observation.tensor.shape[0], slot
            if slot not in deployed:
                assert bool((observation.tensor[:, start:end] == 0.0).all()), slot

    def test_types_must_follow_roster_order(self):
        with pytest.raises(ValueError, match="roster order"):
            _token_spec((build_token_type("meter", ()), build_token_type("self", _static_bindings(1, "s"))))

    def test_duplicate_type_refuses(self):
        with pytest.raises(ValueError, match="duplicate"):
            _token_spec((build_token_type("self", ()), build_token_type("self", ())))

    def test_capacity_must_equal_bindings(self):
        with pytest.raises(ValueError, match="capacity"):
            TokenTypeSchema(
                type_name="meter",
                payload_features=PAYLOAD_SCHEMAS["meter"],
                capacity=3,
                slot_bindings=_static_bindings(2, "m", signature_width=METER_SIGNATURE_WIDTH),
                slot_context_payloads=((0.0,) * len(PAYLOAD_SCHEMAS["meter"]),) * 2,
                effect_catalog_contexts=(),
            )

    def test_payload_features_must_match_engine_schema(self):
        with pytest.raises(ValueError, match="payload schema"):
            TokenTypeSchema(
                type_name="meter",
                payload_features=("wrong",),
                capacity=0,
                slot_bindings=(),
                slot_context_payloads=(),
                effect_catalog_contexts=(),
            )

    def test_slot_binding_indices_are_dense_from_zero(self):
        bad = (SlotBinding(slot_index=1, filler_kind="static", filler_ref="m:1", scope=None),)
        with pytest.raises(ValueError, match="slot_index"):
            build_token_type("meter", bad)

    @pytest.mark.parametrize("type_name", ("self", "meter", "affordance", "agent", "item", "variable_element"))
    def test_non_effect_slot_requires_one_complete_context(self, type_name: str):
        filler_kind = "static" if type_name in {"self", "meter", "affordance", "variable_element"} else "dynamic"
        binding = SlotBinding(
            slot_index=0, filler_kind=filler_kind, filler_ref="decl", scope="global" if type_name == "variable_element" else None
        )

        with pytest.raises(ValueError, match=rf"{type_name}.*slot context"):
            _build_token_type(type_name, (binding,), slot_context_payloads=(), effect_catalog_contexts=())

    @pytest.mark.parametrize("type_name", ("self", "meter", "affordance", "agent", "item", "variable_element"))
    def test_non_effect_slot_rejects_wrong_context_width(self, type_name: str):
        filler_kind = "static" if type_name in {"self", "meter", "affordance", "variable_element"} else "dynamic"
        binding = SlotBinding(
            slot_index=0, filler_kind=filler_kind, filler_ref="decl", scope="global" if type_name == "variable_element" else None
        )

        with pytest.raises(ValueError, match=rf"{type_name}.*expected"):
            _build_token_type(type_name, (binding,), slot_context_payloads=((0.0,),), effect_catalog_contexts=())

    @pytest.mark.parametrize("non_finite", (float("nan"), float("inf"), float("-inf")))
    def test_context_payload_rejects_non_finite_features(self, non_finite: float):
        binding = SlotBinding(slot_index=0, filler_kind="static", filler_ref="decl", scope=None)
        payload = (non_finite,) + (0.0,) * (len(PAYLOAD_SCHEMAS["meter"]) - 1)

        with pytest.raises(ValueError, match=r"meter.*context payload.*finite"):
            _build_token_type("meter", (binding,), slot_context_payloads=(payload,), effect_catalog_contexts=())

    def test_effect_uses_named_catalog_contexts_only(self):
        binding = SlotBinding(slot_index=0, filler_kind="dynamic", filler_ref="effect:agent:0", scope=None)
        payload = (0.0,) * len(PAYLOAD_SCHEMAS["effect"])

        with pytest.raises(ValueError, match="slot_context_payloads must be empty"):
            _build_token_type("effect", (binding,), slot_context_payloads=(payload,), effect_catalog_contexts=())
        schema = _build_token_type(
            "effect",
            (binding,),
            slot_context_payloads=(),
            effect_catalog_contexts=(TokenContext(context_ref="effect:regen", fixed_payload=payload),),
        )
        assert schema.effect_catalog_contexts[0].context_ref == "effect:regen"

    def test_encoding_version(self):
        assert self._spec().encoding_version == "token-1.1"


# --------------------------------------------------------------------------- census advisory


class TestCensusAdvisory:
    def test_no_advisory_at_or_below_threshold(self):
        spec = _token_spec(
            (
                build_token_type(
                    "affordance",
                    _static_bindings(MEAN_CENSUS_ADVISORY, "a", signature_width=AFFORDANCE_SIGNATURE_WIDTH),
                ),
            )
        )
        assert mean_census_advisory(spec, aggregator="mean") is None

    def test_advisory_names_counts_when_any_type_exceeds(self):
        spec = _token_spec(
            (
                build_token_type(
                    "affordance",
                    _static_bindings(MEAN_CENSUS_ADVISORY + 1, "a", signature_width=AFFORDANCE_SIGNATURE_WIDTH),
                ),
            )
        )
        text = mean_census_advisory(spec, aggregator="mean")
        assert text is not None
        assert "affordance" in text and str(MEAN_CENSUS_ADVISORY + 1) in text and "64" in text

    def test_no_advisory_for_attention(self):
        spec = _token_spec(
            (
                build_token_type(
                    "affordance",
                    _static_bindings(MEAN_CENSUS_ADVISORY + 1, "a", signature_width=AFFORDANCE_SIGNATURE_WIDTH),
                ),
            )
        )
        assert mean_census_advisory(spec, aggregator="attention") is None


# --------------------------------------------------------------------------- item-profile exposure refusals


def _compiled_item_profiles(profile_name: str, var_name: str, var_type: str) -> SimpleNamespace:
    """Minimal CompiledVFSProfiles stand-in with one exposed item-profile variable."""
    item_var = SimpleNamespace(
        name=var_name,
        semantic_type="custom",
        lifetime="episode",
        readable_by=["engine", "agent"],
        writable_by=["engine"],
        exposed_to=["agent"],
        type=var_type,
        bounds=None,
        initial_value=0.0,
        normalization=_minmax(),
    )
    return SimpleNamespace(
        global_profile=None,
        agent_profile=None,
        item_profiles={profile_name: SimpleNamespace(variables=[item_var])},
    )


class TestItemProfileExposureRefusals:
    """Unit coverage for the two compile-time refusals `_variable_element_artifacts`
    added at the unit-5 item-profile-exposure landing (token_spec.py). Both were
    previously reachable only through a full compiler run; these hit them directly."""

    def test_exposed_item_variable_without_agent_read_access_refuses(self):
        compiled_vfs_profiles = _compiled_item_profiles("medical", "durability", "float")
        compiled_vfs_profiles.item_profiles["medical"].variables[0].readable_by = ["engine"]
        with pytest.raises(ValueError, match=r"medical\.durability.*exposure requires read access"):
            variable_element_bindings(compiled_vfs_profiles, (), item_capacity_value=1, affordance_bindings=())

    def test_exposed_item_variable_with_zero_item_capacity_refuses(self):
        # token_spec.py:1436-1442: an exposed item-profile variable declares
        # `exposed_to`, but this universe's compiled `item` token capacity is 0 (no
        # items.yaml, or the item-count arithmetic sums to 0) — there is no item-arena
        # slot to bind it against.
        compiled_vfs_profiles = _compiled_item_profiles("medical", "durability", "float")
        with pytest.raises(ValueError, match=r"medical\.durability.*compiled `item` token capacity is 0"):
            variable_element_bindings(compiled_vfs_profiles, (), item_capacity_value=0, affordance_bindings=())

    @pytest.mark.parametrize("var_type", ["int", "vec2i", "vec3i"])
    def test_exposed_item_variable_with_unmapped_type_refuses(self, var_type):
        # These types cannot be produced by canonical scalar-like item declarations.
        # Invalid internal products must refuse rather than acquire a compatibility landing.
        compiled_vfs_profiles = _compiled_item_profiles("medical", "durability", var_type)
        with pytest.raises(ValueError, match=rf"medical\.durability.*'{var_type}'.*no token dtype landing yet"):
            variable_element_bindings(compiled_vfs_profiles, (), item_capacity_value=1, affordance_bindings=())
