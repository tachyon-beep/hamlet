"""What a set encoder cannot bind, reported by `check` from the compiled level.

Three reports: a linear row encoder under mean reads sums only; declarations a binding encoder
under ``slot_identity: none`` may not learn to tell apart (near-twins: closer than 0.5 in every
lane, or three or more that differ in one lane); and randomly placed affordances with equal
declared lanes. Plus the predicate that says which slots' presence can vary on a level.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from tests.test_townlet.helpers.group_tables import bare_table
from townlet.config.affordances_config import AffordanceParamConfig, AffordancesConfig
from townlet.config.arena_config import blocked_regions
from townlet.config.brain_config import BrainConfig
from townlet.universe.compilers.observation import (
    NEAR_TWIN_DISTANCE,
    binding_findings,
    presence_varies,
    token_identity_reports,
)
from townlet.universe.dto.token_spec import (
    PAYLOAD_SCHEMAS,
    TOKEN_TRANSPORT_VERSION,
    DeclaredTraits,
    IdentityKey,
    SlotBinding,
    TokenSpec,
    TypeTraits,
    build_token_type,
    canonical_token_bindings,
    identity_keys,
    lower_token_contexts,
)
from townlet.vfs.schema import NormalizationSpec, VariableDef, VariableScope

MINMAX = NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=True)


def _brain(*, row_encoder: str, aggregator: str, slot_identity: str = "none") -> BrainConfig:
    row: dict[str, Any] = {"mode": "linear"}
    if row_encoder == "interaction_mlp":
        row = {"mode": "interaction_mlp", "hidden_width": 8}
    pool: dict[str, Any] = {"type": "mean"}
    if aggregator == "attention":
        pool = {"type": "attention", "num_heads": 2}
    return BrainConfig.model_validate(
        {
            "reward": "reward",
            "description": "identity report fixture",
            "encoder": {
                "type": "token_set",
                "row_encoder": row,
                "token_embed_dim": 8,
                "aggregator": pool,
                "slot_identity": slot_identity,
                "item_join": "coordinates",
            },
            "memory": {"type": "none"},
            "head": {"type": "q", "hidden": [8], "activation": "relu", "layer_norm": True, "dropout": 0.0},
        }
    )


NO_TRAITS = DeclaredTraits.from_roles(variables={}, effects={}, affordances={}, groups={})
BINDING = _brain(row_encoder="interaction_mlp", aggregator="mean")
LINEAR_MEAN = _brain(row_encoder="linear", aggregator="mean")


def _variable(name: str, *, initial: object = 0.0, dims: int | None = None, semantic_type: str = "custom") -> VariableDef:
    vector = dims is not None and dims > 1
    return VariableDef(
        computed=False,
        bounds=None,
        id=name,
        semantic_type=semantic_type,
        exposed_to=["agent"],
        scope="agent",
        type="vecNf" if vector else "scalar",
        dims=dims,
        lifetime="episode",
        readable_by=["agent", "engine"],
        writable_by=["engine"],
        default=initial,
        description=name,
        normalization=MINMAX,
        initial_value_mode=None,
        initial_value_params=None,
    )


def _affordance(name: str, interaction_type: str = "instant", duration_ticks: int | None = None) -> AffordanceParamConfig:
    return AffordanceParamConfig(
        name=name,
        interactions={},
        interaction_type=interaction_type,
        duration_ticks=duration_ticks,
        available_when="true",
        requires="true",
    )


def _declared_spec(
    variables: tuple[VariableDef, ...],
    affordances: tuple[AffordanceParamConfig, ...] = (),
    *,
    rank: int = 0,
    walls: tuple[tuple[int, int], ...] = (),
) -> TokenSpec:
    """A token spec derived from declarations the way the observation compiler derives it (walls on a 3x3 grid)."""
    config = AffordancesConfig(version="1.0", traits={}, affordances=list(affordances))
    regions = blocked_regions(walls, (3, 3), ("clamp", "clamp"))
    groups = bare_table(agents=1, arena_rows=0, rosters={}, affordances=tuple(a.name for a in affordances))
    bindings = canonical_token_bindings(
        structure_regions=regions,
        groups=groups,
        compiled_effect_catalog=None,
        vfs_variables=variables,
    )
    contexts = {
        name: (payloads, catalog)
        for name, payloads, catalog in lower_token_contexts(
            position_rank=rank,
            structure_regions=regions,
            affordances=config,
            groups=groups,
            compiled_effect_catalog=None,
            vfs_variables=variables,
        )
    }
    return TokenSpec(
        types=tuple(
            build_token_type(name, type_bindings, slot_context_payloads=contexts[name][0], catalog_contexts=contexts[name][1])
            for name, type_bindings in bindings
        ),
        position_rank=rank,
        transport_version=TOKEN_TRANSPORT_VERSION,
        traits={},
    )


def _lane_spec(rows: dict[str, dict[str, float]]) -> TokenSpec:
    """Agent-scope variable rows whose static payloads differ only where ``rows`` says."""
    features = PAYLOAD_SCHEMAS["variable_element"]
    base = dict.fromkeys(features, 0.0)
    base.update({"scope_agent": 1.0, "semantic_custom": 1.0, "norm_kind_minmax": 1.0, "value_width_used": 0.5})
    bindings = tuple(
        SlotBinding(slot_index=index, filler_kind="static", filler_ref=name, scope=VariableScope.AGENT) for index, name in enumerate(rows)
    )
    payloads = tuple(tuple((base | lanes)[feature] for feature in features) for lanes in rows.values())
    return TokenSpec(
        types=(
            build_token_type(
                "self",
                (SlotBinding(slot_index=0, filler_kind="static", filler_ref="self", scope=None),),
                slot_context_payloads=((0.0,) * len(PAYLOAD_SCHEMAS["self"]),),
                catalog_contexts=(),
            ),
            build_token_type("variable_element", bindings, slot_context_payloads=payloads, catalog_contexts=()),
        ),
        position_rank=0,
        transport_version=TOKEN_TRANSPORT_VERSION,
        traits={},
    )


def _near_twins(spec: TokenSpec, brain: BrainConfig = BINDING) -> list[tuple[tuple[str, ...], str]]:
    reports = token_identity_reports(
        spec, brain, deployed=(), random_placement=(), observable_effects=(), declared=NO_TRAITS, partial_vision=False
    )
    return [(report.members, report.lane) for report in reports.near_twins]


class TestNearTwins:
    def test_declared_initial_values_one_eighth_apart_are_near_twins(self):
        spec = _declared_spec((_variable("energy", initial=1.0), _variable("health", initial=0.875)))
        reports = token_identity_reports(
            spec, BINDING, deployed=(), random_placement=(), observable_effects=(), declared=NO_TRAITS, partial_vision=False
        )
        assert [report.text for report in reports.near_twins] == [
            "Near-twins under slot_identity none: energy, health differ by at most 0.125 in any lane (declared_initial: 1 vs "
            "0.875). A set encoder may not learn to tell them apart. Declare slot_identity: learned, or give one a trait the "
            "other lacks."
        ]

    def test_a_pair_close_in_one_lane_is_flagged(self):
        assert _near_twins(_lane_spec({"a": {"declared_initial": 0.5}, "b": {"declared_initial": 0.625}})) == [
            (("a", "b"), "declared_initial")
        ]

    def test_a_close_pair_with_different_traits_is_not_flagged(self):
        spec = _lane_spec({"a": {"declared_initial": 0.5}, "b": {"declared_initial": 0.625}})
        traited = replace(spec, traits={"variable_element": TypeTraits(("vital",), ((0,), ()))})
        assert _near_twins(traited) == []
        # Equal trait sets are compared as before.
        shared = replace(spec, traits={"variable_element": TypeTraits(("vital",), ((0,), (0,)))})
        assert _near_twins(shared) == [(("a", "b"), "declared_initial")]

    def test_three_on_one_lane_with_different_traits_are_not_grouped(self):
        rows = {"a": {"declared_initial": 0.0}, "b": {"declared_initial": 0.5}, "c": {"declared_initial": 1.0}}
        assert _near_twins(_lane_spec(rows)) == [(("a", "b", "c"), "declared_initial")]
        spec = replace(_lane_spec(rows), traits={"variable_element": TypeTraits(("vital",), ((0,), (), ()))})
        assert _near_twins(spec) == []

    def test_a_pair_close_in_two_lanes_is_flagged_by_its_largest_gap(self):
        spec = _lane_spec({"a": {}, "b": {"declared_initial": 0.375, "bounds_low": 0.25}})
        assert _near_twins(spec) == [(("a", "b"), "declared_initial")]

    def test_three_declarations_on_one_lane_are_flagged_at_any_spacing(self):
        spec = _lane_spec({"a": {"declared_initial": 0.0}, "b": {"declared_initial": 0.5}, "c": {"declared_initial": 1.0}})
        reports = token_identity_reports(
            spec, BINDING, deployed=(), random_placement=(), observable_effects=(), declared=NO_TRAITS, partial_vision=False
        )
        assert [(report.members, report.lane, report.values) for report in reports.near_twins] == [
            (("a", "b", "c"), "declared_initial", (0.0, 0.5, 1.0))
        ]
        assert "differ only in one lane (declared_initial: 0, 0.5, 1)" in reports.near_twins[0].text

    def test_a_pair_half_apart_is_not_flagged(self):
        assert NEAR_TWIN_DISTANCE == 0.5
        assert _near_twins(_lane_spec({"a": {"declared_initial": 0.0}, "b": {"declared_initial": 0.5}})) == []

    def test_a_pair_that_differs_in_kind_is_not_flagged(self):
        spec = _declared_spec((_variable("gauge", semantic_type="custom"), _variable("count", semantic_type="temporal")))
        assert _near_twins(spec) == []

    def test_exact_twins_are_not_near_twins(self):
        assert _near_twins(_lane_spec({"a": {}, "b": {}})) == []

    def test_elements_of_one_vector_variable_are_not_compared(self):
        spec = _declared_spec((_variable("wind", dims=3, initial=[0.0, 0.0, 0.0]),))
        assert len(identity_keys(spec)["variable_element"]) == 3
        assert _near_twins(spec) == []

    def test_only_a_binding_encoder_under_none_is_checked(self):
        spec = _lane_spec({"a": {"declared_initial": 0.5}, "b": {"declared_initial": 0.625}})
        assert _near_twins(spec, LINEAR_MEAN) == []
        assert _near_twins(spec, _brain(row_encoder="interaction_mlp", aggregator="mean", slot_identity="learned")) == []
        assert _near_twins(spec, _brain(row_encoder="linear", aggregator="attention")) == [(("a", "b"), "declared_initial")]

    def test_affordances_are_compared_only_on_an_aspatial_substrate(self):
        affordances = (_affordance("NAP", "multi_tick", 3), _affordance("SLEEP", "multi_tick", 4))
        aspatial = _declared_spec((), affordances)
        reports = token_identity_reports(
            aspatial,
            BINDING,
            deployed=("NAP", "SLEEP"),
            random_placement=(),
            observable_effects=(),
            declared=NO_TRAITS,
            partial_vision=False,
        )
        assert [(report.token_type, report.members, report.lane) for report in reports.near_twins] == [
            ("affordance", ("NAP", "SLEEP"), "duration_ticks")
        ]
        spatial = _declared_spec((), affordances, rank=2)
        reports = token_identity_reports(
            spatial,
            BINDING,
            deployed=("NAP", "SLEEP"),
            random_placement=(),
            observable_effects=(),
            declared=NO_TRAITS,
            partial_vision=False,
        )
        assert reports.near_twins == ()

    def test_undeployed_affordances_are_not_compared(self):
        spec = _declared_spec((), (_affordance("NAP", "multi_tick", 3), _affordance("SLEEP", "multi_tick", 4)))
        reports = token_identity_reports(
            spec, BINDING, deployed=("NAP",), random_placement=(), observable_effects=(), declared=NO_TRAITS, partial_vision=False
        )
        assert reports.near_twins == ()


def test_walls_are_never_near_twins():
    """Three separate blocked regions have different locations even with the same static context."""
    spec = _declared_spec((), (), rank=2, walls=((0, 0), (1, 1), (2, 0)))
    assert spec.census["structure"] == 3
    reports = token_identity_reports(
        spec, BINDING, deployed=(), random_placement=(), observable_effects=(), declared=NO_TRAITS, partial_vision=False
    )
    assert reports.near_twins == ()


class TestSumsOnly:
    def test_a_linear_row_encoder_under_mean_reads_sums_of_every_type(self):
        spec = _declared_spec((_variable("energy"), _variable("mood", initial=0.25)), (_affordance("EAT"),))
        for slot_identity in ("none", "learned"):
            report = token_identity_reports(
                spec,
                _brain(row_encoder="linear", aggregator="mean", slot_identity=slot_identity),
                deployed=("EAT",),
                random_placement=(),
                observable_effects=(),
                declared=NO_TRAITS,
                partial_vision=False,
            ).sums_only
            assert report is not None
            assert report.merged == (("self", 1), ("affordance", 1), ("variable_element", 2))
            assert "divides by the number of present tokens of all types" in report.text
            assert report.text.endswith("On this level that merges up to 1 self, 1 affordance and 2 variable_element tokens.")

    def test_a_level_whose_every_type_has_one_slot_is_neither_reported_nor_stamped(self):
        """With one token of a type the brain reads that token's own lanes: nothing is summed away."""
        spec = _declared_spec((_variable("energy"),))
        assert spec.census["self"] == 1 and spec.census["variable_element"] == 1
        reports = token_identity_reports(
            spec, LINEAR_MEAN, deployed=(), random_placement=(), observable_effects=(), declared=NO_TRAITS, partial_vision=False
        )
        assert reports.sums_only is None
        findings = binding_findings(spec, LINEAR_MEAN, (), partial_vision=False, deployed=(), level_name="L0")
        assert findings.degradations == ()
        two = _declared_spec((_variable("energy"), _variable("mood", initial=0.25)))
        assert (
            token_identity_reports(
                two, LINEAR_MEAN, deployed=(), random_placement=(), observable_effects=(), declared=NO_TRAITS, partial_vision=False
            ).sums_only
            is not None
        )
        assert [
            d.token_type for d in binding_findings(two, LINEAR_MEAN, (), partial_vision=False, deployed=(), level_name="L0").degradations
        ] == ["variable_element"]

    @pytest.mark.parametrize("row_encoder, aggregator", [("interaction_mlp", "mean"), ("linear", "attention")])
    def test_a_binding_encoder_does_not_read_sums_only(self, row_encoder, aggregator):
        spec = _declared_spec((_variable("energy"),))
        report = token_identity_reports(
            spec,
            _brain(row_encoder=row_encoder, aggregator=aggregator),
            deployed=(),
            random_placement=(),
            observable_effects=(),
            declared=NO_TRAITS,
            partial_vision=False,
        )
        assert report.sums_only is None


class TestAnonymousAffordances:
    AFFORDANCES = (_affordance("EAT"), _affordance("SLEEP"), _affordance("REST"), _affordance("WORK", "multi_tick", 2))

    def _reports(self, *, random_placement: tuple[str, ...], rank: int = 2, brain: BrainConfig = LINEAR_MEAN):
        spec = _declared_spec((), self.AFFORDANCES, rank=rank)
        return token_identity_reports(
            spec,
            brain,
            deployed=("EAT", "SLEEP", "REST", "WORK"),
            random_placement=random_placement,
            observable_effects=(),
            declared=NO_TRAITS,
            partial_vision=False,
        ).anonymous_affordances

    def test_randomly_placed_affordances_with_equal_lanes_are_anonymous(self):
        reports = self._reports(random_placement=("EAT", "SLEEP", "WORK"))
        assert [report.members for report in reports] == [("EAT", "SLEEP")]
        assert reports[0].text == (
            "Anonymous affordances under slot_identity none: EAT, SLEEP have equal declared lanes and equal traits, and random "
            "placement. The brain can separate them by position but cannot know which is which. Declare slot_identity: "
            "learned, or give them traits."
        )

    def test_randomly_placed_affordances_with_different_traits_are_not_anonymous(self):
        spec = _declared_spec((), self.AFFORDANCES, rank=2)
        affordances = spec.get_type("affordance")
        assert affordances is not None
        rows = tuple((0,) if binding.filler_ref == "EAT" else () for binding in affordances.slot_bindings)
        traited = replace(spec, traits={"affordance": TypeTraits(("edible",), rows)})
        reports = token_identity_reports(
            traited,
            LINEAR_MEAN,
            deployed=("EAT", "SLEEP", "REST", "WORK"),
            random_placement=("EAT", "SLEEP", "REST"),
            observable_effects=(),
            declared=NO_TRAITS,
            partial_vision=False,
        ).anonymous_affordances
        assert [report.members for report in reports] == [("SLEEP", "REST")]

    def test_a_fixed_placement_names_an_affordance(self):
        assert self._reports(random_placement=("EAT",)) == ()

    def test_learned_and_aspatial_levels_are_not_reported(self):
        learned = _brain(row_encoder="interaction_mlp", aggregator="mean", slot_identity="learned")
        assert self._reports(random_placement=("EAT", "SLEEP"), brain=learned) == ()
        assert self._reports(random_placement=("EAT", "SLEEP"), rank=0) == ()


class TestPresenceVaries:
    def test_static_rows(self):
        spec = _declared_spec((_variable("energy"),), (_affordance("EAT"), _affordance("SLEEP")), rank=2)
        keys = identity_keys(spec)
        energy = spec.get_type("variable_element").slot_bindings[0]
        eat, sleep = spec.get_type("affordance").slot_bindings
        self_slot = spec.get_type("self").slot_bindings[0]
        for partial in (False, True):
            assert not presence_varies("variable_element", energy, keys["variable_element"][0], partial_vision=partial, deployed=("EAT",))
            assert not presence_varies("self", self_slot, keys["self"][0], partial_vision=partial, deployed=("EAT",))
        assert presence_varies("affordance", eat, keys["affordance"][0], partial_vision=True, deployed=("EAT",))
        assert not presence_varies("affordance", eat, keys["affordance"][0], partial_vision=False, deployed=("EAT",))
        assert not presence_varies("affordance", sleep, keys["affordance"][1], partial_vision=True, deployed=("EAT",))

    def test_dynamic_and_item_profile_slots_always_vary(self):
        effect = SlotBinding(slot_index=0, filler_kind="dynamic", filler_ref="effect:global:0", scope=None)
        item_row = SlotBinding(slot_index=0, filler_kind="static", filler_ref="crate.charge[0]", scope=VariableScope.ITEM)
        for partial in (False, True):
            assert presence_varies("effect", effect, None, partial_vision=partial, deployed=())
            assert presence_varies("item", effect, None, partial_vision=partial, deployed=())
            assert presence_varies("variable_element", item_row, None, partial_vision=partial, deployed=())

    def test_an_affordance_row_follows_its_affordance(self):
        row = SlotBinding(slot_index=0, filler_kind="static", filler_ref="stock[1]", scope=VariableScope.AFFORDANCE)
        key = IdentityKey("variable", "stock", 0, "group", "SLEEP", "stock@SLEEP")
        assert presence_varies("variable_element", row, key, partial_vision=True, deployed=("SLEEP",))
        assert not presence_varies("variable_element", row, key, partial_vision=False, deployed=("SLEEP",))
        assert not presence_varies("variable_element", row, key, partial_vision=True, deployed=("EAT",))


class TestIdentityKeys:
    def test_keys_name_declarations_not_slots(self):
        spec = _declared_spec((_variable("energy"), _variable("wind", dims=3, initial=[0.0, 0.0, 0.0])), (_affordance("EAT"),))
        keys = identity_keys(spec)
        assert [key.label for key in keys["variable_element"]] == ["energy", "wind[0]", "wind[1]", "wind[2]"]
        assert [(key.kind, key.name, key.element) for key in keys["variable_element"]] == [
            ("variable", "energy", 0),
            ("variable", "wind", 0),
            ("variable", "wind", 1),
            ("variable", "wind", 2),
        ]
        assert [key.label for key in keys["affordance"]] == ["EAT"]
        assert [key.label for key in keys["self"]] == ["self"]

    def test_item_profile_rows_share_one_key_and_affordance_rows_name_their_affordance(self):
        item = SlotBinding(slot_index=0, filler_kind="static", filler_ref="crate.charge[0]", scope=VariableScope.ITEM)
        item_again = SlotBinding(slot_index=1, filler_kind="static", filler_ref="crate.charge[1]", scope=VariableScope.ITEM)
        row = SlotBinding(slot_index=2, filler_kind="static", filler_ref="stock[1]", scope=VariableScope.AFFORDANCE)
        width = len(PAYLOAD_SCHEMAS["variable_element"])
        spec = TokenSpec(
            types=(
                build_token_type(
                    "affordance",
                    tuple(
                        SlotBinding(slot_index=i, filler_kind="static", filler_ref=n, scope=None) for i, n in enumerate(("EAT", "SLEEP"))
                    ),
                    slot_context_payloads=((0.0,) * len(PAYLOAD_SCHEMAS["affordance"]),) * 2,
                    catalog_contexts=(),
                ),
                build_token_type(
                    "variable_element", (item, item_again, row), slot_context_payloads=((0.0,) * width,) * 3, catalog_contexts=()
                ),
            ),
            position_rank=0,
            transport_version=TOKEN_TRANSPORT_VERSION,
            traits={},
        )
        first, second, affordance_row = identity_keys(spec)["variable_element"]
        assert first == second
        assert (first.name, first.owner_kind, first.owner, first.label) == ("charge", "group", "crate", "crate:charge")
        assert (affordance_row.owner_kind, affordance_row.owner, affordance_row.label) == ("group", "SLEEP", "stock@SLEEP")
