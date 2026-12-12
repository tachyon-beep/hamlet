"""Pin the Step 4 corpus's token layout and affordance payloads after the L0 content change."""

import hashlib
import json

from scripts.validate_compiler_cli import CONFIGS_ROOT, EXPECTED_FAIL_DIRS, iter_config_dirs, resolve_primary_level
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

# Removing empty item arenas changes layouts. Disabling unenforced hours changes affordance payloads.
# Token-transfer pack B adds back its item rows without changing the type schema or affordance payloads.
# A price is an interaction write and hours are an expression: the effect-summary and hour lanes move.
# An unscaled price is a literal write, not one scaled by the fatigue multiplier: WORK's and
# SOCIALIZE's effect-summary lanes move.
# Meters became bounded variables (token-2.0): the meter type, the effect-summary and hour lanes
# leave the affordance payload, former meters publish as variable_element rows and a structure
# token joins the roster, so every layout, the type schema and every affordance payload move.
# Token-transfer pack A gains one blocked cell (a structure row B and C lack): its layout moves.
EXPECTED_TOKEN_DIGEST = "2155bc24a945f2d3923b5f791daf0a1930753ed6bc15985f8397a3403dc5df0f"

# The one recorded transfer-contract value: update with the commit note when the schema moves.
RECORDED_TOKEN_TYPE_SCHEMA_HASH = "1bfd0b775e0034eb1d8ba2b1442118f7fff52d6b53fe5d4e05b33440eb967709"


def _identities(universe):
    identities = {}
    for name, level in universe.all_levels.items():
        schema = level.token_spec.get_type("affordance")
        assert schema is not None
        rows = tuple(zip((binding.filler_ref for binding in schema.slot_bindings), schema.slot_context_payloads, strict=True))
        identities[name] = [
            level.layout_hash,
            level.token_type_schema_hash,
            hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        ]
    return identities


def test_shipped_affordance_token_identity_matches_expected_digest():
    results = {}
    for pack in [*iter_config_dirs(CONFIGS_ROOT), CONFIGS_ROOT / "aspatial_test"]:
        if pack.name in EXPECTED_FAIL_DIRS:
            continue
        cold = UniverseCompiler().compile(pack, primary_level=resolve_primary_level(pack), use_cache=False)
        warm = CompiledUniverse.from_dict(cold.to_dict())
        identities = _identities(cold)
        assert _identities(warm) == identities
        results.update({f"{pack.relative_to(CONFIGS_ROOT)}::{name}": payload for name, payload in identities.items()})
    # Worked examples added since Step 4 round-trip but are outside its frozen corpus.
    for example in (
        "test/two_zones::L1_two_zones",
        "test/two_rooms::L1_two_rooms",
        "test/terminal_goal::L0_goal",
        "test/check_wait::L0_check",
        "test/legality_trade::L0_trade",
        "test/drive_recipes::L0_recipes",
        "test/drive_recipes::L1_potential",
        "test/affordance_yield::L0_global",
        "test/affordance_yield::L1_partial",
        "test/token_sums_only::L0_sums_only",
        "test/token_sums_only::L1_sums_only_traits",
        "test/trait_roles_a::L0_learned",
        "test/trait_roles_a::L1_none",
        "test/trait_roles_b::L0_learned",
        "test/token_none_distinct::L0_distinct",
        "test/item_profile_rows::L0_items",
        "test/effect_twins::L0_effects",
    ):
        del results[example]
    # The meters fixtures (test/meters_fixtures) are reference packs for meters as variables, outside the frozen corpus.
    for example in [example for example in results if example.startswith("test/meters_fixtures/")]:
        del results[example]
    assert len(results) == 54
    # One transfer contract across every level of every pack, whatever its rank or content.
    assert {payload[1] for payload in results.values()} == {RECORDED_TOKEN_TYPE_SCHEMA_HASH}
    assert hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest() == EXPECTED_TOKEN_DIGEST
