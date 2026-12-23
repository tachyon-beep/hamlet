"""Pin the Step 4 corpus's token layout and affordance payloads after the L0 content change."""

import hashlib
import json

from scripts.validate_compiler_cli import CONFIGS_ROOT, EXPECTED_FAIL_DIRS, iter_config_dirs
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
# The 0.2.1 encoding (token-2.1) adds the item's own slot and visible geometry for each connected wall region.
# Schema 5 binds item variables to their named item group. Only the items_smoke layout moves.
# Token 2.2 identifies per-world subject joins and wider coordinate blocks. All 54 levels
# change type-schema hash. Their ordinary-rank layout and payload lanes remain unchanged.
EXPECTED_TOKEN_DIGEST = "1679a7014627a3835c6f8b4987cd23579a89723ed3aa1d016dc42fb391c18c6d"

# The one recorded transfer-contract value: update with the commit note when the schema moves.
RECORDED_TOKEN_TYPE_SCHEMA_HASH = "56125837a547f7aad3f4511ac2e677b11c4dd21de564e8e0f0855311f8ef636b"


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
        cold = UniverseCompiler().compile(pack, use_cache=False)
        warm = CompiledUniverse.from_dict(cold.to_dict())
        identities = _identities(cold)
        assert _identities(warm) == identities
        results.update({f"{pack.relative_to(CONFIGS_ROOT)}::{name}": payload for name, payload in identities.items()})
    # One transfer contract across every level of every pack, whatever its rank or content.
    assert {payload[1] for payload in results.values()} == {RECORDED_TOKEN_TYPE_SCHEMA_HASH}
    # Worked examples added since Step 4 round-trip but are outside its frozen corpus.
    for example in (
        "reference/dispatch_a::L0",
        "reference/dispatch_b::L0",
        "reference/lunchbox::L0",
        "reference/orbital_foundry::L0",
        "reference/workshop::L0",
        "reference/zyjkl::L0",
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
        "test/practice_counters::L0_counters",
    ):
        del results[example]
    # The meters fixtures (test/meters_fixtures) are reference packs for meters as variables, outside the frozen corpus.
    for example in [example for example in results if example.startswith("test/meters_fixtures/")]:
        del results[example]
    assert len(results) == 54
    assert hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest() == EXPECTED_TOKEN_DIGEST
