"""Pin the Step 4 corpus's token layout and affordance payloads after the L0 content change."""

import hashlib
import json

from scripts.validate_compiler_cli import CONFIGS_ROOT, EXPECTED_FAIL_DIRS, iter_config_dirs, resolve_primary_level
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

# Removing empty item arenas changes layouts. Disabling unenforced hours changes affordance payloads.
# Token-transfer pack B adds back its item rows without changing the type schema or affordance payloads.
EXPECTED_TOKEN_DIGEST = "3dcbd37ff1d6f9dcbb566e938940cac738f00bcc00decb83f2bc38d4aa91670c"


def _identities(universe):
    identities = {}
    for name, level in universe.all_levels.items():
        schema = level.token_spec.get_type("affordance")
        assert schema is not None
        rows = tuple(zip((binding.filler_ref for binding in schema.slot_bindings), schema.slot_context_payloads, strict=True))
        assert level.token_type_schema_hash.startswith("de093a6e9f59924e")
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
    ):
        del results[example]
    # The meters fixtures (test/meters_fixtures) are reference packs for meters as variables, outside the frozen corpus.
    for example in [example for example in results if example.startswith("test/meters_fixtures/")]:
        del results[example]
    assert len(results) == 54
    assert hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest() == EXPECTED_TOKEN_DIGEST
