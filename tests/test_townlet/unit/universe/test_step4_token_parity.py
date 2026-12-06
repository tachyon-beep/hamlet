"""Pin the Step 4 corpus's token layout and affordance payloads after the L0 content change."""

import hashlib
import json

from scripts.validate_compiler_cli import CONFIGS_ROOT, EXPECTED_FAIL_DIRS, iter_config_dirs, resolve_primary_level
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

# L0_0's pinned meter rates change the affordance payloads, not either layout hash.
EXPECTED_TOKEN_DIGEST = "056a7226ee4aa78dc4eca94bf271b349bae0b2ff0fd1289160d50d5823c35db3"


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
    del results["test/two_zones::L1_two_zones"], results["test/two_rooms::L1_two_rooms"], results["test/terminal_goal::L0_goal"]
    assert len(results) == 54
    assert hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest() == EXPECTED_TOKEN_DIGEST
