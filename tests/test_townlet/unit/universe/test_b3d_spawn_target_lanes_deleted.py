"""The affordance payload carries no spawn-effect lanes, and one type schema spans substrates.

The spawn-target axis went first (a constant spawn target refuses at compile, [EFFECT-SPAWN-TARGET],
S1); the whole command summary, spawned-effect identity included, went with token-2.0. The
affordance payload is its declared parameters (interaction type and duration) plus position.
"""

from __future__ import annotations

from pathlib import Path

import townlet.universe.dto.token_spec as token_spec
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import AFFORDANCE_SIGNATURE_WIDTH, PAYLOAD_SCHEMAS
from townlet.universe.token_hashes import compute_token_type_schema_hash

REPO = Path(__file__).resolve().parents[4]
TRANSFER_PACKS = (
    (REPO / "configs" / "default_curriculum", "L1_full_observability"),
    (REPO / "configs" / "aspatial_test", "L0"),
    (REPO / "configs" / "test" / "substrate_variants" / "cubic_partial", "L2_partial_observability"),
    (REPO / "configs" / "test" / "token_transfer_a", "L0_transfer"),
    (REPO / "configs" / "test" / "token_transfer_b", "L0_transfer"),
    (REPO / "configs" / "test" / "token_transfer_c", "L0_transfer"),
)


def test_no_spawn_effect_lane_in_the_affordance_payload() -> None:
    assert not any("spawn" in feature or feature.startswith("effect_") for feature in PAYLOAD_SCHEMAS["affordance"])
    assert not hasattr(token_spec, "SPAWN_EFFECT_IDENTITY_FEATURES")


def test_affordance_signature_width_follows_the_payload_schema() -> None:
    assert AFFORDANCE_SIGNATURE_WIDTH == sum(
        1 for feature in PAYLOAD_SCHEMAS["affordance"] if not feature.startswith(("position_", "egocentric_"))
    )


def test_the_transfer_contract_is_one_hash_across_substrates() -> None:
    """The type schema, not the width, is the transfer contract (CLAUDE.md carries the value)."""
    hashes = set()
    for pack, level in TRANSFER_PACKS:
        spec = UniverseCompiler().compile(pack, primary_level=level, use_cache=False).get_level(level).token_spec
        hashes.add(compute_token_type_schema_hash(spec))
    assert len(hashes) == 1, hashes
