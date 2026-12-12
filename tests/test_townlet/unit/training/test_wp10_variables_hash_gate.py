"""VFS WP10 (round-2 F5): `variables_hash` is the sixth pack hash, stamped and hard-compared.

The plumbing is generic — `attach_universe_metadata` stamps and `assert_checkpoint_pack_hashes`
compares every key in `PACK_HASH_KEYS`. The runner-level refusal is exercised with a
completed native checkpoint in the integration suite.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    DEMO_CHECKPOINT_KEYS,
    PACK_HASH_KEYS,
    assert_checkpoint_identity,
    attach_universe_metadata,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

MODEL_CONFIG = Path("configs/test/model_config")


@pytest.fixture(scope="module")
def compiled_universe() -> CompiledUniverse:
    return UniverseCompiler().compile(MODEL_CONFIG, use_cache=False)


def test_variables_hash_is_a_pack_hash_and_a_checkpoint_key() -> None:
    assert "variables_hash" in PACK_HASH_KEYS
    assert "variables_hash" in DEMO_CHECKPOINT_KEYS
    assert "experiment_hash" not in PACK_HASH_KEYS


def test_variables_hash_is_stamped_and_hard_compared(compiled_universe: CompiledUniverse) -> None:
    checkpoint: dict[str, object] = {"version": CHECKPOINT_FORMAT_VERSION}
    attach_universe_metadata(checkpoint, compiled_universe, "L0_test")
    assert checkpoint["variables_hash"] == compiled_universe.variables_hash
    assert isinstance(compiled_universe.variables_hash, str) and len(compiled_universe.variables_hash) == 64
    assert assert_checkpoint_identity(checkpoint, compiled_universe, "L0_test") is True

    mismatched = dict(checkpoint)
    mismatched["variables_hash"] = "deadbeef" * 8
    with pytest.raises(ValueError, match="variables_hash mismatch"):
        assert_checkpoint_identity(mismatched, compiled_universe, "L0_test")

    missing = dict(checkpoint)
    del missing["variables_hash"]
    with pytest.raises(ValueError, match="missing variables_hash"):
        assert_checkpoint_identity(missing, compiled_universe, "L0_test")


def test_variables_hash_survives_the_artifact_round_trip(compiled_universe: CompiledUniverse) -> None:
    restored = CompiledUniverse.from_dict(compiled_universe.to_dict())
    assert restored.variables_hash == compiled_universe.variables_hash

    payload = compiled_universe.to_dict()
    del payload["variables_hash"]
    with pytest.raises(ValueError, match="variables_hash"):
        CompiledUniverse.from_dict(payload)
