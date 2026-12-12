"""The committed token_set pack compiles and drives the token-native brain."""

from __future__ import annotations

from pathlib import Path

from townlet.universe.compiler import UniverseCompiler

PACK = Path("configs/test/token_set_smoke")
LEVEL = "L0_test"


def test_pack_drives_the_token_set_encoder() -> None:
    universe = UniverseCompiler().compile(PACK, use_cache=False)

    assert universe.get_level(LEVEL).brain.encoder.type == "token_set"
    token_set = universe.get_level(LEVEL).brain.encoder
    assert token_set is not None
    # The roster is COMPILED, never authored: nothing in the brain names a token type
    # or a capacity.
    assert not hasattr(token_set, "token_field_name")
    token_spec = universe.get_level(LEVEL).token_spec
    assert token_spec.total_dims > 0
    # This pack is the live `variable_element` exerciser — it authors exposed variables.
    assert token_spec.get_type("variable_element").capacity > 0


def test_pack_declares_the_mean_aggregator() -> None:
    universe = UniverseCompiler().compile(PACK, use_cache=False)
    token_set = universe.get_level(LEVEL).brain.encoder
    assert token_set is not None and token_set.aggregator.type == "mean"


def test_attention_level_overrides_the_aggregator_and_forks_the_brain() -> None:
    """L1_attention replaces the pack brain with one that declares attention pooling."""
    universe = UniverseCompiler().compile(PACK, use_cache=False)
    mean, attention = universe.get_level(LEVEL), universe.get_level("L1_attention")

    token_set = attention.brain.encoder
    assert token_set is not None
    assert token_set.aggregator.type == "attention"
    assert token_set.aggregator.num_heads == 4
    assert attention.brain_hash != mean.brain_hash
    assert attention.brain_hash != universe.pack_brain_hash
