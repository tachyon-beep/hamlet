"""Identity keyword arguments for the keyed token-network loader in tests."""

from __future__ import annotations

from typing import Any

from townlet.universe.dto.token_spec import TokenSpec, identity_table_keys, published_trait_names

#: For networks with no learned slot table and no trait vector (slot_identity none, no traits).
NO_IDENTITIES: dict[str, Any] = {"source_keys": {}, "target_keys": {}, "source_traits": {}, "target_traits": {}}


def transfer_identities(source: TokenSpec, target: TokenSpec) -> dict[str, Any]:
    """The keyword arguments `prepare_transfer` passes, read from two compiled token specs."""
    return {
        "source_keys": identity_table_keys(source),
        "target_keys": identity_table_keys(target),
        "source_traits": published_trait_names(source),
        "target_traits": published_trait_names(target),
    }
