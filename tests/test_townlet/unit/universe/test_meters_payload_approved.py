"""The owner-approved token type-schema payload for "meters as variables".

The owner approved this exact payload (type names, filler kinds and feature names, in order),
not a digest of prose. When the token schema moves, the compiled schema must equal this file;
until then this pins the asset itself to its approved hash.
"""

from __future__ import annotations

import json
from pathlib import Path

from townlet.universe.token_hashes import _hash_payload

ASSET = Path(__file__).with_name("meters-payload-APPROVED-1bfd0b77.json")
APPROVED_HASH = "1bfd0b775e0034eb1d8ba2b1442118f7fff52d6b53fe5d4e05b33440eb967709"


def test_approved_payload_hashes_to_the_approved_value() -> None:
    document = json.loads(ASSET.read_text())
    assert _hash_payload(document["payload"]) == APPROVED_HASH
    assert document["token_type_schema_hash"] == APPROVED_HASH
