"""The owner-approved token type-schema payload for "meters as variables".

The owner approved this exact payload (type names, filler kinds and feature names, in order),
not a digest of prose. It is a prediction of what the compiler emits: when the compiled schema
differs, the test prints a named diff (types and lanes added, removed or reordered) so the
difference can be read, explained and recorded with its reason, rather than a bare inequality.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from townlet.universe.compiler import UniverseCompiler
from townlet.universe.token_hashes import _hash_payload, canonical_token_type_schema

ASSET = Path(__file__).with_name("meters-payload-APPROVED-1bfd0b77.json")
APPROVED_HASH = "1bfd0b775e0034eb1d8ba2b1442118f7fff52d6b53fe5d4e05b33440eb967709"


def _named_diff(approved: dict[str, Any], compiled: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key in sorted(set(approved) | set(compiled)):
        if key != "types" and approved.get(key) != compiled.get(key):
            lines.append(f"{key}: approved {approved.get(key)!r}, compiled {compiled.get(key)!r}")
    approved_types = {t["type_name"]: t for t in approved["types"]}
    compiled_types = {t["type_name"]: t for t in compiled["types"]}
    for name in approved_types.keys() - compiled_types.keys():
        lines.append(f"type removed: {name}")
    for name in compiled_types.keys() - approved_types.keys():
        lines.append(f"type added: {name}")
    shared = [name for name in approved_types if name in compiled_types]
    if shared != [name for name in compiled_types if name in approved_types]:
        lines.append(f"types reordered: approved {shared}, compiled {[n for n in compiled_types if n in approved_types]}")
    for name in shared:
        a, c = approved_types[name], compiled_types[name]
        for field in sorted((set(a) | set(c)) - {"type_name", "payload_features"}):
            if a.get(field) != c.get(field):
                lines.append(f"{name}.{field}: approved {a.get(field)!r}, compiled {c.get(field)!r}")
        a_lanes, c_lanes = list(a["payload_features"]), list(c["payload_features"])
        removed = [lane for lane in a_lanes if lane not in c_lanes]
        added = [lane for lane in c_lanes if lane not in a_lanes]
        if removed:
            lines.append(f"{name}: lanes removed {removed}")
        if added:
            lines.append(f"{name}: lanes added {added}")
        kept_a = [lane for lane in a_lanes if lane in c_lanes]
        kept_c = [lane for lane in c_lanes if lane in a_lanes]
        if kept_a != kept_c:
            lines.append(f"{name}: lanes reordered, approved {kept_a}, compiled {kept_c}")
    return lines


def test_approved_payload_hashes_to_the_approved_value() -> None:
    document = json.loads(ASSET.read_text())
    assert _hash_payload(document["payload"]) == APPROVED_HASH
    assert document["token_type_schema_hash"] == APPROVED_HASH


def test_compiled_type_schema_matches_the_approved_prediction() -> None:
    """Prediction: the shipped default_curriculum level compiles to the approved payload."""
    approved = json.loads(ASSET.read_text())["payload"]
    level_name = "L1_full_observability"
    level = UniverseCompiler().compile(Path("configs/default_curriculum"), primary_level=level_name, use_cache=False).get_level(level_name)
    compiled = canonical_token_type_schema(level.token_spec)

    diff = _named_diff(approved, compiled)
    assert not diff, "compiled token type schema differs from the approved payload:\n" + "\n".join(diff)
    assert level.token_type_schema_hash == APPROVED_HASH


def test_named_diff_names_added_removed_and_reordered_lanes() -> None:
    approved = {"encoding_version": "v", "types": [{"type_name": "a", "filler_kind": "static", "payload_features": ["x", "y", "z"]}]}
    compiled = {"encoding_version": "v", "types": [{"type_name": "a", "filler_kind": "static", "payload_features": ["z", "x", "w"]}]}

    assert _named_diff(approved, compiled) == [
        "a: lanes removed ['y']",
        "a: lanes added ['w']",
        "a: lanes reordered, approved ['x', 'z'], compiled ['z', 'x']",
    ]
