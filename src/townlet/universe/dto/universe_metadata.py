"""Universe metadata DTO."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UniverseMetadata:
    """Pack-scope facts and compile provenance of a compiled universe.

    Holds nothing projected from one level: a level's shape (affordances, actions,
    observation width, cells, day length) is ``CompiledUniverse.level_summary``.
    """

    # Identification
    universe_name: str
    schema_version: str

    # Substrate kind and position rank, equal at every level.
    substrate_type: str
    position_dim: int

    # Versioning + provenance
    config_version: str
    compiler_version: str
    compiled_at: str
    config_hash: str
    config_mtime: float  # Maximum modification time of all config files (for cache invalidation)
    provenance_id: str
    compiler_git_sha: str
    python_version: str
    torch_version: str
    pydantic_version: str
