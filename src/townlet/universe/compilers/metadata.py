"""Metadata-domain compiler boundary."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pydantic
import torch

from townlet.config.affordances_config import AffordancesConfig
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.dto import AffordanceInfo, AffordanceMetadata, UniverseMetadata
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.source_map import locate
from townlet.universe.stages import CompilationStage

SCHEMA_VERSION = "1.0"


class MetadataCompiler:
    """Compile public metadata DTOs for the compiled universe."""

    def __init__(
        self,
        *,
        schema_version: str,
        compiler_version: str,
        get_git_sha: Callable[[], str],
    ) -> None:
        self._schema_version = schema_version
        self._compiler_version = compiler_version
        self._get_git_sha = get_git_sha

    @staticmethod
    def build_affordance_metadata(affordances: AffordancesConfig) -> AffordanceMetadata:
        """Affordance metadata derived from per-level affordances.yaml."""
        return AffordanceMetadata(affordances=tuple(AffordanceInfo(id=aff.name, name=aff.name) for aff in affordances.affordances))

    def provenance_versions(self) -> dict[str, str]:
        """The version fields recorded both on the artifact and in its cache fingerprint."""
        return {
            "compiler_version": self._compiler_version,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "pydantic_version": pydantic.__version__,
        }

    def build_universe_metadata(
        self,
        raw: ParsedPack,
        all_levels: Mapping[str, CompiledUniverse.LevelMetadata],
        *,
        experiment_dir: Path,
        config_hash: str,
        config_mtime: float,
        provenance_id: str,
    ) -> UniverseMetadata:
        """Construct the pack-scope UniverseMetadata summary."""
        summary = self.derive_universe_summary(raw, all_levels, experiment_dir=experiment_dir)
        summary.update(self.provenance_versions())
        return UniverseMetadata(
            **summary,
            schema_version=self._schema_version,
            compiled_at=datetime.now(UTC).isoformat(),
            config_hash=config_hash,
            config_mtime=config_mtime,
            provenance_id=provenance_id,
            compiler_git_sha=self._get_git_sha(),
        )

    @staticmethod
    def derive_universe_summary(
        raw: ParsedPack,
        all_levels: Mapping[str, CompiledUniverse.LevelMetadata],
        *,
        experiment_dir: Path,
    ) -> dict[str, Any]:
        """Project the pack-scope metadata recoverable from declarations, without compilation provenance.

        Every level is checked: its TokenSpec position rank must equal its substrate's, and an
        active temporal level must carry a positive day length. Nothing here is projected from
        one level: the position rank is the pack stratum's (every level's substrate is built from
        that stratum, and ``SubstrateFactory`` refuses an arena of another rank).
        """
        temporal_supported = raw.stratum.stratum.temporal_support == "enabled"
        for level_name, level in all_levels.items():
            position_dim = level.substrate.position_dim
            if level.token_spec.position_rank != position_dim:
                raise ValueError(
                    f"Compiled TokenSpec position_rank {level.token_spec.position_rank} disagrees with "
                    f"substrate position_dim {position_dim} for level {level_name!r}"
                )
            settings = level.settings
            if temporal_supported and settings.active_temporal and (settings.day_length is None or settings.day_length <= 0):
                raise CompilationError(
                    CompilationStage.LEVELS.label,
                    [
                        CompilationMessage(
                            code=ErrorCode.UAC_META_DAY_LENGTH,
                            message=(
                                "Missing level.day_length for temporal-enabled stratum.\n"
                                f"  Experiment: {experiment_dir}\n"
                                f"  Level: {level_name}\n"
                                "Provide an explicit positive day_length; no defaults are applied."
                            ),
                            location=locate(raw.source_map, f"levels/{level_name}/level:day_length"),
                        )
                    ],
                )

        config_version = raw.experiment.experiment.version
        if not config_version:
            raise CompilationError(
                CompilationStage.LEVELS.label,
                [
                    CompilationMessage(
                        code=ErrorCode.UAC_META_VERSION,
                        message="experiment.version is required in the experiment declaration and cannot be empty.",
                        location=locate(raw.source_map, "experiment:version"),
                    )
                ],
            )

        return {
            "universe_name": raw.experiment.experiment.metadata.name,
            "substrate_type": raw.stratum.stratum.substrate.type,
            "position_dim": raw.stratum.stratum.substrate.rank,
            "config_version": config_version,
        }
