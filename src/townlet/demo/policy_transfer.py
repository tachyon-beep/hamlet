"""Select a published donor policy for the first boundary of a new training run."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from townlet.config.resolved_launch import resolve_launch
from townlet.demo.run_identity import read_training_run
from townlet.training.transfer import ParameterPolicy, StatePolicy, TransferArtifact, transfer_artifact

if TYPE_CHECKING:
    from townlet.population.vectorized import VectorizedPopulation


class _ReportEncoder(json.JSONEncoder):
    def default(self, value: object) -> object:
        # asdict would try to deepcopy the roster report's read-only mappings.
        if is_dataclass(value):
            return {field.name: getattr(value, field.name) for field in fields(value)}
        if isinstance(value, Mapping):
            return dict(value)
        if isinstance(value, Path):
            return str(value)
        return super().default(value)


@dataclass(frozen=True, slots=True)
class PolicyTransfer:
    checkpoint: Path
    source_db: Path
    source_config: Path
    source_level: str
    parameter_policy: ParameterPolicy
    state_policy: StatePolicy

    def install(self, target: VectorizedPopulation) -> str:
        """Apply the verified policy and prepare its full report before opening any outputs."""
        source = resolve_launch(self.source_config, level_name=self.source_level)
        artifact = TransferArtifact(
            self.checkpoint,
            source_db=self.source_db,
            source_run_id=read_training_run(self.source_db).run_id,
            source_universe=source.compiled,
            source_level=source.level_name,
        )
        report = transfer_artifact(target, artifact, parameter_policy=self.parameter_policy, state_policy=self.state_policy)
        return json.dumps(report, cls=_ReportEncoder)
