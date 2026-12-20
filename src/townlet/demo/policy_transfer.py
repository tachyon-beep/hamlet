"""Select a published donor policy for the first boundary of a new training run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from townlet.config.resolved_launch import resolve_launch
from townlet.demo.run_identity import read_training_run
from townlet.training.transfer import ParameterPolicy, StatePolicy, TransferArtifact, transfer_artifact

if TYPE_CHECKING:
    from townlet.population.vectorized import VectorizedPopulation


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
        return report.encode()
