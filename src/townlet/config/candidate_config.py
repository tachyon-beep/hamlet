"""Which of a run's trained models to keep as its candidate, chosen from the run's own training results."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from townlet.config.measures_config import Identifier
from townlet.config.run_config import MAX_RUN_COUNT


class CandidateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    measure: Identifier
    #: Accepted batches between two decisions.
    every: int = Field(gt=0, le=MAX_RUN_COUNT)
    compare_within: Literal["run", "stage"]
    #: Fewer eligible samples than this give no score, and the batch leaves the candidate alone.
    min_samples: int = Field(gt=0, le=MAX_RUN_COUNT)
    replace: str = Field(min_length=1)
