"""How one learner's practice moves between declared stages, on evidence from its own training."""

from collections import Counter
from collections.abc import Iterator
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import InitErrorDetails

from townlet.config.measures_config import Identifier
from townlet.config.run_config import MAX_RUN_COUNT

MAX_PRACTICE_STAGES = 1024
"""Replay eligibility is decided once for every pair of stages when the pack compiles."""

SettingValue = bool | int | float
Formula = Annotated[str, Field(min_length=1)]


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class PracticeStage(_Declaration):
    name: Identifier
    #: The value each practice setting holds for every episode of this stage.
    settings: dict[Identifier, SettingValue] = Field(alias="set")


class PracticeWindow(_Declaration):
    size: int = Field(gt=0, le=MAX_RUN_COUNT)
    on_change: Literal["clear", "keep"]


class PracticeTransitionConfig(_Declaration):
    source: Identifier = Field(alias="from")
    target: Identifier = Field(alias="to")
    order: int
    when: Formula


class PracticeReplay(_Declaration):
    """What a change of stage does to examples and scales the learner already holds."""

    eligible: Formula
    #: Null exactly when the learner's replay has no priorities.
    priority: Formula | None
    #: Null exactly when the learner has no running reward scale.
    keep_reward_scale: Formula | None


class PracticeConfig(_Declaration):
    initial: Identifier
    stages: list[PracticeStage] = Field(min_length=1, max_length=MAX_PRACTICE_STAGES)
    window: PracticeWindow
    transitions: list[PracticeTransitionConfig]
    replay: PracticeReplay

    def _problems(self) -> Iterator[tuple[tuple[str | int, ...], str]]:
        """Each structural fault at the field that causes it."""
        names = [stage.name for stage in self.stages]
        first = self.stages[0]
        for index, stage in enumerate(self.stages):
            if stage.name in names[:index]:
                yield ("stages", index, "name"), f"Stage '{stage.name}' is declared twice"
            if missing := first.settings.keys() - stage.settings.keys():
                yield (
                    ("stages", index, "set"),
                    f"Stage '{stage.name}' does not set {sorted(missing)}, which stage '{first.name}' sets. "
                    "Every stage must set the same names",
                )
            for name in stage.settings.keys() - first.settings.keys():
                yield (
                    ("stages", index, "set", name),
                    f"Stage '{stage.name}' sets '{name}', which stage '{first.name}' does not. Every stage must set the same names",
                )
        declared = f"Declared stages: {names}"
        if self.initial not in names:
            yield ("initial",), f"Unknown stage '{self.initial}'. {declared}"
        orders: Counter[tuple[str, int]] = Counter()
        for index, transition in enumerate(self.transitions):
            for field, name in (("from", transition.source), ("to", transition.target)):
                if name not in names:
                    yield ("transitions", index, field), f"Unknown stage '{name}'. {declared}"
            if transition.source == transition.target:
                yield ("transitions", index, "to"), f"A transition from '{transition.source}' to itself changes nothing. Remove it"
            key = (transition.source, transition.order)
            orders[key] += 1
            if orders[key] > 1:
                yield (
                    ("transitions", index, "order"),
                    f"Two transitions from '{transition.source}' share order {transition.order}, so neither comes first. "
                    "Give each a different order",
                )
        if self.initial in names:
            reached = {self.initial}
            pending = [self.initial]
            while pending:
                source = pending.pop()
                for transition in self.transitions:
                    if transition.source == source and transition.target not in reached:
                        reached.add(transition.target)
                        pending.append(transition.target)
            for index, name in enumerate(names):
                if name not in reached:
                    yield (
                        ("stages", index, "name"),
                        f"No transitions lead from the initial stage '{self.initial}' to '{name}', so it is never practised",
                    )

    @model_validator(mode="after")
    def check_plan(self) -> PracticeConfig:
        problems = [
            InitErrorDetails(type="value_error", loc=location, input=None, ctx={"error": ValueError(message)})
            for location, message in self._problems()
        ]
        if problems:
            raise ValidationError.from_exception_data(type(self).__name__, problems)
        return self
