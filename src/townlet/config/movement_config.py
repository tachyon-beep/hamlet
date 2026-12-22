"""Which declared function decides each action's move, and which one sees the result.

Every action of a pack with space attaches exactly one move function. The names are the author's.
What a world does follows from the functions they name (``townlet.vfs.movement``).
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, WrapValidator
from pydantic_core import PydanticCustomError

from townlet.config.measures_config import Identifier


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


def _one_refusal(value: Any, handler: Any) -> Any:
    # A union reports a fault once for each form it tried.
    try:
        return handler(value)
    except ValidationError:
        raise PydanticCustomError("movement_commands", "Write all, or a list of at least one action name") from None


class MovementAttachment(_Declaration):
    #: ``all``, or the names of the actions this attachment covers, whether or not a level enables them.
    commands: Annotated[
        Literal["all"] | Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)], WrapValidator(_one_refusal)
    ]
    #: Takes the action's own vector and returns the vector to travel.
    move: Identifier
    #: Takes the asked, decided and travelled vectors. Null for none.
    after_move: Identifier | None


class MovementConfig(_Declaration):
    version: Literal["1.0"]
    attachments: list[MovementAttachment] = Field(min_length=1)
