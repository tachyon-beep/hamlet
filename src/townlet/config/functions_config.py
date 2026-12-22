"""Functions a pack names once and calls by name.

A function that writes nothing gives a value to any expression. A function that writes lists every
variable it can change and runs only as a statement of another writing function or as a hook.
The compiler checks names, types, order and writes (``townlet.vfs.functions``).
"""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag

from townlet.config.measures_config import Identifier

ValueType = Literal["scalar", "int", "bool", "vector"]
Expression = Annotated[str, Field(min_length=1)]


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class LetStatement(_Declaration):
    """Name a value for the statements after it."""

    let: Identifier
    value: Expression


class ModifyStatement(_Declaration):
    """Write one variable of the acting agent."""

    modify: Identifier
    value: Expression


class CallStatement(_Declaration):
    """Run a writing function and discard any result."""

    call: Expression


class ReturnStatement(_Declaration):
    """Give the function's result."""

    result: Expression = Field(alias="return")


_STATEMENTS = ("let", "modify", "call", "return")


def _statement_kind(value: Any) -> str | None:
    if isinstance(value, Mapping):
        return next((kind for kind in _STATEMENTS if kind in value), None)
    kinds: dict[type, str] = {LetStatement: "let", ModifyStatement: "modify", CallStatement: "call", ReturnStatement: "return"}
    return kinds.get(type(value))


Statement = Annotated[
    Annotated[LetStatement, Tag("let")]
    | Annotated[ModifyStatement, Tag("modify")]
    | Annotated[CallStatement, Tag("call")]
    | Annotated[ReturnStatement, Tag("return")],
    Discriminator(
        _statement_kind,
        custom_error_type="function_statement",
        custom_error_message="A statement is one of {{let, value}}, {{modify, value}}, {{call}} or {{return}}",
    ),
]


class FunctionConfig(_Declaration):
    name: Identifier
    #: Each parameter's type, in the order a call passes them.
    parameters: dict[Identifier, ValueType]
    #: Null for a function that only writes.
    returns: ValueType | None
    #: Every variable the function can change, through its callees too. Empty for a pure function.
    writes: list[Identifier]
    body: list[Statement] = Field(min_length=1)


class FunctionsConfig(_Declaration):
    version: Literal["1.0"]
    functions: list[FunctionConfig]
