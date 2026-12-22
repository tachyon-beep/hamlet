"""Check which function each action attaches, and lower the attached functions for a level."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence

from townlet.config.functions_config import FunctionConfig
from townlet.config.movement_config import MovementConfig
from townlet.substrate.base import SpatialSubstrate
from townlet.universe.compilers.expressions import level_namespace
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationErrorCollector, CompilationMessage
from townlet.universe.parsed_pack import ParsedLevel, ParsedPack
from townlet.universe.source_map import locate
from townlet.universe.stages import CompilationStage
from townlet.vfs.movement import MovementProgram, lower_movement
from townlet.vfs.namespace import ExpressionSource
from townlet.world.expression.checked import ExpressionCheckError

_FUNCTION_ENTRY = """\
    - name: standard_move
      parameters: {move: vector}
      returns: vector
      writes: []
      body:
        - {return: "move"}"""

_ATTACHMENTS = """\
movement:
  version: "1.0"
  attachments:
    - commands: all
      move: standard_move
      after_move: null"""


def refuse_aspatial_movement(raw: ParsedPack, errors: CompilationErrorCollector) -> None:
    """Without axes there is nothing for a move function to take or return."""
    if raw.stratum.stratum.substrate.rank:
        return
    found = (locate(raw.source_map, f"levels/{name}/movement") for name, level in raw.levels.items() if level.movement is not None)
    for location in dict.fromkeys(found):
        errors.add(
            "The stratum is aspatial, so nothing can move. Remove `movement`.",
            code=ErrorCode.MOVEMENT_ASPATIAL,
            location=location,
        )


def validate_movement(raw: ParsedPack, substrates: Mapping[str, SpatialSubstrate], errors: CompilationErrorCollector) -> None:
    """Every action of a pack with space attaches exactly one move function of the right shape."""
    if not raw.stratum.stratum.substrate.rank:
        return
    declared: dict[str, FunctionConfig] = {}
    if raw.functions is not None:
        declared.update((function.name, function) for function in raw.functions.functions)
    missing = [name for name, level in raw.levels.items() if level.movement is None]
    if missing:
        errors.add(_missing(raw, missing), code=ErrorCode.MOVEMENT_MISSING, location=locate(raw.source_map, "stratum"))
    # A pack default reaches several levels. Report its faults once.
    found: dict[tuple[ErrorCode, str, str], None] = {}
    for name, level in raw.levels.items():
        if level.movement is not None:
            prefix = f"levels/{name}/movement:attachments"
            vocabulary = action_vocabulary(raw, substrates[name])
            found.update(dict.fromkeys(_coverage_problems(raw, level.movement, vocabulary, prefix)))
            found.update(dict.fromkeys(_function_problems(raw, level.movement, declared, prefix)))
    for code, message, location in found:
        errors.add(message, code=code, location=location)


def action_vocabulary(raw: ParsedPack, substrate: SpatialSubstrate) -> tuple[str, ...]:
    """Every action name in id order, whether or not a level enables it."""
    names = [action.name for action in substrate.get_default_actions()]
    names.extend(action.name for action in raw.actions.actions.custom_actions)
    if raw.items is not None:
        names.extend(action.name for action in raw.items.actions)
    return tuple(dict.fromkeys(names))


def _missing(raw: ParsedPack, levels: Sequence[str]) -> str:
    where = ""
    if len(levels) < len(raw.levels):
        where = f" for {', '.join(levels)}"
    if raw.functions is None:
        example = f'functions:\n  version: "1.0"\n  functions:\n{_FUNCTION_ENTRY}\n\n{_ATTACHMENTS}'
    elif any(function.name == "standard_move" for function in raw.functions.functions):
        example = _ATTACHMENTS
    else:
        example = f"{_ATTACHMENTS}\n\nand this entry under functions.functions:\n\n{_FUNCTION_ENTRY}"
    return (
        f"This pack has space but declares no `movement`{where}. Each action needs a function that decides its move, "
        f"even an action that does not move. To move agents exactly as they ask, add:\n\n{example}\n"
    )


def _listed(names: Sequence[str]) -> str:
    return ", ".join(names)


def _coverage_problems(
    raw: ParsedPack, movement: MovementConfig, vocabulary: Sequence[str], prefix: str
) -> Iterator[tuple[ErrorCode, str, str]]:
    def at(index: int) -> str:
        return locate(raw.source_map, f"{prefix}[{index}].commands")

    covered: dict[str, int] = {}
    for index, attachment in enumerate(movement.attachments):
        names: Sequence[str] = vocabulary
        if attachment.commands != "all":
            names = attachment.commands
        repeated: defaultdict[int, list[str]] = defaultdict(list)
        for position, name in enumerate(names):
            if name not in vocabulary:
                yield (
                    ErrorCode.MOVEMENT_COVERAGE,
                    f"Unknown action {name!r}. This pack's actions: {_listed(vocabulary)}.",
                    locate(raw.source_map, f"{prefix}[{index}].commands[{position}]"),
                )
            elif name in covered:
                repeated[covered[name]].append(name)
            else:
                covered[name] = index
        for first, again in repeated.items():
            other = "This attachment lists it twice"
            if first != index:
                other = f"The attachment at {at(first)} already covers it"
            for name in again:
                yield ErrorCode.MOVEMENT_COVERAGE, f"Attaches {name} again. {other}. An action attaches one move function.", at(index)
    left = [name for name in vocabulary if name not in covered]
    if left:
        example = f"    - commands: [{_listed(left)}]\n      move: {movement.attachments[0].move}\n      after_move: null"
        yield (
            ErrorCode.MOVEMENT_COVERAGE,
            f"No attachment covers {_listed(left)}. Every action needs one, even if it does not move or no level enables it. "
            f"Under attachments, add:\n\n{example}\n",
            locate(raw.source_map, prefix),
        )


def _signature(function: FunctionConfig) -> str:
    parameters = _listed([f"{name}: {kind}" for name, kind in function.parameters.items()])
    return f"{function.name}({parameters}) → {'nothing' if function.returns is None else function.returns}"


def _function_problems(
    raw: ParsedPack, movement: MovementConfig, declared: Mapping[str, FunctionConfig], prefix: str
) -> Iterator[tuple[ErrorCode, str, str]]:
    for index, attachment in enumerate(movement.attachments):
        for field, name, kinds, returns, wanted in (
            ("move", attachment.move, ["vector"], "vector", "takes one vector, the action's own move, and returns the vector to travel"),
            (
                "after_move",
                attachment.after_move,
                ["vector"] * 3,
                None,
                "takes three vectors, the moves asked, decided and travelled, and returns nothing",
            ),
        ):
            if name is None:
                continue
            location = locate(raw.source_map, f"{prefix}[{index}].{field}")
            function = declared.get(name)
            if function is None:
                known = "The pack declares no functions."
                if declared:
                    known = f"Declared functions: {_listed(sorted(declared))}."
                yield ErrorCode.MOVEMENT_FUNCTION, f"{field} names '{name}', which is not a declared function. {known}", location
            elif list(function.parameters.values()) != kinds or function.returns != returns:
                yield (
                    ErrorCode.MOVEMENT_FUNCTION,
                    f"{field} names {_signature(function)}. A function attached as {field} {wanted}.",
                    location,
                )


def attached_functions(movement: MovementConfig, vocabulary: Sequence[str]) -> tuple[tuple[str, str | None], ...]:
    """Each action's ``(move, after_move)`` in the vocabulary's order. The declaration has been checked."""
    by_name = {
        name: (attachment.move, attachment.after_move)
        for attachment in movement.attachments
        for name in (vocabulary if attachment.commands == "all" else attachment.commands)
    }
    return tuple(by_name[name] for name in vocabulary)


def compile_movement(
    raw: ParsedPack, level: ParsedLevel, vocabulary: Sequence[str], sources: Mapping[str, ExpressionSource]
) -> MovementProgram | None:
    """The level's movement programs, the same on compilation and on load. None without space."""
    if level.movement is None:
        return None
    library = raw.function_library
    assert library is not None  # Each attachment names a declared function.
    try:
        return lower_movement(
            attached_functions(level.movement, vocabulary),
            action_names=vocabulary,
            library=library,
            namespace=level_namespace(raw, level.name),
            sources=sources,
        )
    except ExpressionCheckError as exc:
        attached = locate(raw.source_map, f"levels/{level.name}/movement")
        issues = [
            CompilationMessage(
                code=ErrorCode.MOVEMENT_FUNCTION if code is None else ErrorCode(code),
                message=f"{message} Level '{level.name}' runs it for the movement declared at {attached}.",
                location=exc.origin.location,
            )
            for code, message in exc.problems
        ]
        raise CompilationError(CompilationStage.LEVELS.label, issues) from exc
