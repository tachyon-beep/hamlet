"""MessagePack-safe transport for checked trees, without going through source syntax."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields
from enum import Enum
from pathlib import Path, PureWindowsPath
from typing import Any, cast

from townlet.effects.schema import CommandNode, CommandType
from townlet.vfs.namespace import ItemBinding, ReadContext, Symbol, SymbolKind
from townlet.vfs.schema import VariableScope
from townlet.world.expression.ast_nodes import (
    ASTNode,
    BinaryOp,
    Constant,
    FunctionCall,
    IfThenElse,
    OperatorType,
    PathAccess,
    UnaryOp,
    Variable,
    WindowBound,
)
from townlet.world.expression.checked import Expr, Origin

# A closed set of node types. The positional fields are part of the artifact schema.
_NODES = {node.__name__: node for node in (BinaryOp, Constant, FunctionCall, IfThenElse, PathAccess, UnaryOp, Variable, WindowBound)}


def _encode_value(value: Any) -> Any:
    if isinstance(value, ASTNode):
        return [type(value).__name__, *(_encode_value(getattr(value, field.name)) for field in fields(value))]
    if isinstance(value, Enum):
        return ["operator", value.value]
    if isinstance(value, tuple):
        return ["tuple", *(_encode_value(item) for item in value)]
    if isinstance(value, list):
        return ["list", *(_encode_value(item) for item in value)]
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise TypeError(f"Unsupported expression AST value {type(value).__name__}")


def _decode_value(value: Any) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if not isinstance(value, list) or not value or not isinstance(value[0], str):
        raise ValueError(f"Invalid expression AST value {value!r}")
    tag, *parts = value
    if tag == "operator" and len(parts) == 1:
        return OperatorType(parts[0])
    if tag == "tuple":
        return tuple(_decode_value(item) for item in parts)
    if tag == "list":
        return [_decode_value(item) for item in parts]
    node = _NODES.get(tag)
    if node is None or len(parts) != len(fields(node)):
        raise ValueError(f"Invalid expression AST node {tag!r}")
    return node(**{field.name: _decode_value(part) for field, part in zip(fields(node), parts, strict=True)})


def encode_ast(ast: ASTNode) -> list[Any]:
    return cast(list[Any], _encode_value(ast))


def _decode_ast(payload: Any) -> ASTNode:
    node = _decode_value(payload)
    if not isinstance(node, ASTNode):
        raise ValueError("Expected an expression AST node")
    return node


def _encode_item_binding(binding: ItemBinding | None) -> list[list[str] | None] | None:
    if binding is None:
        return None
    return [None if binding.profiles is None else sorted(binding.profiles)]


def _decode_item_binding(payload: Any) -> ItemBinding | None:
    if payload is None:
        return None
    (profiles,) = _record(payload, 1, "item binding")
    if profiles is None:
        return ItemBinding(None)
    if not isinstance(profiles, list) or not all(isinstance(name, str) for name in profiles) or profiles != sorted(set(profiles)):
        raise ValueError("Invalid item binding profiles")
    return ItemBinding(frozenset(profiles))


def encode_expr(expr: Expr, *, root: Path | None) -> list[Any]:
    """Persist the proof and its context alongside the unmodified expression tree.

    The origin is stored relative to the pack root, so the artifact does not record where the pack was compiled.
    A standalone artifact (no pack root) already carries pack-relative origins.
    """
    origin = _pack_relative_origin(expr.origin.path, root)
    context = expr.context
    reads = [
        [
            symbol.kind.value,
            symbol.name,
            symbol.type,
            None if symbol.scope is None else symbol.scope.value,
            symbol.stored,
            symbol.element_rank,
            symbol.own_row,
        ]
        for symbol in sorted(expr.reads, key=lambda symbol: symbol.spelling)
    ]
    return [
        encode_ast(expr.ast),
        expr.type,
        expr.rows,
        reads,
        [
            context.label,
            sorted(scope.value for scope in context.variable_scopes),
            _encode_item_binding(context.item),
            dict(context.engine),
            dict(context.locals),
            sorted(context.carries),
            context.draw_rows,
            context.affordance_row,
            _encode_item_binding(context.self_item),
        ],
        [origin, expr.origin.line, expr.origin.column, expr.origin.pointer],
    ]


def _pack_relative_origin(path: Path, root: Path | None) -> str:
    if root is not None:
        if not path.is_relative_to(root):
            raise ValueError(f"Checked expression origin {path} lies outside the pack {root}")
        path = path.relative_to(root)
    return _stored_origin(path.as_posix()).as_posix()


def _stored_origin(stored: str) -> Path:
    path = Path(stored)
    windows = PureWindowsPath(stored)
    if path.is_absolute() or windows.drive or windows.root or ".." in path.parts or ".." in windows.parts:
        raise ValueError(f"Checked expression origin {stored!r} must be pack-relative without '..' components")
    return path


def decode_expr(payload: Any, *, root: Path | None, field_name: str) -> Expr:
    try:
        return _decode_expr(payload, root)
    except (IndexError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"Compiled universe cache field '{field_name}' has an invalid checked expression: {exc}") from exc


def _decode_expr(payload: Any, root: Path | None) -> Expr:
    ast, kind, rows, reads, context, origin = _record(payload, 6, "checked expression")
    label, scopes, item, engine, locals_, carries, draw_rows, affordance_row, self_item = _record(context, 9, "read context")
    path, line, column, pointer = _record(origin, 4, "origin")
    origin_path = _stored_origin(path)
    return Expr(
        ast=_decode_ast(ast),
        type=kind,
        rows=rows,
        reads=frozenset(
            Symbol(SymbolKind(symbol_kind), name, type_, None if scope is None else VariableScope(scope), stored, rank, own_row)
            for symbol_kind, name, type_, scope, stored, rank, own_row in (_record(read, 7, "read symbol") for read in reads)
        ),
        context=ReadContext(
            label=label,
            variable_scopes=frozenset(VariableScope(scope) for scope in scopes),
            item=_decode_item_binding(item),
            self_item=_decode_item_binding(self_item),
            engine=engine,
            locals=locals_,
            carries=frozenset(carries),
            draw_rows=draw_rows,
            affordance_row=affordance_row,
        ),
        origin=Origin(origin_path if root is None else root / origin_path, line, column, pointer),
    )


def _record(payload: Any, arity: int, label: str) -> list[Any]:
    if not isinstance(payload, list) or len(payload) != arity:
        raise ValueError(f"Expected {label} record with {arity} fields")
    return payload


# Only resolved command syntax crosses the artifact boundary. The expression
# operands are stored separately as checked Exprs keyed by their lexical sites.
_COMMAND_OPERANDS = (
    "path",
    "value_expr",
    "effect_id",
    "target",
    "target_expr",
    "intensity",
    "item_type",
    "position",
    "position_expr",
    "quantity",
    "initial_state",
    "sample_distribution",
    "sample_params",
    "sample_store_path",
    "condition_expr",
    "collection",
    "slot",
    "collection_expr",
    "switch_expr",
    "delay_ticks_expr",
)
_COMMAND_BLOCKS = (
    "then_commands",
    "else_commands",
    "body",
    "default_commands",
    "parallel_commands",
    "delay_commands",
)
_COMMAND_FIELDS = frozenset(("type", "cases", *_COMMAND_OPERANDS, *_COMMAND_BLOCKS))


def encode_commands(commands: Sequence[CommandNode]) -> list[dict[str, Any]]:
    return [
        {
            "type": command.type.value,
            **{field: getattr(command, field) for field in _COMMAND_OPERANDS},
            **{field: encode_commands(getattr(command, field)) for field in _COMMAND_BLOCKS},
            "cases": [{"when": when, "commands": encode_commands(body)} for when, body in command.cases],
        }
        for command in commands
    ]


def decode_commands(payload: Any, *, field_name: str) -> tuple[CommandNode, ...]:
    if not isinstance(payload, list):
        raise ValueError(f"Compiled universe cache field '{field_name}' must be a command list")
    return tuple(_decode_command(command, f"{field_name}[{index}]") for index, command in enumerate(payload))


def _command_fields(payload: Any, fields_: frozenset[str], name: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"Compiled universe cache field '{name}' must be a mapping")
    unknown = payload.keys() - fields_
    if unknown:
        raise ValueError(f"Compiled universe cache field '{name}' has unknown fields: {sorted(unknown)}")
    missing = fields_ - payload.keys()
    if missing:
        raise ValueError(f"Compiled universe cache is missing required field '{name}.{min(missing)}'; recompile the config pack.")
    return payload


def _decode_command(payload: Any, field_name: str) -> CommandNode:
    node = _command_fields(payload, _COMMAND_FIELDS, field_name)
    if not isinstance(node["cases"], list):
        raise ValueError(f"Compiled universe cache field '{field_name}.cases' must be a list")
    cases = []
    for index, data in enumerate(node["cases"]):
        case_field = f"{field_name}.cases[{index}]"
        case = _command_fields(data, frozenset(("when", "commands")), case_field)
        cases.append((case["when"], decode_commands(case["commands"], field_name=f"{case_field}.commands")))
    operands: dict[str, Any] = {field: node[field] for field in _COMMAND_OPERANDS}
    operands.update({field: decode_commands(node[field], field_name=f"{field_name}.{field}") for field in _COMMAND_BLOCKS})
    try:
        kind = CommandType(node["type"])
    except ValueError as exc:
        raise ValueError(f"Compiled universe cache field '{field_name}.type' is invalid: {exc}") from exc
    return CommandNode(type=kind, cases=cases, **operands)
