"""Structural identity of resolved values, independent of transport and source locations."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from townlet.world.expression.ast_nodes import ASTNode
from townlet.world.expression.sharing import shared_form

if TYPE_CHECKING:
    from townlet.world.expression.checked import Expr

type FrozenValue = str | int | float | bool | None | tuple[FrozenValue, ...]


@dataclass(frozen=True)
class ResolvedValue:
    """An immutable snapshot of a declaration with its checked operands in place."""

    tree: FrozenValue


def _json(value: FrozenValue) -> str:
    return dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def identity(value: object) -> str:
    """Hash a typed value, retaining sequence order and ignoring mapping order."""
    return sha256(_json(_freeze(value, "", {}, set())).encode("ascii")).hexdigest()


def resolve_value(value: object, *, site: str, operands: Mapping[str, Expr | str]) -> ResolvedValue:
    """Replace authored operands at their resolver sites before taking the snapshot.

    Site names locate operands during lowering and do not enter the resulting value.
    A resolver site that cannot be tied back to a field is a compiler error.
    """
    return resolve_values({site: value}, operands=operands)[site]


def resolve_values(values: Mapping[str, object], *, operands: Mapping[str, Expr | str]) -> dict[str, ResolvedValue]:
    """Resolve declarations by site, keeping each snapshot separate.

    The field walk assigns each operand to its declaration. Both member names
    and nested mapping keys can contain the separators used in site strings.
    """
    consumed: set[str] = set()
    resolved = {site: ResolvedValue(_freeze(value, site, operands, consumed)) for site, value in values.items()}
    if missing := operands.keys() - consumed:
        raise ValueError(f"Identity has no declaration field for checked operand {min(missing)!r}")
    return resolved


def _member_site(site: str, member: object) -> str:
    if not site or site.endswith(":"):
        return f"{site}{member}"
    return f"{site}.{member}"


def _freeze_field(
    value: object, site: str, operands: Mapping[str, Expr | str], consumed: set[str], metadata: Mapping[str, object]
) -> FrozenValue:
    named_members = cast(str | None, metadata.get("identity_named_members"))
    unordered = metadata.get("identity_unordered") is True
    if named_members is not None or unordered:
        assert isinstance(value, list | tuple)
        return _freeze_sequence(value, site, operands, consumed, named_members=named_members, unordered=unordered)
    return _freeze(value, site, operands, consumed)


def _freeze(value: object, site: str, operands: Mapping[str, Expr | str], consumed: set[str]) -> FrozenValue:
    if site in operands:
        consumed.add(site)
        return _freeze(operands[site], "", {}, set())
    if isinstance(value, ResolvedValue):
        return value.tree
    if isinstance(value, Enum):
        return _freeze(value.value, site, operands, consumed)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, BaseModel):
        members: list[FrozenValue] = []
        for name, field in type(value).model_fields.items():
            options: Mapping[str, object] = {}
            if isinstance(field.json_schema_extra, dict):
                options = field.json_schema_extra
            if options.get("identity") is False:
                continue
            if options.get("identity_if_present") is True and name not in value.model_fields_set:
                continue
            members.append(
                (
                    name,
                    _freeze_field(getattr(value, name), _member_site(site, field.alias or name), operands, consumed, options),
                )
            )
        # A model can pin a persisted identity tag across Python renames. Subclasses keep their own identity.
        attributes = vars(type(value))
        if "_identity_tag" in attributes:
            tag = attributes["_identity_tag"]
        else:
            tag = type(value).__qualname__
        return ("model", tag, tuple(members))
    if isinstance(value, ASTNode):
        return _freeze_expression(value)
    if is_dataclass(value) and not isinstance(value, type):
        return (
            "record",
            type(value).__qualname__,
            tuple(
                (
                    field.name,
                    _freeze_field(getattr(value, field.name), _member_site(site, field.name), operands, consumed, field.metadata),
                )
                for field in fields(value)
                if field.metadata.get("identity") is not False
            ),
        )
    if isinstance(value, Mapping):
        entries = (
            (_freeze(key, "", {}, set()), _freeze(child, _member_site(site, key), operands, consumed)) for key, child in value.items()
        )
        return ("mapping", tuple(sorted(entries, key=lambda entry: _json(entry[0]))))
    if isinstance(value, list | tuple):
        return _freeze_sequence(value, site, operands, consumed, named_members=None, unordered=False)
    if isinstance(value, set | frozenset):
        return _freeze_sequence(value, site, operands, consumed, named_members=None, unordered=True)
    raise TypeError(f"{type(value).__qualname__} is not a structural identity value at {site!r}")


def _freeze_expression(root: ASTNode) -> FrozenValue:
    """The tree as written out in full, or each calculation once where the tree cannot say it."""
    form = shared_form(root)
    if form is None:
        written: dict[int, FrozenValue] = {}

        def tree(node: ASTNode) -> FrozenValue:
            if id(node) not in written:
                written[id(node)] = _freeze_node(node, tree)
            return written[id(node)]

        return tree(root)
    position = form.position
    return ("shared", tuple(_freeze_node(node, lambda operand: ("entry", position[id(operand)])) for node in form.entries))


def _freeze_node(node: ASTNode, operand: Callable[[ASTNode], FrozenValue]) -> FrozenValue:
    def part(value: object) -> FrozenValue:
        if isinstance(value, ASTNode):
            return operand(value)
        if isinstance(value, tuple):
            return ("sequence", tuple(map(part, value)))
        return _freeze(value, "", {}, set())

    return (
        "record",
        type(node).__qualname__,
        tuple((field.name, part(getattr(node, field.name))) for field in fields(node) if field.metadata.get("identity") is not False),
    )


def _freeze_sequence(
    value: Iterable[object],
    site: str,
    operands: Mapping[str, Expr | str],
    consumed: set[str],
    *,
    named_members: str | None,
    unordered: bool,
) -> FrozenValue:
    if named_members is not None:
        # Name-keyed runtime sites are siblings of the authored collection.
        prefix = site.rsplit(":", 1)[0]
        sequence = [_freeze(child, f"{prefix}:{getattr(child, named_members)}:", operands, consumed) for child in value]
    else:
        sequence = [_freeze(child, f"{site}[{index}]", operands, consumed) for index, child in enumerate(value)]
    if unordered:
        sequence.sort(key=_json)
    return ("sequence", tuple(sequence))
