"""Build a command-pipeline compiler from a canonical spelling schema, for unit tests.

Production builds its namespace with ``Namespace.of_registry`` from the compiled roster.
A test supplies a ``{spelling: type}`` mapping. Bare names describe registry variables.
Each ``item.x`` key describes state shared by every item group in the supplied collections.
Without collections, the fixture creates one test group. Bare names have agent scope
unless ``scopes`` states a different scope.
"""

from __future__ import annotations

from collections.abc import Mapping

from townlet.effects.compiler import CommandCompiler
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.namespace import ANY_ITEM, EFFECT_LOCALS, EFFECT_PIPELINE, INTERACTION_PIPELINE, CommandSymbols, Namespace, ReadContext
from townlet.vfs.schema import VariableScope
from townlet.world.expression.references import ReferenceKind, parse_reference

TEST_PROFILE = "test"
"""The item profile for a test without named groups."""


def namespace_from_schema(
    schema: Mapping[str, str], scopes: Mapping[str, str] | None = None, *, collections: tuple[CollectionSpec, ...] = ()
) -> Namespace:
    variables: list[tuple[str, VariableScope | str, str, tuple[int, ...]]] = []
    items: dict[str, str] = {}
    for spelling, value_type in schema.items():
        reference = parse_reference(spelling)
        if reference is None:
            raise ValueError(f"test schema key '{spelling}' is not a canonical spelling")
        declared = "scalar" if value_type == "float" else value_type
        if reference.kind == ReferenceKind.ITEM:
            items[reference.name] = declared
        elif reference.name not in EFFECT_LOCALS:
            variables.append((reference.name, (scopes or {}).get(reference.name, "agent"), declared, ()))
    # All referenced groups share the spelling schema in this fixture. Include
    # empty item owners whose only member is a collection.
    groups = {group for spec in collections for group in spec.holds}
    groups.update(spec.owner for spec in collections if spec.kind == "item")
    namespace = Namespace(variables=variables, item_profiles={group: items for group in groups or {TEST_PROFILE}})
    return namespace.with_collections(collections=collections, item_groups=tuple(sorted(groups)))


def command_symbols(schema: Mapping[str, str], scopes: Mapping[str, str] | None = None) -> CommandSymbols:
    return CommandSymbols(namespace=namespace_from_schema(schema, scopes), expressions={}, time_enabled=True)


def command_compiler(
    schema: Mapping[str, str],
    *,
    item: bool = False,
    effect: bool = True,
    time_enabled: bool = True,
    scopes: Mapping[str, str] | None = None,
    collections: tuple[CollectionSpec, ...] = (),
) -> CommandCompiler:
    context: ReadContext = (EFFECT_PIPELINE if effect else INTERACTION_PIPELINE).with_item(ANY_ITEM if item else None)
    return CommandCompiler(
        namespace_from_schema(schema, scopes, collections=collections), context=context, time_enabled=time_enabled, expressions={}
    )
