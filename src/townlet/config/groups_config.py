"""Schema 5 groups. Bind contained variables to their storage before compilation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Discriminator, Field, StrictInt, Tag, ValidationError, field_validator, model_validator
from pydantic_core import InitErrorDetails

from townlet.config.errors import DuplicateIdentifierError
from townlet.config.items_config import AuthoredItemsConfig, CollectionSource, ItemsCatalogConfig, ItemTypeConfig
from townlet.config.trait_roles import TraitRoles
from townlet.config.variables_config import VariableBody, VariableDeclaration, VariablesConfig
from townlet.vfs.collections import MAX_COLLECTION_SIZE, CollectionSpec
from townlet.vfs.schema import VariableScope
from townlet.world.expression.references import COLLECTION_OPERANDS, RESERVED_NAMES, is_identifier

GroupKind = Literal["agent", "item", "affordance"]
GroupIdentity = Literal["observed", "interchangeable"]
RESERVED_MEMBER_NAMES = RESERVED_NAMES | {"item", "all_agents", "active_effects"}


class GroupTraitError(ValueError):
    """The declaration loader also locates these errors in unsorted trait lists."""


class GroupBindingError(ValueError):
    """Cross-family refusal with a path for each authored field that caused it."""

    def __init__(self, message: str, sites: list[tuple[str, str]]) -> None:
        super().__init__(message)
        self.sites = sites


class Collection(BaseModel):
    """A bounded, ordered set of references to objects in the same world."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    type: Literal["collection"]
    capacity: StrictInt = Field(ge=1, le=MAX_COLLECTION_SIZE)
    holds: tuple[str, ...] = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def valid_id(cls, name: str) -> str:
        if name in RESERVED_MEMBER_NAMES or not is_identifier(name):
            raise ValueError(f"Collection member {name!r} must be an unreserved identifier")
        return name

    @field_validator("holds")
    @classmethod
    def distinct_groups(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(names)) != len(names):
            raise ValueError("Collection holds must list each item group once")
        return names


def _member_kind(value: object) -> str:
    if isinstance(value, Collection) or (isinstance(value, Mapping) and value.get("type") == "collection"):
        return "collection"
    return "variable"


Member = Annotated[
    Annotated[VariableBody, Tag("variable")] | Annotated[Collection, Tag("collection")],
    Discriminator(_member_kind),
]


def _validate_variables(members: Sequence[Member], scope: VariableScope, field: str, group: str | None) -> None:
    """Keep the exact source position of storage-dependent validation errors."""
    seen: set[str] = set()
    for index, member in enumerate(members):
        if member.id in seen:
            raise DuplicateIdentifierError(f"Duplicate {field} identifier {member.id!r}")
        seen.add(member.id)
        if isinstance(member, Collection):
            continue
        if isinstance(member.initial_value, dict) and scope == VariableScope.AFFORDANCE:
            raise ValueError(f"Declare {member.id!r}'s initial_value on each affordance group")
        try:
            bound = member.bind(scope, group)
        except ValidationError as exc:
            raise ValidationError.from_exception_data(
                "Variable",
                [
                    {
                        "type": "value_error",
                        "loc": (field, index, *issue["loc"]),
                        "input": issue["input"],
                        "ctx": {"error": ValueError(issue["msg"].removeprefix("Value error, "))},
                    }
                    for issue in exc.errors(include_url=False)
                ],
            ) from exc
        # Hash literal values in their declared numeric type. Keep omitted fields absent.
        if "initial_value" in member.model_fields_set:
            member.initial_value = bound.initial_value


class WorldVariablesConfig(BaseModel):
    """Only world variables live outside groups."""

    model_config = ConfigDict(extra="forbid")
    version: Literal["1.0"]
    declarations: list[VariableBody]
    traits: TraitRoles

    @model_validator(mode="after")
    def validate_world(self) -> Self:
        _validate_variables(self.declarations, VariableScope.GLOBAL, "declarations", None)
        return self


class GroupDeclaration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    kind: GroupKind
    capacity: StrictInt = Field(ge=1)
    identity: GroupIdentity
    members: list[Member]

    @model_validator(mode="after")
    def validate_group(self) -> Self:
        if self.name in COLLECTION_OPERANDS or (self.kind == "affordance" and self.name in {"item", "self"}):
            raise ValueError(f"Group name {self.name!r} is reserved for collection expressions")
        if not is_identifier(self.name):
            raise ValueError(f"Group name {self.name!r} must be an expression identifier")
        if self.kind == "agent" and self.capacity != 1:
            raise ValueError("Exactly one agent per world is supported. A45 introduces the agent axis.")
        if self.kind == "affordance" and self.capacity != 1:
            raise ValueError("An affordance group has capacity 1. Multiple instances of one affordance are unsupported.")
        if self.kind != "item" and self.identity != "observed":
            raise ValueError(f"A {self.kind} group must declare identity: observed")
        _validate_variables(self.members, VariableScope(self.kind), "members", self.name if self.kind == "item" else None)
        return self

    @property
    def variables(self) -> tuple[VariableBody, ...]:
        return tuple(member for member in self.members if isinstance(member, VariableBody))


def _affordance_schema(member: VariableBody) -> dict[str, object]:
    """Compare access roles without ordering them in the author's declaration."""
    schema = member.model_dump(exclude={"description", "initial_value"})
    for key in ("readable_by", "writable_by", "exposed_to"):
        schema[key] = sorted(schema[key])
    return schema


def _check_roles(roles: TraitRoles, field: str, allowed: set[str]) -> None:
    for role, names in roles.items():
        if not is_identifier(role):
            raise GroupTraitError(f"groups.{field} role {role!r} must be an identifier")
        if not names or len(names) != len(set(names)):
            raise GroupTraitError(f"groups.{field}.{role} must name one or more distinct entries")
        for name in names:
            if name not in allowed:
                raise GroupTraitError(f"groups.{field}.{role} names {name!r}. Choose from {sorted(allowed)}")


class GroupsConfig(BaseModel):
    """Authored group order determines catalog order and registry lowering."""

    model_config = ConfigDict(extra="forbid")
    version: Literal["1.0"]
    groups: list[GroupDeclaration]
    traits: TraitRoles
    member_traits: TraitRoles

    def of_kind(self, kind: GroupKind) -> tuple[GroupDeclaration, ...]:
        return tuple(group for group in self.groups if group.kind == kind)

    @property
    def agent(self) -> GroupDeclaration:
        (agent,) = self.of_kind("agent")
        return agent

    @property
    def affordances(self) -> tuple[GroupDeclaration, ...]:
        return self.of_kind("affordance")

    @property
    def collections(self) -> tuple[CollectionSpec, ...]:
        return tuple(
            CollectionSpec(group.name, group.kind, member.id, member.capacity, member.holds)
            for group in self.groups
            for member in group.members
            if isinstance(member, Collection)
        )

    @model_validator(mode="after")
    def validate_rosters(self) -> Self:
        if len({group.name for group in self.groups}) != len(self.groups):
            raise DuplicateIdentifierError("Duplicate group name. Group names are unique across all kinds.")
        if len(self.of_kind("agent")) != 1:
            raise ValueError("Declare exactly one agent group")
        items = self.of_kind("item")
        group_names = {group.name for group in items}
        errors: list[InitErrorDetails] = [
            {
                "type": "value_error",
                "loc": ("groups", row, "members", slot, "holds", index),
                "input": name,
                "ctx": {"error": ValueError(f"{member.id}.holds names undeclared or non-item group {name!r}")},
            }
            for row, group in enumerate(self.groups)
            for slot, member in enumerate(group.members)
            if isinstance(member, Collection)
            for index, name in enumerate(member.holds)
            if name not in group_names
        ]
        if errors:
            raise ValidationError.from_exception_data("Groups", errors)
        observed = {group.name for group in items if group.identity == "observed"}
        for role, names in self.traits.items():
            hidden = set(names).intersection(group.name for group in items if group.identity == "interchangeable")
            if hidden:
                raise GroupTraitError(f"groups.traits.{role} names interchangeable groups {sorted(hidden)}. Use identity: observed.")
        _check_roles(self.traits, "traits", observed)
        _check_roles(
            self.member_traits, "member_traits", {f"{group.name}:{member.id}" for group in self.groups for member in group.variables}
        )
        return self

    def lower_items(self, authored: AuthoredItemsConfig | None) -> ItemsCatalogConfig | None:
        """Join behaviour to named groups, independently of declaration order."""
        groups = {group.name: group for group in self.of_kind("item")}
        names: set[str] = set()
        if authored is not None:
            names = {item.id for item in authored.item_types}
        if names != groups.keys():
            sites = [
                ("groups", f"groups[{index}].name")
                for index, group in enumerate(self.groups)
                if group.kind == "item" and group.name not in names
            ]
            if authored is not None:
                sites.extend(
                    ("items", f"item_types[{index}].id") for index, item in enumerate(authored.item_types) if item.id not in groups
                )
            raise GroupBindingError(
                f"items.item_types and item groups must match. Missing behaviours {sorted(groups.keys() - names)}, "
                f"missing groups {sorted(names - groups.keys())}",
                sites,
            )
        if authored is None:
            return None
        for group in groups.values():
            if group.capacity > authored.arena_capacity:
                raise GroupBindingError(
                    f"Item group {group.name!r} has capacity {group.capacity} above the pooled arena size {authored.arena_capacity} "
                    "(items.arena_capacity)",
                    [("groups", f"groups[{self.groups.index(group)}].capacity"), ("items", "arena_capacity")],
                )
        catalog = ItemsCatalogConfig(
            version=authored.version,
            max_items_in_world=authored.max_items_in_world,
            arena_capacity=authored.arena_capacity,
            actions=authored.actions,
            projection=authored.projection,
            collections=self.collections,
            item_types=[
                ItemTypeConfig(
                    **item.model_dump(exclude_unset=True, by_alias=True), item_profile=item.id, capacity=groups[item.id].capacity
                )
                for item in authored.item_types
            ],
        )
        sources = {spec.path: spec for spec in catalog.collections if spec.kind != "item"}
        if catalog.projection is not None and (catalog.projection not in sources or sources[catalog.projection].kind != "agent"):
            raise GroupBindingError(
                f"Projection {catalog.projection!r} must name an agent collection or be null", [("items", "projection")]
            )
        for index, action in enumerate(catalog.actions):
            source = action.source
            path = f"actions[{index}]"
            if isinstance(source, CollectionSource):
                if source.path not in sources:
                    raise GroupBindingError(
                        f"Action {action.name!r} must name an agent or affordance collection, got {source.path!r}",
                        [("items", f"{path}.source.path")],
                    )
                if source.slot is not None and source.slot >= sources[source.path].capacity:
                    raise GroupBindingError(
                        f"Action {action.name!r} slot {source.slot} lies outside collection {source.path!r}",
                        [("items", f"{path}.source.slot")],
                    )
            if not catalog.candidates(action):
                raise GroupBindingError(
                    f"Action {action.name!r} has no provider of program {action.run!r} in its source", [("items", f"{path}.run")]
                )
        return catalog

    def _affordance_variables(self) -> list[VariableDeclaration]:
        """A VFS affordance column holds one value per affordance, in level order."""
        if not self.affordances:
            return []
        first, *others = self.affordances
        columns = first.variables
        for group in others:
            if [member.id for member in group.variables] != [member.id for member in columns]:
                raise GroupBindingError(
                    f"Affordance {group.name!r} must repeat the variable roster declared by {first.name!r}",
                    [("groups", f"groups[{self.groups.index(group)}].members")],
                )
        result = []
        for index, base in enumerate(columns):
            schema = _affordance_schema(base)
            initial = {first.name: base.initial_value}
            for group in others:
                member = group.variables[index]
                actual = _affordance_schema(member)
                if actual != schema:
                    field = next(name for name in type(base).model_fields if actual.get(name) != schema.get(name))
                    raise GroupBindingError(
                        f"Affordance roster member {base.id!r} must have the same schema in each group",
                        [("groups", f"groups[{self.groups.index(group)}].members[{index}].{field}")],
                    )
                if base.type != "scalar" and member.initial_value != base.initial_value:
                    raise GroupBindingError(
                        f"Only scalar affordance roster members support per-group initial values ({base.id!r})",
                        [("groups", f"groups[{self.groups.index(group)}].members[{index}].initial_value")],
                    )
                initial[group.name] = member.initial_value
            if base.type == "scalar":
                base = base.model_copy(update={"initial_value": initial})
            result.append(base.bind(VariableScope.AFFORDANCE, None))
        return result

    def lower_variables(self, world: WorldVariablesConfig) -> VariablesConfig:
        """Bind member variables in registry order and retain expression source paths."""
        declarations: list[VariableDeclaration] = []
        sites = {}
        for index, group in enumerate(self.groups):
            if group.kind == "agent":
                for position, member in enumerate(group.members):
                    if isinstance(member, VariableBody):
                        sites[len(declarations)] = f"groups:groups[{index}].members[{position}].expression"
                        declarations.append(member.bind(VariableScope.AGENT, None))
        declarations.extend(self._affordance_variables())
        for position, member in enumerate(world.declarations):
            sites[len(declarations)] = f"variables:declarations[{position}].expression"
            declarations.append(member.bind(VariableScope.GLOBAL, None))
        items = self.of_kind("item")
        declarations.extend(member.bind(VariableScope.ITEM, group.name) for group in items for member in group.variables)
        traits = {role: list(members) for role, members in world.traits.items()}
        kinds = {group.name: group.kind for group in self.groups}
        for role, names in self.member_traits.items():
            if role not in traits:
                traits[role] = []
            for qualified in names:
                owner, identifier = qualified.split(":", 1)
                traits[role].append(identifier if kinds[owner] == "agent" else qualified)
        for spec in self.collections:
            if spec.kind == "agent" and any(var.id == spec.path and var.scope != VariableScope.ITEM for var in declarations):
                raise ValueError(f"A variable named {spec.path!r} conflicts with the agent's collection")
        variables = VariablesConfig(
            version=world.version, declarations=declarations, item_profiles=[group.name for group in items], traits=traits
        )
        variables.bind_sites(sites)
        return variables
