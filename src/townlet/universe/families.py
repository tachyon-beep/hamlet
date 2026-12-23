"""The compiler's declaration vocabulary and its per-family policies."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum, auto
from itertools import chain
from typing import TYPE_CHECKING, Any, Protocol, cast, overload

from pydantic import BaseModel, ConfigDict, StrictInt, ValidationError

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_config import AffordancesConfig
from townlet.config.arena_config import SPARSE_GRID_DOMAIN, ArenaConfig, GridArena
from townlet.config.brain_config import BrainConfig
from townlet.config.candidate_config import CandidateConfig
from townlet.config.drive_config import DriveConfig
from townlet.config.effects_config import EFFECT_SEMANTICS_VERSION, EffectsConfig
from townlet.config.evaluation_config import EvaluationConfig, EvaluationWorlds
from townlet.config.experiment_config import ExperimentConfig
from townlet.config.functions_config import FunctionsConfig
from townlet.config.groups_config import GroupsConfig, WorldVariablesConfig
from townlet.config.items_config import SPAWN_SEMANTICS_VERSION, AuthoredItemsConfig, ItemsAppearanceConfig, ItemsCatalogConfig
from townlet.config.learner_config import LearnerConfig
from townlet.config.level_config import AuthoredLevelConfig
from townlet.config.measures_config import FinalExpression, MeasureConfig, MeasuresConfig
from townlet.config.movement_config import MovementConfig
from townlet.config.practice_config import PracticeConfig
from townlet.config.presentation_config import PresentationConfig
from townlet.config.rules_config import RulesConfig
from townlet.config.run_config import RunConfig
from townlet.config.stratum_config import StratumConfig
from townlet.config.terminals_config import TerminalsConfig
from townlet.config.variables_config import VariablesConfig
from townlet.identity import ResolvedValue, identity, resolve_value
from townlet.universe.source_map import validation_pointer, variable_location_key

if TYPE_CHECKING:
    from townlet.universe.declarations import Decl, DeclarationStore
    from townlet.vfs.transition_schedule import VTCTransitionSchedule
    from townlet.world.expression.checked import Expr, Origin

FamilyValues = dict[str, BaseModel | None]
FamilyHashes = dict[str, str | None]


class Scope(Enum):
    PACK = auto()
    LEVEL = auto()
    LEVEL_WITH_PACK_DEFAULT = auto()
    # Brain also records the authored pack baseline in the compiled artifact.
    PACK_REPLACEABLE_PER_LEVEL = auto()

    def admits(self, level: bool) -> bool:
        return self is Scope.LEVEL_WITH_PACK_DEFAULT or self.stored_at(level)

    def stored_at(self, level: bool) -> bool:
        return self is Scope.PACK_REPLACEABLE_PER_LEVEL or level == (self is not Scope.PACK)


class Role(Enum):
    GATES_RESUME = auto()
    GATES_TRANSFER = auto()
    RECORDED = auto()
    NONE = auto()


class Lookup(Protocol):
    @property
    def family_values(self) -> FamilyValues: ...


class RequiredConfig[M: BaseModel]:
    """Typed runtime access to a required declaration, not another field inventory."""

    def __init__(self, key: str, schema: type[M]) -> None:
        self.key = key
        self.schema = schema

    @overload
    def __get__(self, instance: None, owner: type) -> RequiredConfig[M]: ...
    @overload
    def __get__(self, instance: Any, owner: type) -> M: ...
    def __get__(self, instance: Any, owner: type) -> RequiredConfig[M] | M:
        if instance is None:
            return self
        return self.read(cast(Lookup, instance).family_values)

    def read(self, values: FamilyValues) -> M:
        value = values[self.key]
        if not isinstance(value, self.schema):
            raise ValueError(f"Family {self.key!r} requires {self.schema.__name__}, got {type(value).__name__}")
        return value


class OptionalConfig[M: BaseModel]:
    def __init__(self, key: str, schema: type[M]) -> None:
        self.key = key
        self.schema = schema

    @overload
    def __get__(self, instance: None, owner: type) -> OptionalConfig[M]: ...
    @overload
    def __get__(self, instance: Any, owner: type) -> M | None: ...
    def __get__(self, instance: Any, owner: type) -> OptionalConfig[M] | M | None:
        if instance is None:
            return self
        return self.read(cast(Lookup, instance).family_values)

    def read(self, values: FamilyValues) -> M | None:
        value = values[self.key]
        if value is not None and not isinstance(value, self.schema):
            raise ValueError(f"Family {self.key!r} requires {self.schema.__name__} or None, got {type(value).__name__}")
        return value


# Share each descriptor across parsed and compiled products. During decoding,
# read the same typed value before the enclosing product can be constructed.
PACK_GROUPS = RequiredConfig("groups", GroupsConfig)
WORLD_VARIABLES = RequiredConfig("variables", WorldVariablesConfig)
ITEM_BEHAVIORS = OptionalConfig("items", AuthoredItemsConfig)


def lowered_variables(values: FamilyValues) -> VariablesConfig:
    return PACK_GROUPS.read(values).lower_variables(WORLD_VARIABLES.read(values))


def lowered_items(values: FamilyValues) -> ItemsCatalogConfig | None:
    catalog = PACK_GROUPS.read(values).lower_items(ITEM_BEHAVIORS.read(values))
    return catalog if catalog is not None and catalog.has_arena else None


PACK_EFFECTS = OptionalConfig("effects", EffectsConfig)
PACK_FUNCTIONS = OptionalConfig("functions", FunctionsConfig)
AUTHORED_LEVEL = RequiredConfig("level", AuthoredLevelConfig)
LEVEL_ARENA = OptionalConfig("arena", ArenaConfig)
LEVEL_MEASURES = OptionalConfig("measures", MeasuresConfig)
LEVEL_MOVEMENT = OptionalConfig("movement", MovementConfig)
LEVEL_PRACTICE = OptionalConfig("practice", PracticeConfig)
LEVEL_CANDIDATE = OptionalConfig("candidate", CandidateConfig)


class HashLookup(Protocol):
    @property
    def family_hashes(self) -> FamilyHashes: ...


class FamilyHash:
    """Expose a named digest to a typed consumer without storing it twice."""

    def __init__(self, key: str) -> None:
        self.key = key

    @overload
    def __get__(self, instance: None, owner: type) -> FamilyHash: ...
    @overload
    def __get__(self, instance: Any, owner: type) -> str | None: ...
    def __get__(self, instance: Any, owner: type) -> FamilyHash | str | None:
        if instance is None:
            return self
        return cast(HashLookup, instance).family_hashes[self.key]


Identity = Callable[[Any], str | tuple[str, str] | None]


@dataclass(frozen=True)
class MemberIdentity:
    """Resolve one member and identify the field to mark on a collision (None for a scalar)."""

    field: str | None
    identify: Identity

    def __call__(self, value: Any) -> str | tuple[str, str] | None:
        return self.identify(value)


@dataclass(frozen=True)
class Catalog:
    """Declare how each list independently identifies and merges its members.

    Lists keep authored order unless the schema explicitly treats their members
    as unordered (for example, effects indexed by id).
    ``keyed`` names mappings that every fragment writes and that merge by key: a key in two
    fragments is refused, naming both."""

    identity: Mapping[str, MemberIdentity]
    headers: frozenset[str]
    keyed: frozenset[str]


SINGLETON = None


@dataclass(frozen=True)
class HashContext:
    shared: Mapping[str, Expr]
    level: Mapping[str, Expr]
    #: The level being hashed; None for pack-scope families, whose operands carry no level prefix.
    level_name: str | None
    #: The level's lowered programs: the ``rules`` and ``movement`` identities (None outside a level).
    schedule: VTCTransitionSchedule | None
    #: What a drive or learner expression that calls a function stands for (``CompiledRewards.written_as``).
    texts: Mapping[str, str]


@dataclass(frozen=True)
class Family[M: BaseModel]:
    key: str
    schema: type[M]
    scope: Scope
    required: bool
    merge: Catalog | None
    identity: Role
    # Some DTOs also model their top-level wrapper for runtime access. This is a
    # schema adapter after discovery, not a second accepted YAML spelling.
    dto_wrapper: bool = False
    pack_field: str | None = None
    project_identity: Callable[[M, HashContext], object | None] | None = None
    # Names how the engine carries out this declaration, when that can change while the text stays.
    semantics: str | None = None
    # Whether a declaration has anything for ``semantics`` to act on. None: it always has.
    semantics_apply: Callable[[M], bool] | None = None
    verify_on_export: bool = False
    validate: Callable[[Decl[M], DeclarationStore], None] | None = None
    lower: (
        Callable[[DeclarationStore, Mapping[tuple[str | None, str], Decl[BaseModel]]], dict[tuple[str | None, str], Decl[BaseModel]]] | None
    ) = None
    validate_input: Callable[[Decl[Mapping[str, Any]], DeclarationStore], None] | None = None
    entity_key: Callable[[str | tuple[str, str]], str] | None = None
    aliases: Mapping[str, MemberIdentity] | None = None
    stamp_checkpoint: bool = True

    def __post_init__(self) -> None:
        if self.schema.model_config.get("extra") != "forbid":
            raise TypeError(f"Declaration schema for '{self.key}' must forbid extra fields")

    def required_at(self, level: bool) -> bool:
        return self.required and (self.scope.stored_at(True) if level else self.scope is Scope.PACK)

    def effective_decl[T](self, declarations: Mapping[tuple[str | None, str], Decl[T]], scope: str | None) -> Decl[T] | None:
        declaration = declarations.get((scope, self.key))
        if declaration is None and scope is not None and self.scope.admits(False) and self.scope.admits(True):
            return declarations.get((None, self.key))
        return declaration

    def field(self, level: bool) -> str:
        if level:
            return self.key
        if self.pack_field is not None:
            return self.pack_field
        return f"pack_{self.key}" if self.scope is Scope.PACK_REPLACEABLE_PER_LEVEL else self.key

    def hash_field(self, level: bool) -> str:
        if self.scope is Scope.PACK_REPLACEABLE_PER_LEVEL:
            return f"{self.field(level)}_hash"
        return f"{self.key}_hash"

    def hash(self, value: M | None, ctx: HashContext, *, level: bool) -> str | None:
        if value is None:
            return None
        scoped = f"{self.key}:"
        if level:
            assert ctx.level_name is not None, f"level-scope {self.key} identity needs its level"
            scoped = f"levels/{ctx.level_name}/{scoped}"
        operands: dict[str, Expr | str] = {key: text for key, text in ctx.texts.items() if key.startswith(scoped)}
        operands.update({key: expr for key, expr in chain(ctx.shared.items(), ctx.level.items()) if key.startswith(scoped)})
        projected: object = value
        if self.project_identity is not None:
            projected = self.project_identity(value, ctx)
        elif self.dto_wrapper:
            projected = getattr(value, self.key)
        if projected is None:
            return None
        if not isinstance(projected, ResolvedValue):
            projected = resolve_value(projected, site=scoped, operands=operands)
        if self.semantics is not None and (self.semantics_apply is None or self.semantics_apply(value)):
            projected = (self.semantics, projected)
        return identity(projected)

    def input_value(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return {self.key: payload} if self.dto_wrapper else dict(payload)

    @property
    def member_identities(self) -> Mapping[str, MemberIdentity]:
        if self.merge is not None:
            return self.merge.identity
        return self.aliases if self.aliases is not None else {}

    @property
    def ordered_lists(self) -> frozenset[str]:
        """Array positions are part of identity unless the DTO explicitly says otherwise."""
        if self.merge is None:
            return frozenset()
        ordered = set()
        for field in self.merge.identity:
            metadata = self.schema.model_fields[field].json_schema_extra
            if not isinstance(metadata, dict) or metadata.get("identity_unordered") is not True:
                ordered.add(field)
        return frozenset(ordered)


class CustomActionLabels(BaseModel):
    model_config = ConfigDict(extra="forbid")
    custom: dict[StrictInt, str]


def _field_value(value: Any, name: str) -> str | None:
    if isinstance(value, Mapping):
        field = value.get(name)
        if isinstance(field, str) and field:
            return field
    return None


def _field(name: str) -> MemberIdentity:
    return MemberIdentity(name, lambda value: _field_value(value, name))


def _rule_id(value: Any) -> str | None:
    # TransitionRuleConfig strips whitespace before binding the rule to its writes.
    name = _field_value(value, "id")
    return name.strip() if name else None


def _resolved_rule_identity(value: RulesConfig, ctx: HashContext) -> ResolvedValue:
    # Lowering has already bound the operands and ordered writes by resolved phase and priority.
    assert ctx.schedule is not None
    return resolve_value((value.version, ctx.schedule.transition_rule_program), site="", operands={})


def _movement_identity(value: MovementConfig, ctx: HashContext) -> ResolvedValue:
    # The declaration only names functions. Two spellings that run the same programs are one movement.
    assert ctx.schedule is not None
    return resolve_value((value.version, ctx.schedule.movement_program), site="", operands={})


_TRAIT_ENTITIES: Mapping[str, tuple[str, str, Identity]] = {
    "variables": ("variable", "declarations", _field("id")),
    "effects": ("effect", "effect_definitions", _field("id")),
    "affordances": ("affordance", "affordances", _field("name")),
    "groups": ("group", "groups", _field("name")),
}


def _entities(key: str, value: Mapping[str, Any]) -> list[str]:
    _noun, field, entity = _TRAIT_ENTITIES[key]
    members = value.get(field)
    if not isinstance(members, list):
        return []
    if key == "groups":
        members = [member for member in members if isinstance(member, Mapping) and member.get("kind") == "item"]
    return [name for name in map(entity, members) if isinstance(name, str)]


def _listing(names: list[str]) -> str:
    if not names:
        return "none"
    return ", ".join(names)


def _article(noun: str) -> str:
    return "an" if noun[0] in "aeiou" else "a"


def _group_trait_targets(store: DeclarationStore) -> tuple[list[str], set[str]]:
    """Names come from group membership, even for a variable hidden from observations."""
    qualified: list[str] = []
    interchangeable: set[str] = set()
    groups = store.raw_decl("groups", None)
    if groups is None or not isinstance(rows := groups.value.get("groups"), list):
        return qualified, interchangeable
    for row in rows:
        if not isinstance(row, Mapping) or (owner := _field_value(row, "name")) is None:
            continue
        if row.get("kind") == "item" and row.get("identity") == "interchangeable":
            interchangeable.add(owner)
        if isinstance(members := row.get("members"), list):
            for member in members:
                if isinstance(member, Mapping) and member.get("type") != "collection" and (name := _field_value(member, "id")) is not None:
                    qualified.append(f"{owner}:{name}")
    return qualified, interchangeable


def _check_traits(declaration: Decl[Mapping[str, Any]], store: DeclarationStore) -> None:
    """Check names at their original list positions, before the DTO canonicalizes order."""
    _check_trait_mapping(declaration, store, "traits")
    if declaration.family.key == "groups":
        _check_trait_mapping(declaration, store, "member_traits")


def _check_trait_mapping(declaration: Decl[Mapping[str, Any]], store: DeclarationStore, field: str) -> None:
    from townlet.universe.error_codes import ErrorCode
    from townlet.world.expression.references import IDENTIFIER_GRAMMAR, is_identifier

    family = declaration.family.key
    traits = declaration.value.get(field)
    if not isinstance(traits, Mapping) or not traits:
        return  # The schema reports a missing or malformed mapping.
    qualified, interchangeable = _group_trait_targets(store)
    if field == "member_traits":
        noun = "member"
        own = qualified
    else:
        noun = _TRAIT_ENTITIES[family][0]
        own = _entities(family, declaration.value)
        if family == "groups":
            own = [name for name in own if name not in interchangeable]
    elsewhere = {
        name: other
        for (_scope, other), raw in store.declarations.items()
        if other != family and other in _TRAIT_ENTITIES
        for name in _entities(other, raw.value)
    }

    def refuse(message: str, pointer: str) -> None:
        store.errors.add(message, code=ErrorCode.TRAIT_DECLARATION, location=declaration.at(pointer).location)

    for trait, members in traits.items():
        pointer = f"{field}.{trait}"
        where = f"Trait '{trait}' in {family}.{field}"
        if not isinstance(trait, str) or not is_identifier(trait):
            refuse(f"Trait {trait!r} in {family}.{field} is not an identifier ({IDENTIFIER_GRAMMAR}).", pointer)
            continue
        if not isinstance(members, list):
            continue  # The schema reports a list that is not one.
        if not members:
            refuse(f"{where} lists no {noun}s. List the {noun}s that play it, or delete the trait.", pointer)
        seen: set[str] = set()
        for index, member in enumerate(members):
            if not isinstance(member, str):
                continue  # The schema reports a name that is not a string.
            at = f"{pointer}[{index}]"
            if member in seen:
                refuse(f"{where} lists '{member}' twice.", at)
                continue
            seen.add(member)
            if member in own:
                continue
            if family == "groups" and field == "traits" and member in interchangeable:
                refuse(f"{where} names interchangeable group '{member}'. Use identity: observed.", at)
                continue
            if (other := elsewhere.get(member)) is not None:
                other_noun = _TRAIT_ENTITIES[other][0]
                remedy = f"Name it under {other}.traits."
                if other == "groups" and member in interchangeable:
                    remedy = "Only observed item groups carry group traits. Use groups.traits with identity: observed."
                refuse(
                    f"{where} names '{member}', which is {_article(other_noun)} {other_noun}, not {_article(noun)} {noun}. {remedy}",
                    at,
                )
            else:
                matches = [entry for entry in qualified if member in (entry, entry.replace(":", "."), entry.split(":", 1)[1])]
                if len(matches) == 1:
                    remedy = f"Write '{matches[0]}'"
                    if field != "member_traits":
                        remedy += " under groups.member_traits"
                    refuse(f"{where} names '{member}'. {remedy}.", at)
                else:
                    refuse(f"{where} names '{member}', which is not a declared {noun}. Declared {noun}s: {_listing(own)}.", at)


def _variable_key(identity: str | tuple[str, str]) -> str:
    return variable_location_key(*identity) if isinstance(identity, tuple) else variable_location_key(None, identity)


def _label_collisions(declaration: Decl[Mapping[str, Any]], store: DeclarationStore) -> None:
    from townlet.universe.error_codes import ErrorCode

    if not isinstance(custom := declaration.value.get("custom"), Mapping):
        return
    seen: dict[int, Origin] = {}
    for key in custom:
        try:
            identity = int(key)
        except TypeError, ValueError:
            continue
        origin = declaration.at(f"custom.{key}" if isinstance(key, str) else f"custom[{key}]")
        if identity in seen:
            store.errors.add(
                f"Action label identifier {identity} is declared twice; first declared at {seen[identity].location}",
                code=ErrorCode.DECLARATION_COLLISION,
                location=origin.location,
            )
        else:
            seen[identity] = origin


def _lower_level(
    store: DeclarationStore,
    parsed: Mapping[tuple[str | None, str], Decl[BaseModel]],
) -> dict[tuple[str | None, str], Decl[BaseModel]]:
    from townlet.universe.clocks import lower_level

    return lower_level(store, parsed)


FAMILIES: tuple[Family[Any], ...] = (
    Family("experiment", ExperimentConfig, Scope.PACK, True, SINGLETON, Role.RECORDED, dto_wrapper=True),
    Family("stratum", StratumConfig, Scope.PACK, True, SINGLETON, Role.GATES_RESUME, dto_wrapper=True),
    Family(
        "groups",
        GroupsConfig,
        Scope.PACK,
        True,
        Catalog({"groups": _field("name")}, frozenset({"version"}), frozenset({"traits", "member_traits"})),
        Role.GATES_RESUME,
        validate_input=_check_traits,
    ),
    Family(
        "actions",
        ActionsConfig,
        Scope.PACK,
        True,
        SINGLETON,
        Role.GATES_RESUME,
        dto_wrapper=True,
        aliases={"custom_actions": _field("name")},
    ),
    Family(
        "brain",
        BrainConfig,
        Scope.PACK_REPLACEABLE_PER_LEVEL,
        True,
        SINGLETON,
        Role.GATES_RESUME,
        pack_field="pack_brain",
        verify_on_export=True,
    ),
    Family(
        "items",
        AuthoredItemsConfig,
        Scope.PACK,
        False,
        Catalog(
            {"item_types": _field("id"), "actions": _field("name")},
            frozenset({"version", "max_items_in_world", "arena_capacity", "projection"}),
            frozenset(),
        ),
        Role.GATES_RESUME,
        pack_field="items_catalog",
        project_identity=lambda value, _: value if value.item_types or value.arena_capacity else None,
    ),
    Family(
        "variables",
        WorldVariablesConfig,
        Scope.PACK,
        True,
        Catalog(
            {"declarations": _field("id")},
            frozenset({"version"}),
            frozenset({"traits"}),
        ),
        Role.GATES_RESUME,
        entity_key=_variable_key,
        validate_input=_check_traits,
    ),
    Family(
        "effects",
        EffectsConfig,
        Scope.PACK,
        False,
        Catalog(
            {"effect_definitions": _field("id")}, frozenset({"version", "max_active_effects", "execution_limits"}), frozenset({"traits"})
        ),
        Role.GATES_RESUME,
        validate_input=_check_traits,
        semantics=EFFECT_SEMANTICS_VERSION,
        # An empty catalog is a common declaration. It has nothing to tick, so its runs continue.
        semantics_apply=lambda effects: bool(effects.effect_definitions),
    ),
    # Each expression's identity already holds what its calls mean, so a name or a file moves no hash.
    Family(
        "functions",
        FunctionsConfig,
        Scope.PACK,
        False,
        Catalog({"functions": _field("name")}, frozenset({"version"}), frozenset()),
        Role.NONE,
    ),
    Family("action_labels", CustomActionLabels, Scope.PACK, False, SINGLETON, Role.NONE, validate_input=_label_collisions),
    Family("presentation", PresentationConfig, Scope.PACK, False, SINGLETON, Role.NONE),
    Family("level", AuthoredLevelConfig, Scope.LEVEL, True, SINGLETON, Role.GATES_RESUME, lower=_lower_level, verify_on_export=True),
    Family(
        "affordances",
        AffordancesConfig,
        Scope.LEVEL_WITH_PACK_DEFAULT,
        True,
        Catalog({"affordances": _field("name")}, frozenset({"version"}), frozenset({"traits"})),
        Role.GATES_RESUME,
        validate_input=_check_traits,
    ),
    Family(
        "rules",
        RulesConfig,
        Scope.LEVEL_WITH_PACK_DEFAULT,
        False,
        Catalog({"rules": MemberIdentity("id", _rule_id)}, frozenset({"version"}), frozenset()),
        Role.GATES_RESUME,
        project_identity=_resolved_rule_identity,
    ),
    # Optional here because an aspatial pack has none. A pack with space must declare it.
    Family(
        "movement",
        MovementConfig,
        Scope.LEVEL_WITH_PACK_DEFAULT,
        False,
        SINGLETON,
        Role.GATES_RESUME,
        project_identity=_movement_identity,
    ),
    Family("terminals", TerminalsConfig, Scope.LEVEL_WITH_PACK_DEFAULT, False, SINGLETON, Role.GATES_RESUME, dto_wrapper=True),
    Family("drive", DriveConfig, Scope.LEVEL_WITH_PACK_DEFAULT, True, SINGLETON, Role.GATES_RESUME),
    Family(
        "arena",
        ArenaConfig,
        Scope.LEVEL_WITH_PACK_DEFAULT,
        False,
        SINGLETON,
        Role.GATES_RESUME,
        dto_wrapper=True,
        verify_on_export=True,
        project_identity=lambda value, _: (
            (SPARSE_GRID_DOMAIN, value.arena) if isinstance(value.arena, GridArena) and value.arena.sparse_placement else value.arena
        ),
    ),
    Family("learner", LearnerConfig, Scope.LEVEL_WITH_PACK_DEFAULT, True, SINGLETON, Role.GATES_RESUME, verify_on_export=True),
    Family(
        "run",
        RunConfig,
        Scope.LEVEL,
        True,
        SINGLETON,
        Role.GATES_RESUME,
        project_identity=lambda value, _: value.identity,
        verify_on_export=True,
    ),
    Family(
        "evaluation_worlds",
        EvaluationWorlds,
        Scope.PACK,
        True,
        SINGLETON,
        Role.RECORDED,
        stamp_checkpoint=False,
        verify_on_export=True,
    ),
    Family(
        "evaluation",
        EvaluationConfig,
        Scope.LEVEL_WITH_PACK_DEFAULT,
        True,
        SINGLETON,
        Role.RECORDED,
        stamp_checkpoint=False,
        verify_on_export=True,
    ),
    Family(
        "measures",
        MeasuresConfig,
        Scope.LEVEL_WITH_PACK_DEFAULT,
        False,
        SINGLETON,
        Role.RECORDED,
        dto_wrapper=True,
        stamp_checkpoint=False,
        verify_on_export=True,
    ),
    Family("practice", PracticeConfig, Scope.LEVEL_WITH_PACK_DEFAULT, False, SINGLETON, Role.GATES_RESUME, verify_on_export=True),
    Family("candidate", CandidateConfig, Scope.LEVEL_WITH_PACK_DEFAULT, False, SINGLETON, Role.RECORDED, verify_on_export=True),
    Family(
        "items_appearance",
        ItemsAppearanceConfig,
        Scope.LEVEL_WITH_PACK_DEFAULT,
        False,
        SINGLETON,
        Role.GATES_RESUME,
        # One appearance rule per item type: respawn timers, rule cursors and the despawn
        # re-arm are keyed by item type, so a second rule could never govern respawn.
        aliases={"items": _field("item_type")},
        semantics=SPAWN_SEMANTICS_VERSION,
    ),
)


def scoped_families(level: bool) -> Iterable[Family[Any]]:
    """Families carried by the compiled pack or level, independent of authoring scope."""
    return (family for family in FAMILIES if family.scope.stored_at(level))


def scope_values(parsed: Mapping[tuple[str | None, str], Decl[BaseModel]], scope: str | None) -> FamilyValues:
    values: FamilyValues = {}
    for family in scoped_families(scope is not None):
        decl = parsed.get((scope, family.key))
        if decl is None:
            values[family.key] = None
        else:
            values[family.key] = decl.value
    return values


def typed_decl[M: BaseModel](declaration: Decl[BaseModel], model: type[M]) -> Decl[M]:
    assert isinstance(declaration.value, model)
    return cast("Decl[M]", declaration)


def effective_values(pack: FamilyValues, level: FamilyValues) -> tuple[FamilyValues, frozenset[str]]:
    """Project validated declarations to the level representation carried by the artifact."""
    result = dict(level)
    replacements = set()
    for family in scoped_families(True):
        if family.scope is Scope.PACK_REPLACEABLE_PER_LEVEL:
            if result[family.key] is None:
                result[family.key] = pack[family.key]
            else:
                replacements.add(family.key)
    arena = LEVEL_ARENA.read(result)
    if arena is not None and isinstance(arena.arena, GridArena):
        result[LEVEL_ARENA.key] = ArenaConfig(arena=arena.arena.lower_zones())
    return result, frozenset(replacements)


def _scope_hashes(values: FamilyValues, ctx: HashContext, *, level: bool) -> FamilyHashes:
    return {
        family.hash_field(level): family.hash(values[family.key], ctx, level=level)
        for family in scoped_families(level)
        if family.identity is not Role.NONE
    }


def measure_as_written(measure: MeasureConfig, name: str, level_name: str | None, checked: Mapping[str, Expr]) -> MeasureConfig:
    """The measure with what its expressions stand for, so that moving a formula into a function changes nothing."""
    key = f"levels/{level_name}/measures:{name}"
    select, source = checked[f"{key}.select"], measure.source
    if select.written_as is not None:
        measure = measure.model_copy(update={"select": select.written_as})
    if isinstance(source, FinalExpression) and (text := checked[f"{key}.source.expression"].written_as) is not None:
        measure = measure.model_copy(update={"source": source.model_copy(update={"expression": text})})
    return measure


def bind_progress_measure(values: FamilyValues, hashes: FamilyHashes, ctx: HashContext) -> None:
    """Only the selected declaration feeds training. Reporting-only changes allow resume."""
    selected = AUTHORED_LEVEL.read(values).progress_measure
    if selected is not None:
        measures = LEVEL_MEASURES.read(values)
        if measures is None or selected not in measures.measures:
            raise ValueError(f"Missing progress_measure {selected!r} for level {ctx.level_name!r}")
        measure = measure_as_written(measures.measures[selected], selected, ctx.level_name, ctx.level)
        hashes["level_hash"] = identity((hashes["level_hash"], measure))


def level_hashes(values: FamilyValues, ctx: HashContext) -> FamilyHashes:
    hashes = _scope_hashes(values, ctx, level=True)
    bind_progress_measure(values, hashes, ctx)
    return hashes


def pack_hashes(pack: FamilyValues, ctx: HashContext) -> FamilyHashes:
    return _scope_hashes(pack, ctx, level=False)


def artifact_hash_fields(level: bool) -> Iterable[tuple[str, Family[Any]]]:
    for family in scoped_families(level):
        if family.identity is not Role.NONE:
            yield family.hash_field(level), family


def replacement_field(family: Family[Any]) -> str:
    return f"{family.key}_replaced"


def artifact_family_fields(level: bool) -> tuple[str, ...]:
    return (
        *(family.field(level) for family in scoped_families(level)),
        *(key for key, _ in artifact_hash_fields(level)),
        *(replacement_field(family) for family in scoped_families(level) if level and family.scope is Scope.PACK_REPLACEABLE_PER_LEVEL),
    )


def _cache_value(value: Any) -> Any:
    """Lower a Python-mode model dump to MessagePack values without stringifying map keys."""
    if isinstance(value, Enum):
        return _cache_value(value.value)
    if isinstance(value, dict):
        return {_cache_value(key): _cache_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_cache_value(item) for item in value]
    return value


def encode_declarations(
    values: FamilyValues,
    replacements: frozenset[str],
    *,
    level: bool,
) -> dict[str, Any]:
    encoded: dict[str, Any] = {}
    for family in scoped_families(level):
        value = values[family.key]
        # Preserve authored presence: the variable schema, for example, distinguishes
        # an absent initializer from an explicitly authored null reference.
        if value is None:
            encoded[family.field(level)] = None
        else:
            encoded[family.field(level)] = _cache_value(value.model_dump(by_alias=True, exclude_unset=True))
        if level and family.scope is Scope.PACK_REPLACEABLE_PER_LEVEL:
            encoded[replacement_field(family)] = family.key in replacements
    return encoded


def encode_families(
    values: FamilyValues,
    hashes: FamilyHashes,
    replacements: frozenset[str],
    *,
    level: bool,
) -> dict[str, Any]:
    encoded = encode_declarations(values, replacements, level=level)
    return {**encoded, **{key: hashes[key] for key, _ in artifact_hash_fields(level)}}


def decode_families(
    payload: Mapping[str, Any],
    field_name: str,
    *,
    level: bool,
) -> tuple[FamilyValues, FamilyHashes, frozenset[str]]:
    values: FamilyValues = {}
    hashes: FamilyHashes = {}
    replacements = set()
    for family in scoped_families(level):
        field = family.field(level)
        data = payload[field]
        value = None
        if data is not None:
            try:
                value = family.schema.model_validate(data)
            except ValidationError as exc:
                errors = []
                for issue in exc.errors(include_url=False):
                    pointer = validation_pointer(data, issue["loc"], issue)
                    location = f"{field_name}.{field}"
                    if pointer:
                        location += f":{pointer}"
                    errors.append(f"Compiled universe cache field '{location}': {issue['msg']}")
                raise ValueError("\n".join(errors)) from exc
        if value is None and family.required_at(level):
            raise ValueError(f"{field_name}.{field}: required declaration cannot be null")
        values[family.key] = value
        if level and family.scope is Scope.PACK_REPLACEABLE_PER_LEVEL:
            replaced_field = replacement_field(family)
            replaced = payload[replaced_field]
            if not isinstance(replaced, bool):
                raise ValueError(f"{field_name}.{replaced_field} must be a boolean")
            if replaced:
                replacements.add(family.key)
    for key, family in artifact_hash_fields(level):
        digest = payload[key]
        required = family.required and (level or family.scope is Scope.PACK)
        if not isinstance(digest, str) and (digest is not None or required):
            raise ValueError(f"{field_name}.{key}: expected a declaration hash")
        hashes[key] = digest
    return values, hashes, frozenset(replacements)


@dataclass(frozen=True)
class CheckpointField:
    key: str
    family: Family[Any]
    role: Role
    stored_at_level: bool

    @property
    def nullable(self) -> bool:
        return not self.family.required_at(self.stored_at_level)


def checkpoint_fields(level: bool) -> Iterable[CheckpointField]:
    """Project the registry's declared roles onto checkpoint stamps."""
    for family in scoped_families(level):
        if family.identity is Role.NONE or not family.stamp_checkpoint:
            continue
        role = family.identity
        if not level and family.scope is Scope.PACK_REPLACEABLE_PER_LEVEL:
            role = Role.RECORDED
        yield CheckpointField(family.hash_field(level), family, role, level)


def resume_gate_hash(stamped_hashes: Mapping[str, str | None]) -> str:
    """Bind both declared inputs and how a world evaluates and samples them."""
    from townlet.effects import streams
    from townlet.vfs import schema_hashes

    declarations = {
        field.key: stamped_hashes[field.key]
        for scoped_to_level in (False, True)
        for field in checkpoint_fields(scoped_to_level)
        if field.role is Role.GATES_RESUME
    }
    return identity((schema_hashes.EXPRESSION_SEMANTICS_VERSION, streams.COMMAND_DRAW_DOMAIN, declarations))
