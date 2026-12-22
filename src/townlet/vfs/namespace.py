"""One resolver for every expression consumer.

A ``Namespace`` is the compiler's symbol table as an expression reads it: every
registry variable with its declared scope and type, and every item-state variable. A
``ReadContext`` says what one consumer's runtime serves: which registry scopes a bare
name may read, whether an item is in play, which
engine-provided and pipeline-local names exist, and which function requirements
(history, step, positions) the runtime carries.

``Namespace.entries(context)`` is the one enumeration of what a context can read,
keyed by the canonical spelling (``townlet.world.expression.references``). Every type
checker is fed ``schema(context)`` and every shape proof ``shapes(context)``, both
projections of that enumeration; every runtime context resolves a path through the
same grammar (``parse_reference``). ``refusal(path, context)`` names, for any other
spelling, the one spelling to write instead, so no alias is ever served.

The module also owns expression inlining: a
consumer that reads an expression variable reads the function, not a stored value,
unless the expression needs evaluation-time context; and a ``tick``-lifetime one that
cannot be inlined is refused, because tick state is reset before any consumer runs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

import torch

from townlet.vfs.collections import CollectionSpec
from townlet.vfs.schema import VariableScope, VariableShape, variable_element_shape
from townlet.world.expression.ast_nodes import (
    ASTNode,
    OperatorType,
    PathAccess,
    UnaryOp,
    Variable,
    children,
    read_paths,
    rewrite,
    walk_nodes,
)
from townlet.world.expression.checked import MAX_EXPRESSION_DEPTH
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import (
    EVERY_REQUIREMENT,
    REQUIRES_ACTIONS,
    REQUIRES_AGENT_ROSTER,
    REQUIRES_COLLECTIONS,
    REQUIRES_DAY_LENGTH,
    REQUIRES_HISTORY,
    REQUIRES_INTERACTIONS,
    REQUIRES_POSITIONS,
    REQUIRES_RANDOM,
    REQUIRES_VARIABLE_BOUNDS,
    FunctionFacts,
    unserved_requirement,
)
from townlet.world.expression.references import (
    EFFECT_LOCALS,
    ENGINE_AGENT_ID,
    ENGINE_STRIDE,
    ENGINE_TICK,
    ENTITY_NAMES,
    ENTITY_SELF,
    ITEM_ROOT,
    LEGACY_ROOTS,
    RESERVED_NAMES,
    Reference,
    ReferenceKind,
    parse_reference,
    split_collection_path,
)
from townlet.world.expression.sharing import DEPTH_REASON
from townlet.world.expression.types import element_rank

if TYPE_CHECKING:
    from townlet.vfs.functions import FunctionLibrary

__all__ = [
    "AFTER_MOVE_FUNCTION",
    "AGENT_EXPRESSION",
    "ANY_ITEM",
    "EFFECT_LOCALS",
    "EFFECT_DURATION",
    "ENGINE_AGENT_ID",
    "ENGINE_STRIDE",
    "RESERVED_NAMES",
    "EFFECT_PIPELINE",
    "ENGINE_TICK",
    "GLOBAL_EXPRESSION",
    "INTERACTION_PIPELINE",
    "AFFORDANCE_PIPELINE",
    "ItemBinding",
    "MOVE_FUNCTION",
    "PURE_FUNCTION",
    "SPAWN_PREDICATE",
    "SPELLING_RULE",
    "TRANSITION_WRITE",
    "CommandSymbols",
    "ExpansionDepthError",
    "ExpressionSource",
    "Namespace",
    "ReadContext",
    "SpellingError",
    "Symbol",
    "SymbolKind",
    "action_write_context",
    "expression_sources",
    "inline_expression_reads",
]


SPELLING_RULE = (
    "A variable is its bare id, read in this world by its declared scope; " "the state of the item a context is bound to is 'item.<name>'."
)


class SpellingError(ValueError):
    """A reference spelling a context does not accept; the message names the one to use."""


class ExpansionDepthError(SpellingError):
    """A read would exceed the consumer's AST depth budget after substitution."""

    def __init__(self) -> None:
        super().__init__(f"exceeds the AST depth limit of {MAX_EXPRESSION_DEPTH} after expression variable substitution. {DEPTH_REASON}")


class SymbolKind(StrEnum):
    VARIABLE = "variable"
    ITEM_STATE = "item state"
    ENGINE = "engine name"
    LOCAL = "pipeline-local name"


_SCOPE_SHAPES: dict[VariableScope, str] = {
    VariableScope.GLOBAL: "scalar",
    VariableScope.AGENT: "agent",
    VariableScope.AFFORDANCE: "affordance",
}
"""The leading registry axes a read of each scope yields, in this world (S1)."""


@dataclass(frozen=True)
class Symbol:
    """One readable thing: what it is, its expression type, and its row scope.

    ``scope`` is a variable's declared scope, or the axis an engine name has (``tick`` is a
    world value, ``agent_id`` an agent row); None for item state or a local.
    ``stored`` says the value lives in registry storage (a write-free engine
    name such as ``tick`` is stored; ``agent_id`` and the locals are bound per evaluation).
    ``own_row`` marks a read of one bound affordance's row, one value per world.
    """

    kind: SymbolKind
    name: str
    type: str
    scope: VariableScope | None
    stored: bool
    element_rank: int
    own_row: bool

    @property
    def spelling(self) -> str:
        if self.kind == SymbolKind.ITEM_STATE:
            return Reference(ReferenceKind.ITEM, self.name).spelling
        return self.name

    @property
    def shape(self) -> str:
        """The leading axes a read yields (``VFSProfileCompiler.expression_shape`` labels)."""
        if self.own_row:
            return "scalar"
        if self.scope is not None:
            return _SCOPE_SHAPES[self.scope]
        return "scalar"


@dataclass(frozen=True)
class ItemBinding:
    """The item a context is bound to.

    ``profiles`` holds the names of the possible item groups. An item interaction
    binds the group named by the item type's id. A collection loop binds
    the groups in its member's ``holds``. None means any declared item group.
    A read requires the same member name and type in every candidate group.
    """

    profiles: frozenset[str] | None

    @classmethod
    def of_profile(cls, profile: str) -> ItemBinding:
        """The binding of an item type with a statically known profile."""
        return cls(frozenset({profile}))


ANY_ITEM = ItemBinding(None)
"""An unrestricted item binding reads the state every item group shares."""


@dataclass(frozen=True)
class ReadContext:
    """What one consumer's runtime serves."""

    label: str = field(metadata={"identity": False})
    variable_scopes: frozenset[VariableScope]
    item: ItemBinding | None
    #: The pipeline's original item. The AST records the chosen owner in the path,
    #: and the enclosing command site determines this proof, even in a loop.
    self_item: ItemBinding | None = field(metadata={"identity": False})
    engine: Mapping[str, str]
    locals: Mapping[str, str]
    carries: frozenset[str]
    draw_rows: str
    #: An affordance's pipeline or a source-bound action write reads the bound row by bare name.
    affordance_row: bool

    def with_item(self, item: ItemBinding | None) -> ReadContext:
        """Bind a pipeline's original item. Loop bodies replace only ``item``."""
        return replace(self, item=item, self_item=item)


_LEVEL_REQUIREMENTS = frozenset({REQUIRES_VARIABLE_BOUNDS, REQUIRES_DAY_LENGTH})
_PROFILE_REQUIREMENTS = _LEVEL_REQUIREMENTS | {REQUIRES_HISTORY, REQUIRES_POSITIONS, REQUIRES_RANDOM}
"""What the profile evaluator serves every profile: the history rings, the agent and
affordance positions with the substrate (the environment sets them before the instant-0
evaluation at reset, so a position read is live from the first observation), one random
stream per world, the declared variable bounds and the level clock. The agent profile is also served this
step's interactions (``REQUIRES_INTERACTIONS``), which are per agent row and read as no
interaction at reset. Nothing else carries them: a value evaluated from state alone,
such as a potential, must not read the previous step's interactions."""

GLOBAL_EXPRESSION = ReadContext(
    label="a global variable expression",
    variable_scopes=frozenset({VariableScope.GLOBAL}),
    item=None,
    self_item=None,
    engine={},
    locals={},
    carries=_PROFILE_REQUIREMENTS | {REQUIRES_AGENT_ROSTER},
    draw_rows="scalar",
    affordance_row=False,
)
"""A global expression: globals by bare name, and this world's agents only through a reduction
(``sum_over(energy, where: true, empty: 0.0)``), the one place outside a transition rule an author may reduce."""
AGENT_EXPRESSION = ReadContext(
    label="an agent variable expression",
    variable_scopes=frozenset({VariableScope.GLOBAL, VariableScope.AGENT}),
    item=None,
    self_item=None,
    engine={},
    locals={},
    carries=_PROFILE_REQUIREMENTS | {REQUIRES_INTERACTIONS, REQUIRES_COLLECTIONS},
    draw_rows="agent",
    affordance_row=False,
)


def profile_read_context(scope: VariableScope) -> ReadContext:
    if scope == VariableScope.GLOBAL:
        return GLOBAL_EXPRESSION
    if scope == VariableScope.AGENT:
        return AGENT_EXPRESSION
    raise ValueError(f"No variable expression evaluator for scope {scope.value!r}")


TRANSITION_WRITE = ReadContext(
    label="a transition write or rule",
    variable_scopes=frozenset({VariableScope.GLOBAL, VariableScope.AGENT, VariableScope.AFFORDANCE}),
    item=None,
    self_item=None,
    engine={ENGINE_AGENT_ID: "agent_ref"},
    locals={},
    carries=_LEVEL_REQUIREMENTS | {REQUIRES_RANDOM},
    draw_rows="scalar",
    affordance_row=False,
)
"""The transition phases run with the world streams and the declared variable bounds, but keep
no history and are handed no positions: a position read belongs in an expression variable the
write reads by name."""
TRANSITION_RULE = replace(
    TRANSITION_WRITE,
    label="a transition rule",
    carries=TRANSITION_WRITE.carries | {REQUIRES_INTERACTIONS, REQUIRES_ACTIONS, REQUIRES_AGENT_ROSTER},
)
"""A transition rule: what an action write reads, plus this step's actions and interactions
(``acted``, ``interacted``, ``completed``). A rule before the interaction phase reads no
interaction of this step yet. A rule may reduce over this world's agents (``sum_over``); the
compiler admits that only where the rule's target is global or affordance scope."""
_SOURCE_ACTION_WRITE = replace(TRANSITION_WRITE, label="a source-bound action write", affordance_row=True)


def action_write_context(*, source_bound: bool) -> ReadContext:
    """With a declared source, both operands can read a single affordance row per world."""
    if source_bound:
        return _SOURCE_ACTION_WRITE
    return TRANSITION_WRITE


SPAWN_PREDICATE = ReadContext(
    label="an item spawn predicate",
    variable_scopes=frozenset({VariableScope.GLOBAL, VariableScope.AGENT}),
    item=None,
    self_item=None,
    engine={},
    locals={},
    carries=_LEVEL_REQUIREMENTS,
    draw_rows="scalar",
    affordance_row=False,
)
"""A spawn predicate's runtime context (``townlet.items.manager.SpawnPredicateReads``) is
bound to no world stream, so a draw belongs in an expression variable it reads by name."""
TERMINAL_PREDICATE = ReadContext(
    label="a terminal predicate or reward",
    variable_scopes=frozenset({VariableScope.GLOBAL, VariableScope.AGENT}),
    item=None,
    self_item=None,
    engine={},
    locals={},
    carries=_LEVEL_REQUIREMENTS,
    draw_rows="scalar",
    affordance_row=False,
)
ACTION_PREDICATE = replace(TERMINAL_PREDICATE, label="an action legality predicate", carries=_LEVEL_REQUIREMENTS | {REQUIRES_COLLECTIONS})
REWARD_TERM = ReadContext(
    label="a drive term",
    variable_scopes=frozenset({VariableScope.GLOBAL, VariableScope.AGENT}),
    item=None,
    self_item=None,
    engine={},
    locals={},
    carries=_LEVEL_REQUIREMENTS | {REQUIRES_POSITIONS, REQUIRES_RANDOM, REQUIRES_INTERACTIONS},
    draw_rows="scalar",
    affordance_row=False,
)
"""A drive term or the intrinsic weight, evaluated over the step's successor state. History
is committed before the reward runs, so a temporal operator belongs in an expression
variable the term reads by name."""
REWARD_POTENTIAL = replace(REWARD_TERM, label="a drive potential", carries=REWARD_TERM.carries - {REQUIRES_RANDOM, REQUIRES_INTERACTIONS})
"""A potential is a function of state alone: it is evaluated over the entry state and over
the successor, so it may read neither a draw nor this step's interactions."""
INTERACTION_PIPELINE = ReadContext(
    label="an interaction pipeline",
    variable_scopes=frozenset({VariableScope.GLOBAL, VariableScope.AGENT}),
    item=None,
    self_item=None,
    engine={},
    locals={},
    carries=_LEVEL_REQUIREMENTS | {REQUIRES_POSITIONS, REQUIRES_RANDOM, REQUIRES_COLLECTIONS},
    draw_rows="scalar",
    affordance_row=False,
)
"""An item interaction (``with_item(ItemBinding.of_profile(...))``)."""
AFFORDANCE_PIPELINE = replace(
    INTERACTION_PIPELINE,
    label="an affordance's own pipeline (its commands, available_when and requires)",
    variable_scopes=INTERACTION_PIPELINE.variable_scopes | {VariableScope.AFFORDANCE},
    affordance_row=True,
)
"""An affordance's commands, its ``available_when`` and its ``requires``: what an interaction pipeline reads,
plus every affordance-scope variable as this affordance's own row (one value per world)."""
EFFECT_PIPELINE = ReadContext(
    label="an effect pipeline",
    variable_scopes=frozenset({VariableScope.GLOBAL, VariableScope.AGENT}),
    item=None,
    self_item=None,
    engine={},
    locals=EFFECT_LOCALS,
    carries=_LEVEL_REQUIREMENTS | {REQUIRES_POSITIONS, REQUIRES_RANDOM, REQUIRES_COLLECTIONS},
    draw_rows="scalar",
    affordance_row=False,
)
"""An effect of any scope; an item-scoped effect is ``with_item(ANY_ITEM)``."""
EFFECT_DURATION = replace(EFFECT_PIPELINE, label="an effect duration", locals={"intensity": "float"})
"""The incoming intensity is available before an instance has timers or any hook has run."""
MOVE_FUNCTION = ReadContext(
    label="a move function",
    variable_scopes=frozenset({VariableScope.GLOBAL, VariableScope.AGENT}),
    item=None,
    self_item=None,
    engine={ENGINE_AGENT_ID: "agent_ref", ENGINE_STRIDE: "float"},
    locals={},
    carries=_LEVEL_REQUIREMENTS | {REQUIRES_POSITIONS, REQUIRES_ACTIONS},
    draw_rows="agent",
    affordance_row=False,
)
"""A function run on every live agent's move. It reads committed state, this step's actions and the
position the agent starts from. Interactions have not resolved yet, and it keeps no history and draws nothing."""
AFTER_MOVE_FUNCTION = replace(MOVE_FUNCTION, label="an after-move function")
"""A function run once the agent has moved. Its positions are the new ones: the travelled vector it
receives already says how the agent got there."""
PURE_FUNCTION = ReadContext(
    label="a function body",
    variable_scopes=frozenset({VariableScope.GLOBAL, VariableScope.AGENT, VariableScope.AFFORDANCE}),
    item=ANY_ITEM,
    self_item=ANY_ITEM,
    engine={ENGINE_AGENT_ID: "agent_ref", ENGINE_STRIDE: "float"},
    locals={},
    carries=EVERY_REQUIREMENT - {REQUIRES_RANDOM},
    draw_rows="agent",
    affordance_row=False,
)
"""Everything some caller of a pure function could serve. Each call is checked again in its own context."""


def _record_context(label: str, locals: Mapping[str, str]) -> ReadContext:
    """A decision over named facts alone. The compiler also refuses the clock, which every context can spell."""
    return ReadContext(
        label=label,
        variable_scopes=frozenset(),
        item=None,
        self_item=None,
        engine={},
        locals=locals,
        carries=frozenset(),
        draw_rows="scalar",
        affordance_row=False,
    )


PRACTICE_TRANSITION = _record_context(
    "a practice transition",
    {"stage": "int", "window_count": "int", "window_sum": "float", "batches_at_stage": "int", "samples_at_stage": "int"},
)
REPLAY_ELIGIBILITY = _record_context("a replay eligibility rule", {"collected_stage": "int", "active_stage": "int"})
REPLAY_PRIORITY = _record_context(
    "a replay priority rule", {"priority": "float", "max_priority": "float", "collected_stage": "int", "active_stage": "int"}
)
REWARD_SCALE_RULE = _record_context("a reward scale rule", {"previous_stage": "int", "active_stage": "int"})
CANDIDATE_RULE = _record_context(
    "a candidate rule",
    {"score": "float", "samples": "int", "best_score": "float", "best_samples": "int", "stage": "int", "best_stage": "int"},
)
RECORD_CONTEXTS = (PRACTICE_TRANSITION, REPLAY_ELIGIBILITY, REPLAY_PRIORITY, REWARD_SCALE_RULE, CANDIDATE_RULE)
"""Contexts that read a training record and never a world."""

_WRITABLE_KINDS = frozenset({SymbolKind.VARIABLE, SymbolKind.ITEM_STATE})
"""What a write may target: state. An engine name or a pipeline local is read-only."""

_LEGACY_ENTITY_QUALIFIERS = frozenset({*ENTITY_NAMES, "global", "agent"})


class _RegistryVariable(VariableShape, Protocol):
    @property
    def id(self) -> str: ...

    @property
    def scope(self) -> VariableScope | str: ...


class _ItemVariable(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def type(self) -> str: ...


class _ItemProfile(Protocol):
    @property
    def variables(self) -> Sequence[_ItemVariable]: ...


class Namespace:
    """The symbol table as expressions read it, projected per ``ReadContext``."""

    def __init__(
        self,
        *,
        variables: Iterable[tuple[str, VariableScope | str, str, tuple[int, ...]]],
        item_profiles: Mapping[str, Mapping[str, str]],
    ) -> None:
        """``variables`` are ``(id, scope, declared type, element shape)`` registry variables; ``item_profiles`` maps each
        item profile to its state ``{name: declared type}``.

        The engine clock ``tick`` is an engine name, not a variable: a ``tick`` entry in
        ``variables`` (the registry stores it as a global) is dropped. Any other reserved
        name refuses here as well as at its declaration.
        """
        self.function_facts: FunctionFacts | None = None
        self.collections: tuple[CollectionSpec, ...] = ()
        self.item_groups: tuple[str, ...] = ()
        self.write_target: Symbol | None = None
        self.widths: dict[str, int] = {}
        #: The pack's authored functions, expanded wherever this namespace checks an expression.
        self.functions: FunctionLibrary | None = None
        #: The names a function body or a lowered program adds, by spelling.
        self.bindings: Mapping[str, Symbol] = {}
        #: The bindings whose value only a caller knows. A rule about literals waits for the call.
        self.open_names: frozenset[str] = frozenset()
        self._variables: dict[str, Symbol] = {}
        for name, scope, declared_type, shape in variables:
            if name == ENGINE_TICK:
                continue
            if name in RESERVED_NAMES:
                raise ValueError(f"Variable '{name}' takes a reserved engine or pipeline-local name")
            if shape:
                self.widths[name] = shape[-1]
            self._variables[name] = Symbol(
                SymbolKind.VARIABLE,
                name,
                _expression_type(declared_type),
                VariableScope(scope),
                True,
                element_rank(declared_type, shape),
                False,
            )
        self._item_profiles: dict[str, dict[str, str]] = {
            profile: {name: _expression_type(item_type) for name, item_type in state.items()} for profile, state in item_profiles.items()
        }

    def with_function_facts(self, facts: FunctionFacts) -> Namespace:
        namespace = copy(self)
        namespace.function_facts = facts
        return namespace

    def with_functions(self, functions: FunctionLibrary | None) -> Namespace:
        namespace = copy(self)
        namespace.functions = functions
        return namespace

    def with_bindings(self, bindings: Mapping[str, Symbol], widths: Mapping[str, int], *, open_names: frozenset[str]) -> Namespace:
        """Serve ``bindings`` beside the declared state, in whatever context reads it."""
        namespace = copy(self)
        namespace.bindings = bindings
        namespace.widths = {**self.widths, **widths}
        namespace.open_names = open_names
        return namespace

    def item_state_names(self) -> frozenset[str]:
        return frozenset(name for state in self._item_profiles.values() for name in state)

    def agreed_item_state(self) -> dict[str, Symbol]:
        """Item state by spelling, where every group that declares a name gives it one type."""
        kinds: defaultdict[str, set[str]] = defaultdict(set)
        for state in self._item_profiles.values():
            for name, kind in state.items():
                kinds[name].add(kind)
        found = {}
        for name, declared in kinds.items():
            if len(declared) == 1:
                (kind,) = declared
                symbol = Symbol(SymbolKind.ITEM_STATE, name, kind, None, True, element_rank(kind, ()), False)
                found[symbol.spelling] = symbol
        return found

    def with_collections(self, *, collections: tuple[CollectionSpec, ...], item_groups: tuple[str, ...]) -> Namespace:
        """Bind all possible owners, including groups that have no variable members."""
        namespace = copy(self)
        namespace.collections = collections
        namespace.item_groups = item_groups
        namespace._item_profiles = {group: {} for group in item_groups} | self._item_profiles
        return namespace

    def collection(self, path: str, context: ReadContext) -> CollectionSpec:
        """Prove the path's slot count and target groups for every possible owner.

        For a relative path, the returned declaration describes the shared type.
        The actual owner is always the bound instance at execution.
        """
        if REQUIRES_COLLECTIONS not in context.carries:
            raise ValueError(f"{context.label} does not carry {REQUIRES_COLLECTIONS}")
        role, storage_path = split_collection_path(path)
        matches = [spec for spec in self.collections if spec.path == storage_path]
        if role is None:
            if not matches:
                raise ValueError(f"unknown collection {path!r}")
            if len(matches) > 1:
                raise ValueError(f"ambiguous collection {path!r}")
            return matches[0]

        binding = context.item
        if role == ENTITY_SELF:
            binding = context.self_item
            if binding is None:
                raise ValueError(f"collection {path!r} requires an original item owner")
        if binding is None:
            raise ValueError(f"collection {path!r} requires a bound item")
        owners = self.item_groups
        if binding.profiles is not None:
            owners = tuple(sorted(binding.profiles))
        if not owners:
            raise ValueError(f"collection {path!r} has no possible item owners")
        by_owner: dict[str, CollectionSpec] = {}
        for spec in matches:
            if spec.kind != "item" or spec.owner in by_owner:
                raise ValueError(f"ambiguous collection {path!r}")
            by_owner[spec.owner] = spec
        missing = sorted(set(owners) - by_owner.keys())
        if missing:
            raise ValueError(f"collection {path!r} is missing from candidate item groups {missing}")
        first = by_owner[owners[0]]
        for owner in owners[1:]:
            other = by_owner[owner]
            if other.capacity != first.capacity or set(other.holds) != set(first.holds):
                raise ValueError(f"collection {path!r} needs the same capacity and holds in every candidate item group {sorted(owners)}")
        return first

    def for_write(self, path: str) -> Namespace:
        """Bind the destination of one command value while proving its element width."""
        namespace = copy(self)
        namespace.write_target = self.variable(path)
        return namespace

    @classmethod
    def of_registry(cls, variables: Iterable[_RegistryVariable], *, item_profiles: Mapping[str, _ItemProfile]) -> Namespace:
        """The namespace of a compiled roster: the registry's variables (``VFSCompiler.build_runtime_variables``)
        and every item profile's state.

        The compiler and the environment both build a command pipeline's namespace
        through this one constructor, from the same compiled products.
        """
        return cls(
            variables=[(variable.id, variable.scope, variable.type, variable_element_shape(variable)) for variable in variables],
            item_profiles={
                name: {variable.name: variable.type for variable in profile.variables} for name, profile in item_profiles.items()
            },
        )

    # -- enumeration ------------------------------------------------------------------

    def _engine(self, context: ReadContext) -> dict[str, Symbol]:
        found = {ENGINE_TICK: Symbol(SymbolKind.ENGINE, ENGINE_TICK, "int", VariableScope.GLOBAL, True, 0, False)}
        for name, engine_type in context.engine.items():
            found[name] = Symbol(SymbolKind.ENGINE, name, engine_type, VariableScope.AGENT, False, 0, False)
        return found

    def item_state(self, binding: ItemBinding) -> dict[str, Symbol]:
        """The item state ``binding`` can read: the names every candidate profile declares with one type."""
        if binding.profiles is None:
            profiles = sorted(self._item_profiles)
        else:
            profiles = sorted(binding.profiles)
        if not profiles:
            return {}
        first, *rest = (self._item_profiles[profile] for profile in profiles)
        return {
            name: Symbol(SymbolKind.ITEM_STATE, name, item_type, None, True, element_rank(item_type, ()), False)
            for name, item_type in first.items()
            if all(other.get(name) == item_type for other in rest)
        }

    def entries(self, context: ReadContext) -> dict[str, Symbol]:
        """Every spelling ``context`` reads, canonical, with what it resolves to.

        Engine and local names never collide with a variable: those names are reserved."""
        found: dict[str, Symbol] = {}
        for name, symbol in self._variables.items():
            if symbol.scope in context.variable_scopes:
                if context.affordance_row and symbol.scope == VariableScope.AFFORDANCE:
                    symbol = replace(symbol, own_row=True)
                found[name] = symbol
        found.update(self._engine(context))
        for name, local_type in context.locals.items():
            found[name] = Symbol(SymbolKind.LOCAL, name, local_type, None, False, 0, False)
        if context.item is not None:
            found.update({symbol.spelling: symbol for symbol in self.item_state(context.item).values()})
        found.update(self.bindings)
        return found

    @staticmethod
    def reduction_context(context: ReadContext) -> ReadContext:
        """What a reduction's argument reads in ``context``: its reads plus this world's agent-scope variables."""
        if VariableScope.AGENT in context.variable_scopes:
            return context
        return replace(context, variable_scopes=context.variable_scopes | {VariableScope.AGENT})

    def reduction_entries(self, context: ReadContext) -> dict[str, Symbol]:
        """Every spelling a reduction's argument reads in ``context`` (``entries`` plus agent scope).

        The profile evaluator binds these for a global profile, so a reduction's argument meets its
        agents' values; for a transition rule (which reads agent scope) it equals ``entries``."""
        return self.entries(self.reduction_context(context))

    def schema(self, context: ReadContext) -> dict[str, str]:
        """The type checker's schema: spelling -> expression type."""
        return {spelling: symbol.type for spelling, symbol in self.entries(context).items()}

    def variable(self, name: str) -> Symbol | None:
        """The registry variable ``name``, whatever context reads it."""
        return self._variables.get(name)

    # -- resolution and refusal -------------------------------------------------------

    def resolve(self, path: str, context: ReadContext) -> Symbol:
        """What ``path`` names in ``context``; raises ``SpellingError`` naming the spelling to use."""
        entry = self.entries(context).get(path)
        if entry is not None:
            return entry
        raise SpellingError(self._refusal(path, context, write=False))

    def resolve_write(self, path: str, context: ReadContext) -> Symbol:
        """What a write target ``path`` names; raises ``SpellingError`` for a spelling ``context`` refuses or a
        name that is no state (an engine name such as ``tick`` or ``agent_id``, a pipeline local)."""
        symbol = self.entries(context).get(path)
        if symbol is None:
            raise SpellingError(self._refusal(path, context, write=True))
        if symbol.kind not in _WRITABLE_KINDS:
            raise SpellingError(f"'{path}', the {symbol.kind}, which is no state a write can change.")
        if symbol.own_row:
            raise SpellingError(
                f"'{path}' is affordance-scope state; {context.label} reads its own row but cannot write it. "
                "Write affordance-scope state from a transition rule or an action write."
            )
        return symbol

    def refusal(self, path: str, context: ReadContext) -> str | None:
        """Why ``context`` refuses ``path``, naming the one spelling to use; None when it reads it."""
        if path in self.entries(context):
            return None
        return self._refusal(path, context, write=False)

    def _refusal(self, path: str, context: ReadContext, *, write: bool) -> str:
        entries = self.entries(context)
        intended = self._intended(path, context)
        if intended is not None and intended.spelling != path:
            if intended.spelling in entries:
                return f"'{path}' is not a spelling {context.label} accepts: write '{intended.spelling}'. {SPELLING_RULE}"
            return f"'{path}' is not a spelling: the {intended.kind} is '{intended.spelling}', {self._unread(intended, context)}"
        if intended is not None:
            return f"'{intended.spelling}' names the {intended.kind} '{intended.name}', {self._unread(intended, context)}"
        legacy = _legacy_root(path)
        if legacy is not None:
            root, bare = legacy
            message = (
                f"'{path}' is not a spelling: '{root}.' is no reference root, and the bare name '{bare}' names no "
                f"variable, item state or engine name {context.label} can read."
            )
            if root == "temporal":
                message += f" The engine's one clock is '{ENGINE_TICK}'; a time of day is a declared variable derived from it."
            return f"{message} {SPELLING_RULE}"
        reference = parse_reference(path)
        if reference is None or reference.kind != ReferenceKind.NAME:
            return f"'{path}' is not a reference {context.label} can read. {SPELLING_RULE}"
        if write:
            return f"'{path}' names no variable. Check the spelling of this undeclared write target in {context.label}. {SPELLING_RULE}"
        return f"'{path}' names no variable or item state {context.label} can read. {SPELLING_RULE}"

    def _declaring_profiles(self, name: str) -> list[str]:
        return sorted(profile for profile, state in self._item_profiles.items() if name in state)

    def _any_item_state(self, name: str) -> Symbol | None:
        """Item state ``name`` as some profile declares it (refusal text only)."""
        for profile in self._declaring_profiles(name):
            return Symbol(
                SymbolKind.ITEM_STATE,
                name,
                self._item_profiles[profile][name],
                None,
                True,
                element_rank(self._item_profiles[profile][name], ()),
                False,
            )
        return None

    def _unread(self, symbol: Symbol, context: ReadContext) -> str:
        if symbol.kind == SymbolKind.ITEM_STATE:
            declared = ", ".join(self._declaring_profiles(symbol.name))
            if context.item is None:
                return (
                    f"but {context.label} is bound to no item ('item.' names the item of an item interaction, an "
                    "item-scoped effect or a collection loop)."
                )
            if context.item.profiles is None:
                return (
                    f"which is declared by item groups [{declared}]. {context.label.capitalize()} can bind any item. "
                    f"Declare '{symbol.name}' with the same type in every item group."
                )
            bound = ", ".join(sorted(context.item.profiles))
            return (
                f"which is declared by item groups [{declared}]. "
                f"Declare '{symbol.name}' with the same type in each candidate item group [{bound}]."
            )
        assert symbol.scope is not None
        if context is GLOBAL_EXPRESSION and symbol.scope == VariableScope.AGENT:
            reduce = reduction_suggestion(symbol.name, symbol.type)
            return f"declared scope 'agent'; a global expression cannot widen to per-agent state.{reduce}"
        readable = ", ".join(sorted(scope.value for scope in context.variable_scopes))
        refused = f"declared scope '{symbol.scope.value}', which {context.label} cannot read (it reads {readable} variables)."
        if symbol.scope == VariableScope.AFFORDANCE:
            refused += (
                " An affordance-scope variable is one value per affordance: an affordance's own commands, "
                "available_when and requires read it as that affordance's row. An action write reads its declared "
                "source_affordance row and a transition rule reads it row by row."
            )
        return refused

    def _intended(self, path: str, context: ReadContext) -> Symbol | None:
        """The symbol an old (or out-of-context) spelling means, when it names exactly one."""
        segments = path.split(".")
        qualifier = None
        if len(segments) > 1 and segments[0] in _LEGACY_ENTITY_QUALIFIERS:
            qualifier = segments.pop(0)
        if len(segments) > 1 and segments[0] in LEGACY_ROOTS:
            segments.pop(0)
        if len(segments) == 2 and segments[0] == ITEM_ROOT:
            item = self._any_item_state(segments[1])
            return item if item is not None else self._bare(segments[1], context, qualifier)
        if len(segments) == 2:
            # Any other root the grammar refuses (`foo.energy`): the bare name, when it names one.
            return self._bare(segments[1], context, qualifier)
        if len(segments) != 1:
            return None
        return self._bare(segments[0], context, qualifier)

    def _bare(self, name: str, context: ReadContext, qualifier: str | None) -> Symbol | None:
        served = self.entries(context)
        item = self._any_item_state(name)
        if item is not None and context.item is not None and qualifier in ENTITY_NAMES:
            return item
        if name in served and served[name].kind != SymbolKind.ITEM_STATE:
            return served[name]
        candidates = [symbol for symbol in (self._variables.get(name), item) if symbol is not None]
        in_context = [symbol for symbol in candidates if symbol.spelling in served]
        if in_context:
            return in_context[0]
        return candidates[0] if candidates else None


def reduction_suggestion(text: str, value_type: str) -> str:
    """The reductions that make an agent-shaped ``text`` one value per world, chosen by its type, never its name."""
    if value_type in {"int", "float"}:
        empty = {"int": "0", "float": "0.0"}[value_type]
        return (
            f" Reduce it over this world's agents with sum_over({text}, where: true, empty: {empty}), "
            f"min_over({text}, where: true, empty: {empty}), max_over({text}, where: true, empty: {empty}) "
            f"or mean_over({text}, where: true, empty: 0.0)."
        )
    if value_type == "bool":
        return (
            f" Reduce it over this world's agents with any_over({text}, where: true, empty: false) "
            f"or all_over({text}, where: true, empty: true)."
        )
    return ""


def _legacy_root(path: str) -> tuple[str, str] | None:
    """``(root, bare name)`` when ``path`` is a single name under an old storage root (``bar.x``, ``env.x``)."""
    segments = path.split(".")
    if len(segments) > 2 and segments[0] in _LEGACY_ENTITY_QUALIFIERS:
        segments = segments[1:]
    if len(segments) == 2 and segments[0] in LEGACY_ROOTS and segments[1]:
        return segments[0], segments[1]
    return None


def bind_reads(frame: Frame, symbols: Mapping[str, Symbol], values: Mapping[str, torch.Tensor]) -> dict[str, tuple[Symbol, torch.Tensor]]:
    """Place each served read using the namespace's declaration, never its extent."""

    def rows(symbol: Symbol) -> bool:
        return symbol.scope == VariableScope.AFFORDANCE and not symbol.own_row

    return {
        name: (symbol, frame.place(values[name], "rows" if rows(symbol) else "world", symbol.element_rank))
        for name, symbol in symbols.items()
        if name in values and (frame.rows or not rows(symbol))
    }


def _expression_type(declared_type: str) -> str:
    return "float" if declared_type == "scalar" else declared_type


@dataclass(frozen=True)
class CommandSymbols:
    """What a command-pipeline compiler resolves against: the namespace, the inlinable expressions,
    and whether the substrate keeps time (``stratum.temporal_support``), which gates ``delay``."""

    namespace: Namespace
    expressions: Mapping[str, ExpressionSource]
    time_enabled: bool


# -- expression inlining ---------------------------


@dataclass(frozen=True)
class _Expansion:
    ast: ASTNode
    depth: int


@dataclass(frozen=True)
class ExpressionSource:
    """An expression variable as a consumer reads it.

    An expression variable is a name for a function of state. A consumer that reads one
    reads that function evaluated on the state the consumer sees, not the value the last
    profile evaluation stored: ``expansion.ast`` (the expression with every inlinable expression
    variable it reads substituted, recursively) is substituted into the consumer's
    expression at compile, so it needs no evaluation order.

    ``stored_because`` is None for such a context-free expression. Otherwise it names
    the function that needs evaluation-time context a consumer outside the profile
    evaluator does not carry (temporal history, positions, a random stream):
    re-evaluating a history operator would read its buffers a second time, and
    re-evaluating a draw would draw again, a value the observation never showed; so the
    expression is not inlined and a consumer reads the value its last profile evaluation
    stored. A ``tick``-lifetime one has no stored value by then (tick state resets
    before any consumer runs), so reading it refuses at compile.

    When both fields are None, inlining would exceed the depth limit. The
    profile can still evaluate its authored AST in order. Only a consumer
    that asks to inline it refuses.
    """

    expansion: _Expansion | None
    lifetime: str
    stored_because: str | None


class _CompiledVariable(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def ast(self) -> ASTNode | None: ...

    @property
    def lifetime(self) -> str: ...

    @property
    def type(self) -> str: ...

    @property
    def result_type(self) -> str | None: ...


class _CompiledProfile(Protocol):
    @property
    def variables(self) -> Sequence[_CompiledVariable]: ...


def expression_sources(profiles: Sequence[_CompiledProfile | None]) -> dict[str, ExpressionSource]:
    """Every compiled global/agent expression variable as a consumer reads it, by id.

    ``profiles`` come in evaluation order (global, then agent), each profile's
    variables topologically sorted, so every expression variable an expression reads is
    resolved before the expression itself; cycles were refused by the profile compiler.
    """
    sources: dict[str, ExpressionSource] = {}
    for profile in profiles:
        if profile is None:
            continue
        for variable in profile.variables:
            if variable.ast is None:
                continue
            # Bounds and day length are level metadata. Every consumer has them,
            # so a fraction or window can read the consumer's current state.
            context_call = unserved_requirement(variable.ast, _LEVEL_REQUIREMENTS)
            expansion = None
            if context_call is None:
                try:
                    # Reading the profile's stored scalar converts an integer expression
                    # to float32. Preserve that conversion before the consumer's arithmetic.
                    ast = variable.ast
                    if variable.type == "float" and variable.result_type == "int":
                        ast = UnaryOp(OperatorType.STORAGE_FLOAT32, ast)
                    expansion = _expand_reads(ast, sources, enclosing_depth=0)
                except ExpansionDepthError:
                    pass  # Refuse at the site that consumes the expansion.
            sources[variable.name] = ExpressionSource(expansion, variable.lifetime, context_call)
    return sources


def _expand_reads(ast: ASTNode, sources: Mapping[str, ExpressionSource], *, enclosing_depth: int) -> _Expansion:
    """Visit each authored node once, however many calls share it. Reuse each substituted tree and its measured depth."""
    expanded: dict[int, _Expansion] = {}

    def visit(node: ASTNode) -> _Expansion:
        key = id(node)
        if key not in expanded:
            expanded[key] = replaced(node)
        return expanded[key]

    def replaced(node: ASTNode) -> _Expansion:
        source = None
        if isinstance(node, Variable):
            source = sources.get(node.name)
        elif isinstance(node, PathAccess):
            source = sources.get(".".join(node.segments))
        if source is not None and source.stored_because is None:
            if source.expansion is None:
                raise ExpansionDepthError()
            return source.expansion
        depth = 1 + max((0, *(visit(operand).depth for operand in children(node))))
        if depth + enclosing_depth > MAX_EXPRESSION_DEPTH:
            raise ExpansionDepthError()
        return _Expansion(rewrite(node, lambda operand: visit(operand).ast), depth)

    result = visit(ast)
    if result.depth + enclosing_depth > MAX_EXPRESSION_DEPTH:
        raise ExpansionDepthError()
    return result


def bind_expression_reuse(root: ASTNode, sources: Mapping[str, ExpressionSource]) -> ASTNode:
    """Count edges to pure substituted roots, not paths through a repeated parent.

    Object identity distinguishes occurrences of the same definition from unrelated
    calls with equal syntax. A parent reused twice evaluates its own operands only once.
    A call to an authored function marked its own shared nodes when it was checked.
    """
    incoming = Counter(id(child) for node in walk_nodes((root,)) for child in children(node))
    if not any(count > 1 for count in incoming.values()):
        return root
    shared = {
        id(source.expansion.ast) for source in sources.values() if source.expansion is not None and incoming[id(source.expansion.ast)] > 1
    }
    shared |= {id(node) for node in walk_nodes((root,)) if node.reuse_count}
    bound: dict[int, ASTNode] = {}

    def visit(node: ASTNode) -> ASTNode:
        key = id(node)
        if key not in bound:
            if key in shared:
                bound[key] = rewrite(node, visit, reuse_count=incoming[key] - 1)
            else:
                bound[key] = rewrite(node, visit)
        return bound[key]

    return visit(root)


def substitute_expression_reads(ast: ASTNode, sources: Mapping[str, ExpressionSource], *, consumer: str, enclosing_depth: int) -> ASTNode:
    """``ast`` with every inlinable expression variable it reads substituted by its function.

    Raises ``SpellingError`` when ``ast`` reads (directly or through an inlined
    expression) a ``tick``-lifetime expression variable that cannot be inlined: tick
    state resets before ``consumer`` runs, so it would only ever read the declared literal.
    """
    substituted = _expand_reads(ast, sources, enclosing_depth=enclosing_depth).ast
    for path in sorted(read_paths(substituted)):
        source = sources.get(path)
        if source is None or source.stored_because is None or source.lifetime != "tick":
            continue
        raise SpellingError(
            f"it reads tick-lifetime expression variable '{path}', whose expression calls {source.stored_because}, so "
            f"it is not inlined and {consumer} reads its stored value. Tick-lifetime state resets before {consumer} "
            f"runs, so it would only ever see its declared literal. Declare '{path}' with lifetime episode."
        )
    return substituted


def inline_expression_reads(ast: ASTNode, sources: Mapping[str, ExpressionSource], *, consumer: str, enclosing_depth: int) -> ASTNode:
    """Substitute and bind a complete consumer. Combine separately checked operands before binding."""
    substituted = substitute_expression_reads(ast, sources, consumer=consumer, enclosing_depth=enclosing_depth)
    return bind_expression_reuse(substituted, sources) if substituted is not ast else ast
