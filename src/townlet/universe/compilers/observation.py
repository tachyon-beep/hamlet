"""Observation-domain compiler boundary — the TokenSpec is the compiler's product.

Unit-3 Task-10 cut: the old ``ObservationSpec``/``ObservationActivity``/VFS-mirror
pipeline is DELETED (token-obs spec §2 "what dies"); this compiler now emits exactly one
observation artifact per level — the :class:`~townlet.universe.dto.token_spec.TokenSpec`
— from declarations alone. Every token-spec refusal (exposure rules, capacity, identity)
leaves this compiler as a located ``CompilationError`` carrying its error code.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final, Literal

from townlet.config.affordances_config import AffordancesConfig
from townlet.config.arena_config import ArenaConfig, GridArena, GridRegion
from townlet.config.brain_config import BrainConfig, TokenSetConfig
from townlet.config.effects_config import EffectsConfig
from townlet.config.groups_config import GroupsConfig
from townlet.config.variables_config import VariablesConfig
from townlet.effects.catalog import EffectCatalog
from townlet.effects.programs import CompiledItemType, item_behavior
from townlet.substrate.base import SpatialSubstrate
from townlet.universe.dto.group_table import GroupTable
from townlet.universe.dto.token_spec import (
    AFFORDANCE_SIGNATURE_WIDTH,
    TOKEN_TRANSPORT_VERSION,
    TOKEN_TYPE_FILLER_KIND,
    TRAIT_FAMILIES,
    BindingDegradation,
    DeclaredTraits,
    IdentityKey,
    IdentityKind,
    SlotBinding,
    TokenIdentity,
    TokenSpec,
    TokenSpecRefusalError,
    TokenSubject,
    TokenTypeSchema,
    build_token_type,
    canonical_token_bindings,
    identity_keys,
    identity_table_types,
    lower_token_contexts,
    mean_census_advisory,
    require_position_rank,
    token_identities,
    trait_entity,
    twin_groups,
    type_traits,
)
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.source_map import SourceMap, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.vfs.schema import VariableDef, VariableScope

#: Below this largest-lane distance two declarations are near-twins: the smallest separation
#: measured to train like a clearly distinct pair was 0.5 (gaps of 0.2, 0.1 and 0.05 cost 2.7x,
#: 4.3x and failed seeds respectively).
NEAR_TWIN_DISTANCE: Final[float] = 0.5


def binds_tokens(encoder: TokenSetConfig) -> bool:
    """Whether a row can mix its identity with its content before pooling.

    The member join alone weights member descriptors by their values. The owning
    item's identity enters separately and still needs an interaction MLP or attention.
    """
    return encoder.row_encoder.mode == "interaction_mlp" or encoder.aggregator.type == "attention"


def _joins_item_members(spec: TokenSpec, encoder: TokenSetConfig) -> bool:
    variables = spec.get_type("variable_element")
    return (
        encoder.item_join == "members"
        and variables is not None
        and any(binding.scope is VariableScope.ITEM for binding in variables.slot_bindings)
    )


def _binding_group_traits(
    spec: TokenSpec, encoder: TokenSetConfig, keys: Mapping[str, tuple[IdentityKey, ...]]
) -> dict[str, tuple[int, ...]]:
    """Only a binding join can combine a member value with its owner's published roles.

    Names identify the catalog rows to look up. Equal role sets remain equal, and
    interchangeable groups have no roles even in a mixed catalog.
    """
    if encoder.item_join != "members" or not binds_tokens(encoder) or spec.get_type("item") is None:
        return {}
    owners = keys["item"]
    return {key.name: row for key, row in zip(owners, _key_traits(spec, "item", len(owners)), strict=True) if row}


def sums_only_types(spec: TokenSpec) -> tuple[str, ...]:
    """Types pooled across slots under linear + mean, including any weighted member contributions."""
    return tuple(t.type_name for t in spec.types if t.capacity >= 2)


def presence_varies(
    type_name: str, binding: SlotBinding, key: IdentityKey | None, *, partial_vision: bool, deployed: Collection[str]
) -> bool:
    """Whether a slot's presence can change between frames on this level.

    A dynamically bound slot is assigned at runtime: always. An item-profile variable's row is
    present exactly when its owner item slot holds that profile and is visible: always. An
    affordance, a blocked region and an affordance-scope variable's row are hidden out of vision
    range: only under partial vision, and an undeployed affordance (with its rows) is never
    present. Every other variable row and ``self``: never.
    """
    if TOKEN_TYPE_FILLER_KIND[type_name] == "dynamic":
        return True
    if type_name == "variable_element":
        if binding.scope is VariableScope.ITEM:
            return True
        if binding.scope is VariableScope.AFFORDANCE:
            assert key is not None
            return partial_vision and key.owner in deployed
        return False
    if type_name == "affordance":
        return partial_vision and binding.filler_ref in deployed
    if type_name == "structure":
        return partial_vision
    return False


_VARIABLE_CARRIES: Final[str] = (
    "a variable's token carries its declared parameters (scope, semantic type, normalization, bounds, dtype, lifetime, "
    "initial value, shape) and its traits, not its name"
)
_AFFORDANCE_CARRIES: Final[str] = (
    "an affordance's token carries its interaction type, duration and traits, not its name or what its commands do, and on "
    "this aspatial substrate no position"
)
_DO_NOT_MOVE_THE_WORLD: Final[str] = (
    "Do not change a declared parameter to make them differ; that changes your world. A `flat_mlp` encoder reads slots by "
    "position and compiles this pack unchanged."
)
_BINDING_WAYS: Final[str] = "`row_encoder: {mode: interaction_mlp, hidden_width: <n>}` or `aggregator: {type: attention, num_heads: <n>}`"


_EFFECT_CARRIES: Final[str] = (
    "an effect's token carries its scope, duration, reapply policy and traits, not its name or what its commands do"
)


def _twin_refusal(first: TokenIdentity, second: TokenIdentity, *, sums_only: bool) -> TokenSpecRefusalError:
    """``[TOKEN-IDENTITY]`` for two declarations this brain reads as one token."""
    kind = first.subject.kind
    if kind == "effect":
        carries = _EFFECT_CARRIES
        learned = (
            "each catalog entry then gets its own learned embedding, selected by the token's context_index and carried to "
            "another pack wherever the effect has the same id"
        )
        unchanged = (
            "Do not change a declared parameter to make them differ; that changes your world. A `flat_mlp` encoder reads "
            "the catalog index and compiles this pack unchanged."
        )
    elif kind == "group":
        carries = "an item token exposes position, carrying state, slot coordinates and traits"
        learned = "each observed item group and the shared interchangeable entry get distinct learned embeddings"
        unchanged = "A flat_mlp reads the selector as a one-hot vector. Use identity: interchangeable only for exchangeable groups."
    else:
        if kind == "affordance":
            carries = _AFFORDANCE_CARRIES
        else:
            carries = _VARIABLE_CARRIES
        learned = "each declaration then gets its own learned embedding, carried to another pack wherever the declaration has the same id"
        unchanged = _DO_NOT_MOVE_THE_WORLD
    if sums_only and first.subject.item_profile is not None:
        way_out = (
            "Declare `encoder.slot_identity: learned` or give the members distinct traits. With `item_join: members` "
            "the values then weight distinct member projections. To combine them with the item's position or group "
            f"before pooling, also declare {_BINDING_WAYS}."
        )
    elif sums_only:
        way_out = (
            "Declare `encoder.slot_identity: learned`, or give one of them a trait the other lacks. On this brain (a linear "
            "row encoder under aggregator mean) either tells the agent which of the two is present, not which holds which "
            f"value; for that, also declare {_BINDING_WAYS}."
        )
    else:
        way_out = (
            f"Either declare `encoder.slot_identity: learned`: {learned}. Or give one of them a trait the other lacks, if "
            "they play different roles."
        )
    if first.has_duration_expression or second.has_duration_expression:
        message = (
            f"{first.display} and {second.display} can produce indistinguishable tokens. Their scope, reapply policy "
            "and traits match. This brain reads the evaluated tick count, so a duration expression cannot guarantee "
            f"a distinct identity. {way_out} {unchanged}"
        )
    else:
        message = (
            f"{first.display} and {second.display} are identical as this brain sees them. A token_set encoder reads tokens as "
            f"a set, and {carries}. Every one of those is equal here, so the brain cannot know which of the two holds which "
            f"value. {way_out} {unchanged}"
        )
    return TokenSpecRefusalError(ErrorCode.TOKEN_IDENTITY, second.subject, message, related=first.subject)


_BRAIN_SUBJECT: Final = TokenSubject("brain", None, None)


def _inert_refusal(level_name: str) -> TokenSpecRefusalError:
    return TokenSpecRefusalError(
        ErrorCode.BRAIN_SLOT_IDENTITY_INERT,
        _BRAIN_SUBJECT,
        f"`slot_identity: learned` does nothing on level '{level_name}': a linear row encoder under aggregator mean reads a "
        "slot embedding only through which tokens are present, and on this level every token with an embedding is always "
        f"present. Declare `slot_identity: none`, or a row encoder or aggregator that can bind: {_BINDING_WAYS}.",
        related=None,
    )


@dataclass(frozen=True)
class BindingFindings:
    """What a level's brain cannot bind: refusals (the first is raised) and the degradations a
    run on it is stamped with."""

    refusals: tuple[TokenSpecRefusalError, ...]
    degradations: tuple[BindingDegradation, ...]


def _identity_label(identity: TokenIdentity) -> str:
    subject = identity.subject
    assert subject.name is not None
    name = subject.name
    if subject.item_profile is not None:
        name = f"{subject.item_profile}:{name}"
    if identity.affordance is not None:
        name = f"{name}@{identity.affordance}"
    return name


_IDENTITY_KINDS: Final[Mapping[str, IdentityKind]] = {"affordance": "group", "effect": "effect", "group": "group"}


def _identity_key(identity: TokenIdentity) -> IdentityKey:
    """The identity key of a declaration's first row (its kind, name and owner)."""
    subject = identity.subject
    assert subject.name is not None
    label = _identity_label(identity)
    if subject.kind == "variable":
        if subject.item_profile is not None:
            return IdentityKey("variable", subject.name, 0, "group", subject.item_profile, label)
        if identity.affordance is not None:
            return IdentityKey("variable", subject.name, 0, "group", identity.affordance, label)
        return IdentityKey("variable", subject.name, 0, "none", "", label)
    kind = _IDENTITY_KINDS.get(subject.kind)
    if kind is None:
        raise ValueError(f"Unknown identity subject {subject.kind!r}")
    return IdentityKey(kind, subject.name, 0, "none", "", label)


def _identity_presence_varies(spec: TokenSpec, identity: TokenIdentity, *, partial_vision: bool, deployed: Collection[str]) -> bool:
    """Whether the presence of a declaration's tokens can change between frames on this level."""
    token_type = spec.get_type(identity.token_type)
    if token_type is None or not token_type.slot_bindings:
        return False
    if TOKEN_TYPE_FILLER_KIND[identity.token_type] == "dynamic":
        return presence_varies(identity.token_type, token_type.slot_bindings[0], None, partial_vision=partial_vision, deployed=deployed)
    key = _identity_key(identity)
    for binding, slot_key in zip(token_type.slot_bindings, identity_keys(spec)[identity.token_type], strict=True):
        if (slot_key.kind, slot_key.name, slot_key.owner_kind, slot_key.owner) == (key.kind, key.name, key.owner_kind, key.owner):
            return presence_varies(identity.token_type, binding, slot_key, partial_vision=partial_vision, deployed=deployed)
    raise ValueError(f"{identity.display} has no slot in the compiled token spec")


def binding_findings(
    spec: TokenSpec,
    brain: BrainConfig,
    identities: tuple[TokenIdentity, ...],
    *,
    partial_vision: bool,
    deployed: Collection[str],
    level_name: str,
) -> BindingFindings:
    """The one decision of what a level's brain cannot bind, per brain.

    - ``flat_mlp`` reads slots by position: nothing.
    - A binding set encoder (an interaction MLP row encoder, or attention) refuses twins
      ``[TOKEN-IDENTITY]`` among the declarations it has no learned embedding for: every frame
      is symmetric in them. A recurrent one under ``slot_identity: none`` compiles them instead,
      stamped ``history_only``: it can tell them apart only from how they change over time.
    - A linear row encoder under mean reads sums of every type, under any ``slot_identity``: it
      is stamped ``sums_only`` for every type with two or more slots. It refuses twins only where
      their presence varies (there a learned embedding would say which is present); and it
      refuses ``slot_identity: learned`` where no slot with an embedding ever changes presence,
      because the embedding then adds one constant (``BRAIN-SLOT-IDENTITY-INERT``).
    """
    encoder = brain.encoder
    if not isinstance(encoder, TokenSetConfig):
        return BindingFindings((), ())
    binds = binds_tokens(encoder)
    recurrent = brain.memory.type == "lstm"
    tabled: tuple[str, ...] = ()
    if encoder.slot_identity == "learned":
        tabled = identity_table_types(spec)
    refusals: list[TokenSpecRefusalError] = []
    degradations: list[BindingDegradation] = []
    keys = identity_keys(spec)
    if tabled and not binds:
        embedded_presence_varies = any(
            _tabled_presence_varies(spec, type_name, keys, partial_vision=partial_vision, deployed=deployed) for type_name in tabled
        )
        if not embedded_presence_varies:
            refusals.append(_inert_refusal(level_name))
    joined = _joins_item_members(spec, encoder)
    roles = _binding_group_traits(spec, encoder, keys)
    candidates = []
    for identity in identities:
        if identity.token_type in tabled:
            continue
        owner = identity.subject.item_profile
        if owner is not None and owner in roles:
            identity = replace(identity, signature=(*identity.signature, roles[owner]))
        candidates.append(identity)
    for group in twin_groups(candidates):
        if not binds:
            if any(_identity_presence_varies(spec, member, partial_vision=partial_vision, deployed=deployed) for member in group):
                refusals.append(_twin_refusal(group[0], group[1], sums_only=True))
        elif recurrent and encoder.slot_identity == "none":
            members = tuple(sorted(_identity_label(member) for member in group))
            dynamic = any(member.has_duration_expression for member in group)
            degradations.append(
                BindingDegradation(
                    "history_only", group[0].token_type, members, joined_item_members=joined, has_duration_expression=dynamic
                )
            )
        else:
            refusals.append(_twin_refusal(group[0], group[1], sums_only=False))
    if not binds:
        for type_name in sums_only_types(spec):
            members = tuple(sorted({key.label for key in keys[type_name]}))
            degradations.append(BindingDegradation("sums_only", type_name, members, joined_item_members=joined))
    return BindingFindings(tuple(refusals), tuple(degradations))


def _tabled_presence_varies(
    spec: TokenSpec, type_name: str, keys: Mapping[str, tuple[IdentityKey, ...]], *, partial_vision: bool, deployed: Collection[str]
) -> bool:
    """Whether any slot of a type with a learned table can change presence between frames. A
    dynamically bound type's slots are filled at runtime; a static slot follows its key."""
    token_type = _type(spec, type_name)
    if TOKEN_TYPE_FILLER_KIND[type_name] == "dynamic":
        return any(
            presence_varies(type_name, binding, None, partial_vision=partial_vision, deployed=deployed)
            for binding in token_type.slot_bindings
        )
    return any(
        presence_varies(type_name, binding, key, partial_vision=partial_vision, deployed=deployed)
        for binding, key in zip(token_type.slot_bindings, keys[type_name], strict=True)
    )


def _type(spec: TokenSpec, type_name: str) -> TokenTypeSchema:
    token_type = spec.get_type(type_name)
    assert token_type is not None
    return token_type


@dataclass(frozen=True)
class SumsOnlyReport:
    """A linear row encoder under mean pools every present token into one average."""

    merged: tuple[tuple[str, int], ...]
    joined_item_members: bool

    @property
    def text(self) -> str:
        counts = [f"{count} {type_name}" for type_name, count in self.merged]
        if len(counts) > 1:
            merged = ", ".join(counts[:-1]) + f" and {counts[-1]}"
        else:
            merged = "".join(counts)
        if self.joined_item_members:
            return (
                "A linear row encoder under aggregator mean averages all present tokens. With item_join: members, "
                "each member value weights its own projection, so some member swaps change the result. "
                "Item position and group roles still enter separately from those values. "
                f"On this level that merges up to {merged} tokens."
            )
        return (
            "Brain reads sums only: a linear row encoder under aggregator mean adds every present token's projected lanes "
            "together and divides by the number of present tokens of all types. It sees totals and how many tokens are "
            f"present, never which token holds which value. On this level that merges up to {merged} tokens."
        )


@dataclass(frozen=True)
class NearTwinReport:
    """Declarations a set encoder under ``slot_identity: none`` may not learn to tell apart."""

    token_type: str
    members: tuple[str, ...]
    lane: str
    values: tuple[float, ...]

    @property
    def text(self) -> str:
        names = ", ".join(self.members)
        values = ", ".join(f"{value:g}" for value in self.values)
        if len(self.members) == 2:
            distance = abs(self.values[0] - self.values[1])
            return (
                f"Near-twins under slot_identity none: {names} differ by at most {distance:g} in any lane "
                f"({self.lane}: {' vs '.join(f'{value:g}' for value in self.values)}). A set encoder may not learn to tell "
                "them apart. Declare slot_identity: learned, or give one a trait the other lacks."
            )
        return (
            f"Near-twins under slot_identity none: {names} differ only in one lane ({self.lane}: {values}). A set encoder "
            "may not learn to tell three or more tokens that differ in one lane apart. Declare slot_identity: learned, or "
            "give them traits."
        )


@dataclass(frozen=True)
class AnonymousAffordancesReport:
    """Randomly placed affordances whose declared lanes are equal: position separates them, nothing names them."""

    members: tuple[str, ...]

    @property
    def text(self) -> str:
        return (
            f"Anonymous affordances under slot_identity none: {', '.join(self.members)} have equal declared lanes and equal "
            "traits, and random placement. The brain can separate them by position but cannot know which is which. Declare "
            "slot_identity: learned, or give them traits."
        )


@dataclass(frozen=True)
class HistoryOnlyReport:
    """Twins a recurrent set encoder under ``slot_identity: none`` can separate only over time."""

    members: tuple[str, ...]
    has_duration_expression: bool = False

    @property
    def text(self) -> str:
        if self.has_duration_expression:
            return (
                f"Effects {', '.join(self.members)} can look identical when their timers match. A recurrent brain "
                "can then use history to distinguish them. Use slot_identity: learned for distinct effect identities."
            )
        return (
            f"Twins under slot_identity none: {', '.join(self.members)} are identical in every frame. A recurrent brain can "
            "tell them apart only from how they change over time, if your rules treat them differently. Declare "
            "slot_identity: learned."
        )


@dataclass(frozen=True)
class UnusableTraitsReport:
    """Traits a linear row encoder under mean reads only as presence, on tokens always present."""

    traits: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def text(self) -> str:
        listed = ", ".join(f"{trait} (on {', '.join(carriers)})" for trait, carriers in self.traits)
        return (
            f"Traits this brain cannot use: {listed}. A linear row encoder under aggregator mean reads a trait only through "
            "which tokens are present, and these tokens are always present."
        )


@dataclass(frozen=True)
class UnreadTraitsReport:
    """Traits declared on a level whose brain reads slots by position."""

    families: tuple[str, ...]

    @property
    def text(self) -> str:
        declared = ", ".join(f"{family}.traits" for family in self.families)
        if len(self.families) == 1:
            return f"Traits never read: this level's brain is flat_mlp, which reads slots by position. {declared} is declared."
        return f"Traits never read: this level's brain is flat_mlp, which reads slots by position. {declared} are declared."


@dataclass(frozen=True)
class LoneTraitReport:
    """A trait exactly one published thing carries."""

    trait: str
    carrier: str

    @property
    def text(self) -> str:
        return (
            f"Trait carried by one thing: {self.trait} ({self.carrier}). A trait on one thing is a name, not a role; "
            "slot_identity: learned does that without a declaration."
        )


@dataclass(frozen=True)
class UnpublishedTraitReport:
    """A declared trait no published token carries."""

    trait: str

    @property
    def text(self) -> str:
        return f"Trait nothing published carries: {self.trait}."


ItemAliasCause = Literal["nothing_exposed", "equal_rows"]


@dataclass(frozen=True)
class AliasedItemTypesReport:
    """Two item groups with distinct behaviour but indistinguishable observations."""

    types: tuple[str, str]
    differs: tuple[str, ...]
    cause: ItemAliasCause
    set_encoder: bool
    both_interchangeable: bool

    @property
    def text(self) -> str:
        if self.both_interchangeable:
            selector = "The groups are both interchangeable"
        else:
            selector = "This brain sees identical selector signatures"
        if self.cause == "nothing_exposed":
            cause = "neither group exposes a member"
        else:
            cause = "the groups expose equal member signatures and traits"
        if self.set_encoder:
            remedy = (
                "Use identity: observed with distinct traits or learned identities. "
                "Use item_join: members with interaction_mlp or attention to combine exposed state with the item's position and group."
            )
        else:
            remedy = (
                "A flat_mlp can exploit row position and spawn order. "
                "Use identity: observed for a distinct selector or expose a member in its own row."
            )
        return (
            f"Aliased item types: {', '.join(self.types)} differ in what they do ({', '.join(self.differs)}). "
            f"{selector} and {cause}. "
            f"The action mask may still distinguish them through selection predicates or the programs they provide. {remedy}"
        )


@dataclass(frozen=True)
class TokenIdentityReports:
    """What a level's set encoder cannot bind, and what its traits do, read from the compiled level."""

    sums_only: SumsOnlyReport | None
    near_twins: tuple[NearTwinReport, ...]
    anonymous_affordances: tuple[AnonymousAffordancesReport, ...]
    unusable_traits: UnusableTraitsReport | None
    unread_traits: UnreadTraitsReport | None
    lone_traits: tuple[LoneTraitReport, ...]
    unpublished_traits: tuple[UnpublishedTraitReport, ...]

    @property
    def lines(self) -> tuple[str, ...]:
        found: list[str] = []
        if self.sums_only is not None:
            found.append(self.sums_only.text)
        found.extend(report.text for report in self.near_twins)
        found.extend(report.text for report in self.anonymous_affordances)
        found.extend(self.trait_lines)
        return tuple(found)

    @property
    def trait_lines(self) -> tuple[str, ...]:
        """The trait reports: unusable on this brain, never read, carried once, carried by nothing published."""
        found: list[str] = []
        if self.unusable_traits is not None:
            found.append(self.unusable_traits.text)
        if self.unread_traits is not None:
            found.append(self.unread_traits.text)
        found.extend(report.text for report in self.lone_traits)
        found.extend(report.text for report in self.unpublished_traits)
        return tuple(found)


def token_identity_reports(
    spec: TokenSpec,
    brain: BrainConfig,
    *,
    declared: DeclaredTraits,
    deployed: Collection[str],
    random_placement: Collection[str],
    observable_effects: Collection[str],
    partial_vision: bool,
) -> TokenIdentityReports:
    """The level's identity reports: sums only (a linear row encoder under mean), near-twins (a
    binding set encoder under ``slot_identity: none``), anonymous affordances (any set encoder
    under ``none`` on a spatial substrate); and of traits: those a linear row encoder under mean
    cannot use, those a ``flat_mlp`` brain never reads, those one thing carries and those no
    published token carries."""
    lone, unpublished = _trait_carriers(spec, declared, deployed=deployed, observable_effects=observable_effects)
    encoder = brain.encoder
    if not isinstance(encoder, TokenSetConfig):
        unread = None
        families = tuple(family for family in ("variables", "effects", "affordances", "groups") if getattr(declared, family))
        if families:
            unread = UnreadTraitsReport(families)
        return TokenIdentityReports(None, (), (), None, unread, lone, unpublished)
    sums_only = None
    if not binds_tokens(encoder) and sums_only_types(spec):
        sums_only = SumsOnlyReport(
            tuple((t.type_name, t.capacity) for t in spec.types if t.capacity > 0), joined_item_members=_joins_item_members(spec, encoder)
        )
    near_twins: tuple[NearTwinReport, ...] = ()
    anonymous: tuple[AnonymousAffordancesReport, ...] = ()
    if encoder.slot_identity == "none":
        if binds_tokens(encoder):
            near_twins = _near_twins(spec, encoder, deployed=deployed, observable_effects=observable_effects)
        if spec.position_rank > 0:
            anonymous = _anonymous_affordances(spec, deployed=deployed, random_placement=random_placement)
    unusable = None
    if not binds_tokens(encoder):
        unusable = _unusable_traits(spec, deployed=deployed, observable_effects=observable_effects, partial_vision=partial_vision)
    return TokenIdentityReports(sums_only, near_twins, anonymous, unusable, None, lone, unpublished)


def published_trait_carriers(
    spec: TokenSpec, *, deployed: Collection[str], observable_effects: Collection[str]
) -> dict[str, dict[str, list[tuple[int, IdentityKey]]]]:
    """Per trait-carrying type, per trait name, the published identity keys (with their index)
    that carry it."""
    keys = identity_keys(spec)
    published = published_identities(spec, enabled_affordances=deployed, observable_effects=observable_effects)
    carriers: dict[str, dict[str, list[tuple[int, IdentityKey]]]] = {}
    for type_name, carried in spec.traits.items():
        by_trait: dict[str, list[tuple[int, IdentityKey]]] = {name: [] for name in carried.names}
        for index, (key, row, shown) in enumerate(zip(keys[type_name], carried.rows, published[type_name], strict=True)):
            if shown:
                for trait in row:
                    by_trait[carried.names[trait]].append((index, key))
        carriers[type_name] = by_trait
    return carriers


def _trait_carriers(
    spec: TokenSpec, declared: DeclaredTraits, *, deployed: Collection[str], observable_effects: Collection[str]
) -> tuple[tuple[LoneTraitReport, ...], tuple[UnpublishedTraitReport, ...]]:
    carriers = published_trait_carriers(spec, deployed=deployed, observable_effects=observable_effects)
    lone: list[LoneTraitReport] = []
    unpublished: list[UnpublishedTraitReport] = []
    for type_name, family in TRAIT_FAMILIES.items():
        carried: Mapping[str, frozenset[str]] = getattr(declared, family)
        names = sorted(set().union(*carried.values()))
        by_trait: dict[str, list[tuple[int, IdentityKey]]] = {}
        if type_name in carriers:
            by_trait = carriers[type_name]
        for name in names:
            if name not in by_trait or not by_trait[name]:
                unpublished.append(UnpublishedTraitReport(name))
                continue
            entities = sorted({trait_entity(key) for _, key in by_trait[name]})
            if len(entities) == 1:
                lone.append(LoneTraitReport(name, entities[0]))
    return tuple(lone), tuple(unpublished)


def _unusable_traits(
    spec: TokenSpec, *, deployed: Collection[str], observable_effects: Collection[str], partial_vision: bool
) -> UnusableTraitsReport | None:
    """Traits whose every published carrier is always present: a linear row encoder under mean
    reads a trait only as a constant on each present token."""
    found: list[tuple[str, tuple[str, ...]]] = []
    for type_name, by_trait in published_trait_carriers(spec, deployed=deployed, observable_effects=observable_effects).items():
        token_type = _type(spec, type_name)
        for name, members in by_trait.items():
            varies = False
            for index, key in members:
                if TOKEN_TYPE_FILLER_KIND[type_name] == "dynamic":
                    varies = True
                elif presence_varies(type_name, token_type.slot_bindings[index], key, partial_vision=partial_vision, deployed=deployed):
                    varies = True
            if members and not varies:
                found.append((name, tuple(sorted({trait_entity(key) for _, key in members}))))
    if not found:
        return None
    return UnusableTraitsReport(tuple(found))


def _key_traits(spec: TokenSpec, type_name: str, count: int) -> tuple[tuple[int, ...], ...]:
    """The traits each identity key of a type carries (indices into the type's trait names)."""
    if type_name in spec.traits:
        return spec.traits[type_name].rows
    return ((),) * count


# Member and owner indices live in different trait tables.
_RowRoles = tuple[tuple[int, ...], tuple[int, ...]]
_ComparedRow = tuple[IdentityKey, tuple[float, ...], _RowRoles]


def _compared_rows(
    spec: TokenSpec, encoder: TokenSetConfig, *, deployed: Collection[str], observable_effects: Collection[str]
) -> dict[str, list[_ComparedRow]]:
    """Per type, one static payload per identity key that near-twin detection compares.

    Variable rows (one per key, so an item-profile variable's owner-slot copies count once);
    affordances only on an aspatial substrate (position separates them otherwise); observable
    effect catalog entries. Undeployed affordances and their rows are never present. Each row
    carries its traits and, where the join binds them, its owner's traits."""
    keys = identity_keys(spec)
    roles = _binding_group_traits(spec, encoder, keys)
    rows: dict[str, list[_ComparedRow]] = {
        "variable_element": [],
        "affordance": [],
        "effect": [],
    }
    variables = spec.get_type("variable_element")
    if variables is not None:
        seen: set[IdentityKey] = set()
        variable_keys = keys["variable_element"]
        variable_traits = _key_traits(spec, "variable_element", len(variable_keys))
        for key, binding, payload, traits in zip(
            variable_keys, variables.slot_bindings, variables.slot_context_payloads, variable_traits, strict=True
        ):
            if key in seen or (binding.scope is VariableScope.AFFORDANCE and key.owner not in deployed):
                continue
            seen.add(key)
            owner: tuple[int, ...] = ()
            if binding.scope is VariableScope.ITEM and key.owner in roles:
                owner = roles[key.owner]
            rows["variable_element"].append((key, payload, (traits, owner)))
    affordances = spec.get_type("affordance")
    if affordances is not None and spec.position_rank == 0:
        affordance_keys = keys["affordance"]
        affordance_traits = _key_traits(spec, "affordance", len(affordance_keys))
        for key, payload, traits in zip(affordance_keys, affordances.slot_context_payloads, affordance_traits, strict=True):
            if key.name in deployed:
                rows["affordance"].append((key, payload, (traits, ())))
    effects = spec.get_type("effect")
    if effects is not None:
        effect_keys = keys["effect"]
        effect_traits = _key_traits(spec, "effect", len(effect_keys))
        duration = effects.payload_features.index("duration")
        for key, context, traits in zip(effect_keys, effects.catalog_contexts, effect_traits, strict=True):
            # An expression has no fixed timer for a static distance comparison.
            if key.name in observable_effects and context.fixed_payload[duration] > 0.0:
                rows["effect"].append((key, context.fixed_payload, (traits, ())))
    return rows


def _declaration(key: IdentityKey) -> tuple[str, str, str]:
    """Rows of one declaration (elements of one tensor variable) are never compared with each other."""
    return (key.name, key.owner_kind, key.owner)


def _near_twins(
    spec: TokenSpec, encoder: TokenSetConfig, *, deployed: Collection[str], observable_effects: Collection[str]
) -> tuple[NearTwinReport, ...]:
    reports: list[NearTwinReport] = []
    for type_name, rows in _compared_rows(spec, encoder, deployed=deployed, observable_effects=observable_effects).items():
        schema = spec.get_type(type_name)
        if schema is None:
            continue
        features = schema.payload_features
        grouped: set[frozenset[tuple[str, str, str]]] = set()
        # Three or more declarations with equal traits that differ in one lane only, at any spacing.
        for lane, feature in enumerate(features):
            buckets: dict[tuple[_RowRoles, tuple[float, ...]], dict[tuple[str, str, str], tuple[IdentityKey, float]]] = {}
            for key, payload, traits in rows:
                rest = (traits, payload[:lane] + payload[lane + 1 :])
                if rest not in buckets:
                    buckets[rest] = {}
                if _declaration(key) not in buckets[rest]:
                    buckets[rest][_declaration(key)] = (key, payload[lane])
            for bucket in buckets.values():
                values = {value for _, value in bucket.values()}
                if len(bucket) >= 3 and len(values) >= 3:
                    members = sorted(bucket.values(), key=lambda member: member[0].label)
                    grouped.add(frozenset(bucket))
                    reports.append(
                        NearTwinReport(type_name, tuple(key.label for key, _ in members), feature, tuple(value for _, value in members))
                    )
        # Pairs with equal traits closer than the measured separation in every lane.
        for index, (key_a, payload_a, traits_a) in enumerate(rows):
            for key_b, payload_b, traits_b in rows[index + 1 :]:
                if _declaration(key_a) == _declaration(key_b) or traits_a != traits_b:
                    continue
                if any({_declaration(key_a), _declaration(key_b)} <= group for group in grouped):
                    continue
                gaps = [abs(a - b) for a, b in zip(payload_a, payload_b, strict=True)]
                distance = max(gaps)
                if 0.0 < distance < NEAR_TWIN_DISTANCE:
                    lane = gaps.index(distance)
                    reports.append(
                        NearTwinReport(type_name, (key_a.label, key_b.label), features[lane], (payload_a[lane], payload_b[lane]))
                    )
    return tuple(reports)


def _anonymous_affordances(
    spec: TokenSpec, *, deployed: Collection[str], random_placement: Collection[str]
) -> tuple[AnonymousAffordancesReport, ...]:
    affordances = spec.get_type("affordance")
    if affordances is None:
        return ()
    static_lanes = AFFORDANCE_SIGNATURE_WIDTH
    groups: dict[tuple[tuple[int, ...], tuple[float, ...]], list[str]] = {}
    traits = _key_traits(spec, "affordance", affordances.capacity)
    for binding, payload, carried in zip(affordances.slot_bindings, affordances.slot_context_payloads, traits, strict=True):
        name = binding.filler_ref
        if name in deployed and name in random_placement:
            signature = (carried, payload[:static_lanes])
            if signature not in groups:
                groups[signature] = []
            groups[signature].append(name)
    return tuple(AnonymousAffordancesReport(tuple(names)) for names in groups.values() if len(names) >= 2)


def aliased_item_types(
    groups: GroupTable, item_types: Sequence[CompiledItemType], brain: BrainConfig, identities: Iterable[TokenIdentity]
) -> tuple[AliasedItemTypesReport, ...]:
    """Compare all declared behaviours, even those currently absent from the level.

    Learned embeddings and flat one-hot lanes distinguish catalog entries. Under
    slot_identity=none, only their published signatures (including traits) count.
    Member rows can independently distinguish groups by key, position or signature.
    """
    rows: dict[str, Counter[tuple[object, ...]]] = {item.id: Counter() for item in item_types}
    entries: dict[str, tuple[object, ...]] = {}
    for declaration in identities:
        subject = declaration.subject
        if subject.kind == "group":
            assert subject.name is not None
            entries[subject.name] = declaration.signature
        if subject.kind == "variable" and subject.item_profile in rows:
            rows[subject.item_profile][declaration.signature] += 1

    encoder = brain.encoder
    by_signature = isinstance(encoder, TokenSetConfig) and encoder.slot_identity == "none"

    interchangeable = {group.name for group in groups.of_kind("item") if group.identity == "interchangeable"}

    def selector(name: str) -> tuple[object, ...]:
        if not entries:
            return ()
        entry = name
        if name in interchangeable:
            entry = "*"
        if by_signature:
            return entries[entry]
        return (entry,)

    # Index the observable selector once. A pairwise group lookup scans the
    # entire catalog for every pair, even when every item has its own identity.
    selectors = [selector(item.id) for item in item_types]
    buckets: dict[tuple[object, ...], list[int]] = {key: [] for key in selectors}
    offsets = []
    for index, key in enumerate(selectors):
        candidates = buckets[key]
        offsets.append(len(candidates))
        candidates.append(index)
    behaviors = [item_behavior(item_type) for item_type in item_types]
    reports: list[AliasedItemTypesReport] = []
    for index, first in enumerate(item_types):
        candidates = buckets[selectors[index]]
        for position in range(offsets[index] + 1, len(candidates)):
            other = candidates[position]
            second = item_types[other]
            differs = tuple(field for field, value in behaviors[index].items() if value != behaviors[other][field])
            if not differs:
                continue
            cause: ItemAliasCause
            if not rows[first.id] and not rows[second.id]:
                cause = "nothing_exposed"
            elif by_signature and rows[first.id] == rows[second.id]:
                cause = "equal_rows"
            else:
                continue
            pair = (first.id, second.id)
            shared = all(name in interchangeable for name in pair)
            reports.append(AliasedItemTypesReport(pair, differs, cause, isinstance(encoder, TokenSetConfig), shared))
    return tuple(reports)


def declared_traits(
    variables: VariablesConfig, effects: EffectsConfig | None, affordances: AffordancesConfig, groups: GroupsConfig
) -> DeclaredTraits:
    """The traits a level's declarations name: the pack's variables and effects, the level's
    effective affordances. A pack that declares no effects names no effect traits."""
    effect_roles: Mapping[str, list[str]] = {}
    if effects is not None:
        effect_roles = effects.traits
    return DeclaredTraits.from_roles(variables=variables.traits, effects=effect_roles, affordances=affordances.traits, groups=groups.traits)


def observable_effect_ids(compiled_effect_catalog: EffectCatalog | None) -> tuple[str, ...]:
    """The catalogued effects a token publishes: the observable ones."""
    if compiled_effect_catalog is None:
        return ()
    return tuple(effect.id for effect in compiled_effect_catalog.effects.values() if effect.observable)


def published_identities(
    spec: TokenSpec, *, enabled_affordances: Collection[str], observable_effects: Collection[str]
) -> dict[str, tuple[bool, ...]]:
    """Per identity key of each trait-carrying type, whether its token is ever published on this
    level: an undeployed affordance (and its affordance-scope variable rows) never is, nor is an
    unobservable effect."""
    deployed = set(enabled_affordances)
    observable = set(observable_effects)
    keys = identity_keys(spec)
    published: dict[str, tuple[bool, ...]] = {}
    for type_name in TRAIT_FAMILIES:
        if type_name not in keys:
            continue
        match type_name:
            case "variable_element":
                shown = tuple(
                    binding.scope is not VariableScope.AFFORDANCE or key.owner in deployed
                    for binding, key in zip(_type(spec, type_name).slot_bindings, keys[type_name], strict=True)
                )
            case "affordance":
                shown = tuple(key.name in deployed for key in keys[type_name])
            case "effect":
                shown = tuple(key.name in observable for key in keys[type_name])
            case _:
                shown = (True,) * len(keys[type_name])
        published[type_name] = shown
    return published


class ObservationCompiler:
    """Compile the token observation artifact for one level."""

    def build_token_spec(
        self,
        substrate: SpatialSubstrate,
        affordances: AffordancesConfig,
        groups: GroupTable,
        compiled_effect_catalog: EffectCatalog | None,
        vfs_variables: tuple[VariableDef, ...],
        brain: BrainConfig,
        *,
        arena: ArenaConfig | None,
        traits: DeclaredTraits,
        enabled_affordances: Collection[str],
        partial_vision: bool,
        level_name: str,
        source_map: SourceMap | None,
    ) -> tuple[TokenSpec, tuple[str, ...], tuple[BindingDegradation, ...]]:
        """Compile the TokenSpec for one level (token-obs spec §§1–2).

        Capacities follow the spec §2 table through ``token_spec.py``'s derivations, which read
        the level's compiled group table:

        - ``effect``: Σ per-scope declared budget × denominator; the budget is required
          by the effects DTO whenever any effect is declared (No-Defaults).
        - ``variable_element``: Σ element counts of EXPLICITLY exposed variables —
          canonical registry and item variables with authored ``exposed_to``.
          Exposure-rule failures (unbounded kind, ``one_hot``, ``rank_scaled``, missing
          normalization) are compile refusals.
        - ``agent``: the agent group's rows less the observer, which is 0 while the group
          holds one agent; ``num_agents`` is a batch of independent worlds and must never
          size this (plan Global Constraints).

        What the level's EFFECTIVE brain cannot bind is decided by ``binding_findings``:
        twins (declarations of one kind with equal static identity) enter it as affordances
        only on an aspatial substrate (position lanes separate them otherwise) and only when
        deployed (``enabled_affordances``), and as effects only when observable.

        Every refusal is raised as a ``CompilationError`` for the LEVELS stage with its
        error code and the subject declaration's ``file:line``. Returns (spec, advisories,
        degradations): the only advisory is the ``{type: mean}`` census advisory (spec §2);
        the degradations are what a run on this level is stamped with.
        """
        try:
            return self._build_token_spec(
                substrate,
                affordances,
                groups,
                compiled_effect_catalog,
                vfs_variables,
                brain,
                arena=arena,
                traits=traits,
                enabled_affordances=enabled_affordances,
                partial_vision=partial_vision,
                level_name=level_name,
            )
        except TokenSpecRefusalError as exc:
            raise self._compilation_error(exc, level_name=level_name, source_map=source_map) from exc

    def _build_token_spec(
        self,
        substrate: SpatialSubstrate,
        affordances: AffordancesConfig,
        groups: GroupTable,
        compiled_effect_catalog: EffectCatalog | None,
        vfs_variables: tuple[VariableDef, ...],
        brain: BrainConfig,
        *,
        arena: ArenaConfig | None,
        traits: DeclaredTraits,
        enabled_affordances: Collection[str],
        partial_vision: bool,
        level_name: str,
    ) -> tuple[TokenSpec, tuple[str, ...], tuple[BindingDegradation, ...]]:
        advisories: list[str] = []

        position_rank = require_position_rank(substrate.position_dim, substrate_type=type(substrate).__name__)
        # A local slot represents the i-th visible fragment. Neither capacity nor
        # static identity can depend on how those cells connect out of sight.
        structure_regions: tuple[GridRegion | None, ...]
        if arena is not None and isinstance(grid := arena.arena, GridArena) and grid.structure_disclosure == "local":
            structure_regions = (None,) * grid.max_structure_regions
        else:
            structure_regions = substrate.blocked_regions()
        # The one source of instance counts, rosters and the arena's size for everything below.

        bindings = canonical_token_bindings(
            structure_regions=structure_regions,
            groups=groups,
            compiled_effect_catalog=compiled_effect_catalog,
            vfs_variables=vfs_variables,
        )
        contexts = {
            type_name: (slot_context_payloads, catalog_contexts)
            for type_name, slot_context_payloads, catalog_contexts in lower_token_contexts(
                position_rank=position_rank,
                structure_regions=structure_regions,
                affordances=affordances,
                groups=groups,
                compiled_effect_catalog=compiled_effect_catalog,
                vfs_variables=vfs_variables,
            )
        }
        spec = TokenSpec(
            types=tuple(
                build_token_type(
                    type_name,
                    type_bindings,
                    slot_context_payloads=contexts[type_name][0],
                    catalog_contexts=contexts[type_name][1],
                    position_rank=position_rank,
                )
                for type_name, type_bindings in bindings
            ),
            position_rank=position_rank,
            transport_version=TOKEN_TRANSPORT_VERSION,
            traits={},
        )
        spec = replace(
            spec,
            traits=type_traits(
                spec,
                traits,
                published=published_identities(
                    spec, enabled_affordances=enabled_affordances, observable_effects=observable_effect_ids(compiled_effect_catalog)
                ),
            ),
        )

        degradations: tuple[BindingDegradation, ...] = ()
        if isinstance(brain.encoder, TokenSetConfig):
            findings = binding_findings(
                spec,
                brain,
                token_identities(
                    affordances=affordances,
                    groups=groups,
                    enabled_affordances=enabled_affordances,
                    position_rank=position_rank,
                    compiled_effect_catalog=compiled_effect_catalog,
                    vfs_variables=vfs_variables,
                    traits=traits,
                ),
                partial_vision=partial_vision,
                deployed=enabled_affordances,
                level_name=level_name,
            )
            if findings.refusals:
                raise findings.refusals[0]
            degradations = findings.degradations
            census_note = mean_census_advisory(spec, aggregator=brain.encoder.aggregator.type)
            if census_note is not None:
                advisories.append(census_note)

        return spec, tuple(advisories), degradations

    # ------------------------------------------------------------------ diagnostics

    @staticmethod
    def _compilation_error(refusal: TokenSpecRefusalError, *, level_name: str, source_map: SourceMap | None) -> CompilationError:
        message = str(refusal)
        if refusal.related is not None:
            related_location = _locate_subject(refusal.related, level_name=level_name, source_map=source_map)
            if related_location is not None:
                message = f"{message} ({refusal.related.display} is declared at {related_location}.)"
        return CompilationError(
            CompilationStage.LEVELS.label,
            [
                CompilationMessage(
                    code=refusal.code,
                    message=message,
                    location=_locate_subject(refusal.subject, level_name=level_name, source_map=source_map),
                )
            ],
        )


def _subject_location_keys(subject: TokenSubject, *, level_name: str) -> tuple[str, ...]:
    """Source-map keys for a refusal subject, most specific first.

    Level families are keyed ``levels/<level>/<family>:<entity>``; pack families
    ``<family>:<entity>``; the family key alone is the declaration's own line.
    """
    if subject.kind == "variable":
        assert subject.name is not None
        return (variable_location_key(subject.item_profile, subject.name), "variables")
    if subject.kind == "group":
        return (f"groups:{subject.name}", "groups")
    if subject.kind == "affordance":
        return (
            f"levels/{level_name}/affordances:{subject.name}",
            f"affordances:{subject.name}",
            f"levels/{level_name}/affordances",
            "affordances",
        )
    if subject.kind == "effect":
        return (f"effects:{subject.name}", "effects")
    if subject.kind == "effects":
        return ("effects",)
    if subject.kind == "brain":
        return (f"levels/{level_name}/brain:encoder.slot_identity", f"levels/{level_name}/brain", "brain")
    return ("stratum",)


def _locate_subject(subject: TokenSubject, *, level_name: str, source_map: SourceMap | None) -> str | None:
    if source_map is None:
        return None
    for key in _subject_location_keys(subject, level_name=level_name):
        located = source_map.lookup(key)
        if located is not None:
            return located
    return None
