"""Live compact token publishers, one per compiled token type.

Each publisher writes only its type's dynamic compact lanes into the per-tick token
observation allocated by :class:`TokenObservationEncoder`. Immutable slot and catalog
context stays in the compiled schema and is attached one type at a time at the network
boundary. The live ``variable_element`` path reads registry, affordance and item
state. Each spatial entity and its state rows share one visibility mask per
observation.

Implementation constraints carried verbatim (spec §6):

- publisher write targets use ``.view()`` (raises on copy), never ``.reshape()``;
- output observations are per-tick allocated (see `TokenObservationEncoder.encode`);
- masks are bool;
- registry publisher fills are batched per scope via the arena — never per-variable
  Python loops;
- item-arena reads never hold cross-tick views (gathers copy).

Presence ownership (spec §3): compile-time-static filler kinds publish presence 1
(subject to the visibility filter for spatial types); runtime-dynamic filler kinds
toggle presence through unique-slot writes (`bind_dynamic_slots`). Overflow raises at
publish time naming type, capacity, and source — silent truncation is a lying
observation (spec §2).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field, replace
from typing import Protocol

import torch

from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.grid_fragments import VisibleFragments, reduce_cells
from townlet.substrate.grid_geometry import DiscreteGridSubstrate
from townlet.universe.dto.token_spec import (
    BASE_POSITION_WIDTH,
    DESCRIPTOR_BLOCK_WIDTH,
    SCOPE_VOCABULARY,
    VALUE_BLOCK_WIDTH,
    CompactTokenTypeLayout,
    TokenSubject,
    TokenTypeSchema,
    local_structure_ref,
    normalized_slot,
    require_exposure_normalization,
    structure_ref,
    value_block_width_used,
)
from townlet.universe.dto.token_spec import (
    element_coordinate_block as _element_coordinate_block,
)
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import NormalizationSpec, VariableDef, VariableScope, variable_element_shape

__all__ = [
    "AffordanceTokenPublisher",
    "AgentSlotBatch",
    "AgentTokenPublisher",
    "EffectSlotBatch",
    "EffectTokenPublisher",
    "ItemArenaVariableElementPublisher",
    "ItemSlotBatch",
    "ItemStateSlotDeclaration",
    "ItemTokenPublisher",
    "RegistryVariableElementPublisher",
    "SelfTokenPublisher",
    "StructureTokenPublisher",
    "TokenCapacityError",
    "TokenPublishContext",
    "TokenTypePublisher",
    "bind_dynamic_slots",
    "item_slot_visibility",
]


class TokenCapacityError(ValueError):
    """A publisher was asked to place more live instances than compiled capacity.

    Raised AT PUBLISH TIME, naming type, capacity, and source (spec §2 "overflow is
    loud"): silent truncation is a lying observation.
    """

    def __init__(self, type_name: str, capacity: int, requested: int, source: str) -> None:
        super().__init__(
            f"Token type '{type_name}' overflow at publish time: {requested} live instance(s) "
            f"but compiled capacity is {capacity} (source: {source}).\n"
            "  Rule: overflow raises, naming type, capacity, and source — silent truncation is a "
            "lying observation (spec §2)."
        )
        self.type_name = type_name
        self.capacity = capacity
        self.requested = requested
        self.source = source


def bind_dynamic_slots(type_name: str, capacity: int, slot_indices: torch.Tensor, *, source: str) -> torch.Tensor:
    """Validate a dynamic type's live-instance slot assignment (unique-slot writes).

    Overflow raises `TokenCapacityError`; duplicate or out-of-range slots are refusals —
    dynamic slot assignment is unique-slot writes only (spec §3 presence ownership).
    """
    if slot_indices.dim() != 1:
        raise ValueError(f"Token type '{type_name}': slot_indices must be 1-D, got shape {tuple(slot_indices.shape)}")
    requested = int(slot_indices.shape[0])
    if requested > capacity:
        raise TokenCapacityError(type_name, capacity, requested, source)
    slots = slot_indices.to(dtype=torch.long)
    if requested:
        # ONE device sync per dynamic type per publish: the
        # range test and the duplicate test are both computed device-side and folded
        # into a single scalar before the only `bool()`. The previous form paid two-to
        # -three syncs (`min().item()`, `max().item()`, `torch.unique`) on every tick a
        # live batch flowed. The `.tolist()` diagnostics are on the failure path only,
        # where a sync no longer costs anything.
        in_range = (slots >= 0) & (slots < capacity)
        safe = slots.clamp(0, capacity - 1)
        occupancy = torch.zeros(capacity, dtype=torch.long, device=slots.device)
        occupancy.scatter_add_(0, safe, torch.ones_like(safe))
        bad = (~in_range).any() | (occupancy > 1).any()
        if bool(bad):
            if not bool(in_range.all()):
                raise ValueError(
                    f"Token type '{type_name}': slot index out of range [0, {capacity}) in {slots.tolist()} (source: {source})"
                )
            raise ValueError(
                f"Token type '{type_name}': duplicate slot assignment in {slots.tolist()} (source: {source}).\n"
                "  Rule: dynamic slot assignment is unique-slot writes only (spec §3)."
            )
    return slots


# --------------------------------------------------------------------------- shared blocks

_FILLER_REF_PATTERN = re.compile(r"^(?P<base>.+?)(?:\[(?P<element>\d+)\])?$")


def parse_filler_ref(filler_ref: str) -> tuple[str, int]:
    """Split a `variable_element` filler ref into (variable id, element index).

    The compiler's convention: `id` for scalars, `id[i]` for element i of a
    tensor-shaped variable.
    """
    match = _FILLER_REF_PATTERN.match(filler_ref)
    if match is None:  # pragma: no cover - the pattern matches any non-empty string
        raise ValueError(f"Unparseable variable_element filler ref {filler_ref!r}")
    element = match.group("element")
    return match.group("base"), int(element) if element is not None else 0


def _slot_context_slice(
    schema: TokenTypeSchema,
    slot_index: int,
    first_feature: str,
    width: int,
) -> tuple[float, ...]:
    """Read one static fixed-row block from the schema-owned positional context."""
    start = schema.payload_features.index(first_feature)
    return schema.slot_context_payloads[slot_index][start : start + width]


def _element_param(value: float | list[float] | None, element_index: int, *, element_count: int, where: str) -> float | None:
    """One element's normalization parameter: scalars broadcast; a list must carry one
    entry per element (row-major) — same rule as token_spec's descriptor derivation."""
    if value is None:
        return None
    if isinstance(value, list):
        if len(value) == 1:
            return float(value[0])
        if len(value) != element_count:
            raise ValueError(
                f"{where} lists {len(value)} values but the variable has {element_count} elements; "
                "declare one value per element (row-major over the shape) or a single scalar"
            )
        return float(value[element_index])
    return float(value)


class CompiledValueNormalizer:
    """Batched application of the exposure-admitted normalization kinds to a slab of
    element values — the per-variable Python loop's replacement.

    Compiled once at publisher construction into per-element parameter tensors and
    per-kind masks (four masks over the element axis — constant count, independent of
    variable count), then applied to `[..., n_elements]` values in whole-tensor ops.
    The kinds are the four `kind_to_id` admits at exposure (`require_exposure_normalization`):
    minmax / log_scaled clamp (clip is required at exposure), cyclical_sin_cos lands
    sin in lane 0 and cos in lane 1 of ONE token (spec §1 width rule), binary uses the
    strict `value > threshold` comparison.
    """

    def __init__(self, specs: Sequence[tuple[str, NormalizationSpec, int, int]], device: torch.device) -> None:
        """specs: per element (variable id for errors, spec, element_index, element_count)."""
        n = len(specs)
        self._value_ids = tuple(var_id for var_id, _spec, _element_index, _element_count in specs)
        self._kinds = tuple(spec.kind for _var_id, spec, _element_index, _element_count in specs)
        lo = torch.zeros(n, dtype=torch.float32, device=device)
        hi = torch.ones(n, dtype=torch.float32, device=device)
        scale = torch.ones(n, dtype=torch.float32, device=device)
        kind_ids = torch.zeros(n, dtype=torch.long, device=device)
        width_used = torch.ones(n, dtype=torch.float32, device=device)
        kind_to_id = {"minmax": 0, "log_scaled": 1, "cyclical_sin_cos": 2, "binary": 3}
        for i, (var_id, spec, element_index, element_count) in enumerate(specs):
            require_exposure_normalization(TokenSubject("variable", var_id, None), spec)
            kind_ids[i] = kind_to_id[spec.kind]
            width_used[i] = float(value_block_width_used(spec))
            if spec.kind in ("minmax", "log_scaled"):
                lo_value = _element_param(spec.min, element_index, element_count=element_count, where="normalization.min")
                hi_value = _element_param(spec.max, element_index, element_count=element_count, where="normalization.max")
                assert lo_value is not None and hi_value is not None  # bounded kinds declare both
                lo[i] = lo_value
                hi[i] = hi_value
            elif spec.kind == "cyclical_sin_cos":
                assert spec.period is not None
                scale[i] = spec.period
            elif spec.kind == "binary":
                assert spec.threshold is not None
                scale[i] = spec.threshold
        self._lo = lo
        self._hi = hi
        self._scale = scale
        self._width_used = width_used
        self._masks = {name: kind_ids == kind_id for name, kind_id in kind_to_id.items()}

    @property
    def width_used(self) -> torch.Tensor:
        """[n_elements] float — lanes each element fills (1, or 2 for cyclical_sin_cos)."""
        return self._width_used

    def apply(self, values: torch.Tensor) -> torch.Tensor:
        """[..., n] raw values -> [..., n, VALUE_BLOCK_WIDTH] value lanes, batched."""
        finite_inputs = torch.isfinite(values)
        if not bool(finite_inputs.all()):
            bad_columns = torch.nonzero(~finite_inputs, as_tuple=False)[:, -1].unique().tolist()
            offenders = ", ".join(f"{self._value_ids[index]} ({self._kinds[index]})" for index in bad_columns)
            raise ValueError(f"CompiledValueNormalizer received non-finite live values for: {offenders}")
        span = self._hi - self._lo
        clamped = values.clamp(min=self._lo, max=self._hi)
        lane0 = torch.zeros_like(values)
        lane1 = torch.zeros_like(values)
        minmax = self._masks["minmax"]
        if bool(minmax.any()):
            lane0 = torch.where(minmax, (clamped - self._lo) / span, lane0)
        log_scaled = self._masks["log_scaled"]
        if bool(log_scaled.any()):
            lane0 = torch.where(log_scaled, torch.log1p((clamped - self._lo).clamp(min=0.0)) / torch.log1p(span), lane0)
        cyclical = self._masks["cyclical_sin_cos"]
        if bool(cyclical.any()):
            angle = values * (2.0 * math.pi / self._scale)
            lane0 = torch.where(cyclical, torch.sin(angle), lane0)
            lane1 = torch.where(cyclical, torch.cos(angle), lane1)
        binary = self._masks["binary"]
        if bool(binary.any()):
            lane0 = torch.where(binary, (values > self._scale).to(dtype=values.dtype), lane0)
        normalized = torch.stack((lane0, lane1), dim=-1)
        finite_outputs = torch.isfinite(normalized)
        if not bool(finite_outputs.all()):
            bad_columns = torch.nonzero(~finite_outputs, as_tuple=False)[:, -2].unique().tolist()
            offenders = ", ".join(f"{self._value_ids[index]} ({self._kinds[index]})" for index in bad_columns)
            raise ValueError(f"CompiledValueNormalizer produced non-finite normalized values for: {offenders}")
        return normalized


def _lane(layout: CompactTokenTypeLayout, feature: str) -> int:
    """Compact row column of one dynamic feature."""
    try:
        return layout.dynamic_features.index(feature)
    except ValueError as exc:
        raise ValueError(f"Token type {layout.type_name!r} compact layout has no dynamic feature {feature!r}") from exc


def _require_type(schema: TokenTypeSchema, expected: str) -> TokenTypeSchema:
    if schema.type_name != expected:
        raise ValueError(f"Publisher for token type '{expected}' constructed with schema for '{schema.type_name}'")
    return schema


def _require_layout(
    schema: TokenTypeSchema,
    layout: CompactTokenTypeLayout,
    expected: str,
) -> CompactTokenTypeLayout:
    if layout.type_name != expected:
        raise ValueError(f"Publisher for token type {expected!r} constructed with compact layout for {layout.type_name!r}")
    if layout.capacity != schema.capacity or layout.fixed_row_width != schema.fixed_row_width:
        raise ValueError(f"Token type {expected!r} compact layout disagrees with its compiled schema")
    return layout


# --------------------------------------------------------------------------- publish inputs


@dataclass(frozen=True)
class AgentSlotBatch:
    """Live co-world agents (shared-world packs only — capacity 0 everywhere today).

    Positions are world-shared `[K, D]`, the affordance convention; per-world
    batching semantics arrive with the shared-world declaration surface (admitted
    authoring surface #4), which is also what first gives this type capacity.
    """

    slot_indices: torch.Tensor  # [K] long
    positions: torch.Tensor  # [K, D]
    source: str = "shared-world runtime"


@dataclass(frozen=True)
class ItemSlotBatch:
    """Live item instances keyed by compiled item token slot, PER WORLD.

    Items are per world (S1): world `w` owns item-arena rows `w * C + slot`, where `C`
    is the compiled `item` token capacity, so which instance occupies a slot differs per
    world. Column `k` is compiled slot `slot_indices[k]` in every world; `active` says
    whether that world has an item there. A carried item's position is its holder's.
    """

    slot_indices: torch.Tensor  # [K] long — compiled slots live in at least one world (unique)
    active: torch.Tensor  # [N, K] bool — this world has a live item at this slot
    positions: torch.Tensor  # [N, K, D] ground position, or the holder's when carried
    vfs_rows: torch.Tensor  # [N, K] long — flat item-arena row (w * C + slot)
    carried: torch.Tensor  # [N, K] bool — carried by this world's agent
    owner_slot: torch.Tensor  # [N, K] long — the projected member slot, -1 for no projection
    group_indices: torch.Tensor | None  # [N, K] selector in the compiled catalog, absent for positional contexts
    source: str = "item_manager"


@dataclass(frozen=True)
class EffectSlotBatch:
    """Active effect instances keyed by compiled effect token slot.

    Effect content is PER WORLD, as item content is: `num_agents` is a batch of independent
    worlds and the agent-scope effect store is keyed by world, so which declared effect
    occupies a given slot differs per world. `effect_indices` and `active` are therefore
    `[N, K]`; a slot inactive in a world publishes presence 0 with a zeroed payload,
    exactly as an absent item does.
    """

    slot_indices: torch.Tensor  # [K] long — compiled slots this batch writes
    effect_indices: torch.Tensor  # [N, K] long — index into compiled effect-catalog context order
    remaining_fraction: torch.Tensor  # [N, K] float in [0, 1]
    intensity: torch.Tensor  # [N, K] finite live spawn intensity
    active: torch.Tensor  # [N, K] bool — is this slot occupied in this world
    owner_slot: torch.Tensor  # [N, K] long, world-local subject row, -1 withholds the association
    source: str = "effect_manager"
    encoded_duration: torch.Tensor | None = None  # [N, K] required for catalogs with a duration expression


@dataclass(slots=True)
class _PublicationMasks:
    """Read-only tensor results shared by publishers on the same substrate."""

    items: dict[int, torch.Tensor]
    affordances: dict[tuple[int, int, int], torch.Tensor]


@dataclass(frozen=True)
class TokenPublishContext:
    """Per-tick inputs the publishers read. Every field is optional so each publisher
    can state exactly what it requires (a missing required input is a loud refusal, not
    a silent zero)."""

    positions: torch.Tensor | None = None  # [N, D] observer positions (substrate dtype)
    velocities: torch.Tensor | None = None  # [N, D] velocity features (bounded, caller's contract)
    # `[N, C, D]` in COMPILED SLOT ORDER, precomputed by the caller whenever the affordance
    # layout changes — never per tick (affordance layouts are
    # static between resets, and the per-tick Python loop + `torch.stack` this replaced
    # was the measured cost). `D == 0` is legal and is the aspatial case (review Minor-8):
    # the publisher then requires no observer positions at all.
    affordance_positions: torch.Tensor | None = None
    # `[C]` bool in compiled slot order: which declared affordances are DEPLOYED in this
    # level. Capacity is the declared affordance count; an undeployed instance is padding
    # and publishes presence 0 (the compiler's own ruling — the arena's placement entries
    # are per-instance payload inputs, not extra capacity).
    affordance_deployed: torch.Tensor | None = None
    vision_range: float | None = None  # None = full observability (pass-all)
    agent_slots: AgentSlotBatch | None = None
    item_slots: ItemSlotBatch | None = None
    effect_slots: EffectSlotBatch | None = None

    # An InitVar keeps dataclasses.replace from carrying masks into a context
    # with different inputs. Standalone publishers have no shared storage.
    _publication: InitVar[_PublicationMasks | None] = None
    _masks: _PublicationMasks | None = field(init=False, repr=False, compare=False)

    def __post_init__(self, _publication: _PublicationMasks | None) -> None:
        object.__setattr__(self, "_masks", _publication)

    def for_publication(self) -> TokenPublishContext:
        """Borrow the input tensors for one encode, even when callers reuse this context."""
        return replace(self, _publication=_PublicationMasks(items={}, affordances={}))

    def item_visibility(self, substrate: SpatialSubstrate) -> torch.Tensor:
        assert self.item_slots is not None
        if self._masks is None:
            return item_slot_visibility(substrate, self, self.item_slots)
        key = id(substrate)
        if key not in self._masks.items:
            self._masks.items[key] = item_slot_visibility(substrate, self, self.item_slots)
        return self._masks.items[key]

    def affordance_visibility(self, substrate: SpatialSubstrate, *, num_worlds: int, capacity: int) -> torch.Tensor:
        if self._masks is None:
            return affordance_slot_visibility(substrate, self, num_worlds=num_worlds, capacity=capacity)
        key = (id(substrate), num_worlds, capacity)
        if key not in self._masks.affordances:
            self._masks.affordances[key] = affordance_slot_visibility(substrate, self, num_worlds=num_worlds, capacity=capacity)
        return self._masks.affordances[key]


class TokenTypePublisher(Protocol):
    """The dispatch contract: one publisher per token type, keyed by `type_name`."""

    @property
    def type_name(self) -> str: ...

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        """Fill this type's `[num_worlds, capacity, compact_row_width]` rows for one tick."""
        ...


def _require_input(value: object, publisher: str, field: str) -> None:
    if value is None:
        raise ValueError(f"{publisher} requires TokenPublishContext.{field}; got None")


def item_slot_visibility(substrate: SpatialSubstrate, ctx: TokenPublishContext, batch: ItemSlotBatch) -> torch.Tensor:
    """THE per-slot item visibility mask, `[N, K]` bool in `batch` column order.

    One definition consumed by every publisher that describes a live item — the
    `item` token and its item-state `variable_element` companions — so a hidden item's
    presence can never leak through a companion row. An item is
    visible to an observer world only when that world HAS it (`active`: items are per
    world, S1), and then by the spatial rule (spec §3): its position is within that
    world's `vision_range` under the substrate's declared metric, or that world's agent
    carries it (a carried item is on self). Full observability (`vision_range is None`)
    and aspatial substrates (no positions to hide) need no observer position and see
    every live item of their own world.
    """
    active = batch.active.to(dtype=torch.bool)
    carried = batch.carried.to(dtype=torch.bool)
    if substrate.position_dim == 0 or ctx.vision_range is None:
        return active.clone()
    _require_input(ctx.positions, "item_slot_visibility", "positions")
    assert ctx.positions is not None
    visible = substrate.visible(ctx.positions, batch.positions, ctx.vision_range).to(device=carried.device)  # [N, K]
    if tuple(visible.shape) != tuple(carried.shape):
        raise ValueError(f"item_slot_visibility: substrate.visible() gave {tuple(visible.shape)}, carried is {tuple(carried.shape)}")
    return active & (visible | carried)


def affordance_slot_visibility(substrate: SpatialSubstrate, ctx: TokenPublishContext, *, num_worlds: int, capacity: int) -> torch.Tensor:
    """THE per-slot affordance visibility mask, `[N, C]` bool in compiled slot order.

    One definition consumed by every publisher that describes an affordance: the
    `affordance` token and the rows of an exposed affordance-scope variable, so a row is
    hidden exactly when its affordance is. An affordance is visible to an observer world
    when the level deploys it and, on a spatial substrate, its position is within that
    world's `vision_range` under the substrate's declared metric. An undeployed
    declaration is padding, absent for every observer in every world.
    """
    _require_input(ctx.affordance_deployed, "affordance_slot_visibility", "affordance_deployed")
    assert ctx.affordance_deployed is not None
    if tuple(ctx.affordance_deployed.shape) != (capacity,):
        raise ValueError(
            f"affordance_slot_visibility: affordance_deployed must be [{capacity}] in compiled slot order, "
            f"got {tuple(ctx.affordance_deployed.shape)}"
        )
    deployed = ctx.affordance_deployed.to(dtype=torch.bool).unsqueeze(0)
    dim = substrate.position_dim
    if dim == 0:
        # Aspatial: no observer positions and no entity positions exist, and requiring
        # them would be a lie.
        return deployed.expand(num_worlds, capacity).clone()
    _require_input(ctx.positions, "affordance_slot_visibility", "positions")
    _require_input(ctx.affordance_positions, "affordance_slot_visibility", "affordance_positions")
    assert ctx.positions is not None and ctx.affordance_positions is not None
    if tuple(ctx.affordance_positions.shape) != (num_worlds, capacity, dim):
        raise ValueError(
            f"affordance_slot_visibility: affordance_positions must be [{num_worlds}, {capacity}, {dim}] in compiled slot "
            f"order, got {tuple(ctx.affordance_positions.shape)}"
        )
    visible = substrate.visible(ctx.positions, ctx.affordance_positions, ctx.vision_range)  # [N, C] bool
    return visible & deployed.to(device=visible.device)


# --------------------------------------------------------------------------- publishers


class SelfTokenPublisher:
    """`self` (static, capacity 1): own position + velocity. Always present — the
    visibility filter applies to OTHER spatial entities, never to the observer."""

    type_name = "self"

    def __init__(self, schema: TokenTypeSchema, layout: CompactTokenTypeLayout, substrate: SpatialSubstrate) -> None:
        self._schema = _require_type(schema, "self")
        self._layout = _require_layout(schema, layout, "self")
        self._substrate = substrate
        self._pos0: int | None
        self._vel0: int | None
        if substrate.position_dim > 0:
            self._pos0 = _lane(layout, "position_0")
            self._vel0 = _lane(layout, "velocity_0")
        else:
            self._pos0 = None
            self._vel0 = None

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        if self._schema.capacity == 0:
            return
        dim = self._substrate.position_dim
        rows[:, 0, 0] = 1.0
        if dim > 0:
            assert self._pos0 is not None and self._vel0 is not None
            _require_input(ctx.positions, "SelfTokenPublisher", "positions")
            assert ctx.positions is not None
            rows[:, 0, self._pos0 : self._pos0 + dim] = self._substrate.normalize_positions(ctx.positions)
            if ctx.velocities is not None:
                rows[:, 0, self._vel0 : self._vel0 + dim] = ctx.velocities.to(dtype=rows.dtype)


class AffordanceTokenPublisher:
    """`affordance` (static, one slot per placed instance): interaction-type one-hot,
    position, egocentric delta, and the declared effect summary — all under the
    substrate visibility filter (out of range => presence 0, payload zeroed)."""

    type_name = "affordance"

    def __init__(
        self,
        schema: TokenTypeSchema,
        layout: CompactTokenTypeLayout,
        substrate: SpatialSubstrate,
    ) -> None:
        self._schema = _require_type(schema, "affordance")
        self._layout = _require_layout(schema, layout, "affordance")
        self._substrate = substrate
        self._pos0: int | None
        self._ego0: int | None
        if substrate.position_dim > 0:
            self._pos0 = _lane(layout, "position_0")
            self._ego0 = _lane(layout, "egocentric_0")
        else:
            self._pos0 = None
            self._ego0 = None

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        if self._schema.capacity == 0:
            return
        dim = self._substrate.position_dim
        visible = ctx.affordance_visibility(self._substrate, num_worlds=rows.shape[0], capacity=self._schema.capacity)
        visible = visible.to(device=rows.device)
        if dim > 0:
            assert self._pos0 is not None and self._ego0 is not None
            assert ctx.positions is not None
            assert ctx.affordance_positions is not None
            entity_pos = ctx.affordance_positions
            normalized = self._substrate.normalize_positions(entity_pos.reshape(-1, dim))
            rows[:, :, self._pos0 : self._pos0 + dim] = normalized.reshape_as(entity_pos)
            rows[:, :, self._ego0 : self._ego0 + dim] = self._substrate.egocentric_delta(ctx.positions, entity_pos)
        # Out of range => presence 0 AND payload zeroed (spec §3): an invisible token
        # must not leak its static identity.
        rows.masked_fill_(~visible.unsqueeze(-1), 0.0)
        rows[:, :, 0] = visible.to(dtype=rows.dtype)


class StructureTokenPublisher:
    """One slot per disclosed region or anonymous visible fragment.

    The anchor is the lexicographically first visible cell. Axis extents are the
    minimum and maximum signed offsets from that anchor, with the same wrap and
    normalization rules as the observer's egocentric delta.
    """

    type_name = "structure"

    def __init__(self, schema: TokenTypeSchema, layout: CompactTokenTypeLayout, substrate: SpatialSubstrate, device: torch.device) -> None:
        self._schema = _require_type(schema, "structure")
        self._layout = _require_layout(schema, layout, "structure")
        self._substrate = substrate
        regions = substrate.blocked_regions()
        self._fragments: VisibleFragments | None = None
        local = bool(schema.capacity) and all(b.filler_ref == local_structure_ref(b.slot_index) for b in schema.slot_bindings)
        if not local:
            if len(regions) != schema.capacity:
                raise ValueError(f"Substrate declares {len(regions)} blocked region(s); compiled structure capacity is {schema.capacity}")
            by_ref = {structure_ref(region): region for region in regions}
            ordered = []
            for binding in schema.slot_bindings:
                region = by_ref.pop(binding.filler_ref, None)
                if region is None:
                    raise ValueError(
                        f"Structure slot {binding.slot_index} is bound to {binding.filler_ref!r}, which does not match "
                        "a distinct blocked region of this substrate; recompile the config pack"
                    )
                ordered.append(region)
            regions = tuple(ordered)
        self._region_count = len(regions)
        if not regions:
            return
        # For full visibility a local report agrees with whole-region grouping. Its
        # ordering uses the first visible cell, as does the partial local report.
        slot_by_cell = {cell: index for index, region in enumerate(regions) for cell in region}
        cells = tuple(sorted(slot_by_cell))
        if local:
            if not isinstance(substrate, DiscreteGridSubstrate):
                raise ValueError("A local structure report requires a grid")
            self._fragments = VisibleFragments(cells, substrate.sizes, substrate.boundaries, device)
        self._cells = torch.tensor(cells, dtype=substrate.position_dtype, device=device)
        self._ordinals = torch.arange(len(cells), device=device)
        self._slots = torch.tensor([slot_by_cell[c] for c in cells], dtype=torch.long, device=device)
        self._pos0 = _lane(layout, "position_0")
        self._ego0 = _lane(layout, "egocentric_0")
        self._min0 = _lane(layout, "extent_min_0")
        self._max0 = _lane(layout, "extent_max_0")
        self._size = _lane(layout, "log_visible_cells")
        # Global vision never needs a per-world scan of the wall cells.
        if len(regions) <= schema.capacity:
            self._global_rows = torch.zeros((1, schema.capacity, layout.compact_row_width), device=device, dtype=torch.float32)
            full_vision = torch.ones((1, len(cells)), device=device, dtype=torch.bool)
            self._global_anchors = self._geometry(self._global_rows, full_vision, self._slots.unsqueeze(0))[0]

    def _geometry(self, rows: torch.Tensor, visible: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Reduce visible cells by the selected slot independently per observer."""
        worlds, cells = visible.shape
        dim = self._substrate.position_dim
        assert isinstance(self._substrate, DiscreteGridSubstrate)
        first = reduce_cells(
            slots.new_full((worlds, self._schema.capacity), cells), slots, torch.where(visible, self._ordinals, cells), "amin"
        )
        anchors = self._cells[first.clamp_max(cells - 1)]
        rows[:, :, 0] = first < cells
        rows[:, :, self._pos0 : self._pos0 + dim] = self._substrate.normalize_positions(anchors.flatten(0, 1)).view_as(anchors)

        # The anchor contributes zero on every axis. Masking invisible offsets to
        # zero therefore leaves both extrema unchanged even at a wrapped seam.
        indices = slots.unsqueeze(-1).expand(-1, -1, dim)
        offsets = self._substrate.cell_displacement(anchors.gather(1, indices), self._cells)
        offsets.masked_fill_(~visible.unsqueeze(-1), 0)
        minimum = reduce_cells(torch.zeros_like(anchors), indices, offsets, "amin")
        maximum = reduce_cells(torch.zeros_like(anchors), indices, offsets, "amax")
        rows[:, :, self._min0 : self._min0 + dim] = self._substrate.normalize_displacement(minimum)
        rows[:, :, self._max0 : self._max0 + dim] = self._substrate.normalize_displacement(maximum)
        counts = reduce_cells(torch.zeros_like(first), slots, visible.long(), "sum")
        size = counts.float().log1p()
        rows[:, :, self._size] = size / (1.0 + size)
        return anchors

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        if not self._region_count:
            rows.zero_()
            return
        _require_input(ctx.positions, "StructureTokenPublisher", "positions")
        assert ctx.positions is not None
        dim = self._substrate.position_dim
        if ctx.vision_range is None:
            if self._region_count > self._schema.capacity:
                raise TokenCapacityError("structure", self._schema.capacity, self._region_count, "global wall visibility")
            rows.copy_(self._global_rows)
            anchors = self._global_anchors
        else:
            visible = self._substrate.visible(ctx.positions, self._cells, ctx.vision_range)
            if self._fragments is None:
                slots = self._slots.expand_as(visible)
            else:
                slots = self._fragments.slots(visible)
            anchors = self._geometry(rows, visible, slots)
        rows[:, :, self._ego0 : self._ego0 + dim] = self._substrate.egocentric_delta(ctx.positions, anchors)
        rows.masked_fill_(~rows[:, :, :1].bool(), 0.0)


class AgentTokenPublisher:
    """`agent` (dynamic): other agents sharing the world.

    Capacity is 0 on every shipped pack — no shared-world declaration surface exists,
    and capacity NEVER derives from `num_agents` (a batch of independent worlds, plan
    Global Constraints) — so this publisher is a no-op by construction today. It is
    still built fully: given a synthetic shared-world slot batch it fills position and
    egocentric features under the visibility filter.
    """

    type_name = "agent"

    def __init__(self, schema: TokenTypeSchema, layout: CompactTokenTypeLayout, substrate: SpatialSubstrate) -> None:
        self._schema = _require_type(schema, "agent")
        self._layout = _require_layout(schema, layout, "agent")
        self._substrate = substrate
        self._pos0: int | None
        self._ego0: int | None
        if substrate.position_dim > 0:
            self._pos0 = _lane(layout, "position_0")
            self._ego0 = _lane(layout, "egocentric_0")
        else:
            self._pos0 = None
            self._ego0 = None

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        if self._schema.capacity == 0 or ctx.agent_slots is None:
            return
        batch = ctx.agent_slots
        slots = bind_dynamic_slots(self.type_name, self._schema.capacity, batch.slot_indices, source=batch.source)
        if slots.shape[0] == 0:
            return
        dim = self._substrate.position_dim
        payload = torch.zeros((rows.shape[0], slots.shape[0], rows.shape[2]), dtype=rows.dtype, device=rows.device)
        if dim > 0:
            assert self._pos0 is not None and self._ego0 is not None
            _require_input(ctx.positions, "AgentTokenPublisher", "positions")
            assert ctx.positions is not None
            visible = self._substrate.visible(ctx.positions, batch.positions, ctx.vision_range)  # [N, K] bool
            payload[:, :, self._pos0 : self._pos0 + dim] = self._substrate.normalize_positions(batch.positions)
            payload[:, :, self._ego0 : self._ego0 + dim] = self._substrate.egocentric_delta(ctx.positions, batch.positions)
        else:
            visible = torch.ones((rows.shape[0], slots.shape[0]), dtype=torch.bool, device=rows.device)
        payload.masked_fill_(~visible.unsqueeze(-1), 0.0)
        payload[:, :, 0] = visible.to(dtype=rows.dtype)
        rows[:, slots, :] = payload


class ItemTokenPublisher:
    """`item` (dynamic): world/carried item instances with owner/slot coordinates.

    A carried item is on its owner: its egocentric delta is zeroed for the carrying
    world and it is visible there regardless of stored position.
    """

    type_name = "item"

    def __init__(
        self,
        schema: TokenTypeSchema,
        layout: CompactTokenTypeLayout,
        substrate: SpatialSubstrate,
        owner_slot_capacity: int,
        device: torch.device,
    ) -> None:
        self._schema = _require_type(schema, "item")
        self._layout = _require_layout(schema, layout, "item")
        self._substrate = substrate
        if owner_slot_capacity < 1:
            raise ValueError("ItemTokenPublisher requires owner_slot_capacity >= 1 to normalize owner slots")
        self._owner_slot_capacity = owner_slot_capacity
        self._pos0: int | None
        self._ego0: int | None
        if substrate.position_dim > 0:
            self._pos0 = _lane(layout, "position_0")
            self._ego0 = _lane(layout, "egocentric_0")
        else:
            self._pos0 = None
            self._ego0 = None
        self._carried = _lane(layout, "carried")
        self._item_slot = _lane(layout, "item_slot")
        self._selector: int | None = None
        if schema.uses_catalog:
            self._selector = _lane(layout, "context_index")
        # Round once exactly as the compiler does for variable_element.owner_slot.
        # CUDA division by a scalar can use a rounded reciprocal (e.g. slot 3 of 7).
        self._slot_keys = torch.tensor(
            [normalized_slot(slot, schema.capacity) for slot in range(schema.capacity)], dtype=torch.float32, device=device
        )
        self._owner_slot = _lane(layout, "owner_slot")
        self._owner_applicable = _lane(layout, "owner_slot_applicable")

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        if self._schema.capacity == 0 or ctx.item_slots is None:
            return
        batch = ctx.item_slots
        slots = bind_dynamic_slots(self.type_name, self._schema.capacity, batch.slot_indices, source=batch.source)
        if slots.shape[0] == 0:
            return
        dim = self._substrate.position_dim
        carried = batch.carried.to(dtype=torch.bool)
        # The one per-slot mask shared with the item-state companion rows.
        visible = ctx.item_visibility(self._substrate)
        payload = torch.zeros((rows.shape[0], slots.shape[0], rows.shape[2]), dtype=rows.dtype, device=rows.device)
        if dim > 0:
            assert self._pos0 is not None and self._ego0 is not None
            _require_input(ctx.positions, "ItemTokenPublisher", "positions")
            assert ctx.positions is not None
            num_worlds, k = batch.positions.shape[0], batch.positions.shape[1]
            normalized = self._substrate.normalize_positions(batch.positions.reshape(num_worlds * k, dim))
            payload[:, :, self._pos0 : self._pos0 + dim] = normalized.view(num_worlds, k, dim)
            ego = self._substrate.egocentric_delta(ctx.positions, batch.positions)  # per-world entities: [N, K, D]
            ego = ego.masked_fill(carried.unsqueeze(-1), 0.0)  # carried = on self = relative zero
            payload[:, :, self._ego0 : self._ego0 + dim] = ego
        applicable = batch.owner_slot >= 0
        payload[:, :, self._carried] = carried.to(dtype=rows.dtype)
        # Match the owner_slot descriptor of this item's variable_element rows. A
        # sparse batch's column number and a projected collection slot are independent.
        payload[:, :, self._item_slot] = self._slot_keys.index_select(0, slots)
        payload[:, :, self._owner_slot] = (batch.owner_slot.clamp(min=0).to(dtype=rows.dtype) / self._owner_slot_capacity) * applicable.to(
            dtype=rows.dtype
        )
        payload[:, :, self._owner_applicable] = applicable.to(dtype=rows.dtype)
        if self._selector is not None:
            if batch.group_indices is None or batch.group_indices.shape != batch.active.shape or batch.group_indices.dtype != torch.long:
                raise ValueError("An observed item requires one integer group index per world and slot")
            payload[:, :, self._selector] = batch.group_indices.to(device=rows.device, dtype=rows.dtype)
        payload.masked_fill_(~visible.unsqueeze(-1), 0.0)
        payload[:, :, 0] = visible.to(dtype=rows.dtype)
        rows[:, slots, :] = payload


class EffectTokenPublisher:
    """`effect` (dynamic): active observable effects — compact catalog selector plus
    remaining-fraction and owner coordinates. Subject joins require the same visibility
    as the corresponding entity. The effect itself can remain observable."""

    type_name = "effect"

    def __init__(
        self,
        schema: TokenTypeSchema,
        layout: CompactTokenTypeLayout,
        substrate: SpatialSubstrate,
        device: torch.device,
        *,
        item_capacity: int,
        affordance_capacity: int,
    ) -> None:
        self._schema = _require_type(schema, "effect")
        self._layout = _require_layout(schema, layout, "effect")
        self._substrate = substrate
        self._subject_blocks: dict[str, tuple[int, int, torch.Tensor]] = {}
        for scope, capacity in (("item", item_capacity), ("affordance", affordance_capacity)):
            block = [binding.slot_index for binding in schema.slot_bindings if binding.filler_ref.startswith(f"effect:{scope}:")]
            if not block:
                continue
            if capacity < 1 or block[-1] - block[0] + 1 != len(block):
                raise ValueError(f"EffectTokenPublisher: invalid {scope} subject block")
            # Use exactly the entity and variable rows' float32 keys, including on CUDA.
            keys = torch.tensor([normalized_slot(slot, capacity) for slot in range(capacity)], dtype=torch.float32, device=device)
            self._subject_blocks[scope] = block[0], block[-1], keys
        self._context_index = _lane(layout, "context_index")
        self._remaining = _lane(layout, "remaining_fraction")
        self._intensity = _lane(layout, "live_intensity")
        self._owner_slot = _lane(layout, "owner_slot")
        self._owner_applicable = _lane(layout, "owner_slot_applicable")

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        if self._schema.capacity == 0 or ctx.effect_slots is None:
            return
        batch = ctx.effect_slots
        slots = bind_dynamic_slots(self.type_name, self._schema.capacity, batch.slot_indices, source=batch.source)
        if slots.shape[0] == 0:
            return
        num_worlds, n_slots = rows.shape[0], slots.shape[0]
        indices = batch.effect_indices
        if tuple(indices.shape) != (num_worlds, n_slots):
            raise ValueError(f"EffectTokenPublisher: effect_indices must be [{num_worlds}, {n_slots}], got {tuple(indices.shape)}")
        remaining = batch.remaining_fraction
        if not isinstance(remaining, torch.Tensor):
            raise ValueError("EffectTokenPublisher: remaining_fraction must be a torch.Tensor")
        if tuple(remaining.shape) != (num_worlds, n_slots):
            raise ValueError(f"EffectTokenPublisher: remaining_fraction must be [{num_worlds}, {n_slots}], got {tuple(remaining.shape)}")
        if not remaining.is_floating_point():
            raise ValueError("EffectTokenPublisher: remaining_fraction must use a floating dtype")
        if not torch.isfinite(remaining).all():
            raise ValueError("EffectTokenPublisher: remaining_fraction must be finite")
        intensity = batch.intensity
        if tuple(intensity.shape) != (num_worlds, n_slots):
            raise ValueError(f"EffectTokenPublisher: intensity must be [{num_worlds}, {n_slots}], got {tuple(intensity.shape)}")
        if not torch.isfinite(intensity).all():
            raise ValueError("EffectTokenPublisher: live intensity must be finite")
        active = batch.active
        if not isinstance(active, torch.Tensor):
            raise ValueError("EffectTokenPublisher: active must be a torch.Tensor")
        if tuple(active.shape) != (num_worlds, n_slots):
            raise ValueError(f"EffectTokenPublisher: active must be [{num_worlds}, {n_slots}], got {tuple(active.shape)}")
        owners = batch.owner_slot
        if owners.dtype != torch.long or owners.shape != active.shape:
            raise ValueError(f"EffectTokenPublisher: owner_slot must be a long tensor of shape [{num_worlds}, {n_slots}]")

        payload = torch.zeros((num_worlds, n_slots, rows.shape[2]), dtype=rows.dtype, device=rows.device)
        payload[:, :, self._context_index] = indices.to(device=rows.device, dtype=rows.dtype)
        payload[:, :, self._remaining] = remaining.to(device=rows.device).clamp(0.0, 1.0).to(dtype=rows.dtype)
        if "duration" in self._layout.dynamic_features:
            duration = batch.encoded_duration
            if duration is None or duration.shape != active.shape or not duration.is_floating_point():
                raise ValueError(f"EffectTokenPublisher: encoded_duration must be a floating tensor of shape [{num_worlds}, {n_slots}]")
            if not ((duration > 0) & (duration <= 1) | ~active.bool()).all():
                raise ValueError("EffectTokenPublisher: every live encoded duration must be in (0, 1]")
            payload[:, :, _lane(self._layout, "duration")] = duration.to(device=rows.device, dtype=rows.dtype)
        intensity = intensity.to(device=rows.device, dtype=rows.dtype)
        payload[:, :, self._intensity] = intensity / (1.0 + intensity.abs())
        for scope, (first, last, keys) in self._subject_blocks.items():
            capacity = keys.shape[0]
            safe = owners.clamp(0, capacity - 1)
            applicable = (owners >= 0) & (owners < capacity) & (slots >= first) & (slots <= last)
            if scope == "item":
                items = ctx.item_slots
                if items is None or items.slot_indices.numel() == 0:
                    continue
                # Item columns may be sparse and in an arbitrary order. Match only
                # published rows. Avoid an N x full arena allocation for a few effects.
                ids, order = items.slot_indices.sort()
                index = torch.searchsorted(ids, safe).clamp_max(ids.numel() - 1)
                applicable &= (ids[index] == safe) & ctx.item_visibility(self._substrate).gather(1, order[index])
            else:
                visible = ctx.affordance_visibility(self._substrate, num_worlds=num_worlds, capacity=capacity)
                applicable &= visible.gather(1, safe)
            payload[:, :, self._owner_slot] += keys[safe] * applicable
            payload[:, :, self._owner_applicable] += applicable
        # A slot inactive in this world must not leak the static identity of whatever
        # effect last occupied it (spec §3 presence ownership).
        active = active.to(device=rows.device, dtype=torch.bool)
        payload.masked_fill_(~active.unsqueeze(-1), 0.0)
        payload[:, :, 0] = active.to(dtype=rows.dtype)
        rows[:, slots, :] = payload


class RegistryVariableElementPublisher:
    """`variable_element`, registry half: global/agent-scope exposed variables, read as
    batched slabs from the per-scope arenas (`VariableRegistry.scope_arenas`) —
    never a per-variable Python loop, never a clone per read.

    The gather plan authorizes every binding against the registry's immutable role
    and exposure authority before indexing its arena. Convenience getters enforce the same authority;
    the authorized batched arena read avoids per-variable clones in the hot path.
    """

    type_name = "variable_element"

    def __init__(
        self,
        schema: TokenTypeSchema,
        layout: CompactTokenTypeLayout,
        registry: VariableRegistry,
        slot_indices: Sequence[int],
        device: torch.device,
    ) -> None:
        self._schema = _require_type(schema, "variable_element")
        self._layout = _require_layout(schema, layout, "variable_element")
        self._registry = registry
        slot_positions: list[int] = []
        integer_gathers: dict[str, list[tuple[int, int, int]]] = {}
        global_local: list[int] = []
        global_columns: list[int] = []
        agent_local: list[int] = []
        agent_columns: list[int] = []
        normalizer_specs: list[tuple[str, NormalizationSpec, int, int]] = []
        validated_slot_indices: list[int] = []
        seen_slot_indices: set[int] = set()
        for position, slot_index in enumerate(slot_indices):
            if isinstance(slot_index, bool) or not isinstance(slot_index, int):
                raise ValueError(f"RegistryVariableElementPublisher slot_indices[{position}] must be an integer, got {slot_index!r}")
            if slot_index < 0 or slot_index >= schema.capacity:
                raise ValueError(
                    f"RegistryVariableElementPublisher slot_indices[{position}]={slot_index} is out of range "
                    f"for capacity {schema.capacity}"
                )
            if slot_index in seen_slot_indices:
                raise ValueError(f"RegistryVariableElementPublisher slot_indices contains duplicate slot {slot_index}")
            if validated_slot_indices and slot_index < validated_slot_indices[-1]:
                raise ValueError("RegistryVariableElementPublisher slot_indices must follow compiled order")
            seen_slot_indices.add(slot_index)
            validated_slot_indices.append(slot_index)

        for slot_index in validated_slot_indices:
            binding = schema.slot_bindings[slot_index]
            if binding.slot_index != slot_index:
                raise ValueError(
                    f"variable_element schema binding at position {slot_index} declares slot {binding.slot_index}; "
                    "compiled slot bindings must be position-aligned"
                )
            filler_ref = binding.filler_ref
            base_id, element_index = parse_filler_ref(filler_ref)
            var_def = registry.variables.get(base_id)
            if var_def is None:
                raise ValueError(
                    f"variable_element slot {slot_index} is bound to {filler_ref!r}, which is not a registry variable; "
                    "item-profile state slots belong to ItemArenaVariableElementPublisher"
                )
            scope = VariableScope(var_def.scope)
            if binding.scope != scope:
                raise ValueError(
                    f"variable_element slot {slot_index}: binding scope {binding.scope!r} disagrees with "
                    f"registry variable {base_id!r} scope {scope.value!r}; recompile the config pack"
                )
            if scope == VariableScope.GLOBAL:
                scope_key = "global"
            elif scope == VariableScope.AGENT:
                scope_key = "agent"
            else:
                raise ValueError(
                    f"variable_element slot {slot_index} is bound to {base_id!r} of scope {scope.value!r}; only "
                    "global/agent registry scopes publish through the registry arena (spec §2 scope table)"
                )
            registry.authorize_read(base_id, reader="agent")
            policy = registry.get_access_policy(base_id)
            if "agent" not in policy.exposed_to:
                raise ValueError(f"variable_element slot {slot_index}: variable '{base_id}' is not declared exposed to agent")
            if var_def.type == "int":
                scope_key += "_int"
            arena = registry.scope_arenas[scope_key]
            if base_id not in arena.index:
                raise ValueError(
                    f"variable_element slot {slot_index}: variable {base_id!r} is not arena-backed for the declared publication"
                )
            offset, count = arena.index[base_id]
            if element_index >= count:
                raise ValueError(f"variable_element slot {slot_index}: {filler_ref!r} indexes past {count} element(s)")
            local = len(slot_positions)
            slot_positions.append(int(slot_index))
            spec = require_exposure_normalization(TokenSubject("variable", base_id, None), var_def.normalization)
            if var_def.type == "int":
                if scope_key not in integer_gathers:
                    integer_gathers[scope_key] = []
                integer_gathers[scope_key].append((local, offset + element_index, spec.integer_period()))
            elif scope_key == "global":
                global_local.append(local)
                global_columns.append(offset + element_index)
            else:
                agent_local.append(local)
                agent_columns.append(offset + element_index)
            normalizer_specs.append((base_id, spec, element_index, count))
            context_coordinates = _slot_context_slice(schema, slot_index, "position_0", BASE_POSITION_WIDTH + 1)
            shape = self._element_shape(var_def)
            expected_coordinates = _element_coordinate_block(shape, element_index)
            if context_coordinates != expected_coordinates:
                raise ValueError(
                    f"variable_element slot {slot_index} ({filler_ref!r}) compiled coordinates disagree with "
                    "the runtime variable declaration; recompile the config pack"
                )
            compiled_width = _slot_context_slice(schema, slot_index, "value_width_used", 1)[0]
            expected_width = value_block_width_used(spec) / VALUE_BLOCK_WIDTH
            if compiled_width != expected_width:
                raise ValueError(
                    f"variable_element slot {slot_index} ({filler_ref!r}) compiled value width disagrees with "
                    "the runtime variable declaration; recompile the config pack"
                )
            _slot_context_slice(schema, slot_index, f"scope_{SCOPE_VOCABULARY[0]}", DESCRIPTOR_BLOCK_WIDTH)
        self._slots = torch.tensor(slot_positions, dtype=torch.long, device=device)
        self._integer_gathers: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for key, gathers in integer_gathers.items():
            targets, columns, periods = torch.tensor(gathers, dtype=torch.long, device=device).unbind(1)
            self._integer_gathers.append((key, targets, columns, periods))
        self._global_local = torch.tensor(global_local, dtype=torch.long, device=device)
        self._global_columns = torch.tensor(global_columns, dtype=torch.long, device=device)
        self._agent_local = torch.tensor(agent_local, dtype=torch.long, device=device)
        self._agent_columns = torch.tensor(agent_columns, dtype=torch.long, device=device)
        self._normalizer = CompiledValueNormalizer(normalizer_specs, device)
        self._value0 = _lane(layout, "value_0")

    @property
    def claimed_slots(self) -> tuple[int, ...]:
        """Token slots this publisher fills; the encoder refuses cross-publisher overlap."""
        return tuple(int(slot) for slot in self._slots.tolist())

    @staticmethod
    def _element_shape(var_def: VariableDef) -> tuple[int, ...]:
        return variable_element_shape(var_def)

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        n = self._slots.shape[0]
        if n == 0:
            return
        num_worlds = rows.shape[0]
        arenas = self._registry.scope_arenas
        # One gather per scope and storage dtype. Reduce integer readings while
        # both time and period are exact, before producing a float policy value.
        values = torch.zeros((num_worlds, n), dtype=torch.float32, device=rows.device)
        # Each world's row publishes its own global state (S1: one row per world).
        if self._global_columns.shape[0]:
            values[:, self._global_local] = arenas["global"].tensor.index_select(1, self._global_columns)
        if self._agent_columns.shape[0]:
            values[:, self._agent_local] = arenas["agent"].tensor.index_select(1, self._agent_columns)
        for key, local, columns, periods in self._integer_gathers:
            raw = arenas[key].tensor.index_select(1, columns)
            values[:, local] = torch.remainder(raw, periods).float()
        lanes = self._normalizer.apply(values)  # [N, n, VALUE_BLOCK_WIDTH]
        slots = self._slots
        rows[:, slots, 0] = 1.0
        rows[:, slots, self._value0 : self._value0 + VALUE_BLOCK_WIDTH] = lanes


@dataclass(frozen=True)
class ItemStateSlotDeclaration:
    """One compiled item-state `variable_element` slot: an exposed item-profile variable
    bound to one owner item token slot."""

    slot_index: int
    owner_slot: int
    normalization: NormalizationSpec


class ItemArenaVariableElementPublisher:
    """`variable_element`, item-arena half: item-profile state read from the
    consolidated `item_vfs` `[num_worlds * items_per_world, max_vars]` arena with
    owner/slot coordinates.

    Reads are GATHERS — advanced indexing copies, so no view of the item arena is ever
    held across ticks (spec §6). Presence toggles with the owner item slot's liveness
    AND the occupying item's registered profile matching the slot's declared profile
    (`filler_ref`'s `<profile>` component): `item_vfs` is profile-agnostic storage —
    "all profiles share the same tensor layout using max_profile_vars across all
    profiles" (`VariableRegistry._initialize_item_storage_from_profiles`) — so a
    compiled item token slot occupied by a DIFFERENT profile's item (e.g. a `food` item
    sitting where a `medical` item usually lives) still has SOME value at this
    declaration's column; without the profile check that value would publish as this
    variable's live reading. A dead owner slot, or one occupied by the wrong profile,
    publishes presence 0 with zeroed payload.

    A reference is published as its number within its own world (the agent, or the item's
    arena slot) or -1 for none. The stored batch row would tell the agent which world of
    the batch it is in.

    A matching row uses the same per-world `item_slot_visibility` mask as the
    `item` token. Each world reads its own arena rows (`ItemSlotBatch.vfs_rows`).
    """

    type_name = "variable_element"

    def __init__(
        self,
        schema: TokenTypeSchema,
        layout: CompactTokenTypeLayout,
        registry: VariableRegistry,
        declarations: Sequence[ItemStateSlotDeclaration],
        owner_capacity: int,
        substrate: SpatialSubstrate,
        device: torch.device,
    ) -> None:
        self._schema = _require_type(schema, "variable_element")
        self._layout = _require_layout(schema, layout, "variable_element")
        self._registry = registry
        self._substrate = substrate
        if declarations and owner_capacity < 1:
            raise ValueError("ItemArenaVariableElementPublisher requires owner_capacity >= 1 when slots are declared")
        # Stored raw: capacity 0 is a real state, legal only with zero declarations,
        # where publish() no-ops before reading it (review Minor-8 — no silent 0→1).
        self._owner_capacity = owner_capacity
        # Stable id per compiled item profile — used to compare "which profile does
        # this declared slot expect" against "which profile actually occupies the
        # owner slot right now" without carrying Python strings into the hot path.
        self._profile_vocab: dict[str, int] = {name: index for index, name in enumerate(sorted(registry.item_profile_map))}
        slot_positions: list[int] = []
        columns: list[int] = []
        owner_slots: list[int] = []
        declared_profile_ids: list[int] = []
        agent_refs: list[int] = []
        item_refs: list[int] = []
        normalizer_specs: list[tuple[str, NormalizationSpec, int, int]] = []
        for declaration in declarations:
            if not 0 <= declaration.slot_index < schema.capacity:
                raise ValueError(f"variable_element item-state slot {declaration.slot_index} is out of range [0, {schema.capacity})")
            binding = schema.slot_bindings[declaration.slot_index]
            if binding.scope != VariableScope.ITEM:
                raise ValueError(f"variable_element slot {declaration.slot_index}: item-state binding requires item scope")
            base_ref, _ = parse_filler_ref(binding.filler_ref)
            profile_name, separator, var_name = base_ref.partition(".")
            if not separator or not profile_name or not var_name:
                raise ValueError(
                    f"variable_element slot {declaration.slot_index}: item-state filler_ref "
                    f"{binding.filler_ref!r} must be '<profile>.<variable>'"
                )
            profile_vars = registry.item_profile_map.get(profile_name)
            if profile_vars is None:
                raise ValueError(
                    f"variable_element slot {declaration.slot_index}: item profile {profile_name!r} is not "
                    f"compiled into the registry (available: {sorted(registry.item_profile_map)})"
                )
            if var_name not in profile_vars:
                raise ValueError(
                    f"variable_element slot {declaration.slot_index}: variable {var_name!r} is not in item "
                    f"profile {profile_name!r} (available: {sorted(profile_vars)})"
                )
            registry.authorize_item_read(profile_name, var_name, reader="agent")
            policy = registry.get_item_access_policy(profile_name, var_name)
            if "agent" not in policy.exposed_to:
                raise ValueError(
                    f"variable_element slot {declaration.slot_index}: item variable '{profile_name}.{var_name}' "
                    "is not declared exposed to agent"
                )
            if not (0 <= declaration.owner_slot < owner_capacity):
                raise ValueError(
                    f"variable_element slot {declaration.slot_index}: owner item slot {declaration.owner_slot} is out of "
                    f"range [0, {owner_capacity})"
                )
            compiled_coordinates = _slot_context_slice(schema, declaration.slot_index, "position_0", BASE_POSITION_WIDTH + 1)
            if compiled_coordinates != _element_coordinate_block((), 0):
                raise ValueError(
                    f"variable_element slot {declaration.slot_index} ({binding.filler_ref!r}) compiled coordinates "
                    "disagree with the scalar item-state declaration; recompile the config pack"
                )
            compiled_width = _slot_context_slice(schema, declaration.slot_index, "value_width_used", 1)[0]
            expected_width = value_block_width_used(declaration.normalization) / VALUE_BLOCK_WIDTH
            if compiled_width != expected_width:
                raise ValueError(
                    f"variable_element slot {declaration.slot_index} ({binding.filler_ref!r}) compiled value width "
                    "disagrees with the item-state declaration; recompile the config pack"
                )
            slot_positions.append(declaration.slot_index)
            columns.append(profile_vars[var_name])
            kind = registry.get_item_variable_type(profile_name, var_name)
            if kind == "agent_ref":
                agent_refs.append(len(columns) - 1)
            elif kind == "item_ref":
                item_refs.append(len(columns) - 1)
            owner_slots.append(declaration.owner_slot)
            declared_profile_ids.append(self._profile_vocab[profile_name])
            _slot_context_slice(
                schema,
                declaration.slot_index,
                f"scope_{SCOPE_VOCABULARY[0]}",
                DESCRIPTOR_BLOCK_WIDTH,
            )
            normalizer_specs.append((binding.filler_ref, declaration.normalization, 0, 1))
        self._slots = torch.tensor(slot_positions, dtype=torch.long, device=device)
        self._columns = torch.tensor(columns, dtype=torch.long, device=device)
        self._owner_slots = torch.tensor(owner_slots, dtype=torch.long, device=device)
        # Rows each world owns in what a reference names: one agent, or its part of the item arena.
        self._reference_rows = tuple((slot, 1) for slot in agent_refs) + tuple((slot, registry.items_per_world) for slot in item_refs)
        self._declared_profile_ids = torch.tensor(declared_profile_ids, dtype=torch.long, device=device)
        self._normalizer = CompiledValueNormalizer(normalizer_specs, device)
        self._value0 = _lane(layout, "value_0")

    @property
    def claimed_slots(self) -> tuple[int, ...]:
        """Token slots this publisher fills; the encoder refuses cross-publisher overlap."""
        return tuple(int(slot) for slot in self._slots.tolist())

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        n = self._slots.shape[0]
        if n == 0:
            return
        item_vfs = self._registry.item_vfs
        if item_vfs is None:
            raise ValueError("ItemArenaVariableElementPublisher declared slots but the registry has no item_vfs arena")
        num_worlds = rows.shape[0]
        capacity = self._owner_capacity
        # Scatter sparse batch columns onto compiled owner slots. The item token's
        # mask already excludes inactive items, even under global vision.
        vfs_rows = torch.zeros((num_worlds, capacity), dtype=torch.long, device=rows.device)
        visible = torch.zeros((num_worlds, capacity), dtype=torch.bool, device=rows.device)
        # -1 = no item at this owner slot in this world (never overwritten below, so it
        # never equals a real `_declared_profile_ids` entry). A live item's REGISTERED
        # profile is always a member of `_profile_vocab` — `register_item_instance`
        # validates against the same `registry.item_profile_map` `_profile_vocab` is
        # built from (__init__ above) — so the lookup below indexes directly rather than
        # defaulting; a profile missing from the vocabulary is a registry invariant
        # violation and must raise, not silently fall back to "never matches".
        occupant_profile_ids = torch.full((num_worlds, capacity), -1, dtype=torch.long, device=rows.device)
        batch = ctx.item_slots
        if batch is not None and batch.slot_indices.shape[0]:
            owner_slots = batch.slot_indices.to(device=rows.device, dtype=torch.long)
            vfs_rows[:, owner_slots] = batch.vfs_rows.to(device=rows.device, dtype=torch.long)
            visible[:, owner_slots] = ctx.item_visibility(self._substrate).to(device=rows.device)
            # `item_vfs` is profile-agnostic storage shared by every item profile
            # (docstring above) — the occupying item's OWN registered profile, not
            # mere slot liveness, decides whether this declaration's column holds a
            # meaningful value. Small Python loop over live items, the same scale as
            # `_item_slot_batch`'s own per-item tensor assembly.
            # One host transfer, dict lookups, one scatter.
            worlds, columns = torch.nonzero(batch.active, as_tuple=True)
            arena_rows = batch.vfs_rows[worlds, columns].tolist()
            profile_of = self._registry.item_vfs_index_to_profile
            profile_ids = [-1 if (name := profile_of.get(row)) is None else self._profile_vocab[name] for row in arena_rows]
            if profile_ids:
                occupant_profile_ids[worlds.to(rows.device), owner_slots[columns.to(rows.device)]] = torch.tensor(
                    profile_ids, dtype=torch.long, device=rows.device
                )
        profile_matches = occupant_profile_ids.index_select(1, self._owner_slots) == self._declared_profile_ids.unsqueeze(0)
        present = profile_matches & visible.index_select(1, self._owner_slots)  # [N, n] bool
        source_rows = vfs_rows.index_select(1, self._owner_slots)  # [N, n]
        # Gather COPIES: no view of item_vfs survives this call (spec §6).
        values = item_vfs[source_rows, self._columns.unsqueeze(0)].to(dtype=torch.float32)  # [N, n]
        for slot, rows_per_world in self._reference_rows:
            first_row = torch.arange(num_worlds, device=rows.device, dtype=torch.float32) * rows_per_world
            values[:, slot] = torch.where(values[:, slot] == -1.0, -1.0, values[:, slot] - first_row)
        present_f = present.to(dtype=torch.float32)
        lanes = self._normalizer.apply(values.masked_fill(~present, 0.0))  # [N, n, VALUE_BLOCK_WIDTH]
        slots = self._slots
        # Each world reads its own arena rows; presence 0 zeroes the payload of dead or
        # hidden slots.
        rows[:, slots, 0] = present_f.to(dtype=rows.dtype)
        rows[:, slots, self._value0 : self._value0 + VALUE_BLOCK_WIDTH] = lanes.to(dtype=rows.dtype).masked_fill(
            ~present.unsqueeze(-1), 0.0
        )


class AffordanceVariableElementPublisher:
    """`variable_element`, affordance half: an exposed affordance-scope variable, one row per
    affordance token slot.

    Each row reads its affordance's column of the `[worlds, affordances]` registry storage;
    each world reads its own row (S1). The row index is the affordance token's own slot
    binding, and the compiled `filler_ref` is `<variable>[<affordance slot>]`; the registry's
    affordance axis is checked to agree. Presence follows the owner: a row is present for
    an observer world exactly when its affordance token is (`affordance_slot_visibility`),
    so under partial vision the row is hidden whenever its affordance is, and an undeployed
    affordance's row is padding. A hidden row publishes presence 0 with zeroed payload.
    """

    type_name = "variable_element"

    def __init__(
        self,
        schema: TokenTypeSchema,
        layout: CompactTokenTypeLayout,
        registry: VariableRegistry,
        slot_indices: Sequence[int],
        affordance_schema: TokenTypeSchema,
        registry_affordances: Sequence[str],
        substrate: SpatialSubstrate,
        device: torch.device,
    ) -> None:
        self._schema = _require_type(schema, "variable_element")
        self._layout = _require_layout(schema, layout, "variable_element")
        self._registry = registry
        self._substrate = substrate
        self._affordance_capacity = affordance_schema.capacity
        if len(registry_affordances) != affordance_schema.capacity:
            raise ValueError(
                f"AffordanceVariableElementPublisher: the registry holds {len(registry_affordances)} affordance rows, the "
                f"affordance token {affordance_schema.capacity} slots"
            )
        variables: list[str] = []
        owners: list[int] = []
        normalizer_specs: list[tuple[str, NormalizationSpec, int, int]] = []
        for slot_index in slot_indices:
            binding = schema.slot_bindings[slot_index]
            if binding.scope != VariableScope.AFFORDANCE:
                raise ValueError(f"variable_element slot {slot_index}: an affordance row requires affordance scope")
            base_id, owner = parse_filler_ref(binding.filler_ref)
            var_def = registry.variables.get(base_id)
            if var_def is None or VariableScope(var_def.scope) != VariableScope.AFFORDANCE:
                raise ValueError(f"variable_element slot {slot_index}: {binding.filler_ref!r} names no affordance-scope variable")
            if not 0 <= owner < affordance_schema.capacity:
                raise ValueError(
                    f"variable_element slot {slot_index}: affordance slot {owner} is out of range [0, {affordance_schema.capacity})"
                )
            affordance = affordance_schema.slot_bindings[owner].filler_ref
            if registry_affordances[owner] != affordance:
                raise ValueError(
                    f"variable_element slot {slot_index}: affordance token slot {owner} is {affordance!r}, but registry row "
                    f"{owner} is {registry_affordances[owner]!r}; recompile the config pack"
                )
            registry.authorize_read(base_id, reader="agent")
            if "agent" not in registry.get_access_policy(base_id).exposed_to:
                raise ValueError(f"variable_element slot {slot_index}: variable '{base_id}' is not declared exposed to agent")
            spec = require_exposure_normalization(TokenSubject("variable", base_id, None), var_def.normalization)
            compiled_width = _slot_context_slice(schema, slot_index, "value_width_used", 1)[0]
            if compiled_width != value_block_width_used(spec) / VALUE_BLOCK_WIDTH:
                raise ValueError(
                    f"variable_element slot {slot_index} ({binding.filler_ref!r}) compiled value width disagrees with "
                    "the runtime variable declaration; recompile the config pack"
                )
            variables.append(base_id)
            owners.append(owner)
            normalizer_specs.append((binding.filler_ref, spec, 0, 1))
        self._slots = torch.tensor(list(slot_indices), dtype=torch.long, device=device)
        self._variables = tuple(variables)
        self._owners = torch.tensor(owners, dtype=torch.long, device=device)
        self._normalizer = CompiledValueNormalizer(normalizer_specs, device)
        self._value0 = _lane(layout, "value_0")

    @property
    def claimed_slots(self) -> tuple[int, ...]:
        """Token slots this publisher fills; the encoder refuses cross-publisher overlap."""
        return tuple(int(slot) for slot in self._slots.tolist())

    def publish(self, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        n = self._slots.shape[0]
        if n == 0:
            return
        num_worlds = rows.shape[0]
        storage = {name: self._registry.get(name, reader="agent") for name in dict.fromkeys(self._variables)}
        values = torch.stack(
            [storage[name][:, owner] for name, owner in zip(self._variables, self._owners.tolist(), strict=True)], dim=1
        ).to(
            device=rows.device, dtype=torch.float32
        )  # [N, n]
        visible = ctx.affordance_visibility(self._substrate, num_worlds=num_worlds, capacity=self._affordance_capacity)
        present = visible.to(device=rows.device).index_select(1, self._owners.to(rows.device))  # [N, n] bool
        lanes = self._normalizer.apply(values.masked_fill(~present, 0.0))  # [N, n, VALUE_BLOCK_WIDTH]
        slots = self._slots
        rows[:, slots, 0] = present.to(dtype=rows.dtype)
        rows[:, slots, self._value0 : self._value0 + VALUE_BLOCK_WIDTH] = lanes.to(dtype=rows.dtype).masked_fill(
            ~present.unsqueeze(-1), 0.0
        )
