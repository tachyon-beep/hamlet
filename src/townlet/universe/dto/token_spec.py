"""TokenSpec — the compiled token-observation artifact and its pure derivations.

Spec: docs/design/2026-08-22-token-observation-representation-design.md §§1–2
(token type system, TokenSpec artifact, capacity table, serialization). This module is the
ONE definition of the engine constants and payload schemas the token path dispatches on —
same discipline as `observation_feature.py`: a new token type is a new roster member plus a
new publisher, never a name to match.

What lives here: the frozen artifact dataclasses, the engine constants,
the per-type payload schemas (feature names in order — widths fall out of enum sizes, not
literals), the descriptor block, and the pure derivations the compiler consumes at emission:
capacities per §2's table, the exposure refusals (boundedness / width rules /
`rank_scaled`), the compile-time indistinguishability check, the rank gate, and the
`{type: mean}` census advisory. Nothing here reads a config file or a compiled universe;
every input is a declaration-derived value the caller hands over.

Widths that are DERIVED from closed vocabularies, never written as literals:

- scope one-hot          = ``len(VariableScope)``                      (vfs/schema.py)
- semantic-type one-hot  = ``len(get_args(SemanticType))``             (vfs/semantic_type.py)
- normalization one-hot  = size of ``NormalizationSpec.kind``'s Literal (vfs/schema.py)
- interaction_type       = size of ``InteractionType``                 (config/interaction_type.py)
- effect scope one-hot   = ``len(EffectScope)``                        (config/effects_config.py)

`DESCRIPTOR_BLOCK_WIDTH` is pinned by a single test so any drift in those enums is loud.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from dataclasses import field as dataclass_field
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, get_args

from townlet.config.affordances_config import AffordanceParamConfig
from townlet.config.effects_config import EffectScope, ReapplyPolicy
from townlet.config.interaction_type import InteractionType
from townlet.config.stratum_config import BASE_POSITION_WIDTH
from townlet.numeric import require_float32
from townlet.universe.dto.group_table import GROUP_KINDS, GroupTable
from townlet.universe.error_codes import ErrorCode
from townlet.vfs.access_policy import validate_static_access
from townlet.vfs.schema import NormalizationSpec, VariableDef, VariableScope, variable_element_shape
from townlet.vfs.semantic_type import SemanticType

if TYPE_CHECKING:
    from townlet.config.affordances_config import AffordancesConfig
    from townlet.config.arena_config import GridRegion
    from townlet.effects.catalog import EffectCatalog

# --------------------------------------------------------------------------- refusals

TokenSubjectKind = Literal["group", "variable", "affordance", "effect", "effects", "stratum", "brain"]


@dataclass(frozen=True)
class TokenSubject:
    """What a token-spec refusal is about, in declaration terms.

    The token derivations know declarations, not files: the universe compiler maps a
    subject to the author's ``file:line`` through its source map. ``item_profile`` is the
    name of the group that owns an item variable and None for every other subject.
    ``name`` is None for the declaration-level subjects (``effects``, ``stratum``, ``brain``).
    """

    kind: TokenSubjectKind
    name: str | None
    item_profile: str | None

    @property
    def display(self) -> str:
        if self.kind == "variable":
            if self.item_profile is None:
                return f"Variable '{self.name}'"
            return f"Item variable '{self.item_profile}:{self.name}'"
        if self.kind == "group":
            return "The shared interchangeable item entry" if self.name == "*" else f"Item group '{self.name}'"
        if self.kind == "affordance":
            return f"Affordance '{self.name}'"
        if self.kind == "effect":
            return f"Effect '{self.name}'"
        if self.kind == "effects":
            return "The effects declaration"
        if self.kind == "brain":
            return "The brain declaration"
        return "The stratum declaration"


class TokenSpecRefusalError(ValueError):
    """A declaration cannot enter the token observation; refused at compile.

    Carries the diagnostic ``code`` and the ``subject`` declaration so the universe
    compiler can raise it as a located ``CompilationError``. ``related`` names a second
    declaration when the refusal is about a pair (indistinguishability).
    """

    def __init__(self, code: ErrorCode, subject: TokenSubject, message: str, *, related: TokenSubject | None) -> None:
        self.code = code
        self.subject = subject
        self.related = related
        super().__init__(message)


_EFFECTS_SUBJECT: Final = TokenSubject("effects", None, None)


# --------------------------------------------------------------------------- engine constants

#: Spatial payloads pad to BASE_POSITION_WIDTH or the level's rank, whichever
#: is greater. Variable element coordinates describe an independent VFS shape.

#: Value sub-block width. Scalar kinds use lane 0; ``cyclical_sin_cos`` lands sin/cos in lanes
#: 0–1 of ONE token (spec §1 width rule). A width-used feature accompanies the lanes.
VALUE_BLOCK_WIDTH: Final[int] = 2

#: Compiling ``{type: mean}`` against a census where any one type exceeds this many tokens
#: records a census advisory for ``check`` (spec §2, "token census").
MEAN_CENSUS_ADVISORY: Final[int] = 64

TokenType = Literal["self", "affordance", "agent", "item", "effect", "variable_element", "structure"]

#: The seven live token types in engine-canonical order (spec §1 table). Serialization rows
#: concatenate in this order; the order is part of the layout hash. A variable of any kind —
#: what earlier encodings called a meter included — is a ``variable_element``; ``structure``
#: is one orthogonally connected blocked region.
TOKEN_TYPE_ROSTER: Final[tuple[TokenType, ...]] = get_args(TokenType)

#: Reserved names (spec §1): intent only, NOT settled shapes. They refuse instantiation.
RESERVED_TOKEN_TYPE_NAMES: Final[frozenset[str]] = frozenset({"relation", "message", "group"})

#: Which filler kind each live type takes (spec §3 "presence ownership"): a `static` slot is
#: bound to its filler at compile time; a `dynamic` slot is assigned at runtime and toggles
#: presence. `static` does NOT mean "always present": the §3 visibility filter still zeroes
#: presence (and payload) of any spatial token out of range under partial observability.
FillerKind = Literal["static", "dynamic"]
TOKEN_TYPE_FILLER_KIND: Final[Mapping[str, FillerKind]] = {
    "self": "static",
    "affordance": "static",
    "agent": "dynamic",
    "item": "dynamic",
    "effect": "dynamic",
    "variable_element": "static",
    "structure": "static",
}

# 2.2 binds effect subjects per world and permits position blocks wider than eight axes.
ENCODING_VERSION: Final[str] = "token-2.2"
TOKEN_TRANSPORT_VERSION: Final[str] = "compact-1"

# --------------------------------------------------------------------------- vocabularies (read, not written)

SCOPE_VOCABULARY: Final[tuple[str, ...]] = tuple(member.value for member in VariableScope)
SEMANTIC_TYPE_VOCABULARY: Final[tuple[str, ...]] = get_args(SemanticType)
NORMALIZATION_KIND_VOCABULARY: Final[tuple[str, ...]] = get_args(NormalizationSpec.model_fields["kind"].annotation)
INTERACTION_TYPE_VOCABULARY: Final[tuple[str, ...]] = get_args(InteractionType)
EFFECT_SCOPE_VOCABULARY: Final[tuple[str, ...]] = tuple(member.value for member in EffectScope)
REAPPLY_POLICY_VOCABULARY: Final[tuple[str, ...]] = tuple(member.value for member in ReapplyPolicy)
LIFETIME_VOCABULARY: Final[tuple[str, ...]] = get_args(VariableDef.model_fields["lifetime"].annotation)
VARIABLE_TYPE_VOCABULARY: Final[tuple[str, ...]] = get_args(VariableDef.model_fields["type"].annotation)
DTYPE_VOCABULARY: Final[tuple[str, ...]] = ("float", "int", "bool")

#: VariableDef.type -> dtype flag. References are integer ids. Pinned by
#: test to cover exactly VARIABLE_TYPE_VOCABULARY, so a new VariableDef type is loud here.
_VARIABLE_TYPE_DTYPE: Final[Mapping[str, str]] = {
    "scalar": "float",
    "int": "int",
    "vec2f": "float",
    "vec3f": "float",
    "vecNf": "float",
    "tensor1d": "float",
    "tensor2d": "float",
    "tensor3d": "float",
    "tensorNd": "float",
    "vec2i": "int",
    "vec3i": "int",
    "vecNi": "int",
    "agent_ref": "int",
    "item_ref": "int",
    "affordance_ref": "int",
    "effect_ref": "int",
    "bool": "bool",
}

# --------------------------------------------------------------------------- descriptor block widths

SCOPE_ONE_HOT_WIDTH: Final[int] = len(SCOPE_VOCABULARY)
SEMANTIC_TYPE_ONE_HOT_WIDTH: Final[int] = len(SEMANTIC_TYPE_VOCABULARY)
NORMALIZATION_KIND_ONE_HOT_WIDTH: Final[int] = len(NORMALIZATION_KIND_VOCABULARY)
#: Canonical parameter vector: fixed slots (min, max, clip-flag, scale) + one params-absent
#: flag. "scale" is the kind's single magnitude parameter: `period` for cyclical_sin_cos,
#: `threshold` for binary. Absent slots read 0 and the flag reads 1 when any slot is absent;
#: the kind one-hot already says which slots a kind declares, so absence is never ambiguous.
NORMALIZATION_PARAM_SLOTS: Final[tuple[str, ...]] = ("min", "max", "clip", "scale")
NORMALIZATION_PARAM_VECTOR_WIDTH: Final[int] = len(NORMALIZATION_PARAM_SLOTS) + 1
DTYPE_FLAG_WIDTH: Final[int] = len(DTYPE_VOCABULARY)
LIFETIME_ONE_HOT_WIDTH: Final[int] = len(LIFETIME_VOCABULARY)
#: (normalized owner slot, applicable flag) — item-profile state carries its owner slot.
OWNER_SLOT_COORDINATE_WIDTH: Final[int] = 2

#: A variable's declared bounds (state, not observation: normalization is a separate block).
#: Each side reads its encoded value, or 0 with its ``_absent`` lane set when the variable is
#: unbounded, so an absent bound is never an infinity.
BOUNDS_FEATURES: Final[tuple[str, ...]] = ("bounds_low", "bounds_high", "bounds_low_absent", "bounds_high_absent")

DESCRIPTOR_BLOCK_FEATURES: Final[tuple[str, ...]] = (
    tuple(f"scope_{s}" for s in SCOPE_VOCABULARY)
    + tuple(f"semantic_{s}" for s in SEMANTIC_TYPE_VOCABULARY)
    + tuple(f"norm_kind_{k}" for k in NORMALIZATION_KIND_VOCABULARY)
    + tuple(f"norm_param_{p}" for p in NORMALIZATION_PARAM_SLOTS)
    + ("norm_param_absent",)
    + BOUNDS_FEATURES
    + tuple(f"dtype_{d}" for d in DTYPE_VOCABULARY)
    + tuple(f"lifetime_{lt}" for lt in LIFETIME_VOCABULARY)
    + ("declared_initial", "log_element_count", "owner_slot", "owner_slot_applicable")
)
DESCRIPTOR_BLOCK_WIDTH: Final[int] = len(DESCRIPTOR_BLOCK_FEATURES)

# --------------------------------------------------------------------------- payload schemas

#: Effect static payload (declared identity of an `EffectDefinitionConfig`): scope one-hot,
#: literal duration (saturated log, zero for a duration expression), and reapply-policy one-hot.
#: A variable duration is filled from the active instance when projecting the compact row.
EFFECT_STATIC_FEATURES: Final[tuple[str, ...]] = (
    tuple(f"scope_{s}" for s in EFFECT_SCOPE_VOCABULARY) + ("duration",) + tuple(f"reapply_{p}" for p in REAPPLY_POLICY_VOCABULARY)
)


def saturate(x: float) -> float:
    """Bounded, monotone, scale-free map of a non-negative magnitude into [0, 1): x / (1 + x)."""
    if not math.isfinite(x):
        raise ValueError(f"saturate expects a finite magnitude, got {x}")
    if x < 0:
        raise ValueError(f"saturate expects a non-negative magnitude, got {x}")
    return x / (1.0 + x)


def saturate_signed(x: float) -> float:
    """Signed saturation into (−1, 1): sign(x) · |x| / (1 + |x|)."""
    return math.copysign(saturate(abs(x)), x) if x != 0 else 0.0


def _float32_tuple(values: Iterable[float], *, field: str) -> tuple[float, ...]:
    """Canonicalize a complete model-facing feature vector to its runtime dtype."""
    return tuple(require_float32(value, field=f"{field} feature {index}") for index, value in enumerate(values))


def _float32_range(low: float, high: float, *, field: str, logarithmic: bool) -> tuple[float, float, float]:
    """Validate the arithmetic a float32 normalizer performs over an authored range."""
    low32 = require_float32(low, field=f"{field}.min")
    high32 = require_float32(high, field=f"{field}.max")
    if not low32 < high32:
        raise ValueError(
            f"{field} bounds must remain strictly ordered in float32, got authored ({low!r}, {high!r}) "
            f"and runtime ({low32!r}, {high32!r})"
        )
    span32 = require_float32(high32 - low32, field=f"{field} float32 span")
    require_float32(1.0 / span32, field=f"{field} float32 reciprocal span")
    if logarithmic:
        log_span32 = require_float32(math.log1p(span32), field=f"{field} float32 log1p span")
        require_float32(1.0 / log_span32, field=f"{field} float32 reciprocal log1p span")
    return low32, high32, span32


def _normalization_values(value: float | list[float] | None) -> list[float]:
    if value is None:
        return []
    return [float(item) for item in value] if isinstance(value, list) else [float(value)]


def _require_normalization_float32(subject: TokenSubject, spec: NormalizationSpec) -> None:
    """Refuse exposure parameters whose float32 execution changes their semantics."""
    try:
        _check_normalization_float32(subject, spec)
    except ValueError as exc:
        raise TokenSpecRefusalError(ErrorCode.TOKEN_EXPOSURE, subject, str(exc), related=None) from exc


def _check_normalization_float32(subject: TokenSubject, spec: NormalizationSpec) -> None:
    if spec.kind in _RANGE_KINDS:
        lows = _normalization_values(spec.min)
        highs = _normalization_values(spec.max)
        if len(lows) == 1 and len(highs) > 1:
            lows *= len(highs)
        if len(highs) == 1 and len(lows) > 1:
            highs *= len(lows)
        if len(lows) != len(highs):
            raise ValueError(f"{subject.display}: normalization bounds are not broadcast-compatible")
        for index, (low, high) in enumerate(zip(lows, highs, strict=True)):
            _float32_range(
                low,
                high,
                field=f"{subject.display} normalization[{index}]",
                logarithmic=spec.kind == "log_scaled",
            )
    elif spec.kind == "cyclical_sin_cos":
        assert spec.period is not None
        period32 = require_float32(spec.period, field=f"{subject.display} cyclical period")
        require_float32(2.0 * math.pi / period32, field=f"{subject.display} cyclical float32 factor")
    elif spec.kind == "binary":
        assert spec.threshold is not None
        require_float32(spec.threshold, field=f"{subject.display} binary threshold")


def position_features(prefix: str, *, with_rank: bool, width: int) -> tuple[str, ...]:
    """Name the declared coordinate lanes and optional rank feature."""
    names = tuple(f"{prefix}_{i}" for i in range(width))
    if with_rank:
        return names + (f"{prefix}_rank",)
    return names


def element_coordinate_block(shape: tuple[int, ...], element_index: int) -> tuple[float, ...]:
    """Return one variable element's padded row-major coordinates and normalized rank."""
    if len(shape) > BASE_POSITION_WIDTH:
        raise ValueError(f"Variable element rank {len(shape)} exceeds BASE_POSITION_WIDTH={BASE_POSITION_WIDTH}")
    element_count = 1
    if shape:
        element_count = math.prod(shape)
    if isinstance(element_index, bool) or not isinstance(element_index, int) or not 0 <= element_index < element_count:
        raise ValueError(f"element_index must be an integer within [0, {element_count}), got {element_index!r}")
    coords = [0.0] * BASE_POSITION_WIDTH
    if shape:
        stride = element_count
        for axis, dim in enumerate(shape):
            if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                raise ValueError(f"Variable shape dimensions must be positive integers, got {shape!r}")
            stride //= dim
            axis_index = (element_index // stride) % dim
            coords[axis] = axis_index / max(dim - 1, 1)
    return _float32_tuple((*coords, len(shape) / BASE_POSITION_WIDTH), field="variable element coordinate block")


VALUE_BLOCK_FEATURES: Final[tuple[str, ...]] = tuple(f"value_{i}" for i in range(VALUE_BLOCK_WIDTH)) + ("value_width_used",)


AFFORDANCE_DURATION_FEATURES: Final[tuple[str, ...]] = ("duration_applicable", "duration_ticks")

#: Immutable affordance identity stored on each compiled slot: interaction type and duration.
#: What an affordance does is authored commands and `available_when`, which no token encodes;
#: positions and visibility are dynamic and excluded.
AFFORDANCE_SIGNATURE_WIDTH: Final[int] = len(INTERACTION_TYPE_VOCABULARY) + len(AFFORDANCE_DURATION_FEATURES)

_SPATIAL_TYPES: Final = frozenset({"self", "affordance", "item", "agent", "structure"})


@lru_cache(maxsize=16)
def payload_schemas(rank: int) -> Mapping[str, tuple[str, ...]]:
    """Share ordinary spatial rows across ranks. Only wider spatial contracts change."""
    width = max(BASE_POSITION_WIDTH, rank)
    position = position_features("position", with_rank=True, width=width)
    relative = position_features("egocentric", with_rank=False, width=width)
    return MappingProxyType(
        {
            "self": position + position_features("velocity", with_rank=False, width=width),
            "affordance": tuple(f"interaction_type_{t}" for t in INTERACTION_TYPE_VOCABULARY)
            + AFFORDANCE_DURATION_FEATURES
            + position
            + relative,
            "agent": position + relative,
            "item": position + relative + ("carried", "item_slot", "owner_slot", "owner_slot_applicable"),
            "effect": EFFECT_STATIC_FEATURES + ("remaining_fraction", "live_intensity", "owner_slot", "owner_slot_applicable"),
            "variable_element": position_features("position", with_rank=True, width=BASE_POSITION_WIDTH)
            + VALUE_BLOCK_FEATURES
            + DESCRIPTOR_BLOCK_FEATURES,
            "structure": (
                position
                + relative
                + position_features("extent_min", with_rank=False, width=width)
                + position_features("extent_max", with_rank=False, width=width)
                + ("log_visible_cells",)
            ),
        }
    )


PAYLOAD_SCHEMAS: Final = payload_schemas(BASE_POSITION_WIDTH)

# --------------------------------------------------------------------------- declaration inputs


@dataclass(frozen=True)
class ExposedVariable:
    """A variable declaration as the token derivations see it (declaration-derived, name-free
    apart from `id`, which is used only to NAME declarations in error messages).

    The compiler builds these from `VariableDef` + the field's semantic type; nothing here reads a
    `VariableDef` directly so the derivations stay testable against synthetic declarations.
    """

    id: str
    scope: str
    semantic_type: str
    type: str
    lifetime: str
    default: object
    shape: tuple[int, ...]
    normalization: NormalizationSpec | None
    #: The declared inclusive ``(low, high)`` bounds of a numeric scalar, or None when unbounded.
    bounds: tuple[float, float] | None
    owner_slot: int | None = None
    #: The item profile of an item-scoped variable (its ``id`` is then ``"<profile>.<name>"``).
    item_profile: str | None = None
    #: One row of an affordance-scope variable: the slot of the affordance token it belongs to.
    #: Its ``default`` is then that row's declared initial value.
    affordance_slot: int | None = None

    @property
    def reference(self) -> str:
        """Reports use ``group:member`` for item variables and the bare id for other variables."""
        if self.item_profile is None:
            return self.id
        return f"{self.item_profile}:{self.id.removeprefix(f'{self.item_profile}.')}"

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.item_profile is not None and not self.id.startswith(f"{self.item_profile}."):
            raise ValueError(f"Variable '{self.id}': an item-profile variable's id must be qualified by its profile {self.item_profile!r}")
        if self.scope not in SCOPE_VOCABULARY:
            raise ValueError(f"Variable '{self.reference}': scope {self.scope!r} is not a VariableScope member {SCOPE_VOCABULARY}")
        if self.semantic_type not in SEMANTIC_TYPE_VOCABULARY:
            raise ValueError(f"Variable '{self.reference}': semantic_type {self.semantic_type!r} is not in {SEMANTIC_TYPE_VOCABULARY}")
        if self.type not in _VARIABLE_TYPE_DTYPE:
            raise ValueError(f"Variable '{self.reference}': type {self.type!r} is not a VariableDef type")
        if self.lifetime not in LIFETIME_VOCABULARY:
            raise ValueError(f"Variable '{self.reference}': lifetime {self.lifetime!r} is not in {LIFETIME_VOCABULARY}")

    @property
    def element_count(self) -> int:
        """Tensor-shaped variables tokenize per element; scalars are the rank-0 case."""
        return math.prod(self.shape) if self.shape else 1

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def subject(self) -> TokenSubject:
        """This declaration as a refusal subject (profile-qualified for item variables)."""
        if self.item_profile is None:
            return TokenSubject("variable", self.id, None)
        return TokenSubject("variable", self.id[len(self.item_profile) + 1 :], self.item_profile)


@dataclass(frozen=True)
class EffectDeclaration:
    """An effects.yaml effect's declared parameters — the inputs to `effect_static_payload`."""

    id: str
    scope: str
    duration: int | str
    reapply_policy: str

    def __post_init__(self) -> None:
        if self.scope not in EFFECT_SCOPE_VOCABULARY:
            raise ValueError(f"Effect '{self.id}': scope {self.scope!r} is not an EffectScope member {EFFECT_SCOPE_VOCABULARY}")
        if self.reapply_policy not in REAPPLY_POLICY_VOCABULARY:
            raise ValueError(f"Effect '{self.id}': reapply_policy {self.reapply_policy!r} is not in {REAPPLY_POLICY_VOCABULARY}")
        if isinstance(self.duration, int) and self.duration <= 0:
            raise ValueError(f"Effect '{self.id}': duration must be > 0 ticks")


# --------------------------------------------------------------------------- artifact


@dataclass(frozen=True)
class SlotBinding:
    """One compiled slot bound to exactly one filler in declaration order."""

    slot_index: int
    filler_kind: FillerKind
    filler_ref: str
    scope: VariableScope | None

    def __post_init__(self) -> None:
        if self.slot_index < 0:
            raise ValueError(f"SlotBinding slot_index must be >= 0, got {self.slot_index}")
        if self.filler_kind not in get_args(FillerKind):
            raise ValueError(f"SlotBinding filler_kind must be static|dynamic, got {self.filler_kind!r}")
        if not self.filler_ref:
            raise ValueError("SlotBinding filler_ref must name the declaration it is bound to")
        if self.scope is not None:
            try:
                object.__setattr__(self, "scope", VariableScope(self.scope))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"SlotBinding scope must be a VariableScope member or null, got {self.scope!r}") from exc


@dataclass(frozen=True)
class TokenContext:
    """One named catalog row and its complete fixed payload."""

    context_ref: str
    fixed_payload: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixed_payload", tuple(self.fixed_payload))


def _canonical_fixed_payload(expected_width: int, payload: Sequence[float], *, field: str) -> tuple[float, ...]:
    if len(payload) != expected_width:
        raise ValueError(f"{field} has {len(payload)} features, expected {expected_width}")
    canonical: list[float] = []
    for feature_index, feature in enumerate(payload):
        if isinstance(feature, bool) or not isinstance(feature, int | float):
            raise ValueError(f"{field} feature {feature_index} must be a finite float, got {feature!r}")
        value = float(feature)
        if not math.isfinite(value):
            raise ValueError(f"{field} feature {feature_index} must be finite, got {feature!r}")
        if not -1.0 <= value <= 1.0:
            raise ValueError(f"{field} feature {feature_index} must be within [-1, 1], got {feature!r}")
        canonical.append(require_float32(value, field=f"{field} feature {feature_index}"))
    return tuple(canonical)


IdentityKind = Literal["variable", "effect", "structure", "self", "group"]


@dataclass(frozen=True)
class _CatalogPolicy:
    kind: IdentityKind
    selector_when_empty: bool
    # Keep existing ordinal positions. None appends after the physical lanes.
    selector_position: int | None


_CATALOG_POLICIES: Final[Mapping[str, _CatalogPolicy]] = MappingProxyType(
    {
        "effect": _CatalogPolicy("effect", selector_when_empty=True, selector_position=1),
        "item": _CatalogPolicy("group", selector_when_empty=False, selector_position=None),
    }
)


@dataclass(frozen=True)
class TokenTypeSchema:
    """One token type in a compiled universe: its (engine-constant) payload schema, compiled
    capacity, slot bindings, and census count."""

    type_name: str
    payload_features: tuple[str, ...]
    capacity: int
    slot_bindings: tuple[SlotBinding, ...]
    slot_context_payloads: tuple[tuple[float, ...], ...]
    catalog_contexts: tuple[TokenContext, ...]

    @property
    def coordinate_width(self) -> int:
        return sum(isinstance(f, str) and f.startswith("position_") and f != "position_rank" for f in self.payload_features)

    @property
    def uses_catalog(self) -> bool:
        policy = _CATALOG_POLICIES.get(self.type_name)
        return policy is not None and (policy.selector_when_empty or bool(self.catalog_contexts))

    @property
    def has_dynamic_effect_duration(self) -> bool:
        """Only an expression lacks a positive fixed duration feature."""
        duration = EFFECT_STATIC_FEATURES.index("duration")
        return any(context.fixed_payload[duration] == 0.0 for context in self.catalog_contexts)

    def __post_init__(self) -> None:
        if self.type_name in RESERVED_TOKEN_TYPE_NAMES:
            raise ValueError(
                f"Token type {self.type_name!r} is a reserved name (spec §1): intent only, not a settled "
                "shape. It refuses instantiation until its own unit lands it."
            )
        if self.type_name not in TOKEN_TYPE_ROSTER:
            raise ValueError(f"Token type {self.type_name!r} is not in the closed roster {TOKEN_TYPE_ROSTER}")
        object.__setattr__(self, "payload_features", tuple(self.payload_features))
        object.__setattr__(self, "slot_bindings", tuple(self.slot_bindings))
        object.__setattr__(self, "slot_context_payloads", tuple(tuple(payload) for payload in self.slot_context_payloads))
        object.__setattr__(self, "catalog_contexts", tuple(self.catalog_contexts))
        expected = payload_schemas(self.coordinate_width)[self.type_name]
        if self.payload_features != expected:
            raise ValueError(
                f"Token type {self.type_name!r}: payload schema does not match the engine constant for this width "
                f"(got {len(self.payload_features)} features, engine defines {len(expected)}). Payload "
                "features must be in canonical order."
            )
        if self.capacity < 0:
            raise ValueError(f"Token type {self.type_name!r}: capacity must be >= 0")
        if len(self.slot_bindings) != self.capacity:
            raise ValueError(f"Token type {self.type_name!r}: capacity {self.capacity} but {len(self.slot_bindings)} slot bindings")
        for expected_index, binding in enumerate(self.slot_bindings):
            if self.type_name == "variable_element" and binding.scope is None:
                raise ValueError(f"Token type 'variable_element': slot {binding.slot_index} requires a variable scope")
            if self.type_name != "variable_element" and binding.scope is not None:
                raise ValueError(f"Token type {self.type_name!r}: slot {binding.slot_index} requires null variable scope")
            if binding.slot_index != expected_index:
                raise ValueError(
                    f"Token type {self.type_name!r}: slot_index {binding.slot_index} at position {expected_index}; "
                    "bindings must be dense from 0 in declaration order"
                )
            if binding.filler_kind != TOKEN_TYPE_FILLER_KIND[self.type_name]:
                raise ValueError(
                    f"Token type {self.type_name!r}: slot {binding.slot_index} is {binding.filler_kind!r} but the "
                    f"type's filler kind is {TOKEN_TYPE_FILLER_KIND[self.type_name]!r}"
                )
        if self.uses_catalog:
            if self.slot_context_payloads:
                raise ValueError(f"Token type {self.type_name!r}: slot_context_payloads must be empty for a catalog")
            refs = [context.context_ref for context in self.catalog_contexts]
            if any(not ref for ref in refs):
                raise ValueError(f"Token type {self.type_name!r}: catalog context_ref must be nonempty")
            if len(set(refs)) != len(refs):
                raise ValueError(f"Token type {self.type_name!r}: catalog context_ref values must be unique, got {refs!r}")
            prefix = f"{_CATALOG_POLICIES[self.type_name].kind}:"
            if any(not ref.startswith(prefix) or ref == prefix for ref in refs):
                raise ValueError(f"Token type {self.type_name!r}: expected {prefix}<name> context_ref")
            if len(refs) > 2**24:
                raise ValueError(f"Token type {self.type_name!r}: catalog exceeds the exact float32 index range")
            canonical_contexts = tuple(
                TokenContext(
                    context_ref=context.context_ref,
                    fixed_payload=_canonical_fixed_payload(
                        len(expected),
                        context.fixed_payload,
                        field=f"Token type {self.type_name!r} catalog context {context.context_ref!r} fixed_payload",
                    ),
                )
                for context in self.catalog_contexts
            )
            object.__setattr__(self, "catalog_contexts", canonical_contexts)
        else:
            if self.catalog_contexts:
                raise ValueError(f"Token type {self.type_name!r}: catalog_contexts must be empty")
            if len(self.slot_context_payloads) != self.capacity:
                raise ValueError(
                    f"Token type {self.type_name!r}: capacity {self.capacity} but "
                    f"{len(self.slot_context_payloads)} slot context payloads"
                )
            object.__setattr__(
                self,
                "slot_context_payloads",
                tuple(
                    _canonical_fixed_payload(
                        len(expected),
                        payload,
                        field=f"Token type {self.type_name!r} slot {slot_index} context payload",
                    )
                    for slot_index, payload in enumerate(self.slot_context_payloads)
                ),
            )

    @property
    def payload_width(self) -> int:
        return len(self.payload_features)

    @property
    def fixed_row_width(self) -> int:
        """Presence plus the complete projected payload consumed by the network."""
        return 1 + self.payload_width

    @property
    def census(self) -> int:
        return len(self.slot_bindings)


def build_token_type(
    type_name: str,
    slot_bindings: Sequence[SlotBinding],
    *,
    slot_context_payloads: Sequence[Sequence[float]],
    catalog_contexts: Sequence[TokenContext],
    position_rank: int = 0,
) -> TokenTypeSchema:
    """Construct a type schema from its bindings and the declared spatial rank."""
    if type_name in RESERVED_TOKEN_TYPE_NAMES:
        raise ValueError(
            f"Token type {type_name!r} is a reserved name (spec §1): intent only, not a settled shape. "
            "It refuses instantiation until its own unit lands it."
        )
    if type_name not in PAYLOAD_SCHEMAS:
        raise ValueError(f"Token type {type_name!r} is not in the closed roster {TOKEN_TYPE_ROSTER}")
    return TokenTypeSchema(
        type_name=type_name,
        payload_features=payload_schemas(position_rank)[type_name],
        capacity=len(slot_bindings),
        slot_bindings=tuple(slot_bindings),
        slot_context_payloads=tuple(tuple(payload) for payload in slot_context_payloads),
        catalog_contexts=tuple(catalog_contexts),
    )


#: The token types that carry traits, and the declaration family whose `traits` they read.
TRAIT_FAMILIES: Final[Mapping[str, str]] = {
    "variable_element": "variables",
    "affordance": "affordances",
    "effect": "effects",
    "item": "groups",
}


@dataclass(frozen=True)
class TypeTraits:
    """The traits one token type's published tokens carry.

    ``names`` are the traits at least one published token of the type carries, sorted. ``rows``
    hold one tuple of indices into ``names`` per identity key of the type: per slot for a
    statically bound type, per catalog entry for a selected type."""

    names: tuple[str, ...]
    rows: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "rows", tuple(tuple(row) for row in self.rows))
        if not self.names:
            raise ValueError("TypeTraits needs at least one trait; a type that carries none has no entry")
        if list(self.names) != sorted(set(self.names)):
            raise ValueError(f"TypeTraits names must be sorted and unique, got {self.names!r}")
        used: set[int] = set()
        for row in self.rows:
            if list(row) != sorted(set(row)) or any(not 0 <= index < len(self.names) for index in row):
                raise ValueError(f"TypeTraits row {row!r} must be sorted unique indices into {self.names!r}")
            used.update(row)
        if used != set(range(len(self.names))):
            raise ValueError(f"TypeTraits names {self.names!r} include a trait no row carries")

    def to_plain(self) -> dict[str, object]:
        return {"names": list(self.names), "rows": [list(row) for row in self.rows]}


@dataclass(frozen=True)
class DeclaredTraits:
    """Traits per entity, by family. Item and affordance members use ``group:member``.
    World and agent variables use their bare id after lowering.
    """

    variables: Mapping[str, frozenset[str]]
    effects: Mapping[str, frozenset[str]]
    affordances: Mapping[str, frozenset[str]]
    groups: Mapping[str, frozenset[str]]

    @classmethod
    def from_roles(
        cls,
        *,
        variables: Mapping[str, Sequence[str]],
        effects: Mapping[str, Sequence[str]],
        affordances: Mapping[str, Sequence[str]],
        groups: Mapping[str, Sequence[str]],
    ) -> DeclaredTraits:
        return cls(_carried_by(variables), _carried_by(effects), _carried_by(affordances), _carried_by(groups))

    def of(self, family: str, entity: str) -> frozenset[str]:
        carried: Mapping[str, frozenset[str]] = getattr(self, family)
        if entity in carried:
            return carried[entity]
        return frozenset()

    @property
    def any(self) -> bool:
        return bool(self.variables or self.effects or self.affordances or self.groups)


def _carried_by(roles: Mapping[str, Sequence[str]]) -> dict[str, frozenset[str]]:
    carried: dict[str, set[str]] = {}
    for trait, entities in roles.items():
        for entity in entities:
            if entity not in carried:
                carried[entity] = set()
            carried[entity].add(trait)
    return {entity: frozenset(traits) for entity, traits in carried.items()}


def trait_entity(key: IdentityKey) -> str:
    """A member belongs to its own group. The observer's own variables keep naked keys."""
    if key.owner_kind == "group":
        return f"{key.owner}:{key.name}"
    return key.name


def type_traits(spec: TokenSpec, declared: DeclaredTraits, *, published: Mapping[str, Sequence[bool]]) -> dict[str, TypeTraits]:
    """The traits per token type, from each identity key's declared traits. ``published[type]``
    says, per identity key, whether that token is ever published on this level; a trait only
    unpublished tokens carry is not a name of the type."""
    keys = identity_keys(spec)
    result: dict[str, TypeTraits] = {}
    for type_name, family in TRAIT_FAMILIES.items():
        if type_name not in keys:
            continue
        carried = [declared.of(family, trait_entity(key)) for key in keys[type_name]]
        names = sorted(set().union(*(traits for traits, shown in zip(carried, published[type_name], strict=True) if shown)))
        if not names:
            continue
        index = {name: position for position, name in enumerate(names)}
        result[type_name] = TypeTraits(
            tuple(names), tuple(tuple(sorted(index[name] for name in traits if name in index)) for traits in carried)
        )
    return result


@dataclass(frozen=True)
class CompactTokenTypeLayout:
    """Immutable compact and fixed-row metadata for one token type."""

    type_name: str
    start: int
    end: int
    capacity: int
    compact_row_width: int
    fixed_row_width: int
    dynamic_features: tuple[str, ...]
    fixed_scatter_indices: tuple[int | None, ...]


@dataclass(frozen=True)
class CompactTokenLayout:
    """Derived metadata for the sole compact env/replay transport."""

    types: tuple[CompactTokenTypeLayout, ...]
    dynamic_total_dims: int

    def get_type(self, type_name: str) -> CompactTokenTypeLayout | None:
        for token_type in self.types:
            if token_type.type_name == type_name:
                return token_type
        return None


@dataclass(frozen=True)
class TokenSpec:
    """The compiler's token artifact (spec §2): type schemas in engine-canonical roster order.

    Serialization is compact dynamic state. The fixed projected rows exist only for the
    network boundary and are described separately by ``fixed_*`` derivations.
    """

    types: tuple[TokenTypeSchema, ...]
    position_rank: int
    transport_version: str
    #: The traits each published token carries, per token type that carries any (only
    #: ``variable_element``, ``affordance``, ``item`` and ``effect`` can). ``{}`` when the level publishes none.
    traits: Mapping[str, TypeTraits]
    encoding_version: str = ENCODING_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "types", tuple(self.types))
        if self.encoding_version != ENCODING_VERSION:
            raise ValueError(
                f"TokenSpec encoding_version must be the engine's exact current version "
                f"{ENCODING_VERSION!r}, got {self.encoding_version!r}"
            )
        if isinstance(self.position_rank, bool) or not isinstance(self.position_rank, int):
            raise ValueError(f"TokenSpec position_rank must be an integer, got {self.position_rank!r}")
        if self.position_rank < 0:
            raise ValueError(f"TokenSpec position_rank must be nonnegative, got {self.position_rank}")
        for schema in self.types:
            if schema.type_name in _SPATIAL_TYPES and schema.coordinate_width != max(BASE_POSITION_WIDTH, self.position_rank):
                raise ValueError(f"TokenSpec position_rank {self.position_rank} disagrees with {schema.type_name!r} coordinate width")
        if self.transport_version != TOKEN_TRANSPORT_VERSION:
            raise ValueError(
                f"TokenSpec transport_version must be the engine's exact current version "
                f"{TOKEN_TRANSPORT_VERSION!r}, got {self.transport_version!r}"
            )
        names = [t.type_name for t in self.types]
        if len(set(names)) != len(names):
            raise ValueError(f"TokenSpec has duplicate token types: {names}")
        order = [TOKEN_TYPE_ROSTER.index(n) for n in names]
        if order != sorted(order):
            raise ValueError(f"TokenSpec types must follow engine roster order {TOKEN_TYPE_ROSTER}; got {names}")
        object.__setattr__(self, "traits", MappingProxyType(dict(sorted(self.traits.items()))))
        if self.traits:
            keys = identity_keys(self)
            for type_name, type_traits in self.traits.items():
                if type_name not in TRAIT_FAMILIES:
                    raise ValueError(f"TokenSpec traits: token type {type_name!r} carries no traits; only {sorted(TRAIT_FAMILIES)} do")
                if type_name not in keys:
                    raise ValueError(f"TokenSpec traits: token type {type_name!r} is not in this spec")
                if len(type_traits.rows) != len(keys[type_name]):
                    raise ValueError(
                        f"TokenSpec traits: {type_name} has {len(type_traits.rows)} trait rows for {len(keys[type_name])} identity keys"
                    )

    def __reduce__(self) -> tuple[type[TokenSpec], tuple[object, ...]]:
        """Rebuild through the constructor: ``traits`` is a read-only view, which neither
        ``copy.deepcopy`` nor pickle can copy, and the constructor re-installs it."""
        values = [getattr(self, member.name) for member in fields(self)]
        return (TokenSpec, tuple(dict(value) if isinstance(value, MappingProxyType) else value for value in values))

    @property
    def total_dims(self) -> int:
        return self.compact_layout().dynamic_total_dims

    @property
    def flat_input_dims(self) -> int:
        """A flat network replaces the item catalog index with one lane per entry."""
        items = self.get_type("item")
        if items is None or not items.uses_catalog:
            return self.total_dims
        return self.total_dims + items.capacity * (len(items.catalog_contexts) - 1)

    @property
    def fixed_total_dims(self) -> int:
        return sum(t.capacity * t.fixed_row_width for t in self.types)

    @property
    def census(self) -> dict[str, int]:
        return {t.type_name: t.census for t in self.types}

    def get_type(self, type_name: str) -> TokenTypeSchema | None:
        for t in self.types:
            if t.type_name == type_name:
                return t
        return None

    def row_layout(self) -> tuple[tuple[str, int, int, int], ...]:
        """Compact (type_name, slot_index, start, end) rows in transport order."""
        layout = self.compact_layout()
        rows: list[tuple[str, int, int, int]] = []
        offset = 0
        for t in self.types:
            type_layout = layout.get_type(t.type_name)
            assert type_layout is not None
            for binding in t.slot_bindings:
                rows.append(
                    (
                        t.type_name,
                        binding.slot_index,
                        offset,
                        offset + type_layout.compact_row_width,
                    )
                )
                offset += type_layout.compact_row_width
        return tuple(rows)

    def fixed_row_layout(self) -> tuple[tuple[str, int, int, int], ...]:
        """Fixed projected rows consumed only at the network boundary."""
        rows: list[tuple[str, int, int, int]] = []
        offset = 0
        for token_type in self.types:
            for binding in token_type.slot_bindings:
                rows.append(
                    (
                        token_type.type_name,
                        binding.slot_index,
                        offset,
                        offset + token_type.fixed_row_width,
                    )
                )
                offset += token_type.fixed_row_width
        return tuple(rows)

    def compact_layout(self) -> CompactTokenLayout:
        """Derive compact lane order, offsets, widths, and fixed-row scatter metadata."""
        rank = self.position_rank
        position = tuple(f"position_{index}" for index in range(rank))
        velocity = tuple(f"velocity_{index}" for index in range(rank))
        egocentric = tuple(f"egocentric_{index}" for index in range(rank))
        dynamic_features: dict[str, tuple[str, ...]] = {
            "self": ("presence",) + position + velocity,
            "affordance": ("presence",) + position + egocentric,
            "agent": ("presence",) + position + egocentric,
            "item": ("presence",) + position + egocentric + ("carried", "item_slot", "owner_slot", "owner_slot_applicable"),
            "effect": (
                "presence",
                "remaining_fraction",
                "live_intensity",
                "owner_slot",
                "owner_slot_applicable",
            ),
            "variable_element": ("presence", "value_0", "value_1"),
            # Even the representative cell can change with the observer's vision.
            "structure": (
                ("presence",)
                + position
                + egocentric
                + tuple(f"extent_min_{index}" for index in range(rank))
                + tuple(f"extent_max_{index}" for index in range(rank))
                + ("log_visible_cells",)
            ),
        }
        type_layouts: list[CompactTokenTypeLayout] = []
        offset = 0
        for token_type in self.types:
            type_name = token_type.type_name
            features = dynamic_features[type_name]
            if token_type.uses_catalog:
                position_index = _CATALOG_POLICIES[type_name].selector_position
                offset_in_row = len(features)
                if position_index is not None:
                    offset_in_row = position_index
                features = features[:offset_in_row] + ("context_index",) + features[offset_in_row:]
            if type_name == "effect" and token_type.has_dynamic_effect_duration:
                # Cover mixed catalogs with one lane for every live instance, scattering
                # over the existing fixed duration feature. Literal-only packs keep their layout.
                features += ("duration",)
            indices: list[int | None] = []
            offsets = {name: i for i, name in enumerate(token_type.payload_features, 1)}
            for feature in features:
                if feature == "presence":
                    indices.append(0)
                elif feature == "context_index":
                    indices.append(None)
                else:
                    indices.append(offsets[feature])
            end = offset + token_type.capacity * len(features)
            type_layouts.append(
                CompactTokenTypeLayout(
                    type_name=type_name,
                    start=offset,
                    end=end,
                    capacity=token_type.capacity,
                    compact_row_width=len(features),
                    fixed_row_width=token_type.fixed_row_width,
                    dynamic_features=features,
                    fixed_scatter_indices=tuple(indices),
                )
            )
            offset = end
        return CompactTokenLayout(
            types=tuple(type_layouts),
            dynamic_total_dims=offset,
        )


# --------------------------------------------------------------------------- exposure rules


#: Kinds that certify boundedness by themselves (spec §1 "boundedness is certified at exposure").
_BOUNDED_KINDS: Final[frozenset[str]] = frozenset({"cyclical_sin_cos", "binary"})
#: Range kinds: bounded only with ``clip: true``.
_RANGE_KINDS: Final[frozenset[str]] = frozenset({"minmax", "log_scaled"})


def require_exposure_normalization(subject: TokenSubject, spec: NormalizationSpec | None) -> NormalizationSpec:
    """The exposure refusals, in one place (spec §1 width + boundedness rules).

    - normalization is REQUIRED at exposure (spec §2 "normalization authority");
    - ``one_hot`` is refused on tokenized variables (width-changing; author a clipped minmax
      index instead — its declared range rides in the descriptor block);
    - ``rank_scaled`` is refused at exposure (it ranks across dim 0 = the
      batch = causally independent worlds — non-Markov, constant-zero on globals);
    - ``none`` / ``zscore`` / bare ``masked_value`` / unclipped range kinds are unbounded.
    """
    if spec is None:
        raise TokenSpecRefusalError(
            ErrorCode.TOKEN_EXPOSURE,
            subject,
            f"{subject.display} is exposed but declares no normalization.\n"
            "  Rule: normalization is required at exposure (spec §2, normalization authority) — the "
            "normalization that feeds a token value is declared on the variable being exposed.",
            related=None,
        )
    kind = spec.kind
    if kind == "one_hot":
        raise TokenSpecRefusalError(
            ErrorCode.TOKEN_EXPOSURE,
            subject,
            f"{subject.display} exposes with normalization kind 'one_hot'.\n"
            f"  Rule: one_hot is refused on tokenized variables — it widens 1→C and cannot fit the "
            f"fixed {VALUE_BLOCK_WIDTH}-wide value block (spec §1 width rule). Expose the category as a "
            "clipped minmax index over [0, C-1]; the declared range then rides in the descriptor "
            "block's min/max slots (there is no separate categories-count feature).",
            related=None,
        )
    if kind == "rank_scaled":
        raise TokenSpecRefusalError(
            ErrorCode.TOKEN_EXPOSURE,
            subject,
            f"{subject.display} exposes with normalization kind 'rank_scaled'.\n"
            "  Rule: rank_scaled is refused at profile-variable exposure: it ranks "
            "across dim 0 = the batch = causally independent worlds, so the observation depends on "
            "other worlds' state and reads constant-zero on globals / single-agent batches.",
            related=None,
        )
    bounded = kind in _BOUNDED_KINDS or (kind in _RANGE_KINDS and spec.clip is True)
    if not bounded:
        raise TokenSpecRefusalError(
            ErrorCode.TOKEN_EXPOSURE,
            subject,
            f"{subject.display} exposes with normalization kind '{kind}'"
            f"{' (clip: false)' if kind in _RANGE_KINDS else ''}.\n"
            "  Rule: a value feature entering a token must come from a bounded normalization kind "
            f"({sorted(_BOUNDED_KINDS)}) or a range kind ({sorted(_RANGE_KINDS)}) with clip: true "
            "(boundedness is checked at exposure). Unbounded values can saturate LayerNorm "
            "and make RND reward persistent drift as novelty.",
            related=None,
        )
    _require_normalization_float32(subject, spec)
    return spec


def value_block_width_used(spec: NormalizationSpec) -> int:
    """Lanes of the value block a kind fills: cyclical_sin_cos uses both, every other kind lane 0."""
    return 2 if spec.kind == "cyclical_sin_cos" else 1


def require_position_rank(rank: int, *, substrate_type: str) -> int:
    """Accept every nonnegative rank within the separately checked tensor budgets."""
    if rank < 0:
        raise ValueError(f"Substrate '{substrate_type}' reports negative position rank {rank}")
    return rank


# --------------------------------------------------------------------------- descriptor block derivation


def _one_hot(vocabulary: Sequence[str], member: str) -> tuple[float, ...]:
    return tuple(1.0 if v == member else 0.0 for v in vocabulary)


def _element_param(value: float | list[float] | None, element_index: int, *, element_count: int, where: str) -> float | None:
    """One element's normalization parameter: scalars broadcast; a list must have exactly one
    entry per element (a per-axis list against a multi-axis shape is a named refusal)."""
    if value is None:
        return None
    if isinstance(value, list):
        if len(value) == 1:
            return require_float32(value[0], field=where)
        if len(value) != element_count:
            raise ValueError(
                f"{where} lists {len(value)} values but the variable has {element_count} elements; "
                "declare one value per element (row-major over the shape) or a single scalar"
            )
        return require_float32(value[element_index], field=where)
    return require_float32(value, field=where)


def _flatten(value: object) -> Iterator[float]:
    if isinstance(value, bool):
        yield 1.0 if value else 0.0
    elif isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _flatten(item)
    else:
        raise ValueError(f"Declared default contains a non-numeric entry {value!r}")


def _element_default(default: object, element_index: int, element_count: int, *, where: str) -> float:
    """The declared initial of one element, flattened row-major; scalars broadcast."""
    if default is None:
        return 0.0
    flat = list(_flatten(default))
    if len(flat) == element_count:
        return require_float32(flat[element_index], field=where)
    if len(flat) == 1:
        return require_float32(flat[0], field=where)
    raise ValueError(f"Declared default has {len(flat)} elements but the variable has {element_count}")


def normalize_declared_scalar(value: float, spec: NormalizationSpec, *, element_index: int, element_count: int) -> float:
    """Apply a bounded normalization kind to one declared scalar (the descriptor's 'normalized
    declared initial'). For cyclical_sin_cos the descriptor carries the phase fraction, not the
    sin/cos pair — the pair is the value block's job."""
    value = require_float32(value, field="declared initial")
    kind = spec.kind
    if kind == "minmax" or kind == "log_scaled":
        lo = _element_param(spec.min, element_index, element_count=element_count, where="normalization.min")
        hi = _element_param(spec.max, element_index, element_count=element_count, where="normalization.max")
        assert lo is not None and hi is not None
        v = min(max(value, lo), hi) if spec.clip else value
        if kind == "minmax":
            normalized = (v - lo) / (hi - lo)
        else:
            normalized = math.log1p(v - lo) / math.log1p(hi - lo)
        return require_float32(normalized, field="normalized declared initial")
    if kind == "cyclical_sin_cos":
        assert spec.period is not None
        period = require_float32(spec.period, field="normalization.period")
        return require_float32((value % period) / period, field="normalized declared initial")
    if kind == "binary":
        assert spec.threshold is not None
        threshold = require_float32(spec.threshold, field="normalization.threshold")
        return 1.0 if value > threshold else 0.0
    raise ValueError(f"normalize_declared_scalar: kind {kind!r} is not an exposure-admitted kind")


def normalization_param_vector(spec: NormalizationSpec, *, element_index: int, element_count: int) -> tuple[float, ...]:
    """Canonical (min, max, clip, scale, params_absent) for the descriptor block."""
    lo = _element_param(spec.min, element_index, element_count=element_count, where="normalization.min")
    hi = _element_param(spec.max, element_index, element_count=element_count, where="normalization.max")
    clip = None if spec.clip is None else (1.0 if spec.clip else 0.0)
    scale: float | None
    if spec.kind == "cyclical_sin_cos":
        scale = spec.period
    elif spec.kind == "binary":
        scale = spec.threshold
    elif spec.kind == "one_hot":
        scale = None if spec.categories is None else float(spec.categories)
    elif spec.kind == "zscore":
        scale = _element_param(spec.std, element_index, element_count=element_count, where="normalization.std")
    elif spec.kind == "masked_value":
        scale = spec.fill_value
    else:
        scale = None
    slots = (lo, hi, clip, scale)
    absent = any(s is None for s in slots)
    bounded = (
        0.0 if lo is None else saturate_signed(lo),
        0.0 if hi is None else saturate_signed(hi),
        0.0 if clip is None else clip,
        0.0 if scale is None else saturate_signed(float(scale)),
    )
    return _float32_tuple(bounded + (1.0 if absent else 0.0,), field="normalization descriptor")


def encode_bound(value: float) -> float:
    """One declared bound as a bounded lane: the signed log1p magnitude, saturated by x/(1+x).

    The log keeps neighbouring integer bounds apart in float32 up to about 1e5 (plain saturation
    first merges two neighbours at 4140; ``10001`` and ``10002`` saturate to one float32 without
    the log), so the encoder can tell apart what the declarations tell apart."""
    return saturate_signed(math.copysign(math.log1p(abs(value)), value))


def bounds_vector(bounds: tuple[float, float] | None) -> tuple[float, ...]:
    """``(bounds_low, bounds_high, bounds_low_absent, bounds_high_absent)`` for the descriptor."""
    if bounds is None:
        return (0.0, 0.0, 1.0, 1.0)
    low, high = bounds
    return _float32_tuple((encode_bound(float(low)), encode_bound(float(high)), 0.0, 0.0), field="bounds descriptor")


def affordance_rows(var: ExposedVariable, affordance_bindings: Sequence[SlotBinding]) -> tuple[ExposedVariable, ...]:
    """An exposed affordance-scope variable as its rows: one per affordance token slot, each
    carrying that affordance's declared initial value. The rows reuse the affordance token's
    own slot bindings; the owner lanes stay unset, so no slot index enters the payload."""
    if var.scope != VariableScope.AFFORDANCE.value:
        raise ValueError(f"Variable '{var.id}' is not affordance scope")
    if var.shape:
        raise TokenSpecRefusalError(
            ErrorCode.TOKEN_EXPOSURE,
            var.subject,
            f"{var.subject.display} is an exposed affordance-scope variable of shape {list(var.shape)}; only a scalar "
            "publishes, one row per affordance.",
            related=None,
        )
    initial = var.default
    if isinstance(initial, list | tuple):
        if len(initial) != len(affordance_bindings):
            raise ValueError(
                f"Variable '{var.id}' declares {len(initial)} per-affordance initial values for {len(affordance_bindings)} affordance slots"
            )
        values = tuple(initial)
    else:
        values = (initial,) * len(affordance_bindings)
    return tuple(
        ExposedVariable(
            var.id,
            var.scope,
            var.semantic_type,
            var.type,
            var.lifetime,
            values[binding.slot_index],
            var.shape,
            var.normalization,
            var.bounds,
            None,
            None,
            binding.slot_index,
        )
        for binding in affordance_bindings
    )


def normalized_slot(slot: int, capacity: int) -> float:
    """The same float32 join key for an entity token and every row owned by it."""
    return require_float32(slot / capacity, field="slot coordinate")


def describe_variable(var: ExposedVariable, *, element_index: int, owner_capacity: int | None) -> tuple[float, ...]:
    """The variable-descriptor block for one element (spec §1): fixed-width, name-free, built
    from the declaration. Width == DESCRIPTOR_BLOCK_WIDTH."""
    spec = require_exposure_normalization(var.subject, var.normalization)
    if var.owner_slot is not None:
        if owner_capacity is None or owner_capacity <= 0:
            raise ValueError(f"Variable '{var.id}' carries owner_slot {var.owner_slot} but no owner capacity was given")
        if not 0 <= var.owner_slot < owner_capacity:
            raise ValueError(f"Variable '{var.id}' owner_slot {var.owner_slot} must be within compiled capacity {owner_capacity}")
        owner = (normalized_slot(var.owner_slot, owner_capacity), 1.0)
    else:
        owner = (0.0, 0.0)
    count = var.element_count
    try:
        declared = _element_default(var.default, element_index, count, where=f"{var.subject.display} default")
        initial = normalize_declared_scalar(declared, spec, element_index=element_index, element_count=count)
        block = (
            _one_hot(SCOPE_VOCABULARY, var.scope)
            + _one_hot(SEMANTIC_TYPE_VOCABULARY, var.semantic_type)
            + _one_hot(NORMALIZATION_KIND_VOCABULARY, spec.kind)
            + normalization_param_vector(spec, element_index=element_index, element_count=count)
            + bounds_vector(var.bounds)
            + _one_hot(DTYPE_VOCABULARY, _VARIABLE_TYPE_DTYPE[var.type])
            + _one_hot(LIFETIME_VOCABULARY, var.lifetime)
            + (initial, saturate(math.log1p(var.element_count)))
            + owner
        )
        assert len(block) == DESCRIPTOR_BLOCK_WIDTH
        bounded_block = _float32_tuple(block, field=f"{var.subject.display} descriptor")
    except TokenSpecRefusalError:
        raise
    except ValueError as exc:
        # Declared defaults and normalization parameters are authored facts; their
        # float32 and shape refusals belong to the declaration, not to the derivation.
        raise TokenSpecRefusalError(ErrorCode.TOKEN_EXPOSURE, var.subject, str(exc), related=None) from exc
    if any(not -1.0 <= feature <= 1.0 for feature in bounded_block):
        raise ValueError(f"{var.subject.display} descriptor features must all be within [-1, 1]")
    return bounded_block


def static_payload_signature(var: ExposedVariable, *, owner_capacity: int | None) -> tuple[object, ...]:
    """Everything static about a variable's tokens: the descriptor block per element plus the
    coordinate space (scope, shape). Two exposed variables with equal signatures are
    indistinguishable under permutation-invariant pooling (spec §1)."""
    blocks = tuple(describe_variable(var, element_index=i, owner_capacity=owner_capacity) for i in range(var.element_count))
    return (var.scope, var.shape, blocks)


@dataclass(frozen=True)
class TokenIdentity:
    """One declaration's fixed features. A literal timer can further distinguish effects."""

    subject: TokenSubject
    signature: tuple[object, ...]
    #: The affordance whose row this is, for one row of an affordance-scope variable.
    affordance: str | None = None
    #: The projected float32 duration, absent for expressions and non-effect tokens.
    literal_duration: float | None = None

    @property
    def has_duration_expression(self) -> bool:
        return self.subject.kind == "effect" and self.literal_duration is None

    @property
    def display(self) -> str:
        """The subject as a refusal names it; an affordance-scope row also names its affordance."""
        if self.affordance is None:
            return self.subject.display
        return f"{self.subject.display} (the row of affordance '{self.affordance}')"

    @property
    def token_type(self) -> str:
        """The token type this declaration publishes into."""
        return _IDENTITY_TOKEN_TYPE[self.subject.kind]


#: The token type each identity kind publishes into; its filler kind decides whether
#: ``slot_identity: learned`` gives the declaration's slot an embedding.
_IDENTITY_TOKEN_TYPE: Final[Mapping[str, str]] = {
    "variable": "variable_element",
    "affordance": "affordance",
    "effect": "effect",
    "group": "item",
}


def token_identities(
    *,
    affordances: AffordancesConfig,
    groups: GroupTable,
    enabled_affordances: Collection[str],
    position_rank: int,
    compiled_effect_catalog: EffectCatalog | None,
    vfs_variables: tuple[VariableDef, ...],
    traits: DeclaredTraits,
) -> tuple[TokenIdentity, ...]:
    """The static identity of every declaration whose token a set encoder could not tell from
    another's, in authored order: exposed variables (one per declaration; an item variable's
    owner slots share it); deployed affordances, only on an aspatial substrate (with position
    lanes two affordances differ by where they are, every episode, whatever the deployment
    mode; an affordance outside ``enabled_affordances`` publishes presence 0 forever and is
    padding); observable catalogued effects (an unobservable effect is never published).
    Each signature ends with the declaration's traits: a set encoder reads them too. An
    affordance-scope variable's rows carry the variable's traits."""
    identities: list[TokenIdentity] = []
    deployed = set(enabled_affordances)
    bindings = affordance_slot_bindings(groups)
    for var in exposed_variable_declarations(groups, vfs_variables):
        entity = var.reference
        carried = _trait_signature(traits.of("variables", entity))
        if var.scope != VariableScope.AFFORDANCE.value:
            identities.append(TokenIdentity(var.subject, ("variable", *static_payload_signature(var, owner_capacity=None), carried)))
            continue
        # One identity per deployed row: rows equal in every declared parameter alias. An
        # undeployed row is padding, absent forever.
        for row, binding in zip(affordance_rows(var, bindings), bindings, strict=True):
            if binding.filler_ref in deployed:
                carried = _trait_signature(traits.of("variables", f"{binding.filler_ref}:{entity}"))
                signature = ("variable", *static_payload_signature(row, owner_capacity=None), carried)
                identities.append(TokenIdentity(var.subject, signature, binding.filler_ref))
    if position_rank == 0:
        for affordance in group_affordances(affordances, groups):
            if affordance.name not in deployed:
                continue
            signature = affordance_signature(affordance)
            carried = _trait_signature(traits.of("affordances", affordance.name))
            identities.append(TokenIdentity(TokenSubject("affordance", affordance.name, None), ("affordance", signature, carried)))
    for name in groups.catalog("item"):
        carried = _trait_signature(traits.of("groups", name))
        identities.append(TokenIdentity(TokenSubject("group", name, None), ("group", carried)))
    if compiled_effect_catalog is not None:
        for effect in compiled_effect_catalog.effects.values():
            if not effect.observable:
                continue
            declaration = EffectDeclaration(
                id=effect.id, scope=effect.scope, duration=effect.duration, reapply_policy=effect.reapply_policy
            )
            carried = _trait_signature(traits.of("effects", effect.id))
            payload = effect_static_payload(declaration)
            lane = EFFECT_STATIC_FEATURES.index("duration")
            signature = ("effect", payload[:lane] + payload[lane + 1 :], carried)
            duration = None
            if isinstance(effect.duration, int):
                duration = payload[lane]
            identities.append(TokenIdentity(TokenSubject("effect", effect.id, None), signature, literal_duration=duration))
    return tuple(identities)


def _trait_signature(traits: frozenset[str]) -> tuple[str, ...]:
    return ("traits", *sorted(traits))


def twin_groups(identities: Iterable[TokenIdentity]) -> tuple[tuple[TokenIdentity, ...], ...]:
    """Witnesses of indistinguishable tokens, in authored order.

    A duration expression can produce any literal's projected value. Within one fixed
    signature, group the expressions together and include the first as a witness in each
    literal group. This covers every ambiguous declaration in linear space and time,
    without pairing every expression with every literal or conflating distinct literals.
    """
    roster = tuple(identities)
    literals: dict[tuple[object, ...], dict[float, None]] = {}
    for identity in roster:
        if identity.literal_duration is not None:
            if identity.signature not in literals:
                literals[identity.signature] = {}
            literals[identity.signature][identity.literal_duration] = None
    groups: dict[tuple[tuple[object, ...], float | None], list[TokenIdentity]] = {}
    for identity in roster:
        durations = [identity.literal_duration]
        if identity.has_duration_expression and identity.signature in literals:
            durations.extend(literals.pop(identity.signature))
        for duration in durations:
            key = (identity.signature, duration)
            if key not in groups:
                groups[key] = []
            groups[key].append(identity)
    return tuple(tuple(group) for group in groups.values() if len(group) > 1)


# --------------------------------------------------------------------------- affordance payload math


def affordance_signature(affordance: AffordanceParamConfig) -> tuple[float, ...]:
    """Immutable compiled identity for one affordance slot: interaction type and duration."""
    name = affordance.name
    subject = TokenSubject("affordance", name, None)
    interaction_type = str(affordance.interaction_type)
    if interaction_type not in INTERACTION_TYPE_VOCABULARY:
        raise TokenSpecRefusalError(
            ErrorCode.TOKEN_SPEC,
            subject,
            f"{subject.display}: interaction_type {interaction_type!r} is not in {INTERACTION_TYPE_VOCABULARY}",
            related=None,
        )
    duration_applicable = affordance.duration_ticks is not None
    if affordance.duration_ticks is not None:
        duration = saturate(float(affordance.duration_ticks))
    else:
        duration = 0.0
    signature = (*_one_hot(INTERACTION_TYPE_VOCABULARY, interaction_type), float(duration_applicable), duration)
    assert len(signature) == AFFORDANCE_SIGNATURE_WIDTH
    return _float32_tuple(signature, field=f"Affordance {name!r} static signature")


def encode_effect_duration(ticks: int) -> float:
    """The same projection for a literal and a runtime tick count."""
    return saturate(math.log1p(ticks))


def effect_static_payload(effect: EffectDeclaration) -> tuple[float, ...]:
    """An effect's declared-identity features (len(EFFECT_STATIC_FEATURES) wide, all bounded):
    scope one-hot, saturated log1p(duration), and reapply-policy one-hot. The runtime
    appends remaining fraction, live spawn intensity, and owner coordinates."""
    return _float32_tuple(
        _one_hot(EFFECT_SCOPE_VOCABULARY, effect.scope)
        + (encode_effect_duration(effect.duration) if isinstance(effect.duration, int) else 0.0,)
        + _one_hot(REAPPLY_POLICY_VOCABULARY, effect.reapply_policy),
        field=f"Effect '{effect.id}' static payload",
    )


# --------------------------------------------------------------------------- capacity (spec §2 table)


# Every count below is read from the level's group table. `num_agents` is a batch of independent
# worlds and never sizes a token type.


def self_capacity() -> int:
    """The observer's own row."""
    return 1


def agent_capacity(groups: GroupTable) -> int:
    """Rows for the other agents of the observer's world: 0 while a world holds one agent, and
    the type is then absent."""
    return groups.rows("agent") - 1


def _effect_scope_owners(groups: GroupTable) -> dict[str, int]:
    """Per effect scope, how many owners one world holds: the world itself, then the rows of
    each group kind."""
    return {"global": 1, **{kind: groups.rows(kind) for kind in GROUP_KINDS}}


def effect_capacity(*, max_active_effects: Mapping[str, int] | None, declared_effect_count: int, groups: GroupTable) -> int:
    """Σ over EffectScope of declared per-scope budget × that scope's owners in one world (the
    world itself, then each group kind's rows). The budget is REQUIRED (No-Defaults) whenever
    any effect is declared; with no effects declared the capacity is 0."""
    if declared_effect_count < 0:
        raise ValueError("declared_effect_count must be >= 0")
    if declared_effect_count == 0:
        return 0
    if max_active_effects is None:
        raise TokenSpecRefusalError(
            ErrorCode.TOKEN_CAPACITY,
            _EFFECTS_SUBJECT,
            f"The effects declaration contains {declared_effect_count} effect(s) but no `max_active_effects` budget.\n"
            "  Rule: effect token capacity derives from a per-scope declared budget "
            f"(max_active_effects: {{{', '.join(f'{s}: N' for s in EFFECT_SCOPE_VOCABULARY)}}}), "
            "required if any effects are declared (spec §2 capacity table, No-Defaults).",
            related=None,
        )
    denominators = _effect_scope_owners(groups)
    missing = [s for s in EFFECT_SCOPE_VOCABULARY if s not in max_active_effects]
    unknown = [s for s in max_active_effects if s not in EFFECT_SCOPE_VOCABULARY]
    if missing or unknown:
        raise TokenSpecRefusalError(
            ErrorCode.TOKEN_CAPACITY,
            _EFFECTS_SUBJECT,
            f"max_active_effects must declare exactly the EffectScope members {EFFECT_SCOPE_VOCABULARY}; "
            f"missing {missing}, unknown {unknown}",
            related=None,
        )
    total = 0
    for scope in EFFECT_SCOPE_VOCABULARY:
        budget = max_active_effects[scope]
        if budget < 0:
            raise TokenSpecRefusalError(
                ErrorCode.TOKEN_CAPACITY, _EFFECTS_SUBJECT, f"max_active_effects.{scope} must be >= 0", related=None
            )
        total += budget * denominators[scope]
    return total


def variable_element_capacity(variables: Iterable[ExposedVariable]) -> int:
    """Σ element counts of explicitly exposed variables. Each variable is checked against the
    exposure rules so a refused kind never sizes a capacity. Privacy is declared roles, not a
    scope: `RegistryVariableElementPublisher` authorizes every binding against the declared
    `readable_by`/`exposed_to` before slot binding, so the boundary holds by mechanism."""
    total = 0
    for var in variables:
        require_exposure_normalization(var.subject, var.normalization)
        total += var.element_count
    return total


# --------------------------------------------------------------------------- canonical slot bindings


def variable_element_bindings(groups: GroupTable, vfs_variables: tuple[VariableDef, ...]) -> tuple[SlotBinding, ...]:
    """Derive variable-element bindings in registry declaration order."""
    bindings, _contexts = _variable_element_artifacts(groups, vfs_variables)
    return bindings


#: Internal compiled item expression types map to registry descriptor types.
_ITEM_VAR_TYPE_TO_TOKEN_TYPE: Final[Mapping[str, str]] = {
    "float": "scalar",
    "bool": "bool",
    "agent_ref": "agent_ref",
    "item_ref": "item_ref",
    "affordance_ref": "affordance_ref",
    "effect_ref": "effect_ref",
}


def exposed_variable_declarations(groups: GroupTable, vfs_variables: tuple[VariableDef, ...]) -> tuple[ExposedVariable, ...]:
    """Every exposed declaration as the token derivations see it: registry variables in
    declaration order, then the members of each roster of the group table in table order
    (``owner_slot`` None: one declaration, however many arena rows it will bind against). A
    roster is listed once, however many groups name it. Access policy is checked for every
    variable, exposed or not."""
    declarations: list[ExposedVariable] = []
    for var_def in vfs_variables:
        var_id = var_def.id
        subject = TokenSubject("variable", var_id, None)
        _require_static_access(subject, var_def.readable_by, var_def.writable_by, var_def.exposed_to)
        if not var_def.exposed_to:
            continue
        if var_def.semantic_type is None:
            raise TokenSpecRefusalError(
                ErrorCode.TOKEN_EXPOSURE, subject, f"{subject.display} is exposed and must declare semantic_type", related=None
            )
        semantic_type = str(var_def.semantic_type)

        if var_def.initial_value_mode is not None or var_def.initial_value_params is not None:
            raise ValueError(
                f"Exposed variable '{var_id}' reached variable_element binding with "
                f"initial_value_mode={var_def.initial_value_mode!r} and initial_value_params={var_def.initial_value_params!r}; "
                "the compiler must lower initialization to one explicit declared default"
            )
        if var_def.default is None:
            raise ValueError(
                f"Exposed variable '{var_id}' must have one explicit declared default before variable_element binding; got default=None"
            )

        if isinstance(var_def.scope, VariableScope):
            scope = var_def.scope.value
        else:
            scope = str(var_def.scope)
        declarations.append(
            ExposedVariable(
                var_id,
                scope,
                semantic_type,
                var_def.type,
                var_def.lifetime,
                var_def.default,
                variable_element_shape(var_def),
                var_def.normalization,
                None if var_def.bounds is None else (float(var_def.bounds[0]), float(var_def.bounds[1])),
            )
        )

    for roster in groups.rosters:
        for compiled_var in roster.members:
            subject = TokenSubject("variable", compiled_var.name, roster.name)
            _require_static_access(subject, compiled_var.readable_by, compiled_var.writable_by, compiled_var.exposed_to)
            if not compiled_var.exposed_to:
                continue
            mapped_type = _ITEM_VAR_TYPE_TO_TOKEN_TYPE.get(compiled_var.type)
            if mapped_type is None:
                raise TokenSpecRefusalError(
                    ErrorCode.TOKEN_EXPOSURE,
                    subject,
                    f"{subject.display} declares type {compiled_var.type!r}, which has no token dtype landing yet — "
                    "supported compiled item types are float (authored scalar), bool, and *_ref.",
                    related=None,
                )
            declarations.append(
                ExposedVariable(
                    f"{roster.name}.{compiled_var.name}",
                    "item",
                    str(compiled_var.semantic_type),
                    mapped_type,
                    compiled_var.lifetime,
                    compiled_var.initial_value,
                    (),
                    compiled_var.normalization,
                    compiled_var.bounds,
                    item_profile=roster.name,
                )
            )
    return tuple(declarations)


def _require_static_access(
    subject: TokenSubject, readable_by: Sequence[str], writable_by: Sequence[str], exposed_to: Sequence[str]
) -> None:
    assert subject.name is not None
    if subject.item_profile is None:
        variable_id = subject.name
    else:
        variable_id = f"{subject.item_profile}:{subject.name}"
    try:
        validate_static_access(variable_id, readable_by, writable_by, exposed_to)
    except ValueError as exc:
        raise TokenSpecRefusalError(ErrorCode.TOKEN_EXPOSURE, subject, str(exc), related=None) from exc


def _variable_element_artifacts(
    groups: GroupTable, vfs_variables: tuple[VariableDef, ...]
) -> tuple[tuple[SlotBinding, ...], tuple[tuple[float, ...], ...]]:
    """Derive variable bindings and their complete fixed payloads in one pass. An exposed
    affordance-scope variable binds one row per affordance token slot, and an exposed roster
    member one row per row of the item arena."""
    item_capacity_value = groups.rows("item")
    affordance_bindings = affordance_slot_bindings(groups)
    declarations = exposed_variable_declarations(groups, vfs_variables)
    item_declarations = [exposed for exposed in declarations if exposed.item_profile is not None]
    if item_declarations and item_capacity_value <= 0:
        names = ", ".join(exposed.reference for exposed in item_declarations)
        raise TokenSpecRefusalError(
            ErrorCode.TOKEN_CAPACITY,
            item_declarations[0].subject,
            f"Item group members {names} declare exposed_to, but this universe's compiled `item` token capacity is 0. "
            "Exposed item members need a catalog and at least one arena row. Each world reserves "
            "items.arena_capacity rows, independent of collection members.",
            related=None,
        )

    bindings: list[SlotBinding] = []
    contexts: list[tuple[float, ...]] = []

    def emit(exposed: ExposedVariable, *, owner_capacity: int | None) -> None:
        descriptor_blocks = tuple(
            describe_variable(exposed, element_index=i, owner_capacity=owner_capacity) for i in range(exposed.element_count)
        )
        assert exposed.normalization is not None
        width_used = value_block_width_used(exposed.normalization) / VALUE_BLOCK_WIDTH
        for element_index, descriptor_block in enumerate(descriptor_blocks):
            if exposed.owner_slot is not None:
                filler_ref = f"{exposed.id}[{exposed.owner_slot}]"
            elif exposed.affordance_slot is not None:
                filler_ref = f"{exposed.id}[{exposed.affordance_slot}]"
            elif exposed.element_count == 1:
                filler_ref = exposed.id
            else:
                filler_ref = f"{exposed.id}[{element_index}]"
            bindings.append(
                SlotBinding(slot_index=len(bindings), filler_kind="static", filler_ref=filler_ref, scope=VariableScope(exposed.scope))
            )
            payload = [0.0] * len(PAYLOAD_SCHEMAS["variable_element"])
            try:
                coordinates = element_coordinate_block(exposed.shape, element_index)
            except ValueError as exc:
                raise TokenSpecRefusalError(
                    ErrorCode.TOKEN_EXPOSURE, exposed.subject, f"{exposed.subject.display}: {exc}", related=None
                ) from exc
            position_start = PAYLOAD_SCHEMAS["variable_element"].index("position_0")
            descriptor_start = PAYLOAD_SCHEMAS["variable_element"].index(DESCRIPTOR_BLOCK_FEATURES[0])
            payload[position_start : position_start + BASE_POSITION_WIDTH + 1] = coordinates
            payload[PAYLOAD_SCHEMAS["variable_element"].index("value_width_used")] = width_used
            payload[descriptor_start : descriptor_start + DESCRIPTOR_BLOCK_WIDTH] = descriptor_block
            contexts.append(_float32_tuple(payload, field=f"{exposed.subject.display} fixed payload"))

    for exposed in declarations:
        if exposed.scope == VariableScope.AFFORDANCE.value:
            for row in affordance_rows(exposed, affordance_bindings):
                emit(row, owner_capacity=None)
        elif exposed.item_profile is None:
            emit(exposed, owner_capacity=None)
        else:
            for owner_slot in range(item_capacity_value):
                emit(replace(exposed, owner_slot=owner_slot), owner_capacity=item_capacity_value)

    return tuple(bindings), tuple(contexts)


def effect_slot_refs(*, max_active_effects: Mapping[str, int] | None, groups: GroupTable) -> tuple[str, ...]:
    """Derive the exact scope-blocked effect slot references."""
    if max_active_effects is None:
        return ()
    denominators = _effect_scope_owners(groups)
    refs: list[str] = []
    for scope in EFFECT_SCOPE_VOCABULARY:
        block = max_active_effects[scope] * denominators[scope]
        refs.extend(f"effect:{scope}:{i}" for i in range(block))
    return tuple(refs)


def affordance_slot_bindings(groups: GroupTable) -> tuple[SlotBinding, ...]:
    """The affordance token's slot bindings: one static slot per affordance group, in table
    order. Every affordance-bound row (an affordance-scope variable's) reuses them. The table
    refuses two affordance groups of one name, so each slot's reference is unique."""
    affordance_groups = groups.of_kind("affordance")
    for group in affordance_groups:
        if group.capacity != 1:
            raise ValueError(
                f"The affordance group {group.name!r} has capacity {group.capacity}; several instances of one affordance are "
                "not built, so its slot would have no single owner"
            )
    return tuple(
        SlotBinding(slot_index=index, filler_kind="static", filler_ref=group.name, scope=None)
        for index, group in enumerate(affordance_groups)
    )


def group_affordances(affordances: AffordancesConfig, groups: GroupTable) -> tuple[AffordanceParamConfig, ...]:
    """Each affordance group's declared parameters, in table order. The group table says which
    affordances a level has; their parameters stay in the affordances declaration."""
    declared = {affordance.name: affordance for affordance in affordances.affordances}
    names = tuple(group.name for group in groups.of_kind("affordance"))
    if len(declared) != len(affordances.affordances) or set(names) != set(declared):
        raise ValueError(
            f"The group table's affordance groups {list(names)} are not the affordances declaration's "
            f"{[affordance.name for affordance in affordances.affordances]}; both must come from one level"
        )
    return tuple(declared[name] for name in names)


def structure_ref(region: GridRegion) -> str:
    """Identify the whole canonical region without storing the cell list in the token spec."""
    first = ",".join(str(axis) for axis in region[0])
    digest = hashlib.sha256(json.dumps(region, separators=(",", ":")).encode()).hexdigest()
    return f"region:{first}:{digest}"


def local_structure_ref(slot: int) -> str:
    """Only the visible order is stable. Never encode the unseen wall or its cells."""
    return f"local:{slot}"


def canonical_token_bindings(
    *,
    structure_regions: tuple[GridRegion | None, ...],
    groups: GroupTable,
    compiled_effect_catalog: EffectCatalog | None,
    vfs_variables: tuple[VariableDef, ...],
) -> tuple[tuple[TokenType, tuple[SlotBinding, ...]], ...]:
    """Derive every token type's complete slot bindings from persisted authorities.

    This is the single compiler/loader boundary for token capacity, binding order,
    references, and static signatures. Every count of instances comes from the level's group
    table. It never reads an existing ``TokenSpec``.
    """
    structure_bindings = tuple(
        SlotBinding(
            slot_index=index,
            filler_kind="static",
            filler_ref=structure_ref(region) if region is not None else local_structure_ref(index),
            scope=None,
        )
        for index, region in enumerate(structure_regions)
    )

    affordance_bindings = affordance_slot_bindings(groups)

    other_agents = agent_capacity(groups)
    if other_agents != 0:
        raise ValueError(
            f"The agent group {groups.agent.name!r} has capacity {groups.agent.capacity}, which needs {other_agents} `agent` "
            "token row(s) for the other agents of a world; those rows are not built"
        )

    item_bindings = tuple(
        SlotBinding(slot_index=index, filler_kind="dynamic", filler_ref=f"item:{index}", scope=None) for index in range(groups.rows("item"))
    )

    if compiled_effect_catalog is not None:
        declared_effect_count = len(compiled_effect_catalog.effects)
        max_active_effects = compiled_effect_catalog.max_active_effects
    else:
        declared_effect_count = 0
        max_active_effects = None
    expected_effect_capacity = effect_capacity(
        max_active_effects=max_active_effects, declared_effect_count=declared_effect_count, groups=groups
    )
    effect_refs = effect_slot_refs(max_active_effects=max_active_effects if declared_effect_count else None, groups=groups)
    if len(effect_refs) != expected_effect_capacity:
        raise ValueError(
            "Effect token slot layout disagrees with its declared capacity; canonical effect derivations must "
            "consume the same persisted budget and denominators"
        )
    effect_bindings = tuple(
        SlotBinding(slot_index=index, filler_kind="dynamic", filler_ref=ref, scope=None) for index, ref in enumerate(effect_refs)
    )

    by_type: Mapping[TokenType, tuple[SlotBinding, ...]] = {
        "self": (SlotBinding(slot_index=0, filler_kind="static", filler_ref="self", scope=None),),
        "affordance": affordance_bindings,
        "agent": (),
        "item": item_bindings,
        "effect": effect_bindings,
        "variable_element": variable_element_bindings(groups, vfs_variables),
        "structure": structure_bindings,
    }
    return tuple((type_name, by_type[type_name]) for type_name in TOKEN_TYPE_ROSTER)


def _fixed_payload(features: tuple[str, ...], values: Mapping[str, float]) -> tuple[float, ...]:
    payload = [0.0] * len(features)
    for feature, value in values.items():
        payload[features.index(feature)] = value
    return _float32_tuple(payload, field="Token fixed payload")


def _effect_declarations(compiled_effect_catalog: EffectCatalog | None) -> tuple[EffectDeclaration, ...]:
    """Catalogued effects in catalog-ordinal order, as token declarations."""
    if compiled_effect_catalog is None:
        return ()
    if len(compiled_effect_catalog.effects) > 2**24:
        raise ValueError("Effect catalog has more than 2**24 entries; float32 context indices would not remain exact")
    name_to_id = compiled_effect_catalog.effect_name_to_id
    if name_to_id is None:
        name_to_id = {}
    ordered_effects = sorted(compiled_effect_catalog.effects.values(), key=lambda effect: name_to_id[effect.id])
    return tuple(
        EffectDeclaration(id=effect.id, scope=effect.scope, duration=effect.duration, reapply_policy=effect.reapply_policy)
        for effect in ordered_effects
    )


def lower_token_contexts(
    *,
    position_rank: int,
    structure_regions: tuple[GridRegion | None, ...],
    affordances: AffordancesConfig,
    groups: GroupTable,
    compiled_effect_catalog: EffectCatalog | None,
    vfs_variables: tuple[VariableDef, ...],
) -> tuple[tuple[TokenType, tuple[tuple[float, ...], ...], tuple[TokenContext, ...]], ...]:
    """Derive each type's immutable fixed payload table from persisted declarations. The group
    table says which rows exist; ``affordances`` supplies each affordance group's parameters."""
    rank = require_position_rank(position_rank, substrate_type="compiled TokenSpec")
    schemas = payload_schemas(rank)
    rank_value = rank / max(rank, BASE_POSITION_WIDTH)
    rank_context = {"position_rank": rank_value}

    affordance_static_features = (
        tuple(f"interaction_type_{member}" for member in INTERACTION_TYPE_VOCABULARY) + AFFORDANCE_DURATION_FEATURES
    )
    affordance_contexts = tuple(
        _fixed_payload(
            schemas["affordance"], rank_context | dict(zip(affordance_static_features, affordance_signature(affordance), strict=True))
        )
        for affordance in group_affordances(affordances, groups)
    )

    # Geometry is observer-dependent. Fixed coordinates here would reveal hidden cells.
    structure_contexts = tuple(_fixed_payload(schemas["structure"], rank_context) for _ in structure_regions)

    item_payload = _fixed_payload(schemas["item"], rank_context)
    item_catalog = tuple(TokenContext(f"group:{name}", item_payload) for name in groups.catalog("item"))
    item_contexts: tuple[tuple[float, ...], ...] = ()
    if not item_catalog:
        item_contexts = (item_payload,) * groups.rows("item")

    _variable_bindings, variable_contexts = _variable_element_artifacts(groups, vfs_variables)

    effect_contexts = tuple(
        TokenContext(
            context_ref=f"effect:{effect.id}",
            fixed_payload=_fixed_payload(schemas["effect"], dict(zip(EFFECT_STATIC_FEATURES, effect_static_payload(effect), strict=True))),
        )
        for effect in _effect_declarations(compiled_effect_catalog)
    )

    by_type: Mapping[TokenType, tuple[tuple[tuple[float, ...], ...], tuple[TokenContext, ...]]] = {
        "self": ((_fixed_payload(schemas["self"], rank_context),), ()),
        "affordance": (affordance_contexts, ()),
        "agent": ((), ()),
        "item": (item_contexts, item_catalog),
        "effect": ((), effect_contexts),
        "variable_element": (variable_contexts, ()),
        "structure": (structure_contexts, ()),
    }
    return tuple((type_name, *by_type[type_name]) for type_name in TOKEN_TYPE_ROSTER)


# --------------------------------------------------------------------------- identity keys

OwnerKind = Literal["none", "group"]


@dataclass(frozen=True)
class IdentityKey:
    """The declared thing a token stands for, independent of its slot index.

    ``name`` is the variable id, affordance name or effect id, a blocked region's canonical
    reference, or ``""`` for ``self``. ``element`` is the element index of a tensor
    variable and 0 otherwise. An item-profile variable's rows share one key whatever their
    owner slot (the owner slot is a payload lane); an affordance-scope variable's row is owned
    by its affordance. ``label`` is how reports name the key; it takes no part in equality.
    """

    kind: IdentityKind
    name: str
    element: int
    owner_kind: OwnerKind
    owner: str
    label: str = dataclass_field(compare=False)

    def to_plain(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "name": self.name,
            "element": self.element,
            "owner_kind": self.owner_kind,
            "owner": self.owner,
            "label": self.label,
        }


def _ref_base_and_index(filler_ref: str) -> tuple[str, int | None]:
    """Split ``id`` or ``id[n]`` into the id and the bracketed integer (None without one)."""
    if filler_ref.endswith("]") and "[" in filler_ref:
        base, _, index = filler_ref[:-1].rpartition("[")
        return base, int(index)
    return filler_ref, None


def catalog_selected_types(spec: TokenSpec) -> frozenset[str]:
    """The token types whose rows name a catalog entry in a ``context_index`` lane: their slots
    are assigned at runtime, and what a slot holds is the catalog entry it selects."""
    return frozenset(schema.type_name for schema in spec.types if schema.uses_catalog)


def identity_keys(spec: TokenSpec) -> dict[str, tuple[IdentityKey, ...]]:
    """Each token type's identity keys: one per slot for a statically bound type, one per
    catalog entry for a catalog-selected type, none for the other dynamically bound
    types (their slots are assigned at runtime, and a slot is not an identity)."""
    affordance_names: tuple[str, ...] = ()
    affordance_type = spec.get_type("affordance")
    if affordance_type is not None:
        affordance_names = tuple(binding.filler_ref for binding in affordance_type.slot_bindings)
    catalog_selected = catalog_selected_types(spec)
    keys: dict[str, tuple[IdentityKey, ...]] = {}
    for token_type in spec.types:
        type_name = token_type.type_name
        if type_name in catalog_selected:
            keys[type_name] = tuple(_catalog_identity_key(type_name, context) for context in token_type.catalog_contexts)
            continue
        if type_name == "agent":
            # The type-level builder can bind other instances to a group. Never
            # give an arena address an identity merely because of its spelling.
            names = [
                binding.filler_ref.removeprefix("group:") for binding in token_type.slot_bindings if binding.filler_ref.startswith("group:")
            ]
            if names and (len(names) != token_type.capacity or not all(names)):
                raise ValueError("Agent bindings must identify a group for every other instance or for none")
            keys[type_name] = tuple(IdentityKey("group", name, 0, "none", "", name) for name in names)
            continue
        if TOKEN_TYPE_FILLER_KIND[type_name] == "dynamic":
            keys[type_name] = ()
            continue
        keys[type_name] = tuple(_slot_identity_key(type_name, binding, affordance_names) for binding in token_type.slot_bindings)
    return keys


def _catalog_identity_key(type_name: str, context: TokenContext) -> IdentityKey:
    policy = _CATALOG_POLICIES.get(type_name)
    if policy is None:
        raise ValueError(f"Token type {type_name!r} has no catalog identity key")
    name = context.context_ref.removeprefix(f"{policy.kind}:")
    return IdentityKey(policy.kind, name, 0, "none", "", name)


def _slot_identity_key(type_name: str, binding: SlotBinding, affordance_names: tuple[str, ...]) -> IdentityKey:
    ref = binding.filler_ref
    if type_name == "self":
        return IdentityKey("self", "", 0, "none", "", "self")
    if type_name == "affordance":
        return IdentityKey("group", ref, 0, "none", "", ref)
    if type_name == "structure":
        if ref == local_structure_ref(binding.slot_index):
            return IdentityKey("structure", ref, 0, "none", "", f"visible fragment {binding.slot_index}")
        region = ref.removeprefix("region:")
        first, _, digest = region.partition(":")
        return IdentityKey("structure", region, 0, "none", "", f"region {first} [{digest[:12]}]")
    if type_name != "variable_element":
        raise ValueError(f"Token type {type_name!r} has no static identity key")
    base, index = _ref_base_and_index(ref)
    if binding.scope is VariableScope.ITEM:
        profile, _, name = base.partition(".")
        return IdentityKey("variable", name, 0, "group", profile, f"{profile}:{name}")
    if binding.scope is VariableScope.AGENT and "." in base:
        owner, _, member = base.partition(".")
        return IdentityKey("variable", member, index if index is not None else 0, "group", owner, f"{owner}:{member}")
    if binding.scope is VariableScope.AFFORDANCE:
        assert index is not None
        owner = affordance_names[index]
        return IdentityKey("variable", base, 0, "group", owner, f"{base}@{owner}")
    if index is None:
        return IdentityKey("variable", base, 0, "none", "", base)
    return IdentityKey("variable", base, index, "none", "", ref)


def identity_table_types(spec: TokenSpec) -> tuple[str, ...]:
    """The token types that ``slot_identity: learned`` gives a learned embedding table, in roster
    order: every statically bound type the level publishes, and every catalog-selected type with a
    catalog. Any other dynamically bound type's slots are assigned at runtime and get none."""
    keys = identity_keys(spec)
    return tuple(t.type_name for t in spec.types if t.capacity > 0 and keys[t.type_name])


def identity_table_keys(spec: TokenSpec) -> dict[str, tuple[IdentityKey, ...]]:
    """Each tabled type's table rows: its distinct identity keys in first-slot order. Rows of one
    item-profile variable share a key, so they share a row whatever their owner slot."""
    keys = identity_keys(spec)
    return {type_name: tuple(dict.fromkeys(keys[type_name])) for type_name in identity_table_types(spec)}


def published_trait_names(spec: TokenSpec) -> dict[str, tuple[str, ...]]:
    """Per published token type that carries traits, the trait names it has a learned vector for."""
    published = {t.type_name for t in spec.types if t.capacity > 0}
    return {type_name: tuple(traits.names) for type_name, traits in spec.traits.items() if type_name in published}


def slot_key_rows(spec: TokenSpec) -> dict[str, tuple[int, ...]]:
    """For each tabled, statically bound type, the table row each slot reads. A catalog-selected
    type has none: its row is the catalog entry the slot's ``context_index`` selects."""
    keys = identity_keys(spec)
    catalog_selected = catalog_selected_types(spec)
    rows: dict[str, tuple[int, ...]] = {}
    for type_name, table in identity_table_keys(spec).items():
        if type_name in catalog_selected:
            continue
        index = {key: row for row, key in enumerate(table)}
        rows[type_name] = tuple(index[key] for key in keys[type_name])
    return rows


DegradationKind = Literal["sums_only", "history_only"]


_JOINED_SUM_WARNINGS = {
    "variable_element": (
        "degraded: linear rows under mean sum variable_element values. With item_join: members, "
        "item member values also weight their own projections, so some swaps are distinguishable"
    ),
    "item": (
        "degraded: linear rows under mean pool item positions and group identities separately "
        "from the weighted values added by item_join: members"
    ),
}


@dataclass(frozen=True)
class BindingDegradation:
    """A brain that compiles on this level but cannot bind what it reads.

    ``sums_only``: a linear row encoder under mean averages present tokens. A member join
    can weight contributions before that average. ``history_only``: a recurrent set
    encoder under ``slot_identity: none`` needs history when the visible features of these
    declarations coincide. ``members`` are rendered declaration names, sorted."""

    kind: DegradationKind
    token_type: str
    members: tuple[str, ...]
    # Recomputed from the brain and catalog on reload. Only the diagnostics depend on these.
    joined_item_members: bool
    has_duration_expression: bool = False

    def __post_init__(self) -> None:
        if self.kind not in get_args(DegradationKind):
            raise ValueError(f"BindingDegradation kind must be one of {get_args(DegradationKind)}, got {self.kind!r}")
        if self.token_type not in TOKEN_TYPE_ROSTER:
            raise ValueError(f"BindingDegradation token_type {self.token_type!r} is not in the roster {TOKEN_TYPE_ROSTER}")
        object.__setattr__(self, "members", tuple(self.members))
        if list(self.members) != sorted(self.members):
            raise ValueError(f"BindingDegradation members must be sorted, got {self.members!r}")

    @property
    def line(self) -> str:
        """The one line every record of a degraded run carries."""
        if self.kind == "sums_only":
            if self.joined_item_members and self.token_type in _JOINED_SUM_WARNINGS:
                return _JOINED_SUM_WARNINGS[self.token_type]
            return (
                "degraded: a linear row encoder under aggregator mean reads sums: it cannot tell which "
                f"{self.token_type} token holds which value"
            )
        if self.has_duration_expression:
            return (
                f"degraded: a recurrent set encoder under slot_identity none needs history to distinguish effects "
                f"{', '.join(self.members)} when their timers match"
            )
        return (
            f"degraded: a recurrent set encoder under slot_identity none can tell {self.token_type} "
            f"{', '.join(self.members)} apart only from history"
        )

    def to_plain(self) -> dict[str, object]:
        return {"kind": self.kind, "token_type": self.token_type, "members": list(self.members)}


def degraded_lines(degradations: Iterable[BindingDegradation]) -> tuple[str, ...]:
    """The rendered ``degraded:`` lines of a level, in its degradations' order."""
    return tuple(degradation.line for degradation in degradations)


# --------------------------------------------------------------------------- census advisory


def mean_census_advisory(spec: TokenSpec, *, aggregator: str) -> str | None:
    """Spec §2: compiling ``{type: mean}`` against a census where any single type exceeds
    MEAN_CENSUS_ADVISORY tokens returns a loud advisory naming the counts; None otherwise."""
    if aggregator != "mean":
        return None
    over = {name: count for name, count in spec.census.items() if count > MEAN_CENSUS_ADVISORY}
    if not over:
        return None
    counts = ", ".join(f"{name}={count}" for name, count in over.items())
    return (
        f"Token census advisory: aggregator 'mean' with type count(s) above {MEAN_CENSUS_ADVISORY} — {counts}. "
        "Mean pooling dilutes each token's contribution as the set grows; past this regime prefer "
        "`{type: attention}` (spec §4 regime guidance). Full census: " + ", ".join(f"{name}={count}" for name, count in spec.census.items())
    )


__all__ = [
    "AFFORDANCE_DURATION_FEATURES",
    "AFFORDANCE_SIGNATURE_WIDTH",
    "BOUNDS_FEATURES",
    "DESCRIPTOR_BLOCK_FEATURES",
    "DESCRIPTOR_BLOCK_WIDTH",
    "DTYPE_FLAG_WIDTH",
    "EFFECT_STATIC_FEATURES",
    "ENCODING_VERSION",
    "LIFETIME_ONE_HOT_WIDTH",
    "BASE_POSITION_WIDTH",
    "MEAN_CENSUS_ADVISORY",
    "NORMALIZATION_KIND_ONE_HOT_WIDTH",
    "NORMALIZATION_PARAM_VECTOR_WIDTH",
    "OWNER_SLOT_COORDINATE_WIDTH",
    "PAYLOAD_SCHEMAS",
    "payload_schemas",
    "REAPPLY_POLICY_VOCABULARY",
    "RESERVED_TOKEN_TYPE_NAMES",
    "SCOPE_ONE_HOT_WIDTH",
    "SEMANTIC_TYPE_ONE_HOT_WIDTH",
    "TOKEN_TYPE_FILLER_KIND",
    "TOKEN_TYPE_ROSTER",
    "TOKEN_TRANSPORT_VERSION",
    "VALUE_BLOCK_WIDTH",
    "VARIABLE_TYPE_VOCABULARY",
    "CompactTokenLayout",
    "CompactTokenTypeLayout",
    "EffectDeclaration",
    "ExposedVariable",
    "SlotBinding",
    "TokenContext",
    "BindingDegradation",
    "IdentityKey",
    "TokenIdentity",
    "TokenSpec",
    "TokenSpecRefusalError",
    "TokenSubject",
    "TokenType",
    "TokenTypeSchema",
    "affordance_rows",
    "affordance_slot_bindings",
    "affordance_signature",
    "bounds_vector",
    "agent_capacity",
    "build_token_type",
    "canonical_token_bindings",
    "describe_variable",
    "effect_capacity",
    "effect_slot_refs",
    "effect_static_payload",
    "encode_effect_duration",
    "element_coordinate_block",
    "encode_bound",
    "exposed_variable_declarations",
    "group_affordances",
    "degraded_lines",
    "identity_keys",
    "trait_entity",
    "type_traits",
    "DeclaredTraits",
    "TypeTraits",
    "TRAIT_FAMILIES",
    "identity_table_keys",
    "identity_table_types",
    "slot_key_rows",
    "catalog_selected_types",
    "mean_census_advisory",
    "normalization_param_vector",
    "normalize_declared_scalar",
    "normalized_slot",
    "position_features",
    "require_exposure_normalization",
    "require_position_rank",
    "saturate",
    "saturate_signed",
    "self_capacity",
    "static_payload_signature",
    "structure_ref",
    "local_structure_ref",
    "token_identities",
    "twin_groups",
    "value_block_width_used",
    "variable_element_capacity",
    "variable_element_bindings",
]
