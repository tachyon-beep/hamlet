"""Shared variable declarations for world state and group members."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, TypeGuard

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StrictInt, ValidationError, ValidationInfo, field_validator, model_validator

from townlet.config.errors import DuplicateIdentifierError
from townlet.config.trait_roles import TraitRoles
from townlet.vfs.access_policy import validate_static_access
from townlet.vfs.schema import Bounds, NormalizationSpec, VariableScope, VariableType, check_bounds, variable_element_shape
from townlet.vfs.semantic_type import SemanticType
from townlet.world.expression.references import (
    BATCH_ROW_REFERENCE_TYPES,
    EXPRESSION_KEYWORDS,
    IDENTIFIER_GRAMMAR,
    REFERENCE_TYPES,
    RESERVED_NAMES,
    is_identifier,
)
from townlet.world.expression.types import is_int64_literal

VariableLifetime = Literal["tick", "episode", "persistent"]
# A reference whose target row is episode state: reset() rebuilds what the row holds, so a
# persistent reference would dangle into the next episode. Each names why.
_EPISODE_ROW_REFERENCES: dict[str, str] = {
    "item_ref": (
        "item rows are episode-lifetime: reset() clears the item arena and respawns into the same rows, "
        "so it would name whatever item the next episode puts there"
    ),
    "effect_ref": (
        "effect rows are episode-lifetime: reset() clears every active effect and the next episode's spawns reuse the same rows"
    ),
    "affordance_ref": (
        "what an affordance row holds is episode state: reset() re-places the affordances and clears every occupancy claim on them"
    ),
}
_TENSOR_TYPES = frozenset({"tensor1d", "tensor2d", "tensor3d", "tensorNd"})
_INTEGER_VECTOR_TYPES = frozenset({"vec2i", "vec3i", "vecNi"})


def is_item_profile_name(value: object) -> TypeGuard[str]:
    """Discovery and validation must agree on which names can qualify an item variable."""
    return isinstance(value, str) and bool(value) and not any(char in value for char in ".[]")


def _item_profile_error(model: BaseModel, path: tuple[str | int, ...], value: str | None, message: str) -> ValidationError:
    """Locate a cross-field or catalog error at the authored binding, including in a merged fragment."""
    return ValidationError.from_exception_data(
        type(model).__name__,
        [{"type": "value_error", "loc": (*path, "item_profile"), "input": value, "ctx": {"error": ValueError(message)}}],
    )


class VariableBody(BaseModel):
    """Authored state semantics, independent of file and compiler subsystem."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    type: VariableType
    lifetime: VariableLifetime
    readable_by: list[Literal["engine", "agent"]] = Field(json_schema_extra={"identity_unordered": True})
    writable_by: list[Literal["engine"]] = Field(json_schema_extra={"identity_unordered": True})
    exposed_to: list[Literal["agent"]] = Field(json_schema_extra={"identity_unordered": True})
    # None represents an inapplicable field. Authored nulls are rejected below.
    semantic_type: Annotated[SemanticType | None, Field(exclude_if=lambda value: value is None)] = None
    dims: StrictInt | None = None
    shape: list[StrictInt] | None = None
    initial_value: Any = None
    initial_value_mode: Literal["zeros", "ones", "eye", "random_normal", "random_uniform"] | None = None
    initial_value_params: dict[str, Any] | None = None
    expression: str | None = Field(description="Expression to recompute, or null for stored state.")
    normalization: NormalizationSpec | None = None
    bounds: Bounds | None = Field(
        description=(
            "Inclusive [low, high] value bounds, or null for an unbounded variable. Required on every declaration. "
            "A bounded variable is clamped to them; fraction(x) scales by them."
        )
    )
    description: Annotated[str | None, Field(json_schema_extra={"identity": False})] = None

    @field_validator("semantic_type")
    @classmethod
    def validate_semantic_type(cls, value: SemanticType | None, info: ValidationInfo) -> SemanticType:
        # The validator runs only on authored keys, including explicit null.
        if info.data.get("exposed_to") == []:
            raise ValueError("Omit semantic_type on hidden variables. Only exposed variables publish a semantic type.")
        if value is None:
            raise ValueError("An exposed variable must declare semantic_type")
        return value

    def bind(self, scope: VariableScope, group: str | None) -> VariableDeclaration:
        """Validate storage-dependent rules once the enclosing declaration is known."""
        fields = self.model_dump(exclude_unset=True)
        if group is not None:
            fields["item_profile"] = group
        return VariableDeclaration.model_validate({**fields, "scope": scope})


class VariableDeclaration(VariableBody):
    """A variable bound to its engine storage. Scope is derived solely from containment."""

    scope: VariableScope
    item_profile: Annotated[str | None, Field(validate_default=True, exclude_if=lambda value: value is None)] = None

    @field_validator("item_profile")
    @classmethod
    def validate_item_profile(cls, value: str | None, info: ValidationInfo) -> str | None:
        if info.data.get("scope") == VariableScope.ITEM and not is_item_profile_name(value):
            raise ValueError("Item variables require the name of their item group")
        return value

    @model_validator(mode="after")
    def validate_contract(self) -> VariableDeclaration:
        validate_static_access(self.id, self.readable_by, self.writable_by, self.exposed_to)
        if not is_identifier(self.id):
            # One grammar: the expression lexer's identifier rule and keyword table. A dotted
            # name is a qualified reference ('item.<name>'), `true`/`false`
            # are the literals, `and`/`or`/`not`/`if`/`then`/`else` the operators; anything
            # else could never be read.
            raise ValueError(
                f"Variable id '{self.id}' is not an expression identifier ({IDENTIFIER_GRAMMAR}, not a keyword: "
                f"{', '.join(sorted(EXPRESSION_KEYWORDS))}); no expression could reference it. Choose another id."
            )
        if self.scope != VariableScope.ITEM and self.id in RESERVED_NAMES:
            raise ValueError(
                f"Variable id '{self.id}' is reserved: the engine or an effect pipeline binds it by bare name "
                f"(reserved: {', '.join(sorted(RESERVED_NAMES))}). Choose another id."
            )
        has_literal = "initial_value" in self.model_fields_set
        has_mode = self.initial_value_mode is not None
        if has_literal == has_mode:
            raise ValueError(f"Variable '{self.id}' must declare exactly one initial_value or initial_value_mode")
        if self.initial_value_params is not None and not has_mode:
            raise ValueError(f"Variable '{self.id}' initial_value_params requires initial_value_mode")
        if self.expression is not None:
            if self.scope not in {VariableScope.GLOBAL, VariableScope.AGENT}:
                raise ValueError(f"Variable '{self.id}' expression execution supports global and agent scopes only")
            if has_mode:
                raise ValueError(f"Variable '{self.id}' expression requires literal initial_value, not initial_value_mode")
        if self.scope == VariableScope.ITEM:
            if self.type not in {"scalar", "bool", *REFERENCE_TYPES}:
                raise ValueError(f"Item variable '{self.id}' type has no supported scalar item-arena storage")
            if self.lifetime != "episode":
                raise ValueError(f"Item variable '{self.id}' lifetime must be episode")
        elif "item_profile" in self.model_fields_set:
            raise _item_profile_error(self, (), self.item_profile, f"Variable '{self.id}' item_profile is only meaningful for item scope")
        if self.lifetime == "persistent" and self.type in _EPISODE_ROW_REFERENCES:
            raise ValueError(
                f"Variable '{self.id}' is an {self.type} with lifetime persistent, but {_EPISODE_ROW_REFERENCES[self.type]}, "
                "so a carried reference would name something the next episode never gave it. Declare it lifetime: episode."
            )
        self._validate_bounds()
        if bool(self.exposed_to) != (self.normalization is not None):
            raise ValueError(f"Variable '{self.id}' normalization is required exactly when exposed_to is nonempty")
        if self.exposed_to and self.semantic_type is None:
            raise ValueError(f"Exposed variable '{self.id}' must declare semantic_type")
        if self.exposed_to and self.scope == VariableScope.AFFORDANCE and self.type != "scalar":
            raise ValueError(
                f"Variable '{self.id}' is an exposed affordance-scope {self.type}; an affordance-scope variable publishes "
                "one scalar row per affordance, so only type scalar can be exposed"
            )
        if self.exposed_to and self.type == "int":
            assert self.normalization is not None
            self.normalization.integer_period()
        if self.exposed_to and self.scope != VariableScope.ITEM and self.type in {"bool", *_INTEGER_VECTOR_TYPES, *REFERENCE_TYPES}:
            raise ValueError(
                f"Variable '{self.id}' registry observation publisher requires float32 storage; type '{self.type}' is unsupported"
            )
        if self.type in _TENSOR_TYPES:
            if not self.shape or any(isinstance(axis, bool) or axis <= 0 for axis in self.shape):
                raise ValueError(f"Variable '{self.id}' tensor requires a positive shape")
            ranks = {"tensor1d": 1, "tensor2d": 2, "tensor3d": 3}
            if self.type in ranks and len(self.shape) != ranks[self.type]:
                raise ValueError(f"Variable '{self.id}' tensor shape has the wrong rank")
            if self.dims is not None:
                raise ValueError(f"Variable '{self.id}' tensor uses shape, not dims")
        elif self.shape is not None:
            raise ValueError(f"Variable '{self.id}' shape is only meaningful for tensor types")
        if self.type in {"vecNi", "vecNf"}:
            if self.dims is None or self.dims <= 0:
                raise ValueError(f"Variable '{self.id}' requires dims")
        elif self.dims is not None:
            raise ValueError(f"Variable '{self.id}' does not use dims")
        if has_mode:
            if self.type not in _TENSOR_TYPES:
                raise ValueError(f"Variable '{self.id}' initial_value_mode requires tensor storage")
            assert self.shape is not None
            if self.initial_value_mode == "eye" and (len(self.shape) != 2 or self.shape[0] != self.shape[1]):
                raise ValueError(f"Variable '{self.id}' eye initialization requires square 2D shape")
            if self.initial_value_mode in {"random_normal", "random_uniform"}:
                if self.exposed_to:
                    raise ValueError(f"Variable '{self.id}' random initialization has no exact exposed initial value")
                if self.initial_value_mode == "random_normal":
                    required = {"mean", "std"}
                else:
                    required = {"low", "high"}
                if set(self.initial_value_params or {}) != required:
                    raise ValueError(f"Variable '{self.id}' random initializer requires explicit {sorted(required)} parameters")
                assert self.initial_value_params is not None
                if any(
                    isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
                    for value in self.initial_value_params.values()
                ):
                    raise ValueError(f"Variable '{self.id}' random initializer parameters must be finite numbers")
                if self.initial_value_mode == "random_normal" and self.initial_value_params["std"] < 0:
                    raise ValueError(f"Variable '{self.id}' random initializer std must be nonnegative")
                if self.initial_value_mode == "random_uniform" and self.initial_value_params["low"] > self.initial_value_params["high"]:
                    raise ValueError(f"Variable '{self.id}' random initializer requires low <= high")
            elif self.initial_value_params is not None:
                raise ValueError(f"Variable '{self.id}' deterministic initialization accepts no initial_value_params")
        else:
            self._validate_literal()
            # One value per declared type: `1` and `1.0` on a scalar are one world, so they
            # are one identity in every hash that reads the declaration.
            self.initial_value = self._typed_literal(self.initial_value)
        return self

    def _typed_literal(self, value: Any) -> Any:
        """A validated literal in its declared type: floats for scalars, float vectors and tensors;
        ints for integer scalars, integer vectors and references; booleans and null unchanged."""
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, dict):
            return {affordance: float(entry) for affordance, entry in value.items()}
        if isinstance(value, list):
            return [self._typed_literal(child) for child in value]
        if self.type == "int" or self.type in REFERENCE_TYPES or self.type in _INTEGER_VECTOR_TYPES:
            return int(value)
        return float(value)

    def _validate_bounds(self) -> None:
        """Bounds are an ordered, finite pair on a stored numeric scalar of any scope, with the initial value inside them."""
        if self.bounds is None:
            return
        if self.type == "int":
            raise ValueError(f"Variable '{self.id}' stores an exact int64. Declared bounds use float32. Write 'bounds: null'.")
        if self.type != "scalar":
            raise ValueError(f"Variable '{self.id}' of type '{self.type}' declares bounds; only a numeric scalar can be bounded")
        if self.expression is not None:
            raise ValueError(
                f"Variable '{self.id}' is an expression variable and declares bounds; an expression's value is recomputed, "
                "never clamped. Declare bounds: null, or clamp inside the expression."
            )
        check_bounds(self.id, self.bounds)
        low, high = self.bounds
        if self.initial_value_mode is not None:
            raise ValueError(f"Variable '{self.id}' is bounded and needs a literal initial_value inside its bounds")
        # An affordance-scope variable may declare one initial value per affordance; each lies inside the bounds.
        initial = self.initial_value
        if isinstance(initial, dict):
            for affordance, value in initial.items():
                self._require_inside_bounds(value, f" for affordance '{affordance}'")
        else:
            self._require_inside_bounds(initial, "")

    def _require_inside_bounds(self, value: Any, where: str) -> None:
        assert self.bounds is not None
        low, high = self.bounds
        if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
            raise ValueError(f"Variable '{self.id}' initial_value{where} {value!r} lies outside its bounds [{low}, {high}]")
        # The value is stored in float32: an initial strictly inside the bounds must stay inside there,
        # or a condition on the bound (a terminal, a guard) reads a different world at reset.
        value32, low32, high32 = (float(np.float32(x)) for x in (value, low, high))
        if low < value < high and not low32 < value32 < high32:
            raise ValueError(
                f"Variable '{self.id}' initial_value{where} {value!r} lies strictly inside its bounds [{low}, {high}] "
                f"but collapses onto a bound in float32 storage ({value32!r})"
            )

    def _validate_literal(self) -> None:
        value = self.initial_value
        if self.type == "int":
            if not is_int64_literal(value):
                raise ValueError(f"Variable '{self.id}' initial_value must be an int64 integer literal")
            return
        if isinstance(value, dict):
            self._validate_per_affordance_literal(value)
            return
        if value is None:
            if self.type not in REFERENCE_TYPES:
                raise ValueError(f"Variable '{self.id}' null initial_value is only valid for an unbound reference")
            return
        if self.type == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"Variable '{self.id}' bool initial_value must be boolean")
            return
        if self.type == "scalar" or self.type in REFERENCE_TYPES:
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError(f"Variable '{self.id}' initial_value must be a finite number")
            if self.type in REFERENCE_TYPES and (int(value) != value or value < -1):
                raise ValueError(f"Variable '{self.id}' reference initial_value must be an integer >= -1 or null")
            if self.type in BATCH_ROW_REFERENCE_TYPES and value != -1:
                raise ValueError(
                    f"Variable '{self.id}' {self.type} initial_value {value} names one fixed batch row, but the initial "
                    "value is every world's: the batch is independent worlds (S1), so in every other world it would "
                    "name another world's entity. Declare it null (or -1) and bind it at runtime."
                )
            return

        def check_shape(payload: Any, axes: tuple[int, ...]) -> None:
            if not axes:
                if isinstance(payload, bool) or not isinstance(payload, int | float) or not math.isfinite(payload):
                    raise ValueError(f"Variable '{self.id}' initial_value contains a nonfinite or nonnumeric element")
                if self.type in _INTEGER_VECTOR_TYPES and int(payload) != payload:
                    raise ValueError(f"Variable '{self.id}' integer vector initial_value contains a noninteger element")
                return
            if not isinstance(payload, list) or len(payload) != axes[0]:
                raise ValueError(f"Variable '{self.id}' initial_value must match its declared shape")
            for child in payload:
                check_shape(child, axes[1:])

        check_shape(value, variable_element_shape(self))

    def _validate_per_affordance_literal(self, value: dict[Any, Any]) -> None:
        """A mapping initial value: one declared starting value per affordance, keyed by affordance name.

        Which keys a level needs is a cross-family fact (the level's affordances and its
        deployment); the compiler checks it. Here only the shape of the mapping is checked."""
        if self.scope != VariableScope.AFFORDANCE or self.type != "scalar":
            raise ValueError(
                f"Variable '{self.id}' initial_value is a mapping, which declares one value per affordance; only an "
                f"affordance-scope scalar takes one (this is a {self.scope.value}-scope {self.type})"
            )
        if not value:
            raise ValueError(f"Variable '{self.id}' per-affordance initial_value must name at least one affordance")
        for key, entry in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"Variable '{self.id}' per-affordance initial_value keys must be affordance names; got {key!r}")
            if isinstance(entry, bool) or not isinstance(entry, int | float) or not math.isfinite(entry):
                raise ValueError(f"Variable '{self.id}' initial_value for affordance '{key}' must be a finite number; got {entry!r}")


class VariablesConfig(BaseModel):
    """Storage roster of world variables and group members, with one profile per item group."""

    model_config = ConfigDict(extra="forbid")
    version: Literal["1.0"]
    item_profiles: list[str] = Field(json_schema_extra={"identity_unordered": True})
    # Declaration order is semantic (it orders the agent state roster and the meters), so it is identity.
    declarations: list[VariableDeclaration]
    # Named roles, each listing the variables that play it. Required: `{}` when the pack names none.
    traits: TraitRoles
    _authored_sites: dict[int, str] = PrivateAttr()

    def model_post_init(self, context: Any) -> None:
        self._authored_sites = {i: f"variables:declarations[{i}].expression" for i in range(len(self.declarations))}

    def expression_site(self, index: int) -> str:
        """Registry order can differ from the declaration's family and position."""
        return self._authored_sites[index]

    @property
    def storage_profile_count(self) -> int:
        """Each item type has a profile. Global and agent profiles require at least one variable."""
        return len(self.item_profiles) + sum(any(v.scope == scope for v in self.declarations) for scope in ("global", "agent"))

    def bind_sites(self, sites: dict[int, str]) -> None:
        self._authored_sites = dict(sites)

    @model_validator(mode="after")
    def validate_roster(self) -> VariablesConfig:
        if len(set(self.item_profiles)) != len(self.item_profiles):
            raise DuplicateIdentifierError("Duplicate item profile identifiers")
        if any(not is_item_profile_name(name) for name in self.item_profiles):
            raise ValueError("Item profile identifiers must be nonempty and contain no element separators")
        seen: set[tuple[str | None, str]] = set()
        for index, variable in enumerate(self.declarations):
            identity = (variable.item_profile if variable.scope == VariableScope.ITEM else None, variable.id)
            if identity in seen:
                raise DuplicateIdentifierError(f"Duplicate variable identifier {identity}")
            seen.add(identity)
            if variable.scope == VariableScope.ITEM and variable.item_profile not in self.item_profiles:
                raise _item_profile_error(
                    self,
                    ("declarations", index),
                    variable.item_profile,
                    f"Variable '{variable.id}' uses unknown item profile '{variable.item_profile}'. "
                    f"Available item groups: {sorted(self.item_profiles)}",
                )
        return self

    def for_scope(self, scope: VariableScope) -> tuple[VariableDeclaration, ...]:
        return tuple(variable for variable in self.declarations if variable.scope == scope)

    def for_item_profile(self, profile: str) -> tuple[VariableDeclaration, ...]:
        return tuple(
            variable for variable in self.declarations if variable.scope == VariableScope.ITEM and variable.item_profile == profile
        )
