"""Static, source-located level findings shared by the editor, CLI, checker and trainer."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from townlet.config.variables_config import VariableBody
from townlet.universe.compilers.observation import AliasedItemTypesReport, aliased_item_types, declared_traits
from townlet.universe.dto.token_spec import token_identities
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationMessage
from townlet.universe.families import WORLD_VARIABLES
from townlet.vfs.collections import CollectionLayout
from townlet.vfs.limits import MAX_TENSOR_ELEMENTS

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.source_map import SourceMap


@dataclass(frozen=True)
class CheckSaturation:
    field_path: str
    variable: str
    normalized: tuple[float, float]
    bounds: tuple[float, float]


def _observation_sources(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> Iterator[tuple[str, str, VariableBody]]:
    # Keep the effective index for source lookup. The mark retains the file-local index.
    for i, variable in enumerate(WORLD_VARIABLES.read(universe.family_values).declarations):
        yield f"variables:declarations[{i}]", variable.id, variable
    deployed = set(level.settings.enabled_affordances)
    for i, group in enumerate(universe.groups.groups):
        if group.kind == "affordance" and group.name not in deployed:
            continue
        for j, member in enumerate(group.members):
            if isinstance(member, VariableBody):
                name = member.id
                if group.kind != "agent":
                    name = f"{group.name}.{name}"
                yield f"groups:groups[{i}].members[{j}]", name, member


def saturating_observations(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> tuple[CheckSaturation, ...]:
    """Exposed bounded variables whose clipped normalization range is narrower than their bounds."""
    found: list[CheckSaturation] = []
    for path, name, variable in _observation_sources(universe, level):
        spec = variable.normalization
        if "agent" not in variable.exposed_to or variable.bounds is None or spec is None:
            continue
        if spec.kind not in ("minmax", "log_scaled") or not spec.clip:
            continue
        if not isinstance(spec.min, (int, float)) or not isinstance(spec.max, (int, float)):
            continue
        low, high = variable.bounds
        if spec.min > low or spec.max < high:
            found.append(CheckSaturation(path, name, (float(spec.min), float(spec.max)), (float(low), float(high))))
    return tuple(found)


def aliased_groups(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> tuple[AliasedItemTypesReport, ...]:
    """Catalogued item types that act differently and that the level's brain observes as the same."""
    items = level.interactions.items
    if items is None:
        return ()
    groups = universe.group_table(level.level_name)
    identities = token_identities(
        affordances=level.affordances,
        groups=groups,
        enabled_affordances=level.settings.enabled_affordances,
        position_rank=level.token_spec.position_rank,
        compiled_effect_catalog=universe.compiled_effect_catalog,
        vfs_variables=level.vfs_variables,
        traits=declared_traits(universe.declared_variables, universe.declared_effects, level.affordances, universe.groups),
    )
    return aliased_item_types(groups, items.item_types, level.brain, identities)


def _resource_estimate(level: CompiledUniverse.LevelMetadata) -> str:
    """Count payloads, without assuming a particular device, memory allocator or training outcome."""
    spec = level.token_spec
    worlds = level.run.identity.worlds
    capacity = level.learner.replay.capacity
    census = spec.census
    largest = max(census, key=census.__getitem__)
    row_bytes = spec.total_dims * 4
    text = (
        f"Largest roster by count is {largest} ({census[largest]} {'slot' if census[largest] == 1 else 'slots'}). "
        f"{worlds} {'world' if worlds == 1 else 'worlds'} × {spec.total_dims} compact float32 values × 4 bytes = "
        f"{worlds * row_bytes} bytes per observation batch. At {capacity} {'transition' if capacity == 1 else 'transitions'}, "
        f"current and next observations alone use {capacity * 2 * row_bytes} bytes of replay payload."
    )
    table = level.group_table
    if table.collections:
        layout = CollectionLayout(table.collections)
        _, pairs, width = layout.shape(worlds=worlds, arena_capacity=table.arena_rows)
        text += f" Collection storage uses {worlds} × {pairs} × {width} = {worlds * pairs * width} elements (limit {MAX_TENSOR_ELEMENTS})."
    return text


def level_advisories(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata, sources: SourceMap) -> Iterator[CompilationMessage]:
    """Render the same facts for a recorded artifact or a freshly selected launch view."""
    name = level.level_name

    def message(code: ErrorCode, text: str, key: str) -> CompilationMessage:
        origin = sources.lookup_origin(key)
        if origin is None:
            raise ValueError(f"Missing declaration origin for {key}")
        # The merged index selects the source mark. Editors need the index in that file.
        family, _, _ = key.partition(":")
        return CompilationMessage(code, f"[{name}] {text}", origin.location, field_path=f"{family}:{origin.pointer}", column=origin.column)

    prefix = f"levels/{name}/"
    encoder = f"{prefix}brain:encoder"
    for note in level.token_advisories:
        yield message(ErrorCode.TOKEN_CENSUS, note, f"{encoder}.aggregator.type")
    for degradation in level.binding_degradations:
        field = "slot_identity"
        if degradation.kind == "sums_only":
            field = "row_encoder.mode"
        yield message(ErrorCode.TOKEN_BINDING_DEGRADED, degradation.line, f"{encoder}.{field}")
    for saturation in saturating_observations(universe, level):
        low, high = saturation.normalized
        bound_low, bound_high = saturation.bounds
        for edge, clipped, start, end in (
            ("min", low > bound_low, bound_low, low),
            ("max", high < bound_high, high, bound_high),
        ):
            if clipped:
                yield message(
                    ErrorCode.OBSERVATION_CLIPPED,
                    f"{saturation.variable} publishes the same observation from {start:g} to {end:g}. "
                    f"The clipped range is [{low:g}, {high:g}] and the declared bounds are [{bound_low:g}, {bound_high:g}].",
                    f"{saturation.field_path}.normalization.{edge}",
                )
    aliases = aliased_groups(universe, level)
    if aliases:
        catalog = universe.items_catalog
        assert catalog is not None
        keys = {item.id: f"items:item_types[{i}].id" for i, item in enumerate(catalog.item_types)}
        for report in aliases:
            first, second = report.types
            yield message(
                ErrorCode.ITEM_TYPES_ALIASED,
                f"{report.text} See also {second} at {sources.lookup(keys[second])}.",
                keys[first],
            )
    yield message(ErrorCode.RESOURCE_ESTIMATE, _resource_estimate(level), f"{prefix}learner:replay.capacity")
