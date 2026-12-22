"""Live compact token observation assembly for :class:`VectorizedHamletEnv`.

The environment exposes only the compiled compact ``TokenSpec`` serialization. Each
tick is assembled from dynamic publisher lanes; immutable contexts are attached later
at the network boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from townlet.environment.token_publishers import (
    AffordanceTokenPublisher,
    AffordanceVariableElementPublisher,
    AgentTokenPublisher,
    EffectTokenPublisher,
    ItemArenaVariableElementPublisher,
    ItemStateSlotDeclaration,
    ItemTokenPublisher,
    RegistryVariableElementPublisher,
    SelfTokenPublisher,
    StructureTokenPublisher,
    TokenPublishContext,
    TokenTypePublisher,
    parse_filler_ref,
)
from townlet.universe.dto.token_spec import CompactTokenTypeLayout, TokenSpec, TokenTypeSchema
from townlet.vfs.schema import NormalizationSpec, VariableScope

if TYPE_CHECKING:
    from townlet.environment.vectorized_env import VectorizedHamletEnv


def build_token_observation_encoder(env: VectorizedHamletEnv) -> TokenObservationEncoder:
    """Assemble the live compact token encoder for one environment.

    Select publishers by compiled token type, not by the names of individual declarations.
    Every type with slots needs a publisher. Capacities, slot bindings and their order
    come from the compiled artifact, not from runtime counts.
    """
    spec = env.token_spec
    compact_layout = spec.compact_layout()
    device = env.device
    publishers: list[TokenTypePublisher] = []

    def layout_for(type_name: str) -> CompactTokenTypeLayout:
        layout = compact_layout.get_type(type_name)
        assert layout is not None
        return layout

    self_type = spec.get_type("self")
    if self_type is not None and self_type.capacity > 0:
        publishers.append(SelfTokenPublisher(self_type, layout_for("self"), env.substrate))

    affordance_type = spec.get_type("affordance")
    if affordance_type is not None and affordance_type.capacity > 0:
        publishers.append(AffordanceTokenPublisher(affordance_type, layout_for("affordance"), env.substrate))

    agent_type = spec.get_type("agent")
    if agent_type is not None and agent_type.capacity > 0:
        # Capacity is 0 on every shipped pack: `agent` capacity derives from a DECLARED
        # shared-world count, and no pack declares one (`num_agents` is a batch of
        # independent worlds and must never size this).
        publishers.append(AgentTokenPublisher(agent_type, layout_for("agent"), env.substrate))

    item_type = spec.get_type("item")
    if item_type is not None and item_type.capacity > 0:
        publishers.append(ItemTokenPublisher(item_type, layout_for("item"), env.substrate, _owner_slot_capacity(env), device))

    effect_type = spec.get_type("effect")
    if effect_type is not None and effect_type.capacity > 0:
        publishers.append(
            EffectTokenPublisher(
                effect_type,
                layout_for("effect"),
                env.substrate,
                device,
                item_capacity=spec.census["item"],
                affordance_capacity=spec.census["affordance"],
            )
        )

    element_type = spec.get_type("variable_element")
    if element_type is not None and element_type.capacity > 0:
        # `variable_element` slots are filled by up to three publishers (token-obs spec §3):
        # the registry half (global/agent-scope exposed variables), the affordance half
        # (affordance-scope variables, one row per affordance slot) and the item-arena
        # half (item-profile state, one slot per compiled `item` token slot). The
        # compiler's own convention distinguishes
        # them: an item-arena slot's filler_ref is `<profile>.<variable>[<owner_slot>]`
        # where `<profile>` names a compiled item profile
        # (token_spec.py::_variable_element_artifacts). Slots split by compiled scope.
        if env.vfs_profiles is not None:
            item_profiles = env.vfs_profiles.item_profiles
        else:
            item_profiles = None
        registry_slots, affordance_slots, item_declarations = _split_variable_element_slots(element_type, item_profiles)
        if affordance_slots:
            # An exposed affordance-scope variable: one row per affordance token slot,
            # present exactly when its affordance token is.
            assert affordance_type is not None
            publishers.append(
                AffordanceVariableElementPublisher(
                    element_type,
                    layout_for("variable_element"),
                    env.vfs_registry,
                    affordance_slots,
                    affordance_type,
                    env.metadata.affordance_ids,
                    env.substrate,
                    device,
                )
            )
        if registry_slots:
            publishers.append(
                RegistryVariableElementPublisher(
                    element_type,
                    layout_for("variable_element"),
                    env.vfs_registry,
                    registry_slots,
                    device,
                )
            )
        if item_declarations:
            publishers.append(
                ItemArenaVariableElementPublisher(
                    element_type,
                    layout_for("variable_element"),
                    env.vfs_registry,
                    item_declarations,
                    owner_capacity=item_type.capacity if item_type is not None else 0,
                    substrate=env.substrate,
                    device=device,
                )
            )

    structure_type = spec.get_type("structure")
    if structure_type is not None and structure_type.capacity > 0:
        publishers.append(StructureTokenPublisher(structure_type, layout_for("structure"), env.substrate, device))

    return TokenObservationEncoder(spec, publishers, device)


def _split_variable_element_slots(
    element_type: TokenTypeSchema,
    item_profiles: dict[str, Any] | None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[ItemStateSlotDeclaration, ...]]:
    """Partition a compiled `variable_element` type's slots into (global/agent registry slot
    indices, affordance-row slot indices, item-arena slot declarations) by their explicit
    compiled scope.

    `item_profiles` is `CompiledVFSProfiles.item_profiles` (`dict[str, CompiledItemProfile]`
    at runtime; typed `dict[str, Any]` upstream — see `universe/compiled.py`).
    """
    # Partition compiled bindings; access/exposure is authorized by publishers from
    # the immutable registry policy, never reselected from mutable profile lists.
    profile_normalizations: dict[str, dict[str, NormalizationSpec]] = {}
    if item_profiles:
        for profile_name, profile in item_profiles.items():
            profile_normalizations[profile_name] = {var.name: var.normalization for var in profile.variables}

    registry_slots: list[int] = []
    affordance_slots: list[int] = []
    item_declarations: list[ItemStateSlotDeclaration] = []
    for binding in element_type.slot_bindings:
        if binding.scope == VariableScope.AFFORDANCE:
            affordance_slots.append(binding.slot_index)
            continue
        if binding.scope != VariableScope.ITEM:
            registry_slots.append(binding.slot_index)
            continue
        base_ref, owner_slot = parse_filler_ref(binding.filler_ref)
        profile_name, separator, var_name = base_ref.partition(".")
        if not separator or profile_name not in profile_normalizations:
            raise ValueError(f"variable_element slot {binding.slot_index}: unknown item profile in {binding.filler_ref!r}")
        var_normalizations = profile_normalizations[profile_name]
        if var_name not in var_normalizations:
            raise ValueError(f"variable_element slot {binding.slot_index}: unknown item variable {binding.filler_ref!r}")
        item_declarations.append(
            ItemStateSlotDeclaration(
                slot_index=binding.slot_index,
                owner_slot=owner_slot,
                normalization=var_normalizations[var_name],
            )
        )
    return tuple(registry_slots), tuple(affordance_slots), tuple(item_declarations)


def _owner_slot_capacity(env: VectorizedHamletEnv) -> int:
    """Use the declared projection size to normalize a published slot coordinate."""
    catalog = env.universe.items_catalog
    if catalog is None or catalog.projection is None:
        return 1
    return next(spec.capacity for spec in catalog.collections if spec.kind == "agent" and spec.path == catalog.projection)


class TokenObservationEncoder:
    """The environment's live compact observation encoder.

    Dispatches publishers by token type over the compiled TokenSpec's serialization layout.
    ``variable_element`` slots are filled by up to three publishers: the registry half (global/agent-scope
    exposed variables), the affordance half (affordance-scope rows) and the item-arena half (item-profile state), split by
    :func:`_split_variable_element_slots`.

    :meth:`encode` is called at the environment's single end-of-step observation point,
    after all VTC / effects / evaluator writes of the tick.
    """

    def __init__(self, spec: TokenSpec, publishers: Sequence[TokenTypePublisher], device: torch.device) -> None:
        self._spec = spec
        self._device = device
        self._publishers: dict[str, list[TokenTypePublisher]] = {}
        for publisher in publishers:
            if spec.get_type(publisher.type_name) is None:
                raise ValueError(
                    f"Publisher for token type {publisher.type_name!r} has no type in the compiled TokenSpec "
                    f"(types: {[t.type_name for t in spec.types]})"
                )
            self._publishers.setdefault(publisher.type_name, []).append(publisher)
        for token_type in spec.types:
            if token_type.capacity > 0 and token_type.type_name not in self._publishers:
                raise ValueError(
                    f"Token type {token_type.type_name!r} has capacity {token_type.capacity} but no publisher.\n"
                    "  Every token type with nonzero capacity requires at least one publisher."
                )
        # Cross-publisher slot disjointness (review Minor-6): where one type carries
        # several publishers (variable_element), their slot sets must be disjoint —
        # an overlapping compiled artifact is a bug that must refuse loudly, never
        # resolve as silent last-writer-wins.
        for type_name, type_publishers in self._publishers.items():
            if len(type_publishers) < 2:
                continue
            claimed_by: dict[int, str] = {}
            overlaps: dict[int, tuple[str, str]] = {}
            for publisher in type_publishers:
                claimed = getattr(publisher, "claimed_slots", None)
                if claimed is None:
                    continue
                name = type(publisher).__name__
                for slot in claimed:
                    if slot in claimed_by:
                        overlaps[slot] = (claimed_by[slot], name)
                    else:
                        claimed_by[slot] = name
            if overlaps:
                detail = "; ".join(f"slot {slot}: {a} and {b}" for slot, (a, b) in sorted(overlaps.items()))
                raise ValueError(
                    f"Token type {type_name!r}: overlapping slot claims across publishers — {detail}.\n"
                    "  Rule: cross-publisher slot sets must be disjoint; an overlapping compiled binding is "
                    "an artifact bug and must be loud, never last-writer-wins."
                )

    def encode(self, batch_size: int, ctx: TokenPublishContext) -> torch.Tensor:
        """Build one tick's token observation, `[batch_size, total_dims]` float32.

        The output tensor is allocated PER TICK (spec §6: stored observations are
        cloned or per-tick allocated — nothing here can alias a previous tick, pinned
        by the replay-aliasing test). Each type's rows are addressed through a
        `.view()` of the flat slice — raises on copy, never `.reshape()`.
        """
        observation = torch.zeros((batch_size, self._spec.total_dims), dtype=torch.float32, device=self._device)
        ctx = ctx.for_publication()
        for type_layout in self._spec.compact_layout().types:
            if type_layout.capacity > 0:
                rows = observation[:, type_layout.start : type_layout.end].view(
                    batch_size,
                    type_layout.capacity,
                    type_layout.compact_row_width,
                )
                for publisher in self._publishers.get(type_layout.type_name, []):
                    publisher.publish(rows, ctx)
        return observation
