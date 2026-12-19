"""Network-owned expansion of one compact token type at a time."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from townlet.universe.dto.token_spec import TokenSpec


@dataclass(frozen=True)
class _TypeAssembly:
    capacity: int
    compact_row_width: int
    fixed_row_width: int
    context_buffer: str
    dynamic_lane_buffer: str
    fixed_lane_buffer: str
    selector_lane: int | None


def _checked_indices(type_name: str, selectors: torch.Tensor, presence: torch.Tensor, size: int) -> torch.Tensor:
    """Validate only live rows, then make padding safe to gather."""
    selected = selectors[presence]
    if selected.numel():
        if not bool(torch.isfinite(selected).all()):
            raise ValueError(f"Present {type_name} context_index must be finite before catalog gather")
        if not bool((selected == selected.trunc()).all()):
            raise ValueError(f"Present {type_name} context_index must be integral before catalog gather")
        if not bool((selected.to(dtype=torch.float32).to(dtype=selected.dtype) == selected).all()):
            raise ValueError(f"Present {type_name} context_index must be exactly representable in float32 before catalog gather")
        if size == 0:
            raise ValueError(f"Present {type_name} cannot select from an empty {type_name} catalog")
        if not bool(((selected >= 0) & (selected < size)).all()):
            raise ValueError(f"Present {type_name} context_index must be in range [0, {size}) before catalog gather")
    return torch.where(presence, selectors, torch.zeros_like(selectors)).to(dtype=torch.long)


class FlatItemSelector(nn.Module):
    """Replace the item ordinal at the flat network boundary, leaving compact replay untouched."""

    def __init__(self, spec: TokenSpec) -> None:
        super().__init__()
        schema = spec.get_type("item")
        layout = spec.compact_layout().get_type("item")
        if schema is None or layout is None or not schema.uses_catalog:
            raise ValueError("A flat item selector requires an item catalog")
        self.layout = layout
        self.lane = layout.dynamic_features.index("context_index")
        self.size = len(schema.catalog_contexts)
        self.width = spec.flat_input_dims

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """One active category per present item, zero for empty or out-of-sight slots."""
        layout = self.layout
        rows = obs[..., layout.start : layout.end].reshape(*obs.shape[:-1], layout.capacity, layout.compact_row_width)
        presence = rows[..., 0] != 0
        indices = _checked_indices(layout.type_name, rows[..., self.lane], presence, self.size)
        indicator = torch.nn.functional.one_hot(indices, num_classes=self.size).to(obs.dtype)
        expanded = torch.cat((rows[..., : self.lane], indicator, rows[..., self.lane + 1 :]), dim=-1)
        expanded = expanded.masked_fill(~presence.unsqueeze(-1), 0.0)
        return torch.cat((obs[..., : layout.start], expanded.flatten(-2), obs[..., layout.end :]), dim=-1)


class TokenInputAssembler(nn.Module):
    """Expand ``[B, C, compact_row_width]`` at one type's fixed network boundary."""

    def __init__(self, token_spec: TokenSpec) -> None:
        super().__init__()
        compact_layout = token_spec.compact_layout()
        assemblies: dict[str, _TypeAssembly] = {}
        for type_index, schema in enumerate(token_spec.types):
            type_layout = compact_layout.get_type(schema.type_name)
            assert type_layout is not None
            context_name = f"_token_context_{type_index}"
            dynamic_lane_name = f"_dynamic_lanes_{type_index}"
            fixed_lane_name = f"_fixed_lanes_{type_index}"
            if schema.uses_catalog:
                context_payloads = tuple(context.fixed_payload for context in schema.catalog_contexts)
            else:
                context_payloads = schema.slot_context_payloads
            context_rows = torch.zeros((len(context_payloads), schema.fixed_row_width), dtype=torch.float32)
            if context_payloads:
                context_rows[:, 1:] = torch.tensor(context_payloads, dtype=torch.float32)
            dynamic_lanes = tuple(lane for lane, fixed_lane in enumerate(type_layout.fixed_scatter_indices) if fixed_lane is not None)
            fixed_lanes = tuple(fixed_lane for fixed_lane in type_layout.fixed_scatter_indices if fixed_lane is not None)
            self.register_buffer(context_name, context_rows, persistent=False)
            self.register_buffer(dynamic_lane_name, torch.tensor(dynamic_lanes, dtype=torch.long), persistent=False)
            self.register_buffer(fixed_lane_name, torch.tensor(fixed_lanes, dtype=torch.long), persistent=False)
            selector_lane = None
            if "context_index" in type_layout.dynamic_features:
                selector_lane = type_layout.dynamic_features.index("context_index")
            assemblies[schema.type_name] = _TypeAssembly(
                capacity=schema.capacity,
                compact_row_width=type_layout.compact_row_width,
                fixed_row_width=schema.fixed_row_width,
                context_buffer=context_name,
                dynamic_lane_buffer=dynamic_lane_name,
                fixed_lane_buffer=fixed_lane_name,
                selector_lane=selector_lane,
            )
        self._assemblies = assemblies

    def context_indices(self, type_name: str, dynamic_rows: torch.Tensor) -> torch.Tensor:
        """The catalog entry each row of a catalog-selected type names, ``[B, capacity]`` long,
        with absent rows as 0: the indices :meth:`expand_type` gathered with, which has already
        validated them for the same rows."""
        if type_name not in self._assemblies or self._assemblies[type_name].selector_lane is None:
            raise ValueError(f"Token type {type_name!r} has no context_index lane")
        assembly = self._assemblies[type_name]
        presence = dynamic_rows[:, :, 0] != 0
        selectors = dynamic_rows[:, :, assembly.selector_lane]
        return torch.where(presence, selectors, torch.zeros_like(selectors)).to(dtype=torch.long)

    def expand_type(self, type_name: str, dynamic_rows: torch.Tensor) -> torch.Tensor:
        """``[B, capacity, compact_row_width] -> [B, capacity, fixed_row_width]``."""
        assembly = self._assemblies.get(type_name)
        if assembly is None:
            raise ValueError(f"Unknown token type {type_name!r}")
        expected_tail = (assembly.capacity, assembly.compact_row_width)
        if dynamic_rows.dim() != 3 or tuple(dynamic_rows.shape[1:]) != expected_tail:
            raise ValueError(
                f"Token type {type_name!r} compact rows must have shape [batch, {assembly.capacity}, "
                f"{assembly.compact_row_width}], got {tuple(dynamic_rows.shape)}"
            )
        if not dynamic_rows.is_floating_point():
            raise ValueError(f"Token type {type_name!r} compact rows must use a floating dtype, got {dynamic_rows.dtype}")

        presence = dynamic_rows[:, :, 0] != 0
        context = getattr(self, assembly.context_buffer)
        if assembly.selector_lane is None:
            if context.shape[0] != assembly.capacity:
                raise ValueError(f"Token type {type_name!r} has {context.shape[0]} positional contexts for capacity {assembly.capacity}")
            fixed_rows = (
                context.to(device=dynamic_rows.device, dtype=dynamic_rows.dtype).unsqueeze(0).expand(dynamic_rows.shape[0], -1, -1).clone()
            )
        else:
            selectors = dynamic_rows[:, :, assembly.selector_lane]
            safe_selectors = _checked_indices(type_name, selectors, presence, context.shape[0])
            if context.shape[0] == 0:
                fixed_rows = torch.zeros(
                    (*dynamic_rows.shape[:2], assembly.fixed_row_width),
                    dtype=dynamic_rows.dtype,
                    device=dynamic_rows.device,
                )
            else:
                fixed_rows = (
                    context.to(device=dynamic_rows.device, dtype=dynamic_rows.dtype)
                    .index_select(0, safe_selectors.flatten())
                    .view(dynamic_rows.shape[0], assembly.capacity, assembly.fixed_row_width)
                )

        dynamic_lanes = getattr(self, assembly.dynamic_lane_buffer)
        fixed_lanes = getattr(self, assembly.fixed_lane_buffer)
        fixed_rows[:, :, fixed_lanes] = dynamic_rows[:, :, dynamic_lanes]
        return torch.where(presence.unsqueeze(-1), fixed_rows, torch.zeros_like(fixed_rows))
