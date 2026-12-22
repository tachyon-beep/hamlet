"""Replay columns for a single realised reward program.

The delivered float32 reward remains the learning input. All other columns
travel as one row so eviction, indexing and sequence padding cannot separate
a payment from its operands. The immutable layout is shared by all rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from townlet.environment.reward_ledger import composition_tensor
from townlet.identity import identity

if TYPE_CHECKING:
    from townlet.training.replay_contract import ReplayPrefix
    from townlet.universe.compilers.rewards import CompiledRewards


# Store flags as 0/1 alongside the original binary32 operands. The final two
# binary64 differences (delivery adjustment and composition) derive exactly
# from these operands and the delivered column, even under cancellation.
_TERM_FIELDS = ("fired", "values", "weights", "terms")
_COMPONENTS = (
    "provider_intrinsic_raw",
    "runtime_intrinsic_scale",
    "intrinsic_raw",
    "intrinsic_fired",
    "intrinsic_weight",
    "intrinsic",
    "extrinsic",
    "shaping",
    "delivered",
)


@dataclass(frozen=True, slots=True)
class RewardLayout:
    program_id: str
    term_ids: tuple[str, ...]
    ledgers: tuple[str, ...]
    potential_ids: tuple[str, ...]
    base_weight: float | None
    identity_delivery: bool

    @classmethod
    def compile(cls, program: CompiledRewards) -> RewardLayout:
        return cls(
            identity(program.to_plain()),
            tuple(t.id for t in program.terms),
            tuple(t.ledger for t in program.terms),
            tuple(t.id for t in program.potentials),
            program.base_weight,
            program.identity_delivery,
        )

    @property
    def width(self) -> int:
        return len(self.term_ids) * len(_TERM_FIELDS) + len(self.potential_ids) + len(_COMPONENTS)

    def describe(self) -> dict[str, object]:
        return {
            "program_id": self.program_id,
            "term_ids": list(self.term_ids),
            "ledgers": list(self.ledgers),
            "potential_ids": list(self.potential_ids),
            "base_weight": self.base_weight,
            "term_fields": list(_TERM_FIELDS),
            "components": list(_COMPONENTS),
        }

    def pack(self, info: Mapping[str, Any], delivered: Tensor) -> Tensor:
        """One batched capture. Never call the evaluator or the novelty provider."""
        terms, components = info["reward_terms"], info["reward_components"]
        parts = [terms[name].mT for name in (*_TERM_FIELDS, "potentials")]
        # Keep the actual receipt alongside the terms. The rounded subtotal needs
        # just two ordered additions. A general delivery expression need not be
        # bit-identical if re-evaluated on the host after GPU training.
        inputs = {**components, "intrinsic_weight": info["intrinsic_weight"], "delivered": delivered}
        parts.extend(inputs[name].reshape(-1, 1) for name in _COMPONENTS)
        return torch.cat([part.float() for part in parts], dim=1).detach()

    def term(self, rows: Tensor, term_id: str) -> dict[str, Tensor]:
        """Return aligned operands, eligibility and payment for the requested term."""
        index, n = self.term_ids.index(term_id), len(self.term_ids)
        result = {name: rows[..., i * n + index] for i, name in enumerate(_TERM_FIELDS)}
        result["fired"] = result["fired"].bool()
        if term_id in self.potential_ids:
            result["entry_potential"] = rows[..., len(_TERM_FIELDS) * n + self.potential_ids.index(term_id)]
        return result

    def _operands(self, rows: Tensor) -> dict[str, Tensor]:
        result = {name: rows[..., i - len(_COMPONENTS)] for i, name in enumerate(_COMPONENTS)}
        result["intrinsic_fired"] = result["intrinsic_fired"].bool()
        result["subtotal"] = (result["extrinsic"] + result["intrinsic"]) + result["shaping"]
        return result

    def components(self, rows: Tensor, rewards: Tensor) -> dict[str, Tensor]:
        result = self._operands(rows)
        subtotal = result["subtotal"].double()
        result["adjustment"] = rewards.double() - subtotal
        result["composition"] = composition_tensor(
            rewards,
            result["extrinsic"],
            result["intrinsic"],
            result["shaping"],
            result["adjustment"],
            ordinary=result["extrinsic"] + result["intrinsic"],
            subtotal=result["subtotal"],
            active_ledgers=frozenset(("extrinsic", "intrinsic", "shaping")),
            identity_delivery=self.identity_delivery,
        )
        return result

    def valid_payments(self, rows: Tensor, rewards: Tensor) -> bool:
        """Validate persisted arithmetic without resampling guards, transforms or draws."""
        n = len(self.term_ids)
        fired, values, weights, paid = rows[..., : 4 * n].reshape(*rewards.shape, 4, n).unbind(dim=-2)
        valid = torch.isfinite(rows).all() & ((fired == 0) | (fired == 1)).all()
        valid &= ((fired == 1) | (values == 0)).all() & (values * weights == paid).all()
        intrinsic_fired = rows[..., _COMPONENTS.index("intrinsic_fired") - len(_COMPONENTS)]
        valid &= ((intrinsic_fired == 0) | (intrinsic_fired == 1)).all()
        parts = self._operands(rows)
        valid &= (parts["runtime_intrinsic_scale"] >= 0).all()
        if self.base_weight is None:
            valid &= (~parts["intrinsic_fired"] & (parts["intrinsic"] == 0) & (parts["intrinsic_raw"] == 0)).all()
        else:
            raw = parts["provider_intrinsic_raw"]
            valid &= (raw * self.base_weight == parts["intrinsic_raw"]).all()
            expected = raw * parts["runtime_intrinsic_scale"] * self.base_weight * parts["intrinsic_weight"]
            valid &= (torch.where(parts["intrinsic_fired"], expected, 0.0) == parts["intrinsic"]).all()
        # Fold in authored order as in RewardRuntime. A tree reduction could
        # reject a valid large cancellation or accept a different payment.
        sums: dict[str, Tensor] = {}
        for i, ledger in enumerate(self.ledgers):
            amount = paid[..., i]
            if ledger in sums:
                amount = sums[ledger] + amount
            sums[ledger] = amount
        for ledger in ("extrinsic", "shaping"):
            if ledger in sums:
                valid &= (parts[ledger] == sums[ledger]).all()
            else:
                valid &= (parts[ledger] == 0).all()
        valid &= torch.isfinite(parts["subtotal"]).all() & (parts["delivered"] == rewards).all()
        if self.identity_delivery:
            valid &= (parts["subtotal"] == rewards).all()
        return bool(valid)


def layout_record(layout: RewardLayout | None) -> dict[str, object] | None:
    # Standalone tensor buffers have no experiment. A compiled population
    # always binds its own layout, including for an empty replay.
    return None if layout is None else layout.describe()


def require_layout(layout: RewardLayout | None, record: object, prefix: ReplayPrefix) -> None:
    expected = layout_record(layout)

    def matches() -> bool:
        if expected is None:
            return record is None
        if type(record) is not dict or record.keys() != expected.keys():
            return False
        for key, value in expected.items():
            field = record[key]
            if type(field) is not type(value) or (type(field) is list and not all(type(name) is str for name in field)):
                return False
            if field != value:
                return False
        return True

    prefix.require(matches, "Replay reward layout differs from the compiled term order, columns or reward program", (record,))


def require_evidence(layout: RewardLayout | None, rows: Tensor | None, rewards: Tensor, *, prefix: ReplayPrefix | None) -> None:
    if layout is None:
        if rows is not None:
            raise ValueError("Replay reward evidence requires a bound program")
        return
    if (
        not isinstance(rows, Tensor)
        or rows.shape != (*rewards.shape, layout.width)
        or rows.dtype != torch.float32
        or rows.device != rewards.device
    ):
        raise ValueError(f"Replay reward_evidence must be float32 with {layout.width} columns aligned to the rewards on their device")
    if prefix is not None:
        prefix.require(lambda: layout.valid_payments(rows, rewards), "Replay reward evidence disagrees with payments", (rows, rewards))
