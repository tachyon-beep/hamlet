"""Join-lane transforms and a widened TokenSetEncoder for the issue #135 follow-up experiments.

The join between an item and its exposed variables is one float: ``item_slot`` on the item row and
``owner_slot`` on each item-scope ``variable_element`` row, both ``slot / capacity``. A transform here
re-encodes that coordinate on BOTH rows, as a function of the integer slot index only:

    identity   the lanes are left as the tree publishes them (slot / capacity). No widening.
    xC         both lanes are multiplied by the capacity (integer spacing). No widening.
    fourier4   both lanes are zeroed and 8 lanes are appended to each row:
               sin(2*pi*s/P_k), cos(2*pi*s/P_k) for k = 0..3, periods P_k = 64 ** ((k + 1) / 4).
    fourier8   the same with 16 lanes, k = 0..7, P_k = 64 ** ((k + 1) / 8).
    binary8    both lanes are zeroed and 8 lanes are appended: bit b of s as +1 / -1, b = 0..7.

Every code has a width that does not depend on the capacity. The appended lanes do not exist in the
tree: ``JoinTokenSetEncoder`` subclasses the real ``TokenSetEncoder`` and widens the first Linear of
the ``item`` and ``variable_element`` row encoders, the way the oracle arm of ``binding_train.py``
does. Rows that are absent, and variable rows that are not item-scope, get an all-zero code.

The same subclass can append extra payload lanes to item rows (values passed after the real
observation) and can add a learned row, selected per item row by an integer index, at the point
where ``TokenSetEncoder._encode_rows`` injects an effect row's learned identity.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from townlet.agent.networks import TokenSetEncoder
from townlet.universe.dto.token_spec import PAYLOAD_SCHEMAS

JOINS = ("identity", "xC", "fourier4", "fourier8", "binary8")
FOURIER_MAX_PERIOD = 64.0
ITEM_SLOT_FIXED = 1 + PAYLOAD_SCHEMAS["item"].index("item_slot")
VE_OWNER_FIXED = 1 + PAYLOAD_SCHEMAS["variable_element"].index("owner_slot")
VE_APPLICABLE_FIXED = 1 + PAYLOAD_SCHEMAS["variable_element"].index("owner_slot_applicable")


def code_width(join):
    return {"identity": 0, "xC": 0, "fourier4": 8, "fourier8": 16, "binary8": 8}[join]


def slot_code(join, slot):
    """slot: float tensor of integer slot indices, any shape. Returns [..., code_width(join)]."""
    if join.startswith("fourier"):
        k = int(join[len("fourier") :])
        periods = torch.tensor([FOURIER_MAX_PERIOD ** ((i + 1) / k) for i in range(k)])
        angle = 2 * math.pi * slot.unsqueeze(-1) / periods
        return torch.cat([angle.sin(), angle.cos()], dim=-1)
    if join == "binary8":
        bits = (slot.long().unsqueeze(-1) >> torch.arange(8)) & 1
        return bits.float() * 2 - 1
    return slot.new_zeros((*slot.shape, 0))


class JoinTokenSetEncoder(TokenSetEncoder):
    """The repository's TokenSetEncoder with rows widened OUTSIDE the tree.

    Input: the real compact observation, then ``item_extra`` blocks of ``capacity`` values (one extra
    payload lane per block, per item row), then, when ``n_keys`` is set, one block of ``capacity``
    integer selector values (which learned row each item row selects; absent rows 0).

    ``member`` ([n_keys, n_traits], 0/1) replaces the per-key table by trait vectors: a row adds the
    sum of its key's traits, so two keys with equal membership add the same vector.
    """

    def __init__(self, token_spec, config, *, join, item_extra=0, n_keys=None, member=None):
        super().__init__(token_spec, config)
        if join not in JOINS:
            raise ValueError(f"join must be one of {JOINS}, got {join!r}")
        self.join = join
        self.item_extra = item_extra
        self.base_dim = self.obs_dim
        self.icap = next(lay.capacity for lay in self._layouts if lay.type_name == "item")
        width = code_width(join)
        self._widen("item", width + item_extra)
        if any(lay.type_name == "variable_element" for lay in self._layouts):
            self._widen("variable_element", width)
        slot_width = config.row_encoder.hidden_width if self._slot_inside_row_encoder else config.token_embed_dim
        self.type_table = None
        self.trait_vectors = None
        self.has_selector = n_keys is not None
        if member is not None:
            self.register_buffer("trait_member", member.float(), persistent=False)
            self.trait_vectors = nn.Parameter(torch.zeros(member.shape[1], slot_width))  # zero-init, as the tree's traits
        elif n_keys is not None:
            self.type_table = nn.Parameter(torch.zeros(n_keys, slot_width))  # zero-init, as the tree's slot_embeddings

    def _widen(self, type_name, extra):
        if extra == 0:
            return
        enc = self.encoders[type_name]
        if isinstance(enc, nn.Sequential):
            enc[0] = nn.Linear(enc[0].in_features + extra, enc[0].out_features)
        else:
            self.encoders[type_name] = nn.Linear(enc.in_features + extra, enc.out_features)

    def _recode(self, rows_, lane, applicable):
        """Re-encode the join lane of expanded rows [B, C, W]; return (rows, code lanes or None)."""
        if self.join == "identity":
            return rows_, None
        slot = (rows_[:, :, lane] * self.icap).round()
        rows_ = rows_.clone()
        if self.join == "xC":
            rows_[:, :, lane] = slot * applicable
            return rows_, None
        rows_[:, :, lane] = 0.0
        return rows_, slot_code(self.join, slot) * applicable.unsqueeze(-1)

    def _embed_tokens(self, obs_plus):
        obs = obs_plus[:, : self.base_dim]
        batch_size = obs.shape[0]
        extra = obs_plus[:, self.base_dim :].reshape(batch_size, -1, self.icap)
        assert extra.shape[1] == self.item_extra + int(self.has_selector), extra.shape
        embedded_parts, presence_parts = [], []
        for layout in self._layouts:  # body mirrors TokenSetEncoder._embed_tokens
            dynamic_rows = obs[:, layout.start : layout.end].reshape(batch_size, layout.capacity, layout.compact_row_width)
            rows_ = self.input_assembler.expand_type(layout.type_name, dynamic_rows)
            present = rows_[:, :, 0] > 0.5
            presence_parts.append(present)
            selector = None
            if layout.type_name in self._selected_tables:
                selector = self.input_assembler.context_indices(layout.type_name, dynamic_rows)
            ident = self._identity_rows(layout.type_name, selector)
            if layout.type_name == "item":
                rows_, code = self._recode(rows_, ITEM_SLOT_FIXED, present.float())
                parts = [rows_[:, :, 1:]]
                if code is not None:
                    parts.append(code)
                parts.extend(extra[:, i].unsqueeze(-1) for i in range(self.item_extra))
                payload = torch.cat(parts, dim=-1)
                if self.has_selector:
                    index = torch.where(present, extra[:, self.item_extra], torch.zeros_like(extra[:, 0])).long()
                    if self.trait_vectors is not None:
                        chosen = self.trait_member[index] @ self.trait_vectors
                    else:
                        chosen = self.type_table[index]
                    ident = chosen if ident is None else ident + chosen
            elif layout.type_name == "variable_element":
                rows_, code = self._recode(rows_, VE_OWNER_FIXED, rows_[:, :, VE_APPLICABLE_FIXED] * present.float())
                payload = rows_[:, :, 1:] if code is None else torch.cat([rows_[:, :, 1:], code], dim=-1)
            else:
                payload = rows_[:, :, 1:]
            encoder = self.encoders[layout.type_name]
            if ident is None:  # the three branches mirror TokenSetEncoder._encode_rows
                embedded = encoder(payload)
            elif self._slot_inside_row_encoder:
                first, activation, last = encoder
                embedded = last(activation(first(payload) + ident))
            else:
                embedded = encoder(payload) + ident
            embedded_parts.append(embedded + self.type_embeddings[layout.type_name])
        return torch.cat(embedded_parts, dim=1), torch.cat(presence_parts, dim=1)

    def presence(self, obs_plus):
        return super().presence(obs_plus[:, : self.base_dim])
