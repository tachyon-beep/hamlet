"""Per-instance item state for state_train.py and state_verify.py.

The pack format gives an item variable one initial value per profile, so a reset observation cannot hold
a different value per instance. The per-instance values are therefore SYNTHESISED: the value lane of each
present item-profile ``variable_element`` row of a real `identical` observation is overwritten. Nothing
else is touched. state_verify.py checks that write against real packs authored with other initial values.
"""

from __future__ import annotations

import torch

from scripts.item_identity_135.binding_common import ICAP, g, item_rows

VALUE_LANE = 1  # compact variable_element row: presence, value_0, value_1
VALUE_SEED = 31337


def write_values(obs, values, layout):
    """Overwrite value_0 of every present item-profile variable row with values[b, owner slot]."""
    out = obs.clone()
    vs, ve_, vw, vcap = layout.ve
    v = out[:, vs:ve_].view(obs.shape[0], vcap, vw)
    for blk in layout.blocks:
        rows_ = v[:, blk[0] : blk[0] + ICAP]
        rows_[:, :, VALUE_LANE] = torch.where(rows_[:, :, 0] != 0, values, torch.zeros_like(values))
    return out


def slot_values(obs, layout):
    """The value each arena slot's item holds, read back from the observation's variable rows: [B, ICAP]."""
    vs, ve_, vw, vcap = layout.ve
    v = obs[:, vs:ve_].view(obs.shape[0], vcap, vw)
    return sum(v[:, blk[0] : blk[0] + ICAP, 0] * v[:, blk[0] : blk[0] + ICAP, VALUE_LANE] for blk in layout.blocks)


def state_label(obs, layout):
    """Sum over items of value_i * g(position_i), computed from the observation tensors alone."""
    r = item_rows(obs, layout)
    return (slot_values(obs, layout) * g(r[:, :, 1], r[:, :, 2]) * r[:, :, 0]).sum(1)
