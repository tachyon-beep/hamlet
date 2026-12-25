"""Shared code for the item-binding experiment: world sampler, real-env observation reader, slot-permutation op, labels."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.item_identity_135.packlib import FLAT, compile_pack, make_pack, rows, start

RULE_GROUPING = "per_type"  # a world can hold several items of one type; the compiler refuses two rules for one type
GRID = 5
AGENT, STATION = (3, 2), (0, 4)
CELLS = [(x, y) for x in range(GRID) for y in range(GRID) if (x, y) not in (AGENT, STATION)]
ICAP = 13  # item token capacity (10 world + 3 agent), asserted against the real spec
ITEM_SLOT_LANE = 6  # compact item row: presence,pos0,pos1,ego0,ego1,carried,item_slot,owner_slot,owner_slot_applicable
MODES = ("none", "identical", "different")


def sample_world(idx):
    """n in {2,3,4} uniform; distinct cells; each item independently alpha(+1)/beta(-1)."""
    rng = np.random.default_rng(10_000 + idx)
    n = int(rng.integers(2, 5))
    cells = [CELLS[i] for i in rng.choice(len(CELLS), size=n, replace=False)]
    signs = [int(s) for s in rng.choice([1, -1], size=n)]
    return cells, signs


def appearance(cells, signs, order):
    """order 'AF': alpha rule listed first; 'BF': beta rule first. One rule per type (compiler requirement)."""
    first = 1 if order == "AF" else -1
    name = {1: "alpha", -1: "beta"}
    out = [(name[s], c) for c, s in zip(cells, signs) if s == first]
    out += [(name[s], c) for c, s in zip(cells, signs) if s != first]
    return out


def set_head(path, hidden):
    p = path / "brain.yaml"
    b = yaml.safe_load(p.read_text())
    b["brain"]["head"] = {"type": "q", "hidden": list(hidden), "activation": "relu", "layer_norm": True, "dropout": 0.0}
    p.write_text(yaml.safe_dump(b, sort_keys=False))


def real_obs(name, mode, cells, signs, order, *, packs_dir, encoder=FLAT, head=(64,)):
    """Compile a real pack with these authored placements, reset it, return (env, universe, obs[1,D], slot_sign[ICAP])."""
    app = appearance(cells, signs, order)
    Path(packs_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=packs_dir) as scratch:
        path = make_pack(
            name, packs_dir=scratch, rule_grouping=RULE_GROUPING, expose=mode, appearance=app, health_initial=1.0, encoder=encoder
        )
        set_head(path, head)
        u = compile_pack(path)
    env, obs, _ = start(u)
    slot_sign = torch.zeros(ICAP)
    live = sorted((it.vfs_index, it.item_type) for it in env.item_manager.worlds[0].active.values())
    assert len(live) == len(app)
    r, lay = rows(env, obs, "item")
    assert lay.capacity == ICAP
    # ground truth from the engine's item manager, cross-checked with authored rule
    for (slot, typ), (atyp, cell) in zip(live, app):
        assert typ == atyp, (live, app)
        assert r[slot, 0] == 1
        assert abs(r[slot, 1].item() - cell[0] / (GRID - 1)) < 1e-6 and abs(r[slot, 2].item() - cell[1] / (GRID - 1)) < 1e-6
        assert abs(r[slot, ITEM_SLOT_LANE].item() - slot / ICAP) < 1e-6
        slot_sign[slot] = 1.0 if typ == "alpha" else -1.0
    return env, u, obs.detach().clone(), slot_sign


class Layout:
    """Compact-observation offsets needed by the slot-permutation op (read from a real compiled token spec)."""

    def __init__(self, env):
        spec = env.token_spec
        cl = spec.compact_layout()
        it = cl.get_type("item")
        ve = cl.get_type("variable_element")
        self.D = spec.total_dims
        self.item = (it.start, it.end, it.compact_row_width)
        assert it.capacity == ICAP and it.dynamic_features[ITEM_SLOT_LANE] == "item_slot"
        self.ve = (ve.start, ve.end, ve.compact_row_width, ve.capacity)
        # Each (group, member) occupies ICAP rows in owner order.
        b = spec.get_type("variable_element").slot_bindings
        self.ve_item_rows = [x.slot_index for x in b if x.scope.value == "item"]
        self.ve_refs = [x.filler_ref for x in b if x.scope.value == "item"]
        assert len(self.ve_item_rows) % ICAP == 0
        self.blocks = [self.ve_item_rows[i : i + ICAP] for i in range(0, len(self.ve_item_rows), ICAP)]
        for blk in self.blocks:
            assert blk == list(range(blk[0], blk[0] + ICAP))


def permute_slots(obs, slot_sign, perm, layout):
    """Move the item in arena slot i to slot perm[b, i] (perm: [B, ICAP] long, a permutation per row).
    Item rows move and their item_slot lane is rewritten; each item-profile variable row moves with its owner."""
    batch = obs.shape[0]
    out = obs.clone()
    s, e, w = layout.item
    it = obs[:, s:e].view(batch, ICAP, w)
    new = torch.zeros_like(it)
    idx = perm.unsqueeze(-1).expand(-1, -1, w)
    new.scatter_(1, idx, it)
    slot_val = (torch.arange(ICAP, dtype=torch.float32) / ICAP).unsqueeze(0).expand(batch, -1)
    new[:, :, ITEM_SLOT_LANE] = torch.where(new[:, :, 0] != 0, slot_val, torch.zeros_like(slot_val))
    out[:, s:e] = new.reshape(batch, -1)
    vs, ve_, vw, vcap = layout.ve
    v = out[:, vs:ve_].view(batch, vcap, vw).clone()
    src = obs[:, vs:ve_].view(batch, vcap, vw)
    for blk in layout.blocks:
        blkrows = src[:, blk[0] : blk[0] + ICAP]
        nb = torch.zeros_like(blkrows)
        nb.scatter_(1, perm.unsqueeze(-1).expand(-1, -1, vw), blkrows)
        v[:, blk[0] : blk[0] + ICAP] = nb
    out[:, vs:ve_] = v.reshape(batch, -1)
    new_sign = torch.zeros_like(slot_sign).scatter_(1, perm, slot_sign)
    return out, new_sign


def item_rows(obs, layout):
    s, e, w = layout.item
    return obs[:, s:e].view(obs.shape[0], ICAP, w)


def g(px, py):
    return px - py + 0.5


def label(obs, slot_sign, layout):
    r = item_rows(obs, layout)
    return (slot_sign * g(r[:, :, 1], r[:, :, 2]) * r[:, :, 0]).sum(1)


def af_to_bf_perm(slot_sign):
    """Permutation taking an alpha-first slot assignment to the beta-first one (stable within type)."""
    batch = slot_sign.shape[0]
    key = torch.where(slot_sign < 0, 0, torch.where(slot_sign > 0, 1, 2)).float() * 100 + torch.arange(ICAP).float()
    order = key.argsort(1)  # order[b, j] = old slot placed at new slot j
    perm = torch.zeros(batch, ICAP, dtype=torch.long).scatter_(1, order, torch.arange(ICAP).expand(batch, -1))
    return perm


def random_occupied_perm(slot_sign, gen):
    """Random permutation of the occupied slots among themselves (slots 0..n-1); empties stay."""
    batch = slot_sign.shape[0]
    occ = slot_sign != 0
    key = torch.rand(batch, ICAP, generator=gen) + (~occ).float() * 10 + (~occ).float() * torch.arange(ICAP)
    order = key.argsort(1)
    return torch.zeros(batch, ICAP, dtype=torch.long).scatter_(1, order, torch.arange(ICAP).expand(batch, -1))
