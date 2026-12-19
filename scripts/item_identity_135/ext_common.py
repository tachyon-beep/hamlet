"""Shared code for state_train.py and types_train.py: network builder, held-out split, training loop."""

from __future__ import annotations

import os
import time

import torch

from scripts.item_identity_135.binding_common import ICAP, ITEM_SLOT_LANE, Layout, real_obs, sample_world
from scripts.item_identity_135.binding_train import HEAD, ts, world_keys
from scripts.item_identity_135.join_encoding import JoinTokenSetEncoder
from scripts.item_identity_135.packlib import LEVEL
from townlet.agent.network_factory import NetworkFactory

BATCH = 64
FLAT = {"type": "flat_mlp", "hidden": [128], "activation": "relu", "dropout": 0.0, "layer_norm": False}
BRAINS = ("imlp", "attn", "flat")  # interaction_mlp + mean, linear + attention, flat_mlp


def brain_config(brain, slot_identity):
    if brain == "flat":
        return FLAT
    return ts(slot_identity) if brain == "imlp" else ts(slot_identity, "linear", "attention")


def build(mode, brain, slot_identity, seed, ref_obs, packs_dir, *, join, item_extra=0, n_keys=None, member=None):
    """Compile a real reference pack carrying this brain, check its observation against the stored data,
    build the network with the repository's factory, then swap in the widened encoder (set brains) or
    widen the flat input (flat_mlp: the extra blocks are appended to the flat observation)."""
    cells, signs = sample_world(0)
    cfg_dict = brain_config(brain, slot_identity)
    env, u, obs, _ = real_obs(f"ref_{os.getpid()}", mode, cells, signs, "AF", packs_dir=packs_dir, encoder=cfg_dict, head=HEAD)
    assert torch.equal(obs[0], ref_obs), "brain-bearing reference pack observation differs from generated data"
    cfg, spec = u.get_level(LEVEL).brain, env.token_spec
    torch.manual_seed(1000 + seed)
    if brain == "flat":
        if join != "identity" or n_keys is not None:
            raise ValueError("flat_mlp takes the identity join and extra lanes only")
        net = NetworkFactory.build(cfg, obs_dim=spec.total_dims + ICAP * item_extra, action_dim=1, token_spec=None)
    else:
        net = NetworkFactory.build(cfg, obs_dim=spec.total_dims, action_dim=1, token_spec=spec)
        net.encoder = JoinTokenSetEncoder(spec, cfg.encoder, join=join, item_extra=item_extra, n_keys=n_keys, member=member)
        net._frame_layers = (net.encoder,)
    return net, Layout(env)


def split(obs, mark, layout, n_train):
    """First n_train worlds train; later worlds whose (cell, mark) set never occurs in training are held out."""
    tr_o, tr_m, te_o, te_m = obs[:n_train], mark[:n_train], obs[n_train:], mark[n_train:]
    seen = set(world_keys(tr_o, tr_m, layout))
    keep = torch.tensor([k not in seen for k in world_keys(te_o, te_m, layout)])
    return tr_o, tr_m, te_o[keep], te_m[keep]


def constant_lanes(x):
    """Number of input columns that never vary over the rows of x."""
    return int((x.max(0).values == x.min(0).values).sum()), x.shape[1]


def fit(net, x_tr, y_tr, cv, steps, lr, schedule, seed):
    """Adam regression on the standardised label. cv = (x, y) for the learning curve. Returns (predict, info)."""
    mu, sd = y_tr.mean(), y_tr.std()
    torch.manual_seed(2000 + seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, (lambda i: 1.0 - i / steps) if schedule == "linear" else (lambda i: 1.0))

    def predict(x):
        with torch.no_grad():
            return net(x).squeeze(-1) * sd + mu

    def rel(x, y):
        return (((predict(x) - y) ** 2).mean() / ((mu - y) ** 2).mean()).item()  # MSE relative to the null model (train mean)

    curve, t = [], time.time()
    net.train()
    every = max(steps // 6, 1)
    for i in range(steps):
        if i % every == 0:
            net.eval()
            curve.append(round(rel(*cv), 4))
            net.train()
        idx = torch.randint(0, x_tr.shape[0], (BATCH,))
        loss = ((net(x_tr[idx]).squeeze(-1) - (y_tr[idx] - mu) / sd) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    info = {
        "steps": steps,
        "lr": lr,
        "schedule": schedule,
        "batch": BATCH,
        "params": sum(p.numel() for p in net.parameters()),
        "train_seconds": round(time.time() - t, 1),
        "curve": curve,
        "train_rel": rel(x_tr[:1000], y_tr[:1000]),
    }
    return predict, rel, mu, info


def ref_rel(pred, y, mu):
    return (((pred - y) ** 2).mean() / ((mu - y) ** 2).mean()).item()


__all__ = ["BRAINS", "ICAP", "ITEM_SLOT_LANE", "build", "constant_lanes", "fit", "ref_rel", "split"]
