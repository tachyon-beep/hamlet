#!/usr/bin/env python3
"""Train one job of the item-binding experiment: can a brain bind item type to item position?

    uv run python scripts/item_identity_135/binding_train.py --list
    uv run python scripts/item_identity_135/binding_train.py --out DIR --runs runs --job J --steps S --n-train N \
        --join identity --lr 2e-3 --schedule linear

A job is one (arm, brain, seed). It reads DIR/data_<mode>.pt (written by binding_verify.py), builds the
brain with the repository's network factory from a real compiled pack, regresses a label that needs the
type of the item at each position, and writes DIR/<runs>/job_<J>.json. Each job runs on one CPU thread.

--join re-encodes the item/variable join coordinate (see join_encoding.py). `identity` leaves the
observation and the network exactly as the tree builds them. `xC` multiplies the two join lanes by the
item capacity and widens nothing. The other codes widen rows outside the tree and are refused for
flat_mlp and for the oracle arm.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.a44_encoder_join.artifacts import load_reset, run_and_record, validate_split
from scripts.item_identity_135.binding_common import (
    ICAP,
    ITEM_SLOT_LANE,
    Layout,
    af_to_bf_perm,
    g,
    item_rows,
    label,
    permute_slots,
    random_occupied_perm,
    real_obs,
    sample_world,
)
from scripts.item_identity_135.join_encoding import JOINS, VE_OWNER_FIXED, JoinTokenSetEncoder, code_width
from scripts.item_identity_135.packlib import LEVEL
from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import TokenSetEncoder

torch.set_num_threads(1)

WIDTH = 64


def ts(si, mode="interaction_mlp", agg="mean"):
    row = {"mode": "interaction_mlp", "hidden_width": WIDTH} if mode == "interaction_mlp" else {"mode": "linear"}
    aggregator = {"type": "mean"} if agg == "mean" else {"type": "attention", "num_heads": 4}
    return {
        "type": "token_set",
        "item_join": "coordinates",
        "slot_identity": si,
        "row_encoder": row,
        "token_embed_dim": WIDTH,
        "aggregator": aggregator,
    }


BRAINS = {
    "flat_mlp": {"type": "flat_mlp", "hidden": [128], "activation": "relu", "dropout": 0.0, "layer_norm": False},
    "set none imlp/mean": ts("none"),
    "set none linear/attn": ts("none", "linear", "attention"),
    "set learned imlp/mean": ts("learned"),
    "set learned linear/attn": ts("learned", "linear", "attention"),
}
HEAD = (64,)
# arm -> (mode, train regime, oracle lane, brains)
ARMS = {
    "A_i  none, slots indep (INTER)": ("none", "INTER", False, ["flat_mlp", "set none imlp/mean"]),
    "A_ii none, alpha-first (AF)": ("none", "AF", False, ["flat_mlp", "set none imlp/mean"]),
    "B    identical marker (INTER)": ("identical", "INTER", False, ["flat_mlp", "set learned imlp/mean", "set learned linear/attn"]),
    "B'   identical marker (BLOCK)": ("identical", "BLOCK", False, ["flat_mlp", "set learned imlp/mean"]),
    "C    different marker (INTER)": ("different", "INTER", False, ["set none imlp/mean", "set none linear/attn"]),
    "D    oracle type lane (INTER)": ("none", "INTER", True, ["flat_mlp", "set none imlp/mean", "set none linear/attn"]),
    # added after the recorded 70-job run (jobs 70 to 79); earlier job numbers are unchanged
    "B*   identical marker (SPREAD)": ("identical", "SPREAD", False, ["set learned imlp/mean", "set learned linear/attn"]),
}
SEEDS = 5
JOBS = [(a, b, s) for a, (m, r, o, bs) in ARMS.items() for b in bs for s in range(SEEDS)]
BATCH = 64


class OracleTokenSetEncoder(TokenSetEncoder):
    """The repo's TokenSetEncoder with ONE extra payload lane on item rows (oracle type: +1 alpha, -1 beta, 0 absent).
    Observation = real compact observation ++ ICAP oracle values. Only the item row encoder's first Linear is widened;
    everything else (assembler, identity, aggregator, masking) is the inherited real code."""

    def __init__(self, token_spec, config):
        super().__init__(token_spec, config)
        enc = self.encoders["item"]
        if isinstance(enc, nn.Sequential):
            enc[0] = nn.Linear(enc[0].in_features + 1, enc[0].out_features)
        else:
            self.encoders["item"] = nn.Linear(enc.in_features + 1, enc.out_features)
        self.base_dim = self.obs_dim

    def _embed_tokens(self, obs_plus):
        obs, oracle = obs_plus[:, : self.base_dim], obs_plus[:, self.base_dim :]
        batch_size = obs.shape[0]
        embedded_parts, presence_parts = [], []
        for layout in self._layouts:  # body mirrors TokenSetEncoder._embed_tokens
            dynamic_rows = obs[:, layout.start : layout.end].reshape(batch_size, layout.capacity, layout.compact_row_width)
            rows_ = self.input_assembler.expand_type(layout.type_name, dynamic_rows)
            presence_parts.append(rows_[:, :, 0] > 0.5)
            selector = None
            if layout.type_name in self._selected_tables:
                selector = self.input_assembler.context_indices(layout.type_name, dynamic_rows)
            payload = rows_[:, :, 1:]
            if layout.type_name == "item":
                payload = torch.cat([payload, oracle.unsqueeze(-1)], dim=-1)
            embedded_parts.append(self._encode_rows(layout.type_name, payload, selector, None) + self.type_embeddings[layout.type_name])
        return torch.cat(embedded_parts, dim=1), torch.cat(presence_parts, dim=1)


def build_net(mode, brain, oracle, seed, ref_obs, packs_dir, join="identity"):
    """Compile a real reference pack carrying this brain; build the net with the repo's factory from the compiled config."""
    cells, signs = sample_world(0)
    env, u, obs, _ = real_obs(f"ref_{os.getpid()}", mode, cells, signs, "AF", packs_dir=packs_dir, encoder=BRAINS[brain], head=HEAD)
    assert torch.equal(obs[0], ref_obs), "brain-bearing reference pack observation differs from generated data"
    lv = u.get_level(LEVEL)
    cfg, spec = lv.brain, env.token_spec
    torch.manual_seed(1000 + seed)
    if cfg.encoder.type == "flat_mlp":
        net = NetworkFactory.build(cfg, obs_dim=spec.total_dims + (ICAP if oracle else 0), action_dim=1, token_spec=None)
    else:
        net = NetworkFactory.build(cfg, obs_dim=spec.total_dims, action_dim=1, token_spec=spec)
        if oracle:
            net.encoder = OracleTokenSetEncoder(spec, cfg.encoder)
            net._frame_layers = (net.encoder,)
    if join != "identity":
        if cfg.encoder.type == "flat_mlp" or oracle:
            raise ValueError(f"--join {join} is implemented for token_set brains without the oracle lane only")
        if code_width(join):  # rows widened outside the tree
            net.encoder = JoinTokenSetEncoder(spec, cfg.encoder, join=join)
            net._frame_layers = (net.encoder,)
        else:  # xC: scale the static owner_slot context lane here and the item_slot observation lane in feed()
            asm = net.encoder.input_assembler
            getattr(asm, asm._assemblies["variable_element"].context_buffer)[:, VE_OWNER_FIXED] *= ICAP
    return net, Layout(env), [str(getattr(d, "kind", d)) for d in lv.binding_degradations]


def world_keys(obs, sign, layout):
    r = item_rows(obs, layout)
    out = []
    for b in range(obs.shape[0]):
        out.append(
            frozenset((round(r[b, i, 1].item(), 3), round(r[b, i, 2].item(), 3), sign[b, i].item()) for i in range(ICAP) if sign[b, i] != 0)
        )
    return out


def regime(obs, sign, layout, name, gen):
    if name == "AF":
        return obs, sign
    if name == "BF":
        return permute_slots(obs, sign, af_to_bf_perm(sign), layout)
    if name == "BLOCK":  # reset-reachable: rule order chosen by a fair coin per world
        ob, sb = permute_slots(obs, sign, af_to_bf_perm(sign), layout)
        coin = torch.rand(obs.shape[0], generator=gen) < 0.5
        return torch.where(coin[:, None], ob, obs), torch.where(coin[:, None], sb, sign)
    if name == "INTER":  # occupied slots 0..n-1 randomly permuted: type independent of slot
        return permute_slots(obs, sign, random_occupied_perm(sign, gen), layout)
    if name == "SHIFT":  # out of distribution: every item moved 5 slots up (slots never occupied in training)
        perm = ((torch.arange(ICAP) + 5) % ICAP).expand(obs.shape[0], -1)
        return permute_slots(obs, sign, perm, layout)
    if name == "SPREAD":  # every item at a uniformly random slot of the whole arena: all slots occur in training
        return permute_slots(obs, sign, torch.rand(obs.shape[0], ICAP, generator=gen).argsort(1), layout)
    raise ValueError(name)


def paired_regimes(obs, sign, layout, gen):
    """Hold item order fixed across the seen and unseen rows."""
    inter = regime(obs, sign, layout, "INTER", gen)
    shifted = regime(*inter, layout, "SHIFT", gen)
    return (("INTER", *inter), ("SHIFT", *shifted))


def reassign_types(obs, sign, layout, gen):
    """Keep every item row where it is; shuffle the TYPES among the occupied slots (marker rows / oracle move, items do not)."""
    perm = random_occupied_perm(sign, gen)
    o2, s2 = permute_slots(obs, sign, perm, layout)
    s, e, _ = layout.item
    o2[:, s:e] = obs[:, s:e]
    return o2, s2


def run(job, steps, out, n_train, join, lr, schedule):
    arm, brain, seed = JOBS[job]
    mode, train_regime, oracle, _ = ARMS[arm]
    obs, sign = load_reset(out / f"data_{mode}.pt", n_train)
    try:
        with tempfile.TemporaryDirectory(dir=out) as temp:
            net, layout, degr = build_net(mode, brain, oracle, seed, obs[0], Path(temp), join)
    except Exception as e:
        return {
            "arm": arm,
            "brain": brain,
            "seed": seed,
            "join": join,
            "steps": steps,
            "lr": lr,
            "schedule": schedule,
            "error": f"{type(e).__name__}: {str(e)[:300]}",
        }
    tr_o, tr_s, te_o, te_s = obs[:n_train], sign[:n_train], obs[n_train:], sign[n_train:]
    seen = set(world_keys(tr_o, tr_s, layout))
    keep = torch.tensor([k not in seen for k in world_keys(te_o, te_s, layout)])
    te_o, te_s = te_o[keep], te_s[keep]  # held-out = worlds (type-at-cell sets) never seen in training
    validate_split(tr_o, te_o)
    gen = torch.Generator().manual_seed(777)  # data regime draw is the same for every seed/brain
    x_tr, s_tr = regime(tr_o, tr_s, layout, train_regime, gen)
    y_tr = label(x_tr, s_tr, layout)
    mu, sd = y_tr.mean(), y_tr.std()

    i_s, i_e, i_w = layout.item

    def feed(o, s):
        if join == "xC":
            o = o.clone()
            o[:, i_s:i_e].view(o.shape[0], ICAP, i_w)[:, :, ITEM_SLOT_LANE] *= ICAP
        return torch.cat([o, s], 1) if oracle else o

    xf = feed(x_tr, s_tr)
    torch.manual_seed(2000 + seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, (lambda i: 1.0 - i / steps) if schedule == "linear" else (lambda i: 1.0))
    t = time.time()
    cv_o, cv_s = regime(te_o, te_s, layout, train_regime, torch.Generator().manual_seed(99))
    cv_y = label(cv_o, cv_s, layout)
    cv_f = feed(cv_o, cv_s)

    def quick():
        with torch.no_grad():
            return ((((net(cv_f).squeeze(-1) * sd + mu) - cv_y) ** 2).mean() / ((mu - cv_y) ** 2).mean()).item()

    curve = []
    net.train()
    for i in range(steps):
        if i % 500 == 0:
            net.eval()
            curve.append(round(quick(), 4))
            net.train()
        idx = torch.randint(0, n_train, (BATCH,))
        loss = ((net(xf[idx]).squeeze(-1) - (y_tr[idx] - mu) / sd) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()

    def rel(o, s, y=None):
        y = label(o, s, layout) if y is None else y
        with torch.no_grad():
            p = net(feed(o, s)).squeeze(-1) * sd + mu
        return (((p - y) ** 2).mean() / ((mu - y) ** 2).mean()).item()  # MSE relative to the null model (train mean)

    result = {
        "arm": arm,
        "brain": brain,
        "seed": seed,
        "steps": steps,
        "join": join,
        "lr": lr,
        "schedule": schedule,
        "n_train": x_tr.shape[0],
        "input_dim": xf.shape[1],
        "n_test": int(keep.sum()),
        "degradations": degr,
        "params": sum(p.numel() for p in net.parameters()),
        "train_seconds": round(time.time() - t, 1),
        "final_train_loss": loss.item(),
        "batch": BATCH,
        "curve_every_500": curve,
    }
    pg = torch.Generator().manual_seed(4242)
    with torch.no_grad():
        result["train_rel"] = rel(x_tr[:1000], s_tr[:1000])
    for name in ("AF", "BF", "BLOCK"):
        o, s = regime(te_o, te_s, layout, name, pg)
        result[f"test_{name}"] = rel(o, s)
    for name, o, s in paired_regimes(te_o, te_s, layout, pg):
        result[f"test_{name}"] = rel(o, s)
        if name == "INTER":  # reference on the SAME held-out tensors: type counts known, binding not
            r = item_rows(o, layout)
            gsum = (g(r[:, :, 1], r[:, :, 2]) * r[:, :, 0]).sum(1)
            n, k = (s != 0).sum(1).float(), (s > 0).sum(1).float()
            y = label(o, s, layout)
            result["ref_counts_no_binding"] = ((((2 * k - n) / n * gsum - y) ** 2).mean() / ((mu - y) ** 2).mean()).item()
    # slot-swap probe: the same held-out worlds under the training regime, then with occupied slots re-permuted
    base_o, base_s = regime(te_o, te_s, layout, train_regime, torch.Generator().manual_seed(99))
    result["probe_base"] = rel(base_o, base_s)
    sw_o, sw_s = permute_slots(base_o, base_s, random_occupied_perm(base_s, pg), layout)
    assert torch.allclose(label(sw_o, sw_s, layout), label(base_o, base_s, layout), atol=1e-5)
    result["probe_swap"] = rel(sw_o, sw_s)
    with torch.no_grad():
        pa = net(feed(base_o, base_s)).squeeze(-1) * sd + mu
        pb = net(feed(sw_o, sw_s)).squeeze(-1) * sd + mu
    result["probe_swap_pred_shift_rel"] = (((pa - pb) ** 2).mean() / ((mu - label(base_o, base_s, layout)) ** 2).mean()).item()
    # type-reassign probe: items stay, types shuffled; error against the NEW label and against the OLD label
    ro, rs = reassign_types(base_o, base_s, layout, pg)
    result["probe_reassign_vs_new"] = rel(ro, rs)
    result["probe_reassign_vs_old"] = rel(ro, rs, y=label(base_o, base_s, layout))
    result["test_SPREAD"] = rel(*regime(te_o, te_s, layout, "SPREAD", torch.Generator().manual_seed(4343)))  # own generator, drawn last
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="print the number of jobs and exit")
    p.add_argument("--out", type=Path, help="experiment directory holding data_<mode>.pt")
    p.add_argument("--runs", help="name of the subdirectory of --out that receives job_<J>.json")
    p.add_argument("--job", type=int, help="job index, 0 .. number of jobs - 1")
    p.add_argument("--steps", type=int, help="optimizer steps (the learning rate decays linearly to zero over them)")
    p.add_argument("--n-train", type=int, help="the first N worlds train; later worlds unseen in training are held out")
    p.add_argument("--join", choices=JOINS, help="join-lane transform; `identity` is the tree's slot / capacity")
    p.add_argument("--lr", type=float, help="Adam learning rate (the recorded 70-job run used 2e-3)")
    p.add_argument("--schedule", choices=("linear", "constant"), help="linear decay to zero over --steps, or constant")
    args = p.parse_args()
    if args.list:
        print(len(JOBS))
        return
    missing = [
        f"--{n.replace('_', '-')}" for n in ("out", "runs", "job", "steps", "n_train", "join", "lr", "schedule") if getattr(args, n) is None
    ]
    if missing:
        p.error(f"required: {', '.join(missing)}")
    if not 0 <= args.job < len(JOBS):
        p.error("invalid job number")
    args.seed = JOBS[args.job][2]
    run_and_record(
        args, f"job_{args.job:03d}_{args.join}", lambda a: run(a.job, a.steps, a.out.resolve(), a.n_train, a.join, a.lr, a.schedule)
    )


if __name__ == "__main__":
    main()
