#!/usr/bin/env python3
"""A44 pre-measurement: does joining item state to its item INSIDE the encoder bind the two?

    uv run python scripts/a44_encoder_join/encoder_join_train.py --out DIR --runs NAME --variant own \
        --slot-lanes published --brain imlp --seed 0 --steps 3000 --lr 2e-3 --schedule linear --n-train 5000

The task, data, split, slot regimes, label, references and probe are those of
scripts/item_identity_135/state_train.py (the item-STATE experiment of issue #135): DIR/data_identical.pt
holds real reset observations, each item's exposed value is drawn per instance, and the label is the sum
over items of value_i * g(position_i). Nothing is added to any row and no lane is re-encoded.

The one change is in the network, outside the tree. Item row i and the item-profile variable rows whose
owner slot is i are joined by a STATIC gather: the compiled layout already says which variable rows belong
to which item slot. Each present variable row adds a projection of its payload (plus, under
``slot_identity: learned``, its variable's learned row) to its item's row at the point where
``TokenSetEncoder._encode_rows`` injects a learned identity: ahead of the ReLU inside an interaction_mlp
row encoder, after the projection of a linear one. The variable rows stay in the pool as they are.

Variants: ``own``     the projection is a new zero-initialised Linear without bias (new parameters);
          ``shared``  the projection is the variable_element row encoder's own first layer (no new parameters).

Slot lanes: ``published``  every row is read as the tree publishes it;
            ``zeroed``     the encoder does not read the two slot coordinates: ``item_slot`` on item rows
                           and ``owner_slot`` on variable rows are set to zero before the rows are
                           encoded. The network then has no slot input at all, so its error on slots
                           never occupied in training equals its error on trained slots by construction.
                           The arm shows what the join costs or keeps without the coordinate.

CPU only. Supervised regression on reset observations; there is no reinforcement learning here.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.a44_encoder_join.artifacts import load_reset, run_and_record, validate_split
from scripts.a44_encoder_join.join import SET_BRAINS, SLOT_LANES, EncoderJoinTokenSetEncoder
from scripts.item_identity_135.binding_common import Layout, g, item_rows, real_obs, sample_world
from scripts.item_identity_135.binding_train import HEAD, paired_regimes, regime
from scripts.item_identity_135.ext_common import ICAP, brain_config, constant_lanes, fit, ref_rel, split
from scripts.item_identity_135.packlib import LEVEL
from scripts.item_identity_135.state_common import VALUE_SEED, slot_values, state_label, write_values
from townlet.agent.network_factory import NetworkFactory

torch.set_num_threads(1)

VARIANTS = ("own", "shared")


def build(brain, seed, ref_obs, packs_dir, variant, slot_lanes):
    """Compile the reference pack, check it against the stored data, build with the repository's factory
    and swap in the joining encoder: the steps and seeding of ext_common.build."""
    cells, signs = sample_world(0)
    env, universe, obs, _ = real_obs(
        f"ref_{os.getpid()}", "identical", cells, signs, "AF", packs_dir=packs_dir, encoder=brain_config(brain, "learned"), head=HEAD
    )
    assert torch.equal(obs[0], ref_obs), "brain-bearing reference pack observation differs from generated data"
    cfg, spec = universe.get_level(LEVEL).brain, env.token_spec
    layout = Layout(env)
    torch.manual_seed(1000 + seed)
    net = NetworkFactory.build(cfg, obs_dim=spec.total_dims, action_dim=1, token_spec=spec)
    net.encoder = EncoderJoinTokenSetEncoder(
        spec, cfg.encoder, blocks=[block[0] for block in layout.blocks], variant=variant, slot_lanes=slot_lanes
    )
    net._frame_layers = (net.encoder,)
    return net, layout


def run(args):
    out = args.out.resolve()
    obs, sign = load_reset(out / "data_identical.pt", args.n_train)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        net, layout = build(args.brain, args.seed, obs[0], Path(temp), args.variant, args.slot_lanes)
    values = torch.rand(obs.shape[0], ICAP, generator=torch.Generator().manual_seed(VALUE_SEED))
    obs = write_values(obs, values, layout)
    tr_o, tr_s, te_o, te_s = split(obs, sign, layout, args.n_train)
    validate_split(tr_o, te_o)
    x_tr, _ = regime(tr_o, tr_s, layout, "INTER", torch.Generator().manual_seed(777))
    y_tr = state_label(x_tr, layout)
    cv_o, _ = regime(te_o, te_s, layout, "INTER", torch.Generator().manual_seed(99))
    _, rel, mu, info = fit(net, x_tr, y_tr, (cv_o, state_label(cv_o, layout)), args.steps, args.lr, args.schedule, args.seed)
    const, width = constant_lanes(x_tr)
    res = {
        "task": "state",
        "arm": f"encoder_join_{args.variant}" + ("" if args.slot_lanes == "published" else "_slot_lanes_zeroed"),
        "brain": args.brain,
        "join": "identity",
        "seed": args.seed,
        "n_train": x_tr.shape[0],
        "n_test": te_o.shape[0],
        "input_dim": x_tr.shape[1],
        **info,
    }
    res["input_constant_columns"] = f"{const}/{width}"
    pg = torch.Generator().manual_seed(4242)
    for name, o, _ in paired_regimes(te_o, te_s, layout, pg):
        y = state_label(o, layout)
        res[f"test_{name}"] = rel(o, y)
        # references on the SAME held-out tensors, as in state_train.py; the SHIFT pair shows that
        # the no-binding reader, which ignores slots, scores the same on slots never occupied in training
        r = item_rows(o, layout)
        gi = g(r[:, :, 1], r[:, :, 2]) * r[:, :, 0]
        v, n = slot_values(o, layout), r[:, :, 0].sum(1)
        prefix = "ref_" if name == "INTER" else "ref_unseen_"
        res[f"{prefix}values_without_binding"] = ref_rel(v.sum(1) / n * gi.sum(1), y, mu)
        res[f"{prefix}positions_only"] = ref_rel(0.5 * gi.sum(1), y, mu)
        if name == "INTER":
            perm = torch.rand(o.shape[0], ICAP, generator=pg).masked_fill(r[:, :, 0] == 0, 2.0).argsort(1)
            o2 = write_values(o, v.gather(1, perm), layout)
            assert torch.allclose(slot_values(o2, layout).sum(1), v.sum(1), atol=1e-5)
            res["probe_redeal_vs_new"] = rel(o2, state_label(o2, layout))
            res["probe_redeal_vs_old"] = rel(o2, y)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="experiment directory holding data_identical.pt")
    p.add_argument("--runs", required=True, help="subdirectory of --out that receives the job's json")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--slot-lanes", required=True, choices=SLOT_LANES, help="whether the encoder reads item_slot and owner_slot")
    p.add_argument("--brain", required=True, choices=SET_BRAINS)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--lr", required=True, type=float)
    p.add_argument("--schedule", required=True, choices=("linear", "constant"))
    p.add_argument("--n-train", required=True, type=int)
    args = p.parse_args()
    run_and_record(args, f"state_encoder_join_{args.variant}_{args.slot_lanes}_{args.brain}", run)


if __name__ == "__main__":
    main()
