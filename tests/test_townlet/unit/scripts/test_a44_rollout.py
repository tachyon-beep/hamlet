"""Exercise the A44 M1 measurement on short real trajectories, without training."""

from __future__ import annotations

import pytest
import torch


def test_respawn_moves_a_new_item_into_the_vacated_row_and_charge_keeps_decaying(tmp_path):
    from scripts.a44_encoder_join.rollout import collect, compile_probe

    world = compile_probe(tmp_path, members=3, brain="imlp", identity="none")
    data = collect(world, first=40, count=4, offset=0, ticks=4)
    assert data["obs"].shape[0] == 16
    assert data["counts"].min().item() >= 2
    assert data["counts"].max().item() <= 4
    assert torch.equal(data["ids"][0], data["ids"][1])
    assert int((data["ids"][1] != data["ids"][2]).sum()) == 1
    assert (data["values"][0, 0] - data["values"][1, 0]).tolist() == [1 / 128] * 3


def test_same_world_moves_to_held_out_rows_with_no_change_to_state_or_target(tmp_path):
    from scripts.a44_encoder_join.rollout import collect, compile_probe, verify_pair

    world = compile_probe(tmp_path, members=1, brain="attn", identity="learned")
    seen = collect(world, first=14, count=5, offset=0, ticks=4)
    shifted = collect(world, first=14, count=5, offset=4, ticks=4)
    assert torch.equal(seen["y"], shifted["y"])
    assert torch.equal(seen["reference"], shifted["reference"])
    assert seen["values"][:, 4:].count_nonzero() == 0
    assert torch.equal(shifted["values"][:, 4:], seen["values"][:, :4])
    verify_pair(world, seen, shifted)
    shifted["obs"][1, 0] += 1
    with pytest.raises(ValueError, match="paired"):
        verify_pair(world, seen, shifted)


def test_target_uses_position_and_charge_from_the_live_item_and_tracks_equal_sum_swaps(tmp_path):
    from scripts.a44_encoder_join.rollout import collect, compile_probe

    world = compile_probe(tmp_path, members=3, brain="attn", identity="none")
    a, b = (collect(world, first=17, count=4, offset=0, ticks=1, swapped=flip) for flip in (False, True))
    assert torch.equal(a["values"].sum(dim=-1), b["values"].sum(dim=-1))
    assert torch.equal(a["values"][:, 0], b["values"][:, 1])
    assert torch.equal(a["reference"], b["reference"])
    assert torch.all(a["y"] != b["y"])
    for row in a, b:
        (x0, y0), (x1, y1) = row["cells"][0, :2].tolist()
        u, v = row["values"][0, :2, 0].tolist()
        assert row["y"][0].item() == u * (0.5 + (x0 - y0) / 4) + v * (0.5 + (x1 - y1) / 4)


def test_collection_is_bit_exact_independent_of_batch_width_and_torch_global_rng(tmp_path):
    from scripts.a44_encoder_join.rollout import collect, compile_probe

    world = compile_probe(tmp_path, members=1, brain="imlp", identity="none")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        both = collect(world, first=17, count=2, offset=0, ticks=4)
        torch.manual_seed(64)
        one = collect(world, first=18, count=1, offset=0, ticks=4)
    for name in ("obs", "y", "reference", "values", "actions"):
        assert torch.equal(both[name][4:], one[name]), name


def test_three_descriptors_are_linearly_independent_without_slot_or_identity(tmp_path):
    from scripts.a44_encoder_join.rollout import compile_probe, descriptor_rank
    from scripts.item_identity_135.packlib import LEVEL

    world = compile_probe(tmp_path, members=3, brain="imlp", identity="none")
    assert descriptor_rank(world.get_level(LEVEL).token_spec) == 3


@pytest.mark.parametrize("brain", ["imlp", "attn"])
@pytest.mark.parametrize("identity", ["none", "learned"])
def test_only_member_sensitive_join_can_distinguish_the_zeroed_swaps(tmp_path, brain, identity):
    from scripts.a44_encoder_join.join import build_model
    from scripts.a44_encoder_join.rollout import collect, compile_probe

    world = compile_probe(tmp_path, members=3, brain=brain, identity=identity)
    obs = [collect(world, first=22, count=5, offset=0, ticks=1, swapped=flip)["obs"] for flip in (False, True)]
    shift = collect(world, first=22, count=5, offset=4, ticks=1, swapped=False)["obs"]
    stock = build_model(world, variant="stock", slot_lanes="published", seed=4)
    for variant in ("shared", "gated"):
        net = build_model(world, variant=variant, slot_lanes="zeroed", seed=4)
        assert stock.state_dict().keys() == net.state_dict().keys()
        for key, weight in stock.state_dict().items():
            assert torch.equal(weight, net.state_dict()[key]), key
        with torch.no_grad():
            a, b = (net.encoder(o) for o in obs)
            torch.testing.assert_close(a, net.encoder(shift), atol=1e-6, rtol=1e-5)
            if variant == "shared":
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
            else:
                assert torch.all((a - b).abs().amax(dim=1) > 1e-6)


@pytest.mark.parametrize("brain", ["imlp", "attn"])
@pytest.mark.parametrize("identity", ["none", "learned"])
def test_built_member_join_reproduces_experimental_forward_and_gradient(tmp_path, brain, identity):
    from scripts.a44_encoder_join.join import build_model
    from scripts.a44_encoder_join.rollout import collect, compile_probe

    base = compile_probe(tmp_path, members=3, brain=brain, identity=identity)
    built = compile_probe(tmp_path, members=3, brain=brain, identity=identity, item_join="members")
    obs = collect(base, first=6, count=3, offset=4, ticks=4)["obs"]
    experiment = build_model(base, variant="gated", slot_lanes="published", seed=3)
    production = build_model(built, variant="stock", slot_lanes="published", seed=3)
    a, b = experiment(obs), production(obs)
    assert torch.equal(a, b)
    a.sum().backward()
    b.sum().backward()
    for (name, p), (other, q) in zip(experiment.named_parameters(), production.named_parameters(), strict=True):
        assert name == other
        assert torch.equal(p.grad, q.grad), name
