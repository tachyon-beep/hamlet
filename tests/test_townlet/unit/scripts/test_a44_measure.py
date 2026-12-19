"""Decision rules for the A44 M1 rollout regression."""

from __future__ import annotations

import pytest
import torch


def test_strict_decision_checks_all_seeds_and_both_means():
    from scripts.a44_encoder_join.measure import decide

    below = [0.009] * 5
    above = [0.11] * 5
    good = decide(0.1, above, below, above, below, below)
    assert good["published_pass"] and good["zeroed_pass"] and good["remove_slots"]
    assert good["zeroed_minus_published_seen"] == [0.0] * 5
    assert not decide(0.1, above, below, below, below, below)["remove_slots"]
    assert not decide(0.1, above, below, above, [0.0091] * 5, below)["remove_slots"]
    assert not decide(0.1, above, below, above, below[:4] + [0.011], below)["zeroed_pass"]
    assert not decide(0.1, below, below, above, below, below)["published_pass"]
    with pytest.raises(ValueError):
        decide(0.1, above, below, above, below[:4], below)
    with pytest.raises(ValueError):
        decide(0.1, above, below, above, below, [float("nan")] * 5)


def test_grid_is_complete_and_the_redesign_reuses_exactly_the_matched_controls():
    from scripts.a44_encoder_join.measure import jobs

    primary, redesign = jobs("primary"), jobs("redesign")
    assert len({j.name for j in primary}) == len(primary) == 120
    assert len({j.name for j in redesign}) == len(redesign) == 80
    assert {j.variant for j in redesign} == {"gated"}
    assert {j.variant for j in primary} == {"stock", "shared"}
    for j in primary:
        if j.variant == "stock":
            assert j.slot_lanes == "published"
    assert {(j.members, j.brain, j.identity, j.seed, j.slot_lanes) for j in primary} == {
        (j.members, j.brain, j.identity, j.seed, j.slot_lanes) for j in redesign
    }


def test_generated_miniature_rollout_has_disjoint_trajectories_and_matched_shifts(tmp_path):
    from scripts.a44_encoder_join.measure import dataset, digest
    from scripts.a44_encoder_join.rollout import compile_probe

    world = compile_probe(tmp_path, members=3, brain="imlp", identity="none")
    data = dataset(world, train=12, test=8, batch=4)
    assert data["train"]["y"].numel() == 12 * 8
    assert torch.equal(data["seen"]["y"], data["unseen"]["y"])
    assert torch.all(data["swap_a"]["y"] != data["swap_b"]["y"])
    assert digest(data) == digest(dataset(world, train=12, test=8, batch=6))
    data["train"]["obs"][0, 0] += 1.0
    assert digest(data) != digest(dataset(world, train=12, test=8, batch=6))


def test_evidence_is_replayable_across_brains_and_cannot_be_replaced(tmp_path, monkeypatch):
    from scripts.a44_encoder_join import measure

    def small(world):
        return generate(world, train=16, test=8, batch=4)

    generate = measure.dataset
    monkeypatch.setattr(measure, "dataset", small)
    # This exercises the storage and scoring path without training on the fixture.
    monkeypatch.setattr(measure, "_fit", lambda model, train, seed: (train["y"].mean(), train["y"].std()))
    for stage in ("primary", "redesign"):
        (tmp_path / stage).mkdir()
    info = measure._prepare(tmp_path, 3)
    path = tmp_path / "manifest.json"
    measure.save_json(path, {"datasets": {"3": info}})
    with pytest.raises(FileExistsError):
        measure.save_json(path, {"datasets": {}})
    job = measure.Job(3, "attn", "learned", 0, "shared", "zeroed")
    original = measure._run(tmp_path, "primary", job)
    second = measure._run(tmp_path, "redesign", measure.Job(3, "attn", "learned", 0, "gated", "zeroed"))
    assert original["initial"] == second["initial"]
    assert original["params"] == second["params"]
    assert original["predictions"] != second["predictions"]
    with pytest.raises(FileExistsError):
        measure._run(tmp_path, "primary", job)
    measure._world.cache_clear()
    measure._data.cache_clear()
