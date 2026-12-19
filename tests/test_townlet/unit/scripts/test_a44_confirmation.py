"""A44 production confirmation must use the measured arms and compare exact inputs and outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch


def test_matching_reproduction_checks_every_fit_and_detects_one_wrong_digest():
    from scripts.a44_encoder_join.measure import check_replay, jobs

    evidence = Path(__file__).resolve().parents[4] / "scripts" / "a44_encoder_join" / "results"
    runs = []
    for file, source, target in (("m1-primary.json", "stock", "coordinates"), ("m1-redesign.json", "gated", "members")):
        saved = json.loads((evidence / file).read_text())
        runs.extend(dict(r, variant=target) for r in saved["runs"] if r["variant"] == source and r["slot_lanes"] == "published")
    assert len(jobs("production")) == len(runs) == 80
    assert {j.variant for j in jobs("production")} == {"coordinates", "members"}
    assert all(j.slot_lanes == "published" for j in jobs("production"))
    assert check_replay(saved["manifest"], runs) == {"data": 2, "initial": 80, "predictions": 80}
    runs[7]["predictions"] = "corrupt"
    assert check_replay(saved["manifest"], runs) == {"data": 2, "initial": 80, "predictions": 79}
    with pytest.raises(ValueError):
        check_replay(saved["manifest"], runs[:-1])
    with pytest.raises(ValueError):
        check_replay(saved["manifest"], runs[:-1] + runs[:1])


def test_flat_task_reconstructs_reference_population_before_birthing_real_items():
    from scripts.a44_encoder_join.confirm_flat import _cases

    data = _cases()
    assert len(data["train"]) == 4976
    assert len(data["test"]) == 883
    assert data["train"][0] == ((0, (2, 0)), (1, (2, 2)))
    assert data["test"][0] == ((3, (4, 2)), (1, (1, 1)), (3, (3, 0)))
    assert {frozenset(row) for row in data["train"]}.isdisjoint(frozenset(row) for row in data["test"])
    for examples in data.values():
        for row in examples:
            assert max(sum(t == label for t, _ in row) for label in range(4)) <= 3


def test_flat_confirmation_reads_real_groups_and_checks_the_networks_expansion(tmp_path):
    from scripts.a44_encoder_join.confirm_flat import _collect, _compile, check_one_hot
    from scripts.item_identity_135.packlib import LEVEL
    from townlet.agent.network_factory import NetworkFactory

    universe = _compile(tmp_path)
    level = universe.get_level(LEVEL)
    cases = [((0, (4, 0)), (1, (1, 1))), ((1, (4, 0)), (0, (1, 1))), ((2, (4, 0)), (3, (1, 1)))]
    data = _collect(universe, cases, batch=2)
    assert torch.equal(data["y"], torch.tensor([1.0, -1.0, 0.5]))
    spec = level.token_spec
    net = NetworkFactory.build(level.brain, obs_dim=spec.total_dims, action_dim=1, token_spec=spec)
    width = check_one_hot(net, data["obs"], spec)
    assert width == spec.total_dims + 13 * 3
    net.flat_selector = torch.nn.Identity()
    with pytest.raises(ValueError, match="width"):
        check_one_hot(net, data["obs"], spec)
