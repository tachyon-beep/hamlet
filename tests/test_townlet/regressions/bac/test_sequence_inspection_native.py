"""Offline sequence inspection, relocation and refusal by a current native learner."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import equal, make_parent
from townlet.training.historical_checkpoint import archive_standalone_replay
from townlet.universe.compiler import UniverseCompiler


def _episode(width, reward, *, interior_terminal):
    observations = torch.arange(3 * width, dtype=torch.float32).reshape(3, width) / 100
    return {
        "observations": observations,
        "actions": torch.zeros(3, dtype=torch.int64),
        "rewards": torch.tensor([reward, reward + 1, reward + 2], dtype=torch.float32),
        "rewards_extrinsic": torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32),
        "rewards_shaping": torch.tensor([-0.25, 0.0, 0.25], dtype=torch.float32),
        "next_observations": observations + 0.125,
        "dones": torch.tensor([False, True, False] if interior_terminal else [False, False, True]),
    }


@pytest.mark.parametrize("second_episode", [False, True], ids=["one-episode", "two-episodes"])
def test_relocated_sequence_archive_stays_inspectable_and_refuses_native_restore(tmp_path, second_episode):
    compiled = UniverseCompiler().compile(Path("configs/test/bac_remediation/recurrent"), primary_level="L0_0_minimal", use_cache=False)
    receiver = make_parent(compiled)
    episodes = [_episode(receiver.env.observation_dim, 17.0, interior_terminal=True)]
    if second_episode:
        episodes.append(_episode(receiver.env.observation_dim, 7.0, interior_terminal=False))
    for episode in episodes:
        episode["rewards_intrinsic"] = None
    count = 3 * len(episodes)
    raw = dict(
        format_version=5,
        replay_kind="sequential",
        capacity=receiver.population.replay_buffer.capacity,
        num_transitions=count,
        episodes=episodes,
    )
    archive = archive_standalone_replay(raw)
    original = copy.deepcopy(raw)
    digest = archive.source_digest
    for generation in range(2):
        assert archive.source_formats == {"scope": "standalone_replay", "replay": 5, "replay_kind": "sequential"}
        assert archive.source_digest == digest
        assert archive.reward_semantics == "historical_recorded_pre_fix"
        assert archive.approval_reference == "BAC-HISTORY-A-2026-11-01"
        rows = archive.query_rows(offset=0, limit=count)
        for key in episodes[0]:
            if key == "rewards_intrinsic":
                assert key not in rows and not rows[key + "_present"].any()
            else:
                equal(rows[key], torch.cat([episode[key] for episode in episodes]))
        assert rows["rewards_extrinsic_present"].all() and rows["rewards_shaping_present"].all()
        equal(rows["episode_ids"], torch.arange(len(episodes)).repeat_interleave(3))
        receipt = archive.export(tmp_path / f"export-{generation}.pt")
        assert receipt.row_count == count and receipt.source_digest == digest
        moved = receipt.destination.rename(tmp_path / f"relocated-{generation}.pt")
        raw = torch.load(moved, map_location="cpu", weights_only=True)
        equal(original, raw)
        archive = archive_standalone_replay(raw)
    receiver.bind()
    before = receiver.population.capture_native_checkpoint_data(mode="initial")
    wrong = copy.deepcopy(before)
    wrong["replay_buffer"] = raw
    with pytest.raises(ValueError, match="format|version|captured|replay"):
        receiver.population.prepare_native_checkpoint_data(wrong, mode="initial")
    equal(receiver.population.capture_native_checkpoint_data(mode="initial"), before)
    equal(archive.original_state, original)
