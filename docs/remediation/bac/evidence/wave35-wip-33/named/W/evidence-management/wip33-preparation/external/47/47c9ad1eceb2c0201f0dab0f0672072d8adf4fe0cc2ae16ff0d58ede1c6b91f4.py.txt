"""Explicit two-device pytest selection for the BAC unindexed-switch duty."""

import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from townlet.config.bac_options import ReplayOptions
from townlet.exploration.rng_custody import process_rng_domain
from townlet.training.prioritized_replay_buffer import PrioritizedReplayBuffer
from townlet.training.replay_buffer import ReplayBuffer
from townlet.training.replay_contract import ReplayRequest
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer
from townlet.training.state import RewardTensor


def switch_owner(family, selector):
    if family == "flat":
        return ReplayBuffer(4, selector)
    if family == "per":
        return PrioritizedReplayBuffer(4, 1.0, 0.0, False, selector)
    options = ReplayOptions(
        sampling_mode="successive_without_replacement", uniform_sequence_adapter="legacy_episode_length_with_replacement",
        sequence_mode="fixed_full", retention_mode="whole_episode", sequence_objective="window_mean", priority_reduction="max_abs",
    )
    if family == "sequence":
        return SequentialReplayBuffer.for_replay(4, selector, options=options, action_dim=2, legality_mode="captured")
    assert family == "sequence-per"
    return SequentialReplayBuffer.for_prioritized_replay(
        4, selector, options=options, action_dim=2, legality_mode="captured", alpha=0.6, beta=0.4,
        beta_annealing=False, beta_vector_tick_horizon=100, current_vector_tick=0, rng=np.random.default_rng(911), origin="authored",
    )


@pytest.mark.parametrize("family", ("flat", "per", "sequence", "sequence-per"))
def test_unindexed_replay_switch(family, record_property):
    """After each switch, retain rows on the CUDA device selected at push time."""
    assert torch.cuda.device_count() == 2
    selector = torch.device("cuda")
    owner = switch_owner(family, selector)
    recurrent = isinstance(owner, SequentialReplayBuffer)
    devices = [f"GPU-{str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-')}" for i in range(2)]
    observations = []
    domain = process_rng_domain()
    real_sync = torch.cuda.synchronize
    for turn, target in enumerate((0, 1, 0)):
        with torch.cuda.device(target):
            owner.clear()
            values = torch.arange(8, dtype=torch.float32).reshape(4, 2) + 10 * turn
            flat = torch.arange(4, dtype=torch.float32)
            rewards = RewardTensor(flat, extrinsic=flat, intrinsic=None, shaping=None, is_composed=False)
            begin = time.monotonic_ns()
            enrolled_before = list(domain._members[owner.rng_participant].cuda_devices)
            push_syncs = []

            def push_sync(index):
                real_sync(index)
                push_syncs.append(index)

            with patch.object(torch.cuda, "synchronize", push_sync):
                masks = torch.ones(4, 2, dtype=torch.bool)
                if recurrent:
                    episode = dict(observations=values, actions=flat.long() % 2, rewards=flat, next_observations=values + 1,
                                   dones=torch.tensor([False, False, False, True]))
                    owner.store_captured_episode(episode, next_action_masks=masks, legality_recorded=torch.ones(4, dtype=torch.bool))
                else:
                    owner.push_recorded(values, flat.long() % 2, rewards, values + 1, flat.bool(), masks)
            enrolled_after_push = list(domain._members[owner.rng_participant].cuda_devices)
            sample_syncs = []

            def sample_sync(index):
                real_sync(index)
                sample_syncs.append(index)

            with patch.object(torch.cuda, "synchronize", sample_sync):
                if recurrent:
                    request = ReplayRequest(1, 2, 1, "successive_without_replacement", "fixed_full", "window_mean")
                    sample = owner.sample_batch(request, lineage=None).observations
                else:
                    sample = owner.sample(2, lineage=None)["observations"]
            enrolled_after_sample = list(domain._members[owner.rng_participant].cuda_devices)
            stored = owner.episodes[0]["observations"] if recurrent else owner.observations
            assert stored is not None and stored.is_cuda and owner.device is selector
            actual = stored.cpu().tolist()
            observations.append(
                {
                    "selected": torch.cuda.current_device(),
                    "sample_device": str(sample.device),
                    "sample_rows": sample.cpu().tolist(),
                    "enrolled_before": enrolled_before,
                    "enrolled_after_push": enrolled_after_push,
                    "enrolled_after_sample": enrolled_after_sample,
                    "completed_push_devices": push_syncs,
                    "completed_sample_devices": sample_syncs,
                    "selector": str(owner.device),
                    "storage_device": str(stored.device),
                    "rows": actual,
                    "start_ns": begin,
                    "end_ns": time.monotonic_ns(),
                }
            )
            assert stored.device == torch.device("cuda", target) and actual == values.tolist()
    state = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    record_property(
        "bac_cuda_unindexed_switch_v1",
        json.dumps(
            {
                "schema": "bac-hardware-unindexed-switch-v1",
                "family": family,
                "pid": os.getpid(),
                "start_identity": state[19],
                "owner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "physical_uuids": devices,
                "observations": observations,
            },
            sort_keys=True,
        ),
    )
