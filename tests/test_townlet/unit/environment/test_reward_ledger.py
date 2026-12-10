import pytest


def test_reward_reconciliation_scales_with_terms_even_when_delivered_is_zero():
    from tests.test_townlet.helpers.reward_ledger import reconcile

    reconcile(0.0, 2**28, 1.0, 0.0, -(2**28))
    with pytest.raises(ValueError, match="Reward ledger"):
        reconcile(0.0, 2**28, 2**16, 0.0, -(2**28))


@pytest.mark.parametrize(
    ("key", "wrong"),
    [("composition_reward", 0.0), ("total_reward", 1e-7), ("extrinsic_reward", float(2**60 + 256)), ("extrinsic_reward", 2**60 + 1)],
)
def test_recording_metadata_requires_exact_derivation_from_frames(key, wrong):
    from townlet.recording.data_structures import reconcile_recording_episode

    frame = {
        "reward": 0.0,
        "extrinsic_reward": float(2**60),
        "intrinsic_reward": 1.0,
        "shaping_reward": float(-(2**60)),
        "composition_reward": -1.0,
    }
    metadata = {**frame, "total_reward": frame["reward"]}
    reconcile_recording_episode(metadata, [frame])
    with pytest.raises(ValueError, match=key):
        reconcile_recording_episode({**metadata, key: wrong}, [frame])
