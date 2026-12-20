from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from tests.test_townlet.utils.builders import make_test_recorded_step
from townlet.environment.reward_ledger import reward_inputs_for_lane
from townlet.recording.data_structures import deserialize_step


def test_reward_reconciliation_scales_with_terms_even_when_delivered_is_zero():
    from tests.test_townlet.helpers.reward_ledger import reconcile

    reconcile(0.0, 2**28, 1.0, 0.0, -(2**28))
    with pytest.raises(ValueError, match="Reward ledger"):
        reconcile(0.0, 2**28, 2**16, 0.0, -(2**28))


@pytest.mark.parametrize(
    ("key", "wrong"),
    [
        ("composition_reward", 0.0),
        ("total_reward", 1e-7),
        ("extrinsic_reward", float(2**60 + 256)),
        ("extrinsic_reward", 2**60 + 1),
        ("adjustment_reward", -1e-8),
    ],
)
def test_recording_metadata_requires_exact_derivation_from_frames(key, wrong):
    from townlet.recording.data_structures import reconcile_recording_episode

    frame = {
        "reward": 0.0,
        "extrinsic_reward": float(2**60),
        "intrinsic_reward": 1.0,
        "shaping_reward": float(-(2**60)),
        "adjustment_reward": 0.0,
        "composition_reward": -1.0,
    }
    metadata = {**frame, "total_reward": frame["reward"]}
    reconcile_recording_episode(metadata, [frame])
    with pytest.raises(ValueError, match=key):
        reconcile_recording_episode({**metadata, key: wrong}, [frame])


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")])],
)
def test_recorded_term_carries_exact_binary32_payment(device):
    """A recorded product rounds once, even when it is negative, subnormal or at the finite limit."""
    limit = torch.finfo(torch.float32)
    values = torch.tensor([[-0.8, limit.max, limit.max, -limit.tiny, limit.tiny, 7.0]], device=device)
    weights = torch.tensor([[0.9, -1.0, 0.5, 0.5, 2**-24, 0.0]], device=device)
    contributions = values * weights
    subtotal = contributions[0]
    zero = torch.zeros_like(subtotal)
    info = {
        "reward_terms": {"values": values, "weights": weights, "terms": contributions, "fired": torch.ones_like(values, dtype=torch.bool)},
        "reward_components": {
            "subtotal": subtotal,
            "intrinsic_fired": zero.bool(),
            "provider_intrinsic_raw": zero,
            "intrinsic_raw": zero,
            "runtime_intrinsic_scale": zero,
        },
        "intrinsic_weight": zero,
    }
    reference = values.cpu() * weights.cpu()
    assert torch.equal(contributions.cpu(), reference)
    for lane, paid in enumerate(reference[0].tolist()):
        program = SimpleNamespace(terms=(SimpleNamespace(id="weighted", ledger="extrinsic"),), base_weight=None)
        inputs = reward_inputs_for_lane(info, program, lane)
        step = asdict(make_test_recorded_step(reward=paid))
        step["reward_inputs"] = inputs
        [term] = deserialize_step(step).reward_inputs["terms"]
        assert term == {
            "id": "weighted",
            "ledger": "extrinsic",
            "fired": True,
            "value": values[0, lane].item(),
            "weight": weights[0, lane].item(),
            "contribution": paid,
        }
        inputs["terms"][0]["contribution"] = 0.0 if paid else 1.0
        with pytest.raises(ValueError, match="weighted"):
            deserialize_step(step)


@pytest.mark.parametrize(("key", "value"), [("value", 1.0 + 2**-35), ("weight", 2**129), ("contribution", 1.0 + 2**-35)])
def test_recording_rejects_operands_that_cannot_be_observed_in_a_binary32_term(key, value):
    step = asdict(make_test_recorded_step())
    step["reward_inputs"]["terms"][0][key] = value
    with pytest.raises(ValueError, match="pay"):
        deserialize_step(step)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")])],
)
def test_recorded_novelty_preserves_scale_then_base_rounding_without_ordinary_terms(device):
    """The diagnostic base-weighted reading loses information when the runtime applies scale first."""
    raw, scale, base, weight = (torch.tensor([x], device=device) for x in (0.1, 0.7, 0.3, -0.6))
    paid = raw * scale * base * weight
    reordered = raw * base * scale * weight
    assert paid.item() != reordered.item()
    assert paid.item() == (raw.cpu() * scale.cpu() * base.cpu() * weight.cpu()).item()
    no_terms = torch.empty((0, 1), device=device)
    info = {
        "reward_terms": {"values": no_terms, "weights": no_terms, "terms": no_terms, "fired": no_terms.bool()},
        "reward_components": {
            "subtotal": paid,
            "intrinsic_fired": torch.ones_like(paid, dtype=torch.bool),
            "provider_intrinsic_raw": raw,
            "intrinsic_raw": raw * base,
            "runtime_intrinsic_scale": scale,
        },
        "intrinsic_weight": weight,
    }
    program = SimpleNamespace(terms=(), base_weight=0.3)
    inputs = reward_inputs_for_lane(info, program, 0)
    step = asdict(make_test_recorded_step(reward=paid.item()))
    step.update(reward_inputs=inputs, extrinsic_reward=0.0, intrinsic_reward=paid.item())
    assert deserialize_step(step).reward_inputs["terms"] == []
    step.update(reward=reordered.item(), intrinsic_reward=reordered.item())
    inputs["subtotal"] = reordered.item()
    with pytest.raises(ValueError, match="intrinsic ledger"):
        deserialize_step(step)
