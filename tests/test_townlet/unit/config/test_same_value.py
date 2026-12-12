"""``same_value`` compares receipts exactly as ``torch.equal`` would, at one host sync per device.

Structure, dtypes, devices and shapes refuse eagerly; the tensors' elements are reduced on their
own device, so a comparison of many tensors costs at most one sync per device group.
"""

from __future__ import annotations

import warnings

import pytest
import torch

from townlet.config.world_roster import same_value

# The sync debug mode's warning per synchronizing operation (its one-off "prototype" notice is not one).
SYNC = "called a synchronizing CUDA operation"
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def _tensors(count: int, device: str = "cpu") -> list[torch.Tensor]:
    return [torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3) + index for index in range(count)]


def _syncs(compare) -> tuple[bool, int]:
    """``compare()``'s result and how many host syncs it took, by torch's sync debug mode."""
    torch.cuda.synchronize()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            result = compare()
        finally:
            torch.cuda.set_sync_debug_mode(0)
    return result, sum(str(warning.message).startswith(SYNC) for warning in caught)


@pytest.mark.parametrize("position", [0, 3, 6], ids=["first", "middle", "last"])
def test_a_difference_in_one_tensor_among_many_is_found(position: int) -> None:
    left = _tensors(7)
    right = [tensor.clone() for tensor in left]
    assert same_value({"vfs": left}, {"vfs": right})
    right[position][1, 2] += 1.0
    assert not same_value({"vfs": left}, {"vfs": right})


def test_nan_is_unequal_to_itself_and_negative_zero_equals_zero() -> None:
    nan = torch.tensor([1.0, float("nan")])
    assert not same_value(nan, nan.clone())
    assert not torch.equal(nan, nan.clone())
    assert same_value(torch.tensor([-0.0]), torch.tensor([0.0]))
    assert torch.equal(torch.tensor([-0.0]), torch.tensor([0.0]))


def test_dtype_and_shape_mismatches_refuse() -> None:
    base = torch.zeros(2, 3)
    assert not same_value([base, base], [base, base.to(torch.float64)])
    assert not same_value([base, base], [base, base.reshape(3, 2)])
    assert not same_value({"a": base}, {"a": base, "b": base})


@pytest.mark.gpu
@CUDA
def test_a_device_mismatch_refuses() -> None:
    assert not same_value(torch.zeros(3), torch.zeros(3, device="cuda"))


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("differ", ["none", "cpu", "cuda"])
def test_tensors_on_two_devices_are_compared_in_one_call(differ: str) -> None:
    left = {"host": _tensors(3), "device": _tensors(3, "cuda")}
    right = {"host": [tensor.clone() for tensor in left["host"]], "device": [tensor.clone() for tensor in left["device"]]}
    if differ == "cpu":
        right["host"][1][0, 0] = -1.0
    if differ == "cuda":
        right["device"][1][0, 0] = -1.0
    assert same_value(left, right) is (differ == "none")


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("count", [1, 8, 64])
def test_a_comparison_costs_one_sync_per_device_group_whatever_the_tensor_count(count: int) -> None:
    left = {"host": _tensors(count), "device": _tensors(count, "cuda")}
    right = {"host": [tensor.clone() for tensor in left["host"]], "device": [tensor.clone() for tensor in left["device"]]}
    assert _syncs(lambda: same_value(left, right)) == (True, 1)
    right["device"][count - 1][0, 0] = -1.0
    assert _syncs(lambda: same_value(left, right)) == (False, 1)


@pytest.mark.gpu
@CUDA
def test_a_structural_mismatch_refuses_before_any_element_is_read() -> None:
    left = _tensors(8, "cuda")
    right = [tensor.clone() for tensor in left]
    right[-1] = right[-1].reshape(3, 2)
    assert _syncs(lambda: same_value(left, right)) == (False, 0)
