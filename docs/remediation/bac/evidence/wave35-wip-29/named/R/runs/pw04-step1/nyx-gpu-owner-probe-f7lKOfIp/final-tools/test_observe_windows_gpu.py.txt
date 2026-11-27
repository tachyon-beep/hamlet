import pytest
from observe_windows_gpu import UNPROVED, classify

GPU = "GPU-00000000-0000-0000-0000-000000000001"
OTHER = "GPU-00000000-0000-0000-0000-000000000002"
GUEST = f"0, {GPU}, RTX, 16380, 617.42, [N/A]\n"
HOST = f"1, {GPU}, RTX, 617.42\n0, {OTHER}, RTX, 617.42\n"


def test_matching_uuid_deduplicates_processes():
    result = classify(GUEST, GPU, HOST, f"{GPU}, 1\n{GPU}, 1\n{GPU}, 2\n{OTHER}, 4\n")
    assert result == dict(status="occupied", selected_rows=3, selected_distinct_pids=2, host_compute_rows=4)


@pytest.mark.parametrize("output", ["", f"{OTHER}, 8\n"])
def test_empty_or_other_device_is_unproved(output):
    assert classify(GUEST, GPU, HOST, output)["status"] == UNPROVED


@pytest.mark.parametrize("output", ["[Not Supported]\n", f"{GPU}, [N/A]\n", f"{GPU}, 0\n", "unknown, 1\n"])
def test_malformed_compute_observation(output):
    with pytest.raises(ValueError):
        classify(GUEST, GPU, HOST, output)


@pytest.mark.parametrize("inventory", [HOST + HOST, HOST.replace("RTX", "different"), "", f"0, {OTHER}, RTX, 617.42\n"])
def test_mismatched_inventory(inventory):
    with pytest.raises(ValueError):
        classify(GUEST, GPU, inventory, "")
