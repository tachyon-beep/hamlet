"""Only native completion after every CUDA dispatch covers the measured phase."""

import pytest
import verify_bac_hardware_v1 as verifier


def observation(index):
    return {
        "start_ns": 10,
        "end_ns": 20,
        "events": [
            [12, "aten._to_copy.default", [index]],
            [14, "aten.clone.default", [index]],
            [16, "torch._C._cuda_synchronize", [index]],
        ],
    }


@pytest.mark.parametrize("index", [0, 1])
def test_native_return_after_all_dispatches(index):
    verifier.indexed_cuda_returns(observation(index), index)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("fault", ["early", "duplicate", "missing", "late-work", "native-error", "wrong-device", "outside", "tied"])
def test_uncovered_or_unbound_work(index, fault):
    row = observation(index)
    events = row["events"]
    if fault == "early":
        events[0][1], events[-1][1] = events[-1][1], events[0][1]
    elif fault == "duplicate":
        events[1][1] = events[-1][1]
    elif fault == "missing":
        events.pop()
    elif fault == "late-work":
        events.append([18, "aten.add_.Tensor", [index]])
    elif fault == "native-error":
        events[-1][1] = "torch.cuda.synchronize"
    elif fault == "wrong-device":
        events[-1][2] = [1 - index]
    elif fault == "outside":
        events[-1][0] = row["end_ns"]
    else:
        events[1][0] = events[0][0]
    with pytest.raises(ValueError):
        verifier.indexed_cuda_returns(row, index)
