"""Independent checks for the small seeded admission fixtures."""

from dataclasses import fields
from types import BuiltinFunctionType

import numpy as np
import torch

from townlet.exploration.rng_custody import AmbientRNGDomain

_RESOLUTION_CODE = AmbientRNGDomain._resolve_cuda.__code__
_NATIVE_SYNC = torch._C._cuda_synchronize
_NATIVE_CURRENT = torch._C._cuda_getDevice
assert type(_NATIVE_SYNC) is type(_NATIVE_CURRENT) is BuiltinFunctionType


def hardware_event(frame, event, arg, completions, resolutions):
    if event == "c_return" and arg is _NATIVE_SYNC:
        assert not completions, "excess native completions in one operation"
        completions.append(_NATIVE_CURRENT())
    if event == "return" and frame.f_code is _RESOLUTION_CODE:
        assert len(resolutions) < 2, "excess resolver returns in one operation"
        local = frame.f_locals
        resolutions.append(dict(selector=str(local["device"]), result=arg, initialized=local.get("initialized"), count=local.get("count")))


def rows_for(family):
    from test_replay_cuda_producer import _rows
    from test_replay_rng_custody import _episode

    recurrent = family.startswith("sequence")
    rows = _episode() if recurrent else _rows()
    size = len(rows["actions"])
    rows["legality_recorded"] = torch.ones(size, dtype=torch.bool)
    if recurrent:
        rows["next_action_masks"] = torch.ones((size, 2), dtype=torch.bool)
    for component in ("extrinsic", "intrinsic", "shaping"):
        key = "rewards_" + component
        rows.setdefault(key, None)
        rows[key + "_present"] = torch.full((size,), rows[key] is not None)
    return rows


def tensor_record(name, actual, expected, target):
    if expected is None:
        assert actual is None, (name, actual)
        return None
    assert type(actual) is torch.Tensor and actual.device == target, (name, getattr(actual, "device", None), target)
    cpu = actual.detach().cpu()
    assert cpu.dtype == expected.dtype and torch.equal(cpu, expected), (name, cpu, expected)
    return dict(device=str(actual.device), dtype=str(cpu.dtype), shape=list(cpu.shape), values=cpu.tolist())


def retained(family, owner, target):
    expected = rows_for(family)
    recurrent = family.startswith("sequence")
    data = owner.episodes[0] if recurrent else vars(owner)
    if recurrent:
        expected = {n: v for n, v in expected.items() if not n.endswith("_present")}
        expected["transition_ids"] = torch.arange(3)
    else:
        # The fixture has no intrinsic labels. Some flat storage backing arrays
        # represent missing labels with zeroes and a separate presence column.
        expected["rewards_intrinsic"] = torch.zeros(4)
    result = {name: tensor_record(name, data[name], value, target) for name, value in expected.items()}
    return dict(device=str(target), rows=result["observations"]["values"], fields=result)


def sample_record(family, sample, target):
    source = rows_for(family)
    obs = sample.observations.detach().cpu()
    recurrent = family.startswith("sequence")
    if recurrent:
        indices = (obs[..., 0] - 1).long()
        assert indices.tolist() in ([[0, 1]], [[1, 2]])
        units = indices[:, 0] if family == "sequence-per" else indices[:, -1]
    else:
        indices = ((obs[:, 0] - 1) / 2).long()
        assert indices.shape == (2,) and len(indices.unique()) == 2 and bool(((indices >= 0) & (indices < 4)).all())
        units = indices
    expected = {n: None if v is None else v[indices] for n, v in source.items()}
    expected.update(
        loss_mask=torch.ones_like(indices, dtype=torch.bool),
        lengths=torch.full_like(units, 2 if recurrent else 1),
        weights=torch.ones(len(units), dtype=torch.float64),
        unit_ids=units,
    )
    assert {f.name for f in fields(sample)} == set(expected) | {"sampling"}
    tensors = {n: tensor_record(n, getattr(sample, n), v, target) for n, v in expected.items()}
    receipt = sample.sampling
    priority = family in ("per", "sequence-per")
    mode = (
        "successive_without_replacement"
        if priority
        else ("legacy_episode_length_with_replacement" if recurrent else "uniform_without_replacement")
    )
    rule = "successive_conditional_residual_v1" if priority else ("uniform" if recurrent else "unit_weights")
    values = dict(
        indices=units.tolist(),
        weights=[1.0] * len(units),
        population_size=2 if recurrent else 4,
        conditional_draw_probabilities=[0.5] if recurrent else [0.25, 1 / 3],
        mode=mode,
        objective_unit="window" if recurrent else "transition",
        weight_rule=rule,
    )
    assert {f.name for f in fields(receipt)} == set(values)
    for name, exp in values.items():
        actual = getattr(receipt, name)
        if isinstance(actual, np.ndarray):
            assert actual.dtype == (np.int64 if name == "indices" else np.float64)
            actual = actual.tolist()
        assert actual == exp, (name, actual, exp)
    return dict(
        device=str(target),
        fields=tensors,
        receipt=values,
        values=obs.tolist(),
        rewards=tensors["rewards"]["values"],
        masks=tensors["next_action_masks"]["values"],
    )
