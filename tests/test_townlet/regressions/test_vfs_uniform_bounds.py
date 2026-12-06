"""Bounded authored draws remain representable inside their float32 interval."""

from pathlib import Path

import pytest
import torch

from tests.test_townlet.unit.vfs.test_random_expressions import N, _compile, _decl, _pack, _reg, _started


@pytest.mark.parametrize(
    ("low", "high"),
    [
        ("1.0", "1.0000001192092896"),
        ("-300000000000000000000000000000000000000.0", "300000000000000000000000000000000000000.0"),
    ],
    ids=["adjacent-floats", "wide-finite"],
)
def test_authored_bounded_uniform_is_finite_and_half_open(tmp_path: Path, low: str, high: str) -> None:
    pack = _pack(tmp_path, [_decl("bounded", expression=f"uniform({low}, {high})")])
    env, _, step = _started(_compile(pack))
    draws = [_reg(env, "bounded").clone()]
    for _ in range(2):
        step(torch.full((N,), env.action_ids["WAIT"]))
        draws.append(_reg(env, "bounded").clone())
    values = torch.stack(draws)
    assert values.dtype == torch.float32 and values.device.type == "cpu"
    assert torch.isfinite(values).all()
    assert (values >= float(low)).all() and (values < float(high)).all()
    if float(low) < 0:
        assert values.min() < 0 < values.max()
