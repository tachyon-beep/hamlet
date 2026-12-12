"""A former meter reaches the observation only through its declared exposure.

The registry's access policy for a meter is its declaration: read and write authorization are
`readable_by` / `writable_by`, and `exposed_to` is the one gate the variable_element publisher
checks before a row is bound. A meter declared unexposed is still readable by the engine and the
agent's expressions but has no row in the observation.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from townlet.universe.compiler import UniverseCompiler

PACK = Path("configs/default_curriculum")
L1 = "L1_full_observability"


def _env(pack: Path):
    universe = UniverseCompiler().compile(pack, primary_level=L1, use_cache=False)
    env, _step = start_vector_action_episode(universe, level=L1, worlds=("w",))
    return env


def _bound(env) -> list[str]:
    return [binding.filler_ref for binding in env.token_spec.get_type("variable_element").slot_bindings]


def test_a_former_meter_is_observed_only_through_its_declared_exposure(tmp_path: Path) -> None:
    shipped = tmp_path / "shipped"
    shutil.copytree(PACK, shipped, ignore=shutil.ignore_patterns(".compiled"))
    env = _env(shipped)
    policy = env.vfs_registry.get_access_policy("energy")
    assert (policy.readable_by, policy.writable_by, policy.exposed_to) == (("engine", "agent"), ("engine",), ("agent",))
    assert "energy" in _bound(env)

    hidden = tmp_path / "hidden"
    shutil.copytree(PACK, hidden, ignore=shutil.ignore_patterns(".compiled"))
    edit_meter_variable(hidden, "energy", exposed_to=[], normalization=None)
    env = _env(hidden)
    policy = env.vfs_registry.get_access_policy("energy")
    # Read and write authorization are unchanged; only the exposure differs.
    assert (policy.readable_by, policy.writable_by, policy.exposed_to) == (("engine", "agent"), ("engine",), ())
    assert "energy" not in _bound(env)
    assert _bound(env) == [name for name in _bound(_env(shipped)) if name != "energy"]
    energy = env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]]
    assert torch.equal(energy, torch.ones_like(energy))
