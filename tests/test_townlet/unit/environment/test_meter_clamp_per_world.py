"""One world's action never clamps another world's meters (owner ruling S1; verify_B2c L1).

The movement-cost, interaction-cost and interaction-effect clamps ran `torch.clamp` over
every row whenever any agent moved or interacted. A meter another world had pushed past
its bound (an unclamped item write) was therefore clamped before passive depletion in one
run and after it in another, depending only on what world 0 did.

The rule now: a meter write made by an agent's own action is clamped in that agent's row
at once; every world's meters are clamped at `clamp_and_validate` each step.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances
from townlet.determinism import seed_all
from townlet.universe.compiler import UniverseCompiler

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"


@pytest.fixture(scope="module")
def universe():
    return UniverseCompiler().compile(WITNESS, primary_level=LEVEL, use_cache=False)


def _world1_energy_after(universe, world0_action: str) -> tuple[float, torch.Tensor]:
    seed_all(3)
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("actor", "observer"))
    walk_to_affordances(env, step, ("SLEEP", "SLEEP"))
    energy = env.vfs_registry.agent_state_columns["energy"]
    execute = env._action_executor.move

    def after_unclamped_item_write(actions):
        env.vfs_registry.agent_state()[1, energy] = 1.2
        return execute(actions)

    if world0_action == "move":
        action = next(a.id for a in env.action_space.actions if a.type == "movement" and env.get_action_masks()[0, a.id])
    else:
        action = env.action_ids[world0_action]
    with patch.object(env._action_executor, "move", after_unclamped_item_write):
        result = step(torch.tensor([action, env.action_ids["WAIT"]]))
    return float(env.vfs_registry.agent_state()[1, energy]), result.observations[1].clone()


@pytest.mark.parametrize("world0_action", ["INTERACT", "move"])
def test_world0s_action_does_not_clamp_world1(universe, world0_action: str) -> None:
    quiet = _world1_energy_after(universe, "WAIT")
    active = _world1_energy_after(universe, world0_action)
    assert quiet[0] == active[0] == 1.0  # depleted 1.2 -> 1.19, then clamped once at clamp_and_validate
    assert torch.equal(quiet[1], active[1])


def test_an_agents_own_cost_is_clamped_in_its_row_at_once(universe) -> None:
    from townlet.vfs.bounds import clamp_where, world_cells

    meters = torch.tensor([[1.5, -0.5], [1.5, -0.5]])
    # The mask has the value's exact shape: a world mask is spread over its worlds' rows.
    out = clamp_where(meters, world_cells(torch.tensor([True, False]), meters), torch.tensor([0.0, 0.0]), torch.tensor([1.0, 1.0]))
    assert out.tolist() == [[1.0, 0.0], [1.5, -0.5]]
