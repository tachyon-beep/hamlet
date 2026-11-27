"""Golden-path smoke test for the post-dormancy rescue.

Named regression baseline for the rescue plan
(`docs/plans/2026-05-14-hamlet-rescue-recovery-plan.md`, Tranche 1).

Asserts the minimum viable Hamlet pipeline still works:
`configs/default_curriculum` → `UniverseCompiler.compile(...,
primary_level="L0_0_minimal", use_cache=False)` →
`VectorizedHamletEnv.from_universe(num_agents=2, device="cpu")` → `reset()` →
five deterministic WAIT steps through an ENV-issued manual physical session.

Each test recompiles to avoid sharing universe state between functions and
to keep the failure isolation clean (see filigree hamlet-c1260e52ab for an
example of why shared state across this suite has historically been
hazardous).
"""

from __future__ import annotations

from pathlib import Path

import torch

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.vectorized_env import VectorizedHamletEnv, WorldReceiptIssuer
from townlet.exploration.scoped_curiosity import CuriosityBank
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.universe.compiler import UniverseCompiler

CONFIG_DIR = Path("configs/default_curriculum")
LEVEL_NAME = "L0_0_minimal"
NUM_AGENTS = 2
NUM_STEPS = 5


def _compile_rescue_universe():
    return UniverseCompiler().compile(
        CONFIG_DIR,
        primary_level=LEVEL_NAME,
        use_cache=False,
    )


def _reset_manual_environment():
    universe = _compile_rescue_universe()
    world_ids = ("smoke-A", "smoke-B")
    seed = universe.get_level(LEVEL_NAME).training.seed
    env = VectorizedHamletEnv.from_universe(
        universe,
        level_name=LEVEL_NAME,
        num_agents=NUM_AGENTS,
        device="cpu",
        world_roster=WorldRosterDeclaration(world_ids),
        training_seed=seed,
        lane_world_ids=world_ids,
    )
    policy = universe.effective_run.exploration
    descriptor = WorldCuriosityDescriptor.from_policy(
        policy, world_ids=world_ids, observation_dim=env.observation_dim, action_dim=env.action_dim, training_seed=seed
    )
    bank = CuriosityBank(
        policy=policy,
        descriptor=descriptor,
        device=env.device,
        validate_accepted_episode=env.validate_accepted_episode,
        issuer_factory=lambda owner: WorldReceiptIssuer(owner=owner),
        report_allocation=lambda estimate: None,
    )
    # A local controller owns the manual session. The bank owns its episode activation.
    controller = object()
    roles = dict.fromkeys(
        ("population", "curriculum", "exploration", "network", "optimizer", "scheduler", "replay", "selection"), controller
    )
    roles["curiosity"] = bank
    authority = env.bind_boundary_authority(owner=controller, role_owners=roles)
    session = env.bind_manual_execution(population_owner=controller)
    release = env.install_boundary_release(authority.bootstrap(first_batch_episode=0))
    reservation = env.prepare_episode(batch_episode=0, release=release)
    reset = env.reset(reservation=reservation)
    return env, reset, session, WorldReceiptIssuer(owner=controller), bank


def test_compile_l0_0_minimal_no_cache():
    """Stage A: the rescue config compiles with cache disabled."""
    universe = _compile_rescue_universe()

    assert universe is not None
    assert universe.all_levels is not None
    assert LEVEL_NAME in universe.all_levels


def test_env_instantiate_and_reset():
    """Stage B: env instantiates from the compiled universe and reset returns
    a [num_agents, obs_dim] tensor on CPU."""
    _, reset, _, _, _ = _reset_manual_environment()
    obs = reset.observation

    assert obs.shape[0] == NUM_AGENTS
    assert obs.shape[1] > 0
    assert obs.device.type == "cpu"
    assert torch.isfinite(obs).all()


def test_env_step_deterministic_sequence():
    """Stage C: stepping five WAIT actions produces well-shaped, finite
    rewards/dones and does not crash. WAIT is chosen so the test does not
    depend on substrate-specific movement validity."""
    env, reset, session, population_issuer, bank = _reset_manual_environment()
    accepted = reset.accepted
    env.activate_episode(
        accepted=accepted,
        population_receipt=population_issuer.issue(kind="activation", payload={"accepted": accepted}),
        curiosity_receipt=bank.begin_episode(accepted=accepted),
    )
    actions = torch.full((NUM_AGENTS,), env.action_ids["WAIT"], dtype=torch.long, device="cpu")

    for tick in range(1, NUM_STEPS + 1):
        result = session.step(accepted=accepted, actions=actions, depletion_multiplier=1.0)
        obs, rewards, dones, info = result.observations, result.rewards, result.dones, result.info
        assert result.physical_tick == tick
        assert obs.shape == (NUM_AGENTS, env.observation_dim)
        assert rewards.shape == (NUM_AGENTS,)
        assert dones.shape == (NUM_AGENTS,)
        assert torch.isfinite(obs).all()
        assert torch.isfinite(rewards).all()
        assert dones.dtype == torch.bool
        assert isinstance(info, dict)
