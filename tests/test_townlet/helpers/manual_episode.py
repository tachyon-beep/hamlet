"""Exercise physical environment steps through a real manual session and curiosity bank."""

from collections.abc import Callable

import torch

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.manual_physical import ManualPhysicalSession, ManualPhysicalStepResult
from townlet.environment.vectorized_env import VectorizedHamletEnv, WorldReceiptIssuer, WorldRecord
from townlet.exploration.scoped_curiosity import CuriosityBank
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.universe.compiled import CompiledUniverse


def reset_manual_episode(
    env: VectorizedHamletEnv, *, training_seed: int, practice_stage: int | None = None
) -> tuple[WorldRecord, ManualPhysicalSession, WorldReceiptIssuer, CuriosityBank]:
    policy = env.universe.exploration_policy_for_level(env.level_name)
    descriptor = WorldCuriosityDescriptor.from_policy(
        policy, world_ids=env.world_ids, observation_dim=env.observation_dim, action_dim=env.action_dim, training_seed=training_seed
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
    release = env.install_boundary_release(authority.bootstrap())
    reservation = env.prepare_episode(batch_episode=0, release=release, practice_stage=practice_stage)
    reset = env.reset(reservation=reservation)
    return reset, session, WorldReceiptIssuer(owner=controller), bank


def start_manual_episode(
    env: VectorizedHamletEnv, *, training_seed: int | None = None, practice_stage: int | None = None
) -> tuple[torch.Tensor, Callable[[torch.Tensor], ManualPhysicalStepResult]]:
    """Activate the authored test environment and return its reset reading and physical step."""
    reset, session, issuer, bank = reset_manual_episode(
        env,
        training_seed=env.level.run.identity.seed if training_seed is None else training_seed,
        practice_stage=practice_stage,
    )
    accepted = reset.accepted
    env.activate_episode(
        accepted=accepted,
        population_receipt=issuer.issue(kind="activation", payload={"accepted": accepted}),
        curiosity_receipt=bank.begin_episode(accepted=accepted),
    )

    def step(actions: torch.Tensor) -> ManualPhysicalStepResult:
        return session.step(accepted=accepted, actions=actions)

    return reset.observation, step


def create_world_environment(
    universe: CompiledUniverse, *, level: str, worlds: tuple[str, ...], device: str | torch.device
) -> VectorizedHamletEnv:
    """Create the declared world lanes without activating an episode."""
    return VectorizedHamletEnv.from_universe(
        universe,
        num_agents=len(worlds),
        level_name=level,
        device=device,
        world_roster=WorldRosterDeclaration(worlds),
        lane_world_ids=worlds,
        training_seed=universe.get_level(level).run.identity.seed,
    )


def start_vector_action_episode(
    universe: CompiledUniverse, *, level: str, worlds: tuple[str, ...]
) -> tuple[VectorizedHamletEnv, Callable[[torch.Tensor], ManualPhysicalStepResult]]:
    """Start the declared lanes and return their physical-step operation."""
    env = create_world_environment(universe, level=level, worlds=worlds, device="cpu")
    _, step = start_manual_episode(env)

    return env, step


def start_named_action_episode(
    universe: CompiledUniverse, *, level: str, worlds: tuple[str, ...]
) -> tuple[VectorizedHamletEnv, Callable[[str], ManualPhysicalStepResult]]:
    """Use the same named action in every lane."""
    env, step = start_vector_action_episode(universe, level=level, worlds=worlds)

    def apply_action(name: str) -> ManualPhysicalStepResult:
        actions = torch.full((len(worlds),), env.action_ids[name], dtype=torch.long, device=env.device)
        return step(actions)

    return env, apply_action


def walk_to_affordances(
    env: VectorizedHamletEnv,
    step: Callable[[torch.Tensor], ManualPhysicalStepResult],
    destinations: tuple[str, ...],
) -> None:
    """Walk each test lane to its selected affordance on an unobstructed 2D grid."""
    targets = torch.stack([env.affordance_layout[name][lane] for lane, name in enumerate(destinations)])
    walk_to_positions(env, step, targets)


def walk_to_positions(env: VectorizedHamletEnv, step: Callable[[torch.Tensor], ManualPhysicalStepResult], targets: torch.Tensor) -> None:
    """Move each lane to a specified 2D grid cell using admitted physical actions."""
    moves = {tuple(action.delta): action.id for action in env.action_space.actions if action.type == "movement"}
    distance = int((targets - env.positions).abs().sum(dim=1).max().item())
    for _ in range(distance):
        actions = []
        for dx, dy in (targets - env.positions).sign().tolist():
            if dx:
                actions.append(moves[(dx, 0)])
            elif dy:
                actions.append(moves[(0, dy)])
            else:
                actions.append(env.action_ids["WAIT"])
        assert not step(torch.tensor(actions, device=env.device)).dones.any()
    assert torch.equal(env.positions, targets)
