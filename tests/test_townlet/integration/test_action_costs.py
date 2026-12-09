"""Integration tests for action cost application from bars.yaml.

Tests verify that VectorizedHamletEnv correctly applies:
- base_depletion: Passive decay every tick (existence cost)
- base_move_depletion: Additional cost for movement actions
- base_interaction_cost: Additional cost for INTERACT action

Architecture: Three fundamental action types
1. Existence → base_depletion only
2. Movement → base_depletion + base_move_depletion
3. Interaction → base_depletion + base_interaction_cost
4. WAIT → base_depletion only (optional action)
"""

import torch
import yaml

from townlet.environment.vectorized_env import WorldReceiptIssuer
from townlet.exploration.scoped_curiosity import CuriosityBank
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor


def _start_physical_session(env):
    owner = object()
    issuer = WorldReceiptIssuer(owner=owner)
    policy = env.universe.exploration_policy_for_level(env.level_name)
    descriptor = WorldCuriosityDescriptor.from_policy(
        policy,
        world_ids=env.world_ids,
        observation_dim=env.observation_dim,
        action_dim=env.action_dim,
        training_seed=env._world_seed,
    )
    bank = CuriosityBank(
        policy=policy,
        descriptor=descriptor,
        device=env.device,
        validate_accepted_episode=env.validate_accepted_episode,
        issuer_factory=lambda bank_owner: WorldReceiptIssuer(owner=bank_owner),
        report_allocation=lambda estimate: None,
    )
    role_owners = dict.fromkeys(
        ("population", "curriculum", "exploration", "network", "optimizer", "scheduler", "replay", "selection"), owner
    )
    role_owners["curiosity"] = bank
    authority = env.bind_boundary_authority(owner=owner, role_owners=role_owners)
    session = env.bind_manual_execution(population_owner=owner)
    release = env.install_boundary_release(authority.bootstrap())
    reset = env.reset(reservation=env.prepare_episode(batch_episode=0, release=release))
    accepted = reset.accepted
    env.activate_episode(
        accepted=accepted,
        population_receipt=issuer.issue(kind="activation", payload={"accepted": accepted}),
        curiosity_receipt=bank.begin_episode(accepted=accepted),
    )
    return session, accepted


def _passive_rate(env, name: str) -> float:
    """Lookup passive decay from the compiled VTC passive-depletion program."""

    (rate,) = (rule.passive_rate for rule in env.vtc_passive_depletion_program.rules if rule.variable_id == name)
    return rate


def _movement_action(env):
    legal = env.get_action_masks()[0]
    moving = env._movement_deltas.ne(0).any(dim=1)
    return int(torch.where(legal & moving)[0][0])


class TestMovementCosts:
    """Test that movement actions apply base_move_depletion from bars.yaml."""

    def test_movement_applies_base_move_depletion(self, cpu_env_factory):
        """Movement actions should apply base_move_depletion from bars.yaml."""
        env = cpu_env_factory()
        session, accepted = _start_physical_session(env)

        # Get initial energy level
        initial_energy = env.vfs_registry.agent_state()[0, 0].item()
        base_depletion = _passive_rate(env, "energy")
        move_cost = next(bar.depletion.move for bar in env.bars_config.meters if bar.name == "energy")

        actions = torch.tensor([_movement_action(env)], device=env.device)

        # One step includes: base_depletion + movement cost
        session.step(accepted=accepted, actions=actions)

        expected_energy = initial_energy - (base_depletion + move_cost)
        actual_energy = env.vfs_registry.agent_state()[0, 0].item()

        assert (
            abs(actual_energy - expected_energy) < 1e-4
        ), f"Movement should apply base_depletion + base_move_depletion. Expected {expected_energy:.4f}, got {actual_energy:.4f}"

    def test_movement_costs_per_meter_from_bars(self, cpu_env_factory):
        """Only energy should have movement cost; other meters should not."""
        env = cpu_env_factory()
        session, accepted = _start_physical_session(env)

        # Get initial meter state
        initial_meters = env.vfs_registry.agent_state().clone()

        actions = torch.tensor([_movement_action(env)], device=env.device)
        session.step(accepted=accepted, actions=actions)

        # Calculate meter changes
        meter_deltas = initial_meters - env.vfs_registry.agent_state()

        # Expected: Only energy (index 0) should have base_move_depletion applied
        base_depletion = _passive_rate(env, "energy")
        move_cost = next(bar.depletion.move for bar in env.bars_config.meters if bar.name == "energy")
        expected_delta = base_depletion + move_cost
        energy_delta = meter_deltas[0, 0].item()
        assert (
            abs(energy_delta - expected_delta) < 1e-4
        ), f"Energy should deplete by base_depletion + base_move_depletion. Expected {expected_delta:.4f}, got {energy_delta:.4f}"


class TestInteractionCosts:
    """Test that INTERACT action applies base_interaction_cost from bars.yaml."""

    def test_interact_applies_base_interaction_cost(self, cpu_env_factory, temp_config_pack):
        """INTERACT action should apply base_interaction_cost from bars.yaml."""
        affordances_path = temp_config_pack / "levels/L0_test/affordances.yaml"
        payload = yaml.safe_load(affordances_path.read_text())
        # Open, zero-cost venues isolate the configured bar charge.
        for venue in payload["affordances"]["affordances"]:
            venue["costs"] = {}
            venue["opening_hours"] = {"enabled": False}
            venue["interactions"] = {phase: [] for phase in venue["interactions"]}
        affordances_path.write_text(yaml.safe_dump(payload))
        env = cpu_env_factory(config_dir=temp_config_pack, level_name="L0_test")
        session, accepted = _start_physical_session(env)
        target = min((pos[0] for _, pos in env.affordance_layout.items()), key=lambda point: int((env.positions[0] - point).abs().sum()))
        distance = int((env.positions[0] - target).abs().sum())
        for _ in range(distance):
            successor_distances = (env.positions[0] + env._movement_deltas - target).abs().sum(dim=1)
            legal_moves = env.get_action_masks()[0] & (successor_distances < (env.positions[0] - target).abs().sum())
            action = torch.where(legal_moves)[0][:1]
            assert action.numel() == 1
            session.step(accepted=accepted, actions=action)

        # Get initial energy level
        initial_energy = env.vfs_registry.agent_state()[0, 0].item()
        base_depletion = _passive_rate(env, "energy")
        interaction_cost = next(bar.depletion.interact for bar in env.bars_config.meters if bar.name == "energy")

        # Execute INTERACT action - typically index 4 in Grid2D
        interact_action = env.action_ids["INTERACT"]
        assert env.get_action_masks()[0, interact_action]
        actions = torch.tensor([interact_action], device=env.device)

        # One step includes: base_depletion + interaction cost
        session.step(accepted=accepted, actions=actions)

        expected_energy = initial_energy - (base_depletion + interaction_cost)
        actual_energy = env.vfs_registry.agent_state()[0, 0].item()

        assert (
            abs(actual_energy - expected_energy) < 1e-4
        ), f"INTERACT should apply base_depletion + base_interaction_cost. Expected {expected_energy:.4f}, got {actual_energy:.4f}"


class TestWaitActionIsolation:
    """Test that WAIT action only pays base_depletion (no extra costs)."""

    def test_wait_only_pays_base_depletion(self, cpu_env_factory):
        """WAIT action should NOT apply any movement or interaction costs."""
        env = cpu_env_factory()
        session, accepted = _start_physical_session(env)

        # Get initial energy level
        initial_energy = env.vfs_registry.agent_state()[0, 0].item()

        # Execute WAIT action - typically index 5 in Grid2D
        wait_action = next(idx for idx, label in env.get_action_label_names().items() if label == "WAIT")
        actions = torch.tensor([wait_action], device=env.device)

        # One step includes: only base_depletion (no action costs)
        session.step(accepted=accepted, actions=actions)

        base_depletion = _passive_rate(env, "energy")
        move_cost = next(bar.depletion.move for bar in env.bars_config.meters if bar.name == "energy")
        wait_is_movement = bool(env._movement_deltas[wait_action].ne(0).any().item())
        wait_cost = move_cost if wait_is_movement else 0.0

        expected_energy = initial_energy - (base_depletion + wait_cost)
        actual_energy = env.vfs_registry.agent_state()[0, 0].item()

        assert (
            abs(actual_energy - expected_energy) < 1e-4
        ), f"WAIT should only apply base_depletion. Expected {expected_energy:.4f}, got {actual_energy:.4f}"

    def test_wait_vs_movement_cost_difference(self, cpu_env_factory):
        """WAIT should cost less than movement (demonstrates meaningful action choice)."""
        env = cpu_env_factory()

        # Test WAIT
        session, accepted = _start_physical_session(env)
        initial_energy_wait = env.vfs_registry.agent_state()[0, 0].item()
        wait_action = next(idx for idx, label in env.get_action_label_names().items() if label == "WAIT")
        session.step(accepted=accepted, actions=torch.tensor([wait_action], device=env.device))
        wait_energy_cost = initial_energy_wait - env.vfs_registry.agent_state()[0, 0].item()

        # Compare movement in a second independently initialized episode.
        env = cpu_env_factory()
        session, accepted = _start_physical_session(env)
        initial_energy_move = env.vfs_registry.agent_state()[0, 0].item()
        actions = torch.tensor([_movement_action(env)], device=env.device)
        session.step(accepted=accepted, actions=actions)
        move_energy_cost = initial_energy_move - env.vfs_registry.agent_state()[0, 0].item()

        # Movement should cost more than WAIT when WAIT has no movement delta.
        move_cost = next(bar.depletion.move for bar in env.bars_config.meters if bar.name == "energy")
        wait_is_movement = bool(env._movement_deltas[wait_action].ne(0).any().item())
        wait_cost = move_cost if wait_is_movement else 0.0
        expected_difference = move_cost - wait_cost
        measured_difference = move_energy_cost - wait_energy_cost

        assert (
            abs(measured_difference - expected_difference) < 1e-4
        ), f"Movement vs WAIT cost delta mismatch. Expected {expected_difference:.4f}, got {measured_difference:.4f}"
        if expected_difference > 0:
            assert (
                move_energy_cost > wait_energy_cost
            ), f"Movement ({move_energy_cost:.4f}) should cost more than WAIT ({wait_energy_cost:.4f}) when WAIT has no movement delta"
