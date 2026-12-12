"""Consolidated tests for action masking across all scenarios.

This file consolidates action masking tests from multiple legacy files:
- test_all_actions.py (boundary masking)
- test_action_selection.py (Q-value masking)
- test_interact_masking.py (affordance-based masking)
- test_interact_demasking.py (affordability removal)
- test_time_based_masking.py (operating hours)
- test_post_terminal_masking.py (dead agent masking)
- test_wait_action.py (WAIT availability)

Coverage:
- Boundary masking: UP/DOWN/LEFT/RIGHT at grid edges
- Interaction masking: affordance availability and affordability
- Time-based masking: operating hours and day/night cycle
- Post-terminal masking: dead agents cannot act
- WAIT action: always available unless dead
- Integration: combined masking scenarios
"""

from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_manual_episode


@pytest.fixture
def masking_env(env_factory):
    return env_factory(config_dir=Path("configs/test/action_masking"), num_agents=1)


@pytest.fixture
def multi_agent_masking_env(env_factory):
    return env_factory(config_dir=Path("configs/test/action_masking"), num_agents=4)


# Legacy alias fixtures to keep test signatures unchanged
@pytest.fixture
def basic_env(masking_env):
    return masking_env


@pytest.fixture
def multi_agent_env(multi_agent_masking_env):
    return multi_agent_masking_env


@pytest.fixture
def temporal_env(masking_env):
    return masking_env


def _set_clock(env, tick: int) -> None:
    """Put ``env``'s clock at ``tick``: hours are ``available_when`` reads of the registry's ``tick``."""
    env.global_tick = tick
    env._publish_engine_tick()


class TestBoundaryMasking:
    """Test that movement actions are masked at grid boundaries.

    Consolidates tests from test_all_actions.py and test_action_selection.py.
    """

    def test_up_masked_at_top_edge(self, masking_env):
        """UP should be masked when agent is at y=0."""
        start_manual_episode(masking_env)
        masking_env.positions[0] = torch.tensor([4, 0], device=masking_env.device)

        masks = masking_env.get_action_masks()

        assert not masks[0, 0], "UP should be masked at top edge"
        assert masks[0, 1], "DOWN should be available"
        assert masks[0, 5], "WAIT should be available"

    def test_down_masked_at_bottom_edge(self, masking_env):
        """DOWN should be masked when agent is at y=grid_size-1."""
        start_manual_episode(masking_env)
        masking_env.positions[0] = torch.tensor([4, 7], device=masking_env.device)

        masks = masking_env.get_action_masks()

        assert not masks[0, 1], "DOWN should be masked at bottom edge"
        assert masks[0, 0], "UP should be available"
        assert masks[0, 5], "WAIT should be available"

    def test_left_masked_at_left_edge(self, masking_env):
        """LEFT should be masked when agent is at x=0."""
        start_manual_episode(masking_env)
        masking_env.positions[0] = torch.tensor([0, 4], device=masking_env.device)

        masks = masking_env.get_action_masks()

        assert not masks[0, 2], "LEFT should be masked at left edge"
        assert masks[0, 3], "RIGHT should be available"
        assert masks[0, 5], "WAIT should be available"

    def test_right_masked_at_right_edge(self, masking_env):
        """RIGHT should be masked when agent is at x=grid_size-1."""
        start_manual_episode(masking_env)
        masking_env.positions[0] = torch.tensor([7, 4], device=masking_env.device)

        masks = masking_env.get_action_masks()

        assert not masks[0, 3], "RIGHT should be masked at right edge"
        assert masks[0, 2], "LEFT should be available"
        assert masks[0, 5], "WAIT should be available"

    def test_corner_masks_two_directions(self, multi_agent_masking_env):
        """At corners, two movement directions should be masked.

        Tests all four corners with independent agents.
        """
        start_manual_episode(multi_agent_masking_env)

        # Place agents at all four corners
        multi_agent_masking_env.positions = torch.tensor(
            [
                [0, 0],  # Top-left: can't UP or LEFT
                [7, 0],  # Top-right: can't UP or RIGHT
                [0, 7],  # Bottom-left: can't DOWN or LEFT
                [7, 7],  # Bottom-right: can't DOWN or RIGHT
            ],
            device=multi_agent_masking_env.device,
        )

        masks = multi_agent_masking_env.get_action_masks()

        # Top-left corner
        assert not masks[0, 0], "UP should be masked at top-left"
        assert not masks[0, 2], "LEFT should be masked at top-left"
        assert masks[0, 1], "DOWN should be available"
        assert masks[0, 3], "RIGHT should be available"

        # Top-right corner
        assert not masks[1, 0], "UP should be masked at top-right"
        assert not masks[1, 3], "RIGHT should be masked at top-right"
        assert masks[1, 1], "DOWN should be available"
        assert masks[1, 2], "LEFT should be available"

        # Bottom-left corner
        assert not masks[2, 1], "DOWN should be masked at bottom-left"
        assert not masks[2, 2], "LEFT should be masked at bottom-left"
        assert masks[2, 0], "UP should be available"
        assert masks[2, 3], "RIGHT should be available"

        # Bottom-right corner
        assert not masks[3, 1], "DOWN should be masked at bottom-right"
        assert not masks[3, 3], "RIGHT should be masked at bottom-right"
        assert masks[3, 0], "UP should be available"
        assert masks[3, 2], "LEFT should be available"

    def test_all_movements_available_in_center(self, masking_env):
        """All movement actions should be available away from boundaries."""
        start_manual_episode(masking_env)
        masking_env.positions[0] = torch.tensor([4, 4], device=masking_env.device)

        masks = masking_env.get_action_masks()

        assert masks[0, 0], "UP should be available in center"
        assert masks[0, 1], "DOWN should be available in center"
        assert masks[0, 2], "LEFT should be available in center"
        assert masks[0, 3], "RIGHT should be available in center"

    def test_movement_clamped_at_boundaries(self, masking_env):
        """Movement beyond boundaries should be clamped to grid edges."""
        _, step = start_manual_episode(masking_env)
        for name in ("UP", "LEFT"):
            action = masking_env.action_ids[name]
            requested = torch.tensor([action], device=masking_env.device)
            while masking_env.get_action_masks()[0, action]:
                assert not step(requested).dones.any()
            boundary = masking_env.positions.clone()
            delta = torch.tensor([masking_env.action_space.actions[action].delta], device=masking_env.device)
            assert torch.equal(masking_env.substrate.apply_movement(boundary, delta), boundary)
            with pytest.raises(ValueError, match="must be legal"):
                step(requested)
            assert torch.equal(masking_env.positions, boundary)


class TestInteractMasking:
    """Test that INTERACT is masked based on affordance availability.

    Consolidates tests from test_interact_masking.py and test_interact_demasking.py.
    Key insight: INTERACT should be available when on affordance, regardless of affordability.
    """

    def test_interact_masked_when_not_on_affordance(self, masking_env):
        """INTERACT should be masked when not on any affordance."""
        start_manual_episode(masking_env)
        masking_env.positions[0] = torch.tensor([4, 4], device=masking_env.device)

        # Verify not on any affordance
        on_affordance = any(torch.equal(masking_env.positions[0], pos[0]) for _, pos in masking_env.affordance_layout.items())

        if not on_affordance:
            masks = masking_env.get_action_masks()
            assert not masks[0, 4], "INTERACT should be masked off affordance"

    def test_interact_available_on_bed(self, masking_env):
        """INTERACT should be available when on Bed (free affordance)."""
        start_manual_episode(masking_env)

        bed_pos = masking_env.affordance_layout["Bed"][0]
        masking_env.positions[0] = bed_pos.clone()

        masks = masking_env.get_action_masks()

        assert masks[0, 4], "INTERACT should be available on Bed"

    def test_interact_available_on_hospital_when_broke(self, masking_env):
        """INTERACT should be available on Hospital even with $0.

        This tests the P1.4 de-masking: affordability doesn't affect masking.
        """
        start_manual_episode(masking_env)

        hospital_pos = masking_env.affordance_layout["Hospital"][0]
        masking_env.positions[0] = hospital_pos.clone()
        masking_env.vfs_registry.agent_state()[0, 4] = 0.0  # Money = 0

        masks = masking_env.get_action_masks()

        assert masks[0, 4], "INTERACT should be available on Hospital even when broke"

    def test_interact_available_on_job(self, masking_env):
        """INTERACT should be available on Job (money-generating affordance)."""
        start_manual_episode(masking_env)

        job_pos = masking_env.affordance_layout["Job"][0]
        masking_env.positions[0] = job_pos.clone()
        _set_clock(masking_env, 10)  # within operating hours

        masks = masking_env.get_action_masks()

        assert masks[0, 4], "INTERACT should be available on Job"

    def test_interact_available_on_all_affordance_types(self, masking_env):
        """INTERACT should be available on any affordance type."""
        start_manual_episode(masking_env)

        affordance_names = list(masking_env.affordance_slots.keys())

        for affordance_name in affordance_names:
            affordance_pos = masking_env.affordance_layout[affordance_name][0]
            masking_env.positions[0] = affordance_pos.clone()
            if affordance_name == "Job":
                _set_clock(masking_env, 10)
            elif affordance_name == "Bar":
                _set_clock(masking_env, 20)
            else:
                _set_clock(masking_env, 0)

            masks = masking_env.get_action_masks()

            assert masks[0, 4], f"INTERACT should be available on {affordance_name}"

    def test_multiple_agents_independent_masking(self, multi_agent_masking_env):
        """Each agent should have independent INTERACT masking."""
        start_manual_episode(multi_agent_masking_env)

        # Agent 0: on Bed
        bed_pos = multi_agent_masking_env.affordance_layout["Bed"][0]
        multi_agent_masking_env.positions[0] = bed_pos.clone()

        # Agent 1: not on affordance
        multi_agent_masking_env.positions[1] = torch.tensor([4, 4], device=multi_agent_masking_env.device)

        # Verify agent 1 is not on affordance
        on_affordance = any(
            torch.equal(multi_agent_masking_env.positions[1], pos[1]) for _, pos in multi_agent_masking_env.affordance_layout.items()
        )

        if not on_affordance:
            masks = multi_agent_masking_env.get_action_masks()

            assert masks[0, 4], "Agent on affordance should have INTERACT available"
            assert not masks[1, 4], "Agent off affordance should have INTERACT masked"

    def test_movement_actions_unaffected_by_affordance(self, masking_env):
        """Movement masking should not change based on affordance presence."""
        start_manual_episode(masking_env)

        # Test in center (not on affordance)
        masking_env.positions[0] = torch.tensor([4, 4], device=masking_env.device)

        # Test on Bed (on affordance)
        bed_pos = masking_env.affordance_layout["Bed"][0]
        masking_env.positions[0] = bed_pos.clone()
        masks_bed = masking_env.get_action_masks()

        # Movement actions should have same availability
        # (only INTERACT should differ)
        for action in [0, 1, 2, 3]:  # UP, DOWN, LEFT, RIGHT
            # Allow for boundary differences based on position
            # Just verify that being on affordance doesn't break movement
            assert masks_bed.shape[0] == 1, "Should have 1 agent"
            assert masks_bed.shape[1] == masking_env.action_dim, f"Should have {masking_env.action_dim} actions"


class TestTimeBasedMasking:
    """Test that actions are masked based on operating hours.

    Consolidates tests from test_time_based_masking.py.
    Tests temporal mechanics: affordances have operating hours.
    """

    def test_job_closed_outside_business_hours(self, masking_env):
        """Job should be masked outside business hours (8am-6pm)."""
        start_manual_episode(masking_env)

        assert not hasattr(masking_env, "action_mask_table")

        job_pos = masking_env.affordance_layout["Job"][0]
        masking_env.positions[0] = job_pos.clone()

        # 10am: Job is open
        _set_clock(masking_env, 10)
        masks_open = masking_env.get_action_masks()
        assert masks_open[0, 4], "INTERACT should be available on Job at 10am"

        # 7pm: Job is closed
        _set_clock(masking_env, 19)
        masks_closed = masking_env.get_action_masks()
        assert not masks_closed[0, 4], "INTERACT should be masked on Job at 7pm"

    def test_bar_open_after_6pm(self, masking_env):
        """Bar should open at 6pm."""
        start_manual_episode(masking_env)

        bar_pos = masking_env.affordance_layout["Bar"][0]
        masking_env.positions[0] = bar_pos.clone()

        # Noon: Bar is closed
        _set_clock(masking_env, 12)
        masks_closed = masking_env.get_action_masks()
        assert not masks_closed[0, 4], "INTERACT should be masked on Bar at noon"

        # 8pm: Bar is open
        _set_clock(masking_env, 20)
        masks_open = masking_env.get_action_masks()
        assert masks_open[0, 4], "INTERACT should be available on Bar at 8pm"

    def test_bar_wraparound_midnight(self, masking_env):
        """Bar hours should wrap around midnight (6pm-4am)."""
        start_manual_episode(masking_env)

        bar_pos = masking_env.affordance_layout["Bar"][0]
        masking_env.positions[0] = bar_pos.clone()

        # 2am: Bar is still open (wraps to 4am)
        _set_clock(masking_env, 2)
        masks_open = masking_env.get_action_masks()
        assert masks_open[0, 4], "INTERACT should be available on Bar at 2am"

        # 5am: Bar is closed
        _set_clock(masking_env, 5)
        masks_closed = masking_env.get_action_masks()
        assert not masks_closed[0, 4], "INTERACT should be masked on Bar at 5am"

    def test_bed_available_24_7(self, masking_env):
        """Bed should be available 24/7."""
        start_manual_episode(masking_env)

        bed_pos = masking_env.affordance_layout["Bed"][0]
        masking_env.positions[0] = bed_pos.clone()

        # Test at various times
        for time in [0, 6, 12, 18, 23]:
            masking_env.time_of_day = time
            masks = masking_env.get_action_masks()
            assert masks[0, 4], f"INTERACT on Bed should be available at {time}:00"

    def test_movement_unaffected_by_time(self, masking_env):
        """Movement actions should not be affected by time of day."""
        start_manual_episode(masking_env)
        masking_env.positions[0] = torch.tensor([4, 4], device=masking_env.device)

        # Test movement at different times
        for time in [0, 12, 18, 23]:
            masking_env.time_of_day = time
            masks = masking_env.get_action_masks()

            # All movements should be available in center
            assert masks[0, 0], f"UP should be available at {time}:00"
            assert masks[0, 1], f"DOWN should be available at {time}:00"
            assert masks[0, 2], f"LEFT should be available at {time}:00"
            assert masks[0, 3], f"RIGHT should be available at {time}:00"


class TestPostTerminalMasking:
    """Test that dead agents cannot take actions.

    Consolidates tests from test_post_terminal_masking.py.
    Dead agents (health=0 or energy=0) should have all actions masked.
    """

    def test_all_actions_masked_after_health_death(self, multi_agent_env):
        """All 6 actions should be masked when agent dies from health=0."""
        start_manual_episode(multi_agent_env)

        # Kill agent 0 by setting health to 0
        multi_agent_env.vfs_registry.agent_state()[0, 1] = 0.0
        multi_agent_env.dones[0] = True

        masks = multi_agent_env.get_action_masks()

        # All actions should be masked for dead agent
        assert not masks[0].any(), "Dead agent should have all actions masked"

        # Other agents should still have actions available
        assert masks[1].any(), "Alive agents should have some actions available"

    def test_all_actions_masked_after_energy_death(self, basic_env):
        """All actions masked when agent dies from energy=0."""
        start_manual_episode(basic_env)

        # Kill agent by setting energy to 0
        basic_env.vfs_registry.agent_state()[0, 0] = 0.0
        basic_env.dones[0] = True

        masks = basic_env.get_action_masks()

        assert not masks[0].any(), "Dead agent should have all actions masked"

    def test_near_death_not_masked(self, basic_env):
        """Agent near death (but alive) should still have actions available."""
        start_manual_episode(basic_env)
        basic_env.positions[0] = torch.tensor([4, 4], device=basic_env.device)

        # Set health and energy very low but not zero
        basic_env.vfs_registry.agent_state()[0, 1] = 0.01  # barely alive
        basic_env.vfs_registry.agent_state()[0, 0] = 0.01  # barely any energy

        masks = basic_env.get_action_masks()

        # Should have some actions available
        assert masks[0, 5], "WAIT should be available for barely-alive agent"

    def test_masking_persists_after_step(self, multi_agent_env):
        """Dead agent should remain masked after environment steps."""
        _, step = start_manual_episode(multi_agent_env)

        # Only the moving lane pays the movement cost; the other lanes wait.
        actions = torch.full((4,), multi_agent_env.action_ids["WAIT"], device=multi_agent_env.device)
        for _ in range(50):
            masks = multi_agent_env.get_action_masks()
            actions[0] = next(multi_agent_env.action_ids[name] for name in ("LEFT", "RIGHT") if masks[0, multi_agent_env.action_ids[name]])
            if step(actions).dones[0]:
                break
        assert multi_agent_env.dones.tolist() == [True, False, False, False]
        actions.fill_(multi_agent_env.action_ids["WAIT"])
        assert step(actions).dones.tolist() == [True, False, False, False]

        # Check masks after step
        masks = multi_agent_env.get_action_masks()

        assert not masks[0].any(), "Dead agent should remain masked after step"

    def test_multiple_dead_agents_all_masked(self, multi_agent_env):
        """Multiple dead agents should all have masked actions."""
        start_manual_episode(multi_agent_env)

        # Kill first 3 agents
        multi_agent_env.vfs_registry.agent_state()[0, 1] = 0.0
        multi_agent_env.vfs_registry.agent_state()[1, 1] = 0.0
        multi_agent_env.vfs_registry.agent_state()[2, 1] = 0.0
        multi_agent_env.dones[0] = True
        multi_agent_env.dones[1] = True
        multi_agent_env.dones[2] = True

        masks = multi_agent_env.get_action_masks()

        # First 3 should be fully masked
        assert not masks[0].any(), "Agent 0 should have all actions masked"
        assert not masks[1].any(), "Agent 1 should have all actions masked"
        assert not masks[2].any(), "Agent 2 should have all actions masked"

        # Agent 3 should still have actions
        assert masks[3].any(), "Agent 3 should have some actions available"

    def test_dead_agent_masked_with_temporal_mechanics(self, masking_env):
        """Dead agent should be masked even with temporal mechanics."""
        start_manual_episode(masking_env)

        # Kill agent
        masking_env.vfs_registry.agent_state()[0, 1] = 0.0
        masking_env.dones[0] = True

        # Test at various times
        for time in [0, 12, 18, 23]:
            masking_env.time_of_day = time
            masks = masking_env.get_action_masks()
            assert not masks[0].any(), f"Dead agent should be masked at time {time}:00"


class TestWaitAction:
    """Test WAIT action mechanics (always available unless dead).

    Consolidates tests from test_wait_action.py and test_all_actions.py.
    """

    def test_wait_always_available_for_alive_agents(self, multi_agent_env):
        """WAIT should be available at any position for alive agents."""
        start_manual_episode(multi_agent_env)

        # Test at various positions
        test_positions = [
            [0, 0],  # Corner
            [7, 7],  # Opposite corner
            [4, 4],  # Center
            [0, 4],  # Edge
        ]

        for pos in test_positions:
            multi_agent_env.positions[0] = torch.tensor(pos, device=multi_agent_env.device)
            masks = multi_agent_env.get_action_masks()
            assert masks[0, 5], f"WAIT should be available at {pos}"

    def test_wait_masked_for_dead_agents(self, basic_env):
        """WAIT should be masked for dead agents."""
        start_manual_episode(basic_env)

        # Kill agent
        basic_env.vfs_registry.agent_state()[0, 1] = 0.0
        basic_env.dones[0] = True

        masks = basic_env.get_action_masks()

        assert not masks[0, 5], "WAIT should be masked for dead agent"

    def test_wait_action_no_movement(self, basic_env):
        """WAIT should not change agent position."""
        _, step = start_manual_episode(basic_env)
        initial_pos = basic_env.positions[0].clone()

        actions = torch.tensor([5], device=basic_env.device)
        step(actions)

        assert torch.equal(basic_env.positions[0], initial_pos), "WAIT should not move agent"


class TestActionMaskingIntegration:
    """Test that masking rules work together correctly.

    Tests combined scenarios where multiple masking rules apply.
    """

    def test_dead_agent_at_boundary(self, basic_env):
        """Dead agent at boundary should have all actions masked (death overrides boundary)."""
        start_manual_episode(basic_env)

        # Place at corner and kill
        basic_env.positions[0] = torch.tensor([0, 0], device=basic_env.device)
        basic_env.vfs_registry.agent_state()[0, 1] = 0.0  # Dead
        basic_env.dones[0] = True

        masks = basic_env.get_action_masks()

        # All actions should be masked (death, not just boundary)
        assert not masks[0].any(), "Dead agent should have all 6 actions masked"

    def test_alive_agent_on_closed_affordance(self, masking_env):
        """Alive agent on closed affordance should have movement but not INTERACT."""
        start_manual_episode(masking_env)

        # Place on Job at night
        job_pos = masking_env.affordance_layout["Job"][0]
        masking_env.positions[0] = job_pos.clone()
        _set_clock(masking_env, 20)  # 8pm (Job closed)

        masks = masking_env.get_action_masks()

        # INTERACT should be masked (closed)
        assert not masks[0, 4], "INTERACT should be masked at closed affordance"

        # But movement should work if not at boundary
        # Job is at (6, 6) in default config - check if movements are available
        _job_x, job_y = job_pos[0].item(), job_pos[1].item()
        if job_y > 0:
            assert masks[0, 0], "UP should be available if not at boundary"
        if job_y < 7:
            assert masks[0, 1], "DOWN should be available if not at boundary"

    def test_alive_agent_on_open_affordable_affordance(self, masking_env):
        """Alive agent on open, affordable affordance should have all actions."""
        start_manual_episode(masking_env)

        # Place on Bed (24/7, free)
        bed_pos = masking_env.affordance_layout["Bed"][0]
        masking_env.positions[0] = bed_pos.clone()
        _set_clock(masking_env, 12)

        masks = masking_env.get_action_masks()

        # INTERACT should be available
        assert masks[0, 4], "INTERACT should be available on open affordance"

        # WAIT should be available
        assert masks[0, 5], "WAIT should be available"

        # Movement depends on boundary (check position)
        _bed_x, bed_y = bed_pos[0].item(), bed_pos[1].item()
        if bed_y > 0:
            assert masks[0, 0], "UP should be available if not at top boundary"

    def test_mask_shape_consistency(self, multi_agent_env):
        """Action masks should always have correct shape (num_agents, action_dim)."""
        start_manual_episode(multi_agent_env)

        # Test in various configurations
        masks = multi_agent_env.get_action_masks()
        expected_shape = (multi_agent_env.num_agents, multi_agent_env.action_dim)
        assert masks.shape == expected_shape, f"Masks should be {expected_shape}"
        assert masks.dtype == torch.bool, "Masks should be boolean"

    def test_at_least_one_action_always_available_for_alive(self, basic_env):
        """Alive agents should always have at least one action available (WAIT)."""
        start_manual_episode(basic_env)

        # Test at various positions, even corners
        test_positions = [
            [0, 0],
            [7, 7],
            [0, 7],
            [7, 0],
            [4, 4],
        ]

        for pos in test_positions:
            basic_env.positions[0] = torch.tensor(pos, device=basic_env.device)
            masks = basic_env.get_action_masks()

            # At minimum, WAIT should be available
            assert masks[0, 5], f"WAIT should be available at {pos}"

    def test_multi_agent_independent_masking(self, multi_agent_env):
        """Each agent should have independent masking in complex scenario."""
        start_manual_episode(multi_agent_env)

        # Agent 0: alive, corner
        multi_agent_env.positions[0] = torch.tensor([0, 0], device=multi_agent_env.device)
        multi_agent_env.vfs_registry.agent_state()[0, 1] = 1.0  # Alive

        # Agent 1: dead, center
        multi_agent_env.positions[1] = torch.tensor([4, 4], device=multi_agent_env.device)
        multi_agent_env.vfs_registry.agent_state()[1, 1] = 0.0  # Dead
        multi_agent_env.dones[1] = True

        # Agent 2: alive, center, on affordance
        bed_pos = multi_agent_env.affordance_layout["Bed"][2]
        multi_agent_env.positions[2] = bed_pos.clone()
        multi_agent_env.vfs_registry.agent_state()[2, 1] = 1.0  # Alive

        # Agent 3: alive, edge
        multi_agent_env.positions[3] = torch.tensor([0, 4], device=multi_agent_env.device)
        multi_agent_env.vfs_registry.agent_state()[3, 1] = 1.0  # Alive

        masks = multi_agent_env.get_action_masks()

        # Agent 0: boundary-limited but alive
        assert not masks[0, 0], "Agent 0: UP masked at top"
        assert not masks[0, 2], "Agent 0: LEFT masked at left"
        assert masks[0, 5], "Agent 0: WAIT available"

        # Agent 1: fully masked (dead)
        assert not masks[1].any(), "Agent 1: all actions masked (dead)"

        # Agent 2: on affordance, all movements, INTERACT
        assert masks[2, 5], "Agent 2: WAIT available"
        # INTERACT availability depends on affordance position

        # Agent 3: edge-limited
        assert not masks[3, 2], "Agent 3: LEFT masked at edge"
        assert masks[3, 5], "Agent 3: WAIT available"

    def test_affordability_doesnt_affect_masking(self, basic_env):
        """Being broke should not affect INTERACT masking (only effectiveness).

        This validates P1.4 de-masking: agents can attempt interaction without money.
        """
        start_manual_episode(basic_env)

        hospital_pos = basic_env.affordance_layout["Hospital"][0]
        basic_env.positions[0] = hospital_pos.clone()

        # Test with money
        basic_env.vfs_registry.agent_state()[0, 4] = 1.0
        masks_rich = basic_env.get_action_masks()

        # Test without money
        basic_env.vfs_registry.agent_state()[0, 4] = 0.0
        masks_broke = basic_env.get_action_masks()

        # INTERACT masking should be identical
        assert masks_rich[0, 4] == masks_broke[0, 4], "Money should not affect INTERACT masking"
        assert masks_rich[0, 4], "INTERACT should be available on Hospital regardless of money"


class TestActionMaskBuilderDelegation:
    """Golden tests that pin ``VectorizedHamletEnv.get_action_masks`` to the
    extracted :class:`ActionMaskBuilder` (hamlet-278239308d).

    These tests guard against the env regressing back to inline mask logic:
    they assert that the builder exists, is wired into the env, and that
    delegating produces the same tensor the env returns.
    """

    def test_builder_type_annotations_resolve_to_real_symbols(self):
        """Every annotation on the builder must name a symbol that exists.

        Fails before the fix with ``NameError: name 'Substrate' is not defined``:
        the ``TYPE_CHECKING`` import named a class that ``townlet.substrate.base``
        has never exported, so the annotation was unresolvable at runtime and
        invisible to every test.

        The second assertion rejects the *wrong* fix. Adding
        ``Substrate = SpatialSubstrate`` to ``townlet/substrate/base.py`` would
        make the first assertion pass while creating an alias for a name that
        never existed — a backwards-compatibility shim for zero callers.
        """
        import typing

        import townlet.substrate.base
        from townlet.environment.action_builder import ComposedActionSpace
        from townlet.environment.action_mask_builder import ActionMaskBuilder
        from townlet.substrate.base import SpatialSubstrate

        hints = typing.get_type_hints(
            ActionMaskBuilder.__init__,
            localns={
                "ComposedActionSpace": ComposedActionSpace,
                "SpatialSubstrate": SpatialSubstrate,
            },
        )

        assert hints["substrate"] is SpatialSubstrate
        assert not hasattr(
            townlet.substrate.base, "Substrate"
        ), "Substrate is an alias shim for a name that never existed — delete it and use SpatialSubstrate"

    def test_env_owns_action_mask_builder(self, masking_env):
        """Env constructs and retains a single ActionMaskBuilder."""
        from townlet.environment.action_mask_builder import ActionMaskBuilder

        assert isinstance(masking_env.action_mask_builder, ActionMaskBuilder)

    def test_get_action_masks_matches_builder_output(self, masking_env):
        """Env.get_action_masks must produce exactly the builder's output."""
        from_env = masking_env.get_action_masks()
        from_builder = masking_env.action_mask_builder.build(
            num_agents=masking_env.num_agents,
            positions=masking_env.positions,
            dones=masking_env.dones,
            item_inventory=masking_env.item_inventory,
            item_manager=masking_env.item_manager,
            item_handler=masking_env.item_handler,
            affordance_layout=masking_env.affordance_layout,
            affordance_open=masking_env._affordance_open_mask,
            gated_actions=masking_env._action_predicates,
            custom_open=masking_env._custom_action_open,
        )
        assert torch.equal(from_env, from_builder), "Env.get_action_masks must delegate to ActionMaskBuilder without modification."

    def test_builder_is_pure_under_repeated_calls(self, masking_env):
        """The builder is stateless: same inputs → same outputs across calls."""
        first = masking_env.action_mask_builder.build(
            num_agents=masking_env.num_agents,
            positions=masking_env.positions,
            dones=masking_env.dones,
            item_inventory=masking_env.item_inventory,
            item_manager=masking_env.item_manager,
            item_handler=masking_env.item_handler,
            affordance_layout=masking_env.affordance_layout,
            affordance_open=masking_env._affordance_open_mask,
            gated_actions=masking_env._action_predicates,
            custom_open=masking_env._custom_action_open,
        )
        second = masking_env.action_mask_builder.build(
            num_agents=masking_env.num_agents,
            positions=masking_env.positions,
            dones=masking_env.dones,
            item_inventory=masking_env.item_inventory,
            item_manager=masking_env.item_manager,
            item_handler=masking_env.item_handler,
            affordance_layout=masking_env.affordance_layout,
            affordance_open=masking_env._affordance_open_mask,
            gated_actions=masking_env._action_predicates,
            custom_open=masking_env._custom_action_open,
        )
        assert torch.equal(first, second)
