"""Physical world projected from a training checkpoint for policy viewing."""

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any, Never

import torch

from townlet.config.world_roster import validate_world_snapshot
from townlet.environment.parent_custody import env_guard
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.vfs.random_draws import DrawInstant, VFSRandomness, VFSWorldContext


class ViewerWorld(VectorizedHamletEnv):
    """An inference world has its own episode cursors and never issues a training release."""

    def bind_boundary_authority(self, *, owner: object, role_owners: Mapping[str, object]) -> Never:
        raise ValueError("A viewer world cannot issue training boundary authority")

    def _viewer_draws(self, cursors: Mapping[str, int]) -> VFSRandomness:
        return VFSRandomness(
            context=VFSWorldContext(
                training_seed=self._world_seed,
                world_ids=self.world_ids,
                world_episode_seqs=tuple(cursors[name] for name in self.world_ids),
            )
        )

    @env_guard
    def install_view(self, *, kind: str, world: Mapping[str, Any], layout: dict, persistent: Mapping[str, torch.Tensor]) -> None:
        self._require_phase("fresh-unbound", "viewer-ready")
        state = validate_world_snapshot(world, kind, self._world_roster, self._world_seed, self.semantic_execution_identity)
        producer = {name: row for row, name in enumerate(state["destination_lane_binding"]["world_ids"])}
        rows = tuple(producer[name] for name in self.world_ids)
        projected = self.vfs_registry.project_persistent_rows(persistent, producer_rows=rows)
        cursors = dict(state["accepted_episode_seqs"])
        draws = self._viewer_draws(cursors)
        positions = self._validate_affordance_positions(layout)
        self.vfs_registry.restore_persistent_state(projected)
        self.affordances.update(positions)
        self._affordance_layout_cache = None
        self._world_cursors = cursors
        self.vfs_randomness = draws
        self._world_phase = "viewer-ready"

    @env_guard
    def begin_viewer_episode(self) -> torch.Tensor:
        self._require_phase("fresh-unbound", "viewer-ready")
        cursors = {world: sequence + 1 for world, sequence in self._world_cursors.items()}
        draws = self._viewer_draws(cursors)
        self._world_cursors, self.vfs_randomness = cursors, draws
        self._world_phase = "viewer-active"
        try:
            return self._reset_world_state()
        except BaseException:
            self._world_phase = "quarantined"
            raise

    def _vfs_draws(self) -> DrawInstant:
        self._require_phase("viewer-active")
        if self.vfs_randomness.context != self._current_vfs_context():
            raise ValueError("Viewer VFS draws disagree with the episode cursor")
        return self.vfs_randomness.instant(tick=self.global_tick, device=self.device)

    @env_guard
    def step_viewer_episode(
        self, actions: torch.Tensor, depletion_multiplier: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        self._require_phase("viewer-active")
        active = ~self.dones
        if (
            not isinstance(actions, torch.Tensor)
            or actions.layout != torch.strided
            or actions.shape != (self.num_agents,)
            or actions.dtype != torch.long
            or actions.device != self.device
            or ((actions < 0) | (actions >= self.action_dim)).any()
        ):
            raise ValueError("Viewer actions must match the current world lanes")
        if isinstance(depletion_multiplier, bool) or not isinstance(depletion_multiplier, Real) or not math.isfinite(depletion_multiplier):
            raise ValueError("Viewer depletion multiplier must be finite and numeric")
        if not active.any() or not self._build_action_masks()[active].gather(1, actions[active, None]).all():
            raise ValueError("Viewer action is unavailable in the current physical state")
        try:
            return self._advance_physics(actions, active, depletion_multiplier, self._physical_reward)
        except BaseException:
            self._world_phase = "quarantined"
            raise

    @env_guard
    def end_viewer_episode(self) -> None:
        self._require_phase("viewer-active")
        self._world_phase = "viewer-ready"
