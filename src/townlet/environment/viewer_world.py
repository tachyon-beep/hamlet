"""Physical world projected from a training checkpoint for policy viewing."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Never

import torch

from townlet.config.world_roster import validate_world_snapshot
from townlet.environment.action_mask_builder import NoLegalActionError
from townlet.environment.parent_custody import env_guard
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.vfs.random_draws import DrawInstant, VFSRandomness, VFSWorldContext

if TYPE_CHECKING:
    from townlet.demo.evaluation_view import ServingCuriosity


class ViewerWorld(VectorizedHamletEnv):
    """An inference world has its own episode cursors and never issues a training release.

    Without bound serving curiosity it is a physical world whose intrinsic reward is
    zero; a live viewer binds its session-owned ``ServingCuriosity`` before serving.
    """

    _serving_curiosity: ServingCuriosity | None = None
    _selected_stage: int | None = None

    def bind_boundary_authority(self, *, owner: object, role_owners: Mapping[str, object]) -> Never:
        raise ValueError("A viewer world cannot issue training boundary authority")

    @env_guard
    def bind_serving_curiosity(self, curiosity: ServingCuriosity) -> None:
        self._require_phase("fresh-unbound", "viewer-ready")
        if curiosity.world_ids != tuple(self.world_ids):
            raise ValueError("Serving curiosity must own exactly this viewer's evaluation worlds")
        self._serving_curiosity = curiosity

    @env_guard
    def select_practice_stage(self, name: str) -> None:
        """Choose the declared stage every later episode of this viewer plays."""
        self._require_phase("fresh-unbound", "viewer-ready")
        program = self.level.practice_program
        if program is None:
            raise ValueError(f"Level {self.level_name!r} declares no practice, so it has no stage {name!r}")
        self._selected_stage = program.stage_index(name)

    def _stage_to_play(self) -> int:
        """A viewer never picks a stage for its caller. A level without a plan has only stage 0."""
        program = self.level.practice_program
        if program is None:
            return 0
        if self._selected_stage is None:
            raise ValueError(f"Level {self.level_name!r} declares practice. Name the stage to run: {list(program.stage_names)}")
        return self._selected_stage

    def _serving_reward(
        self, curiosity: ServingCuriosity, predecessor: torch.Tensor, actions: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        raw, scales = curiosity.reward(predecessor=predecessor, actions=actions, successor=self._get_observations(), active=active)
        return self._reward_calculator._apply_shaped_rewards(intrinsic_raw=raw, runtime_intrinsic_scale=scales), None

    def _viewer_draws(self, cursors: Mapping[str, int]) -> VFSRandomness:
        return VFSRandomness(
            context=VFSWorldContext(
                training_seed=self._world_seed,
                world_ids=self.world_ids,
                world_episode_seqs=tuple(cursors[name] for name in self.world_ids),
            )
        )

    @env_guard
    def install_view(self, *, kind: str, world: Mapping[str, Any], persistent: Mapping[str, torch.Tensor]) -> None:
        self._require_phase("fresh-unbound", "viewer-ready")
        state = validate_world_snapshot(world, kind, self._world_roster, self._world_seed, self.semantic_execution_identity)
        producer = {name: row for row, name in enumerate(state["destination_lane_binding"]["world_ids"])}
        rows = tuple(producer[name] for name in self.world_ids)
        projected = self.vfs_registry.project_persistent_rows(persistent, producer_rows=rows)
        cursors = dict(state["accepted_episode_seqs"])
        draws = self._viewer_draws(cursors)
        self.vfs_registry.restore_persistent_state(projected)
        self._world_cursors = cursors
        self.vfs_randomness = draws
        self._place_episode_layout(draws.context)
        self._world_phase = "viewer-ready"

    @env_guard
    def begin_viewer_episode(self) -> torch.Tensor:
        self._require_phase("fresh-unbound", "viewer-ready")
        self._practice_stage = self._stage_to_play()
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
    def step_viewer_episode(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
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
        masks = self._build_action_masks()
        if (active & ~masks.any(dim=1)).any():
            raise NoLegalActionError(f"Viewer world has no legal action: level={self.level_name}, tick={self.global_tick}")
        if not active.any() or not masks[active].gather(1, actions[active, None]).all():
            raise ValueError("Viewer action is unavailable in the current physical state")
        curiosity = self._serving_curiosity
        reward = self._physical_reward
        if curiosity is not None:
            predecessor = self._get_observations()

            def reward() -> tuple[torch.Tensor, None]:
                return self._serving_reward(curiosity, predecessor, actions, active)

        try:
            entry_hour = None
            if self.enable_temporal_mechanics:
                entry_hour = self.time_of_day
            observations, rewards, dones, info = self._advance_physics(actions, active, reward)
            info["entry_action_masks"] = masks
            info["entry_time_of_day"] = entry_hour
            return observations, rewards, dones, info
        except BaseException:
            self._world_phase = "quarantined"
            raise

    @env_guard
    def end_viewer_episode(self) -> None:
        self._require_phase("viewer-active")
        self._world_phase = "viewer-ready"
