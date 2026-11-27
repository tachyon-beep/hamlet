"""Test controller for genuine POP, ENV, and BANK boundaries on CPU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from townlet.config.brain_config import apply_training_overrides
from townlet.config.exploration_policy import build_exploration
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.curriculum.factory import build_curriculum
from townlet.environment.vectorized_env import WorldReceiptIssuer
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.episode import freeze_lane_outcome


@dataclass(eq=False)
class ParentFixture:
    """Real component owners; this object owns only local bootstrap choreography."""

    env: Any
    population: VectorizedPopulation
    runtime: Any
    bank: Any
    reports: list[Any]
    boundary: Any = None
    release: Any = None
    record: Any = None
    reservation: Any = None

    def bind(self) -> None:
        pop = self.population
        self.boundary = self.env.bind_boundary_authority(
            owner=self,
            role_owners={
                "population": pop,
                "curiosity": self.bank,
                "curriculum": pop.curriculum,
                "exploration": self.runtime,
                "network": pop.q_network,
                "optimizer": pop.optimizer,
                # A constant schedule has no separate live scheduler owner.
                "scheduler": pop if pop.scheduler is None else pop.scheduler,
                "replay": pop.replay_buffer,
                "selection": self.runtime,
            },
        )

    def enter(self, batch: int = 0) -> None:
        pop = self.population
        if self.boundary is None:
            self.bind()
            self.release = self.boundary.bootstrap(first_batch_episode=batch)
            self.env.install_boundary_release(self.release)
        reservation = self.env.prepare_episode(batch_episode=batch, release=self.release)
        self.reservation = reservation
        self.env.validate_episode_reservation(reservation)
        pop.bind_episode_worlds(world_ids=self.env.world_ids, world_episode_seqs=reservation.world_episode_seqs)
        pop.begin_batch_episode(batch, planned_horizon=pop.max_steps_per_episode)
        self.record, activation = pop.reset(reservation=reservation, retired_world_ids=())
        assert activation.owner is pop
        curiosity = self.runtime.begin_episode(accepted=self.record.accepted)
        self.env.activate_episode(
            accepted=self.record.accepted,
            population_receipt=activation,
            curiosity_receipt=curiosity,
        )
        assert torch.equal(pop.current_obs, self.record.observation)

    def complete(self) -> tuple[Any, ...]:
        """Real component effects under a local controller; no HC/T26 native attestation."""
        pop, accepted = self.population, self.record.accepted
        for lane in range(len(self.env.world_ids)):
            pop.flush_episode(lane, reason="budget")
        outcomes = tuple(sorted(pop.completed_outcomes, key=lambda event: event.outcome.agent_idx))
        key = accepted.batch_episode
        participants = tuple(world for world in accepted.world_ids if any(event.world_id == world for event in outcomes))
        content = tuple((item.payload.hex(), item.fingerprint) for item in map(freeze_lane_outcome, outcomes))
        curriculum = pop.curriculum.prepare_episode_outcomes(outcomes)
        bank = self.runtime.prepare_completion(
            accepted=accepted, boundary_key=key, completion_content=content, outcomes=outcomes, participated_world_ids=participants
        )
        closing = self.env.prepare_episode_close(
            accepted=accepted,
            boundary_key=key,
            completion_content=content,
            participated_world_ids=participants,
            dispositions=bank.prepared_receipt,
        )
        self.env.freeze_episode_close(closing)
        pop.curriculum.commit_prepared_episode_outcomes(curriculum)
        retirement = self.runtime.commit_completion(prepared=bank)
        pop.commit_episode_outcomes(outcomes)
        pop.sync_exploration_metrics()
        assert torch.equal(pop.current_epsilons, self.runtime.epsilon_tensor(batch_size=len(self.env.world_ids), device="cpu"))
        kinds = (
            "curriculum_receipt",
            "exploration_receipt",
            "population_commit_receipt",
            "epsilon_install_receipt",
            "selection_sync_receipt",
        )
        owners = (pop.curriculum, self.runtime, pop, self.runtime, self.runtime, self)
        self.effect_issuers = tuple(WorldReceiptIssuer(owner=owner) for owner in owners)
        payload = dict(accepted=accepted, boundary_key=key, completion_content=content)
        effects = {kind: issuer.issue(kind=kind, payload=payload) for kind, issuer in zip(kinds, self.effect_issuers[:-1], strict=True)}
        closure = self.env.close_episode(closing, dispositions=retirement)
        effects.update(batch_episode=key, accepted_identity=accepted, completion_content=content, retirement_receipt=retirement)
        receipt = self.effect_issuers[-1].issue(kind="boundary_effects", payload=effects)
        self.release = self.boundary.completed(closure=closure, effects=receipt)
        self.env.install_boundary_release(self.release)
        return outcomes

    def candidate(self) -> dict[str, Any]:
        masks = self.env.get_action_masks()
        return {
            "accepted": self.record.accepted,
            "world_ids": self.env.world_ids,
            "predecessor": self.population.current_obs.clone(),
            "actions": masks.long().argmax(dim=1),
            "active_on_entry": ~self.env.dones.clone(),
        }


def make_configured_parent(
    compiled: Any,
    worlds: tuple[str, ...],
    selected_policy: Any,
    *,
    train_frequency: int,
    batch_size: int,
    sequence_length: int,
    max_grad_norm: float,
    max_episodes: int,
    horizon: int,
    min_transitions: int,
) -> ParentFixture:
    device = torch.device("cpu")
    selected = compiled.get_level(compiled.metadata.primary_level)
    effective = compiled.effective_run
    assert effective.training.population.size == len(worlds)
    env = compiled.create_environment(
        num_agents=len(worlds),
        level_name=compiled.metadata.primary_level,
        device=device,
        world_roster=WorldRosterDeclaration.from_dict({"schema": "world-roster-v1", "world_ids": list(worlds)}),
        training_seed=selected.training.seed,
        lane_world_ids=worlds,
    )
    curriculum = build_curriculum(
        effective.training,
        curriculum_options=effective.options.curriculum,
        static_policy=effective.static_policy,
        device=device,
    )
    curriculum.initialize_population(len(worlds))
    descriptor = WorldCuriosityDescriptor.from_policy(
        selected_policy,
        world_ids=worlds,
        observation_dim=selected.token_spec.total_dims,
        action_dim=selected.action_metadata.total_actions,
        training_seed=selected.training.seed,
    )
    owner: dict[str, Any] = {}
    reports: list[Any] = []

    def issuer_factory(bank: Any) -> Any:
        assert "bank" not in owner
        owner["bank"] = bank
        return WorldReceiptIssuer(owner=bank)

    def validate_committed_batch(*, batch_episode: int, outcomes: tuple[Any, ...]) -> None:
        owner["population"].validate_committed_batch(batch_episode=batch_episode, outcomes=outcomes)

    def validate_parent_cadence(*, cadence: Any, mode: str, accepted: Any, parent_restore: Any) -> None:
        owner["population"].validate_parent_cadence(cadence=cadence, mode=mode, accepted=accepted, parent_restore=parent_restore)

    runtime = build_exploration(
        policy=selected_policy,
        descriptor=descriptor,
        device=device,
        validate_accepted_episode=env.validate_accepted_episode,
        issuer_factory=issuer_factory,
        report_allocation=reports.append,
        validate_committed_batch=validate_committed_batch,
        validate_parent_cadence=validate_parent_cadence,
    )
    pop = VectorizedPopulation.for_training(
        env=env,
        curriculum=curriculum,
        exploration=runtime,
        agent_ids=list(worlds),
        device=device,
        brain_config=apply_training_overrides(compiled.brain, selected.training),
        obs_dim=selected.token_spec.total_dims,
        train_frequency=train_frequency,
        batch_size=batch_size,
        sequence_length=sequence_length,
        max_grad_norm=max_grad_norm,
        action_dim=selected.action_metadata.total_actions,
        tb_logger=None,
        max_episodes=max_episodes,
        max_steps_per_episode=horizon,
        replay_options=effective.options.replay,
        min_transitions=min_transitions,
        replay_rng=np.random.Generator(np.random.PCG64(selected.training.seed)),
        replay_origin="authored",
        beta_vector_tick_horizon=max_episodes * horizon,
        beta_horizon_origin=f"explicit test episodes{max_episodes} * declared test horizon{horizon}; vector ticks",
        current_vector_tick=0,
    )
    owner["population"] = pop
    return ParentFixture(env, pop, runtime, owner["bank"], reports)
