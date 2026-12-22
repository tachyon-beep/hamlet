"""Shared fixtures for exercising real BANK providers and world authority."""

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from townlet.config.exploration_policy import IntrinsicTransitionContext, resolve_exploration_policy
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.vectorized_env import VectorizedHamletEnv, WorldReceiptIssuer
from townlet.exploration.scoped_curiosity import CuriosityBank
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.training.episode import EpisodeCompletion, LaneOutcome, freeze_lane_outcome
from townlet.universe.compiler import UniverseCompiler

FAMILIES = ("none", "count_based", "rnd", "adaptive_rnd", "icm")
TRAINABLE = ("rnd", "adaptive_rnd", "icm")
MODES = ("paced_fifo",)
IDS = ("A", "B")


def equal(left, right):
    """Independent value witness; never call the production checkpoint comparator."""
    assert type(left) is type(right), (type(left), type(right))
    if isinstance(left, torch.Tensor):
        assert (left.dtype, left.shape, left.device, left.layout) == (right.dtype, right.shape, right.device, right.layout)
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, Mapping):
        assert left.keys() == right.keys()
        if isinstance(left, OrderedDict):
            assert list(left) == list(right)
        for key in left:
            equal(left[key], right[key])
        if hasattr(left, "_metadata"):
            equal(left._metadata, right._metadata)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            equal(a, b)
    else:
        assert left == right


def storages(value):
    if isinstance(value, torch.Tensor):
        return {value.untyped_storage().data_ptr()} if value.numel() else set()
    if isinstance(value, Mapping):
        return set().union(*(storages(item) for item in value.values()))
    if isinstance(value, (tuple, list)):
        return set().union(*(storages(item) for item in value))
    return set()


@pytest.fixture(scope="module")
def compiled():
    return UniverseCompiler().compile(Path("configs/test/token_set_smoke"), use_cache=False)


def policy(compiled, family, scope):
    level = compiled.get_level("L0_test")
    drive = declare_intrinsic(family, scope=scope, target=0.0, max_entries=4)
    return resolve_exploration_policy(
        drive, behaviour=level.learner.behaviour, worlds=2, progress_measure="episode_length", progress_better="higher"
    )


class Rig:
    """Actual ENV authority; other roles are explicitly local receipt interfaces."""

    def __init__(self, compiled, selected, ids=IDS, *, width=3, seed=701, membership=IDS, bind_manual=True):
        self.roster = WorldRosterDeclaration.from_dict({"schema": "world-roster-v1", "world_ids": list(membership)})
        self.env = VectorizedHamletEnv(
            universe=compiled,
            level_name="L0_test",
            num_agents=len(ids),
            device="cpu",
            world_roster=self.roster,
            training_seed=seed,
            lane_world_ids=ids,
        )
        self.reports = []
        descriptor = WorldCuriosityDescriptor.from_policy(
            selected,
            world_ids=ids,
            observation_dim=width,
            action_dim=2,
            training_seed=seed,
        )
        self.bank = CuriosityBank(
            policy=selected,
            descriptor=descriptor,
            device="cpu",
            validate_accepted_episode=self.env.validate_accepted_episode,
            issuer_factory=lambda owner: WorldReceiptIssuer(owner=owner),
            report_allocation=self.reports.append,
        )
        self.issuer = WorldReceiptIssuer(owner=self)
        roles = {
            name: self for name in ("population", "curriculum", "exploration", "network", "optimizer", "scheduler", "replay", "selection")
        }
        roles["curiosity"] = self.bank
        self.authority = self.env.bind_boundary_authority(owner=self, role_owners=roles)
        self.manual_session = self.env.bind_manual_execution(population_owner=self) if bind_manual else None
        self.release = None
        self.accepted = None
        self.batches = []

    def begin(self, batch, *, initial_active=None):
        if self.release is None:
            self.release = self.env.install_boundary_release(self.authority.bootstrap())
        reservation = self.env.prepare_episode(batch_episode=batch, release=self.release, practice_stage=0)
        self.env.validate_episode_reservation(reservation)
        self.accepted = self.env.reset(reservation=reservation).accepted
        if initial_active is not None:
            retired = tuple(world for world, active in zip(self.accepted.world_ids, initial_active, strict=True) if not active)
            intent = self.issuer.issue(
                kind="initial_participation_intent",
                payload={
                    "accepted": self.accepted,
                    "world_ids": self.accepted.world_ids,
                    "retired_world_ids": retired,
                    "population_revision": 0,
                },
            )
            prepared = self.env.prepare_initial_participation(accepted=self.accepted, intent=intent)
            ready = self.issuer.issue(
                kind="initial_participation_ready",
                payload={"accepted": self.accepted, "intent": intent, "prepared": prepared, "population_revision": 0},
            )
            self.env.commit_initial_participation(prepared=prepared, population_ready=ready)
        self.env.activate_episode(
            accepted=self.accepted,
            population_receipt=self.issuer.issue(kind="activation", payload={"accepted": self.accepted}),
            curiosity_receipt=self.bank.begin_episode(accepted=self.accepted),
        )
        self.batches.append(batch)

    def step(self, tick, active=(True, True)):
        # Actual ENV supplies participation and authority; curiosity uses explicit synthetic geometry.
        assert self.manual_session is not None
        retired = tuple(
            world
            for world, eligible, done in zip(self.accepted.world_ids, active, self.env.dones.tolist(), strict=True)
            if not eligible and not done
        )
        if retired:
            self.manual_session.retire(accepted=self.accepted, world_ids=retired, reason="cap")
        actions = self.env.get_action_masks().to(torch.int64).argmax(dim=1)
        physical = self.manual_session.step(accepted=self.accepted, actions=actions)
        assert physical.info["active_on_entry"].tolist() == list(active)
        return service(self.bank, self.accepted, tick, active)

    def close(self):
        token = self.accepted
        participants = tuple(world for world in token.world_ids if self.bank._cursor[world]["participated"])
        outcomes = tuple(
            LaneOutcome(
                outcome=EpisodeCompletion(
                    agent_idx=token.world_ids.index(world),
                    terminal=None,
                    reason="cap",
                    survival_time=int(self.env.step_counts[token.world_ids.index(world)].item()),
                    final_observation=torch.zeros(3),
                    final_state=self.env.vfs_registry.agent_state()[token.world_ids.index(world)].detach().cpu().clone(),
                ),
                progress_measure="episode_length",
                progress_better="higher",
                progress_value=float(self.env.step_counts[token.world_ids.index(world)].item()),
                batch_episode=token.batch_episode,
                planned_horizon=20,
                reward_total=1.0,
                reward_extrinsic=0.5,
                reward_intrinsic=0.5,
                reward_shaping=0.0,
                reward_adjustment=0.0,
                reward_composition=0.0,
                policy_entropy=0.0,
                world_id=world,
                world_episode_seq=token.world_episode_seqs[token.world_ids.index(world)],
            )
            for world in participants
        )
        content = tuple((value.payload.hex(), value.fingerprint) for value in map(freeze_lane_outcome, outcomes))
        prepared = self.bank.prepare_completion(
            accepted=token,
            boundary_key=token.batch_episode,
            completion_content=content,
            outcomes=outcomes,
            participated_world_ids=participants,
        )
        closing = self.env.prepare_episode_close(
            accepted=token,
            boundary_key=token.batch_episode,
            completion_content=content,
            participated_world_ids=participants,
            dispositions=prepared.prepared_receipt,
        )
        self.env.freeze_episode_close(closing)
        dispositions = self.bank.commit_completion(prepared=prepared)
        closure = self.env.close_episode(closing, dispositions=dispositions)
        fields = dict(accepted=token, boundary_key=token.batch_episode, completion_content=content)
        children = {
            name: self.issuer.issue(kind=name, payload=fields)
            for name in (
                "curriculum_receipt",
                "exploration_receipt",
                "epsilon_install_receipt",
                "population_commit_receipt",
                "selection_sync_receipt",
            )
        }
        effects = self.issuer.issue(
            kind="boundary_effects",
            payload=dict(
                batch_episode=token.batch_episode,
                accepted_identity=token,
                completion_content=content,
                retirement_receipt=dispositions,
                **children,
            ),
        )
        self.release = self.env.install_boundary_release(self.authority.completed(closure=closure, effects=effects))

    def world_state(self):
        return self.env.checkpoint_world_state(
            kind="COMPLETED",
            release=self.release,
            retained_binding_batches=self.env.accepted_binding_batches(),
            initial=None,
        )

    def prepare_parent(self, source):
        world_state = source.world_state()
        self.parent_world_state = world_state
        self.parent = self.env.prepare_world_restore(
            kind="COMPLETED",
            state=world_state,
            world_roster=self.roster,
            destination_world_ids=self.env.world_ids,
            semantic_execution_identity=self.env.semantic_execution_identity,
        )
        self.views = []
        parent = self.parent

        def validate(*, prepared, curiosity_state):
            # Read the phase without starting a guarded ENV operation under the BANK RNG scope.
            if prepared is not parent or self.release is not None or self.env._world_phase != "fresh-bound":
                raise ValueError("parent comparison requires this receiver's pending preparation")
            equal(prepared.state, world_state)
            self.views.append(curiosity_state)

        self.validate_parent = validate
        return self.parent, validate

    def install_parent(self):
        boundary = self.issuer.issue(
            kind="restored_boundary", payload={"kind": "COMPLETED", "state": self.parent_world_state, "prepared": self.parent}
        )
        release = self.authority.restored(restore=self.parent, boundary=boundary)
        self.release = self.env.install_world_restore(prepared=self.parent, release=release)


def service(bank, accepted, tick, active):
    rows = len(accepted.world_ids)
    predecessor = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3) * 0.07 + tick * 0.2
    context = IntrinsicTransitionContext(
        predecessor=predecessor,
        successor=predecessor + 0.11,
        actions=torch.tensor([index % 2 for index in range(rows)]),
        active_on_entry=torch.tensor(active),
        vector_tick=tick,
    )
    stamp = bank.prepare_step_stamp(
        accepted=accepted, world_ids=accepted.world_ids, active_on_entry=context.active_on_entry, vector_tick=tick
    )
    reward = bank.reward(context=context, stamp=stamp, accepted=accepted, update_stats=True)
    receipts = bank.admit_and_service(context=context, stamp=stamp, accepted=accepted)
    return context, stamp, reward, receipts


def backend(bank, operation):
    """Standalone shared callback; the installed provider never leaves its owner."""
    assert bank.scope == "shared", "inspect private state inside on_backend callback"
    return bank._shared.call(operation, lineage=None)


def on_backend(bank, operation, world="A"):
    """Standalone managed observation/effect; only owned values leave callbacks."""
    if bank.scope == "shared":
        return backend(bank, operation)
    return bank._owners[world].call(lambda provider, sources: operation(provider), lineage=None)


def validate_live(bank, state, world="A"):
    on_backend(bank, lambda provider: provider.validate_state(state), world)


@contextmanager
def observe_training(bank, family, world="A"):
    batches, handles = [], []

    def observe(module, inputs):
        if torch.is_grad_enabled():
            batches.append(inputs[0].detach().clone())

    def install(provider):
        model = provider.encoder if family == "icm" else (provider.rnd if family == "adaptive_rnd" else provider).predictor_network
        handles.append(model.register_forward_pre_hook(observe))

    def remove(provider):
        for handle in handles:
            handle.remove()

    on_backend(bank, install, world)
    try:
        yield batches
    except BaseException as error:
        try:
            on_backend(bank, remove, world)
        except BaseException as cleanup:
            error.add_note(f"Training-hook cleanup also failed: {cleanup!r}")
        raise
    else:
        on_backend(bank, remove, world)


def modules(provider, family):
    if family == "adaptive_rnd":
        return {"rnd.predictor_network": provider.rnd.predictor_network}
    if family == "rnd":
        return {"predictor_network": provider.predictor_network}
    if family == "icm":
        return {key: getattr(provider, key) for key in ("encoder", "inverse_model", "forward_model")}
    return {}


def native_ledger(native, family):
    if family == "adaptive_rnd":
        native = native["rnd_state"]
    if family in ("rnd", "adaptive_rnd"):
        values = native["predictor_service"]
        return values, values["pending_observations"]
    return native["counters"], native["pending"]


def snapshot_native(snapshot):
    return snapshot["backend"]["backend"]


def learned(native, family):
    if family == "adaptive_rnd":
        return {key: learned(value, "rnd") if key == "rnd_state" else value for key, value in native.items()}
    if family == "rnd":
        return {
            key: native[key]
            for key in (
                "fixed_network",
                "predictor_network",
                "optimizer",
                "reward_rms_mean",
                "reward_rms_var",
                "reward_rms_count",
            )
        }
    if family == "icm":
        return {key: native[key] for key in ("encoder", "inverse_model", "forward_model", "optimizer", "last_loss")}
    if family == "count_based":
        return {key: native[key] for key in ("counts", "lru", "eviction_count")}
    return native


def live(bank, world="A"):
    return on_backend(bank, lambda provider: live_provider(provider, bank.policy.strategy), world)


def live_provider(provider, family):
    params = [p for module in modules(provider, family).values() for p in module.parameters()]
    gradients = {
        key: {name: None if p.grad is None else p.grad.detach().clone() for name, p in module.named_parameters()}
        for key, module in modules(provider, family).items()
    }
    refs = tuple((id(p), p.data_ptr(), None if p.grad is None else p.grad.data_ptr()) for p in params)
    storage_ids = {p.data_ptr() for p in params} | {p.grad.data_ptr() for p in params if p.grad is not None}
    if family in ("rnd", "adaptive_rnd"):
        rnd = provider.rnd if family == "adaptive_rnd" else provider
        assert all(p.grad is None for p in rnd.fixed_network.parameters())
        storage_ids.update(p.data_ptr() for p in rnd.fixed_network.parameters())
    adam = provider.rnd.optimizer if family == "adaptive_rnd" else getattr(provider, "optimizer", None)
    if adam is not None:
        grouped = [p for group in adam.param_groups for p in group["params"]]
        assert {id(p) for p in grouped} == {id(p) for p in params}
        assert {id(p) for p in adam.state}.issubset({id(p) for p in params})
        refs += tuple(
            (id(p), tuple(v.data_ptr() for v in state.values() if isinstance(v, torch.Tensor))) for p, state in adam.state.items()
        )
        storage_ids.update(v.data_ptr() for state in adam.state.values() for v in state.values() if isinstance(v, torch.Tensor))
    return {
        "provider_id": id(provider),
        "native": provider.checkpoint_state(),
        "gradients": gradients,
        "refs": refs,
        "storage_ids": tuple(sorted(storage_ids)),
    }


def set_gradients(bank):
    def assign(provider):
        parameters = (p for module in modules(provider, bank.policy.strategy).values() for p in module.parameters())
        for index, parameter in enumerate(parameters):
            parameter.grad = None if index % 3 == 0 else torch.full_like(parameter, 0.0 if index % 3 == 1 else 0.125)

    on_backend(bank, assign)
