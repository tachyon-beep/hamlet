"""
Vectorized Hamlet environment for GPU-native training.

Batches multiple independent Hamlet environments into a single vectorized
environment with tensor operations [num_agents, ...].
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import current_thread
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self, cast
from weakref import WeakKeyDictionary, WeakSet, WeakValueDictionary

import torch

from townlet.config.arena_config import ArenaPlacement, FixedPlacement, GridArena, RandomPlacement
from townlet.config.exploration_policy import ExplorationRuntime, IntrinsicStepHandoff, IntrinsicTransitionContext
from townlet.config.world_roster import (
    WORLD_LIFECYCLE_SCHEMA,
    WorldAcceptedEpisode,
    WorldEpisodeReservation,
    WorldOwnerReceipt,
    WorldRecord,
    WorldRosterDeclaration,
    exact_integer,
    exact_world_ids,
    frozen_value,
    owned_value,
    same_value,
    validate_world_snapshot,
    world_binding,
    world_execution_identity,
)
from townlet.environment import env_factory
from townlet.environment.action_builder import ComposedActionSpace
from townlet.environment.action_config import ActionConfig
from townlet.environment.action_executor import ActionExecutor
from townlet.environment.action_labels import ActionLabels
from townlet.environment.action_mask_builder import ActionMaskBuilder, exhausted_mask
from townlet.environment.affordance_engine import AffordanceEngine
from townlet.environment.arena_placement import draw_continuous_positions, draw_grid_positions
from townlet.environment.interaction import InteractionBatch
from townlet.environment.manual_physical import ManualPhysicalSession, ManualPhysicalStepResult
from townlet.environment.observation_encoder import build_token_observation_encoder
from townlet.environment.parent_custody import EnvCustody, EnvParentCustody, env_guard
from townlet.environment.reward_calculator import RewardCalculator
from townlet.environment.token_publishers import (
    EffectSlotBatch,
    ItemSlotBatch,
    TokenCapacityError,
    TokenPublishContext,
)
from townlet.items import ItemActionHandler, ItemManager
from townlet.measures import MeasurementRuntime
from townlet.universe.compilers.legality import Gate
from townlet.universe.compilers.terminals import EventHistory, EventRecord
from townlet.universe.dto import RuntimeActionSpace
from townlet.universe.dto.token_spec import encode_effect_duration
from townlet.universe.storage import require_storage, world_storage
from townlet.vfs.collection_reads import batch_collection_read
from townlet.vfs.evaluator import VFSEvaluator
from townlet.vfs.movement import HookWrites, MovementRunner
from townlet.vfs.namespace import AGENT_EXPRESSION, GLOBAL_EXPRESSION, Namespace, Symbol
from townlet.vfs.random_draws import DrawInstant, VFSRandomness, VFSWorldContext
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableScope
from townlet.vfs.storage_dtype import storage_dtype
from townlet.vfs.transition_graph import INTERACTION_PHASE, MOVEMENT_PHASE
from townlet.vfs.transition_schedule import VTCTransitionContext, VTCTransitionRunner, VTCTransitionState
from townlet.vfs.vtc import VTCActionWriteProgram, VTCInteractionProgressProgram
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.context import ActionsTaken, InteractionSlots, VariableBounds
from townlet.world.expression.context import ExecutionContext as ExpressionContext
from townlet.world.expression.frame import Frame

if TYPE_CHECKING:
    from townlet.effects.manager import ActiveEffect
    from townlet.environment.restore_attempt import WorldRestoreAttempt
    from townlet.exploration.world_curiosity_state import CuriosityStepStamp
    from townlet.items.action_handlers import ObjectSelection
    from townlet.population.runtime_registry import AgentRuntimeRegistry
    from townlet.population.vectorized import VectorizedPopulation
    from townlet.recording.data_structures import RecordedEffect
    from townlet.training.checkpoint_utils import TokenRosterReport
    from townlet.training.clock_ledger import PreparedVectorStep
    from townlet.training.transfer import ParameterPolicy, StatePolicy, TransferArtifact, TransferReport
    from townlet.universe.compiled import CompiledUniverse
    from townlet.vfs.schema import VariableDef


# Import consolidated NullItemManager (ENV-009)
from townlet.environment.null_managers import NullItemManager

_WORLD_ROLES = {"population", "curiosity", "curriculum", "exploration", "network", "optimizer", "scheduler", "replay", "selection"}
_EFFECT_ROLES = {
    "curriculum_receipt": "curriculum",
    "exploration_receipt": "exploration",
    "population_commit_receipt": "population",
    "epsilon_install_receipt": "exploration",
    "selection_sync_receipt": "selection",
}


@dataclass(eq=False, slots=True)
class TokenTransferBoundary:
    """A single synchronous transfer under the destination environment's installed release."""

    env: VectorizedHamletEnv
    release: WorldRecord
    call: object
    population: VectorizedPopulation
    receiving_owners: tuple[object, ...]
    revision: int
    publishing: bool = False

    def validate(self, *, role: str, owner: object) -> None:
        env = self.env
        env._env_custody.check_process()
        call = env._env_custody.active
        if (
            env._token_transfer is not self
            or call is None
            or call is not self.call
            or call[1] is not current_thread()
            or env._world_role_owners.get(role) is not owner
        ):
            raise ValueError("foreign or expired token transfer boundary")
        owners = self.population._native_owner_identities()
        if (
            self.population._checkpoint_revision != self.revision
            or len(owners) != len(self.receiving_owners)
            or any(a is not b for a, b in zip(owners, self.receiving_owners, strict=True))
        ):
            raise ValueError("token transfer receiving owners changed")
        env._require_phase("bootstrap-ready", "released-completed")
        env._require_release(self.release)

    def begin_population_publication(self, *, owner: VectorizedPopulation) -> None:
        """Mark publication before the population's first live write."""
        self.validate(role="population", owner=owner)
        self.publishing = True


class WorldReceiptIssuer:
    """Cooperative owner custody; copied or duck-typed evidence is never issued."""

    def __init__(self, *, owner: object):
        self._owner = owner
        self._issued: WeakValueDictionary[int, WorldOwnerReceipt] = WeakValueDictionary()
        self._provisional: WeakValueDictionary[int, WorldOwnerReceipt] = WeakValueDictionary()

    @property
    def owner(self) -> object:
        return self._owner

    def issue(self, *, kind: str, payload: Mapping[str, Any]) -> WorldOwnerReceipt:
        if not isinstance(kind, str) or not kind or not isinstance(payload, Mapping):
            raise ValueError("owner receipts require a kind and owned field mapping")
        receipt = WorldOwnerReceipt(kind, self.owner, 0, frozen_value(payload), self)
        self._issued[id(receipt)] = receipt
        return receipt

    def stage(self, *, kind: str, payload: Mapping[str, Any]) -> WorldOwnerReceipt:
        receipt = self.issue(kind=kind, payload=payload)
        self._provisional[id(receipt)] = receipt
        return receipt

    def publish(self, receipt: WorldOwnerReceipt) -> None:
        if self._provisional.get(id(receipt)) is not receipt:
            raise ValueError("cannot publish a foreign or unstaged receipt")
        del self._provisional[id(receipt)]

    def revoke(self, receipt: WorldOwnerReceipt) -> None:
        if self._issued.get(id(receipt)) is not receipt:
            raise ValueError("cannot revoke a foreign or expired receipt")
        if id(receipt) in self._provisional:
            del self._provisional[id(receipt)]
        del self._issued[id(receipt)]

    @staticmethod
    def validate(receipt: Any, kind: str, owner: object) -> WorldOwnerReceipt:
        if not isinstance(receipt, WorldOwnerReceipt) or not isinstance(receipt._issuer, WorldReceiptIssuer):
            raise ValueError("committed evidence requires an issued owner receipt")
        issuer = receipt._issuer
        if issuer._issued.get(id(receipt)) is not receipt or receipt.kind != kind or receipt.owner is not owner:
            raise ValueError("wrong receipt kind, issuer or copied evidence")
        return receipt


class WorldBoundaryAuthority:
    """T26's bound release capability; saving is never a release side effect."""

    def __init__(self, env: VectorizedHamletEnv, owner: object):
        self._env, self._owner = env, owner

    def _bound_env(self) -> VectorizedHamletEnv:
        if self._env._world_authority is not self:
            raise ValueError("boundary capability was not bound by this ENV")
        self._env._participation_ingress()
        self._env._check_committed_participation()
        return self._env

    @env_guard
    def bootstrap(self) -> WorldRecord:
        env = self._bound_env()
        env._require_phase("fresh-bound", "bootstrap-ready")
        if env._world_bootstrap is not None:
            return env._world_bootstrap
        env._world_bootstrap = env._record("release", {"release_kind": "bootstrap", "next_batch_episode": 0})
        return env._world_bootstrap

    @env_guard
    def completed(self, *, closure: WorldRecord, effects: WorldOwnerReceipt) -> WorldRecord:
        env = self._bound_env()
        env._require_phase("closed-awaiting-release", "released-completed")
        env._valid_record(closure, "closure")
        if closure is not env._world_closure:
            raise ValueError("release must name the current closure")
        proof = WorldReceiptIssuer.validate(effects, "boundary_effects", self._owner)
        fields = proof.payload
        required = {
            "batch_episode",
            "accepted_identity",
            "completion_content",
            "retirement_receipt",
            "curriculum_receipt",
            "exploration_receipt",
            "population_commit_receipt",
            "epsilon_install_receipt",
            "selection_sync_receipt",
        }
        if set(fields) != required or fields["accepted_identity"] is not env._world_accepted:
            raise ValueError("effects require the exact accepted boundary")
        exact_integer(fields["batch_episode"], 0, "effects batch")
        if fields["batch_episode"] != closure.boundary_key or not same_value(fields["completion_content"], closure.completion_content):
            raise ValueError("effects disagree with closure content")
        if fields["retirement_receipt"] is not closure.dispositions:
            raise ValueError("retirement evidence disagrees")
        for name in required - {"batch_episode", "accepted_identity", "completion_content", "retirement_receipt"}:
            child = fields[name]
            WorldReceiptIssuer.validate(child, name, env._world_role_owners[_EFFECT_ROLES[name]])
            if set(child.payload) != {"accepted", "boundary_key", "completion_content"}:
                raise ValueError("effect receipt requires exact correlation fields")
            exact_integer(child.boundary_key, 0, "effect boundary")
            if (
                child.accepted is not env._world_accepted
                or child.boundary_key != closure.boundary_key
                or not same_value(child.completion_content, closure.completion_content)
            ):
                raise ValueError("effect receipt belongs to another boundary")
        return env._equal_record(
            "completed_release",
            "release",
            {
                "release_kind": "completed",
                "next_batch_episode": closure.boundary_key + 1,
                "closure": closure,
                "effects": effects,
            },
        )

    @env_guard
    def prepare_initial_snapshot(self, *, release: WorldRecord, owners: WorldOwnerReceipt) -> WorldRecord:
        env = self._bound_env()
        env._require_phase("bootstrap-ready")
        env._require_release(release)
        proof = WorldReceiptIssuer.validate(owners, "initial_owners", self._owner)
        exact_integer(proof.bootstrap_first_batch, 0, "initial bootstrap batch")
        fields = proof.payload
        names = {"population", "curriculum", "exploration", "network", "optimizer", "scheduler", "replay", "selection"}
        if set(fields) != names | {"semantic_execution_identity", "bootstrap_first_batch", "world_binding"}:
            raise ValueError("initial preparation requires every current owner")
        if (
            proof.semantic_execution_identity != env.semantic_execution_identity
            or proof.bootstrap_first_batch != release.next_batch_episode
            or tuple(proof.world_binding) != env.world_ids
        ):
            raise ValueError("initial owner identity disagrees")
        for name in names:
            child = fields[name]
            WorldReceiptIssuer.validate(child, "initial_owner", env._world_role_owners[name])
            if set(child.payload) != {"role", "state", "semantic_execution_identity", "bootstrap_first_batch", "world_binding"}:
                raise ValueError("initial owner must provide its prepared current state")
            if (
                child.role != name
                or child.semantic_execution_identity != env.semantic_execution_identity
                or type(child.bootstrap_first_batch) is not int
                or child.bootstrap_first_batch != release.next_batch_episode
                or tuple(child.world_binding) != env.world_ids
            ):
                raise ValueError("initial owner role or correlation disagrees")
        return env._record("initial_snapshot", {"release": release, "owners": owners})

    @env_guard
    def restored(self, *, restore: WorldRecord, boundary: WorldOwnerReceipt) -> WorldRecord:
        from townlet.environment.restore_attempt import consume_restore_route

        env = self._bound_env()
        consume_restore_route(env=env, prepared=restore, route="release")
        env._require_phase("fresh-bound")
        env._valid_record(restore, "prepared_restore")
        proof = WorldReceiptIssuer.validate(boundary, "restored_boundary", self._owner)
        if set(proof.payload) != {"kind", "state", "prepared"} or proof.prepared is not restore:
            raise ValueError("restore requires matching joint prepared evidence")
        if proof.payload["kind"] != restore.state["kind"] or not same_value(proof.state, restore.state):
            raise ValueError("joint restore evidence disagrees")
        return env._record(
            "release", {"release_kind": "restored", "next_batch_episode": restore.state["next_batch_episode"], "restore": restore}
        )

    def restore_bank_attempt(
        self, *, prepared: WorldRecord, bank: Any, validate_parent_restore: Callable[..., Any], finalize_component: Callable[..., Any]
    ) -> AbstractContextManager[WorldRestoreAttempt]:
        from townlet.environment.restore_attempt import restore_attempt

        if self._env._world_restore_terminal:
            raise ValueError("receiver is terminal after failed restore composition")
        return restore_attempt(
            authority=self,
            prepared=prepared,
            child=bank,
            profile="bank",
            validate_parent_restore=validate_parent_restore,
            finalize_component=finalize_component,
        )

    def restore_runtime_attempt(
        self, *, prepared: WorldRecord, runtime: Any, validate_parent_restore: Callable[..., Any], finalize_component: Callable[..., Any]
    ) -> AbstractContextManager[WorldRestoreAttempt]:
        from townlet.environment.restore_attempt import restore_attempt

        if self._env._world_restore_terminal:
            raise ValueError("receiver is terminal after failed restore composition")
        return restore_attempt(
            authority=self,
            prepared=prepared,
            child=runtime,
            profile="runtime",
            validate_parent_restore=validate_parent_restore,
            finalize_component=finalize_component,
        )


class VectorizedHamletEnv:
    """
    GPU-native vectorized Hamlet environment.

    Batches multiple independent environments for parallel execution.
    All state is stored as PyTorch tensors on specified device.
    """

    EFFECT_OBS_SLOTS = 8  # Fixed number of observable effect slots per agent

    runtime_registry: AgentRuntimeRegistry | None
    positions: torch.Tensor
    _velocity: torch.Tensor
    dones: torch.Tensor
    step_counts: torch.Tensor
    intrinsic_weights: torch.Tensor
    _movement_deltas: torch.Tensor
    interaction_progress: torch.Tensor
    last_interaction_position: torch.Tensor
    time_of_day: int
    action_space: ComposedActionSpace
    action_ids: dict[str, int]
    affordances: dict[str, torch.Tensor]
    affordance_engine: AffordanceEngine

    def __init__(
        self,
        *,
        universe: CompiledUniverse,
        level_name: str,
        num_agents: int,
        device: torch.device | str,
        world_roster: WorldRosterDeclaration,
        training_seed: int,
        lane_world_ids: tuple[str, ...],
    ):
        """
        Initialize vectorized environment.

        Args:
            universe: CompiledUniverse artifact produced by UniverseCompiler
            level_name: Which level to instantiate (e.g., "L0_0_minimal")
            num_agents: Number of parallel agents to simulate
            device: PyTorch device or device string (must be provided explicitly)

        Behavioral parameters such as grid size, observability, energy costs and
        affordance selection come from the compiled universe.
        """
        self._env_custody = EnvCustody(self)
        self._initialize_world_identity(world_roster, training_seed, lane_world_ids, num_agents, universe.resume_hash_for_level(level_name))
        if device is None:
            raise ValueError("VectorizedHamletEnv requires an explicit device; cannot default to CPU/GPU.")
        torch_device = torch.device(device) if isinstance(device, str) else device
        if torch_device.type == "cuda" and torch_device.index is None:
            torch_device = torch.device("cuda", torch.cuda.current_device())

        level = universe.get_level(level_name)
        self.level_name = level_name
        self.level = level
        self.universe = universe
        self.config_pack_path = Path(universe.experiment_dir or ".")
        self.num_agents = num_agents
        self.device = torch_device
        require_storage(universe, level_name, world_storage(universe, level, worlds=num_agents), torch_device)
        self._action_executor = ActionExecutor(self)
        self._reward_calculator = RewardCalculator(self)
        self.metadata = self.universe.level_summary(level_name)

        settings = level.settings
        self.partial_observability = settings.active_vision != "global"
        # Normalized [0, 1] radius under partial vision; None (pass-all) under global vision.
        self.vision_range = settings.vision_range
        self.enabled_affordances = list(settings.enabled_affordances)
        self.temporal_support_enabled = self.universe.stratum.stratum.temporal_support == "enabled"
        self.temporal_active = settings.active_temporal
        # Temporal mechanics (day/night cycle) are only active when support is enabled
        # and the level marks temporal as active.
        self.enable_temporal_mechanics = self.temporal_support_enabled and self.temporal_active
        # Curriculum day_length controls temporal encoding when mechanics are enabled.
        # When temporal mechanics are active, day_length must be explicitly specified.
        if self.enable_temporal_mechanics:
            if settings.day_length is None:
                raise ValueError(
                    "level.day_length is required when active_temporal=true and " "stratum.temporal_support='enabled'. No defaults allowed."
                )
            self.day_length = settings.day_length
        else:
            # Temporal inactive: allow day_length to be null; use metadata ticks_per_day (may be 0) when absent.
            inactive_day_length = settings.day_length
            if inactive_day_length is None:
                self.day_length = self.metadata.ticks_per_day
            else:
                self.day_length = inactive_day_length

        self.substrate = level.substrate

        # Action labels are provided by the compiler via ActionSpaceMetadata.
        level_action_metadata = level.action_metadata
        compiled_labels = getattr(level_action_metadata, "labels", {}) or {}
        if not compiled_labels:
            raise ValueError("Compiled action labels missing; recompile configs to generate ActionSpaceMetadata.labels.")

        # Canonical action names, index -> name. Consumers that key on an engine action (INTERACT) read
        # these, never the user-facing labels, which a pack may rename.
        self.action_names: dict[int, str] = {action.id: action.name for action in level_action_metadata.actions}

        # Rehydrate into ActionLabels for downstream helpers
        self.action_labels = ActionLabels(
            labels=dict(compiled_labels),
            description=getattr(level_action_metadata, "label_description", ""),
            domain=getattr(level_action_metadata, "label_domain", ""),
        )

        # Metadata and observation activity
        # Experiment-level label for batching/logging, derived from experiment.yaml.
        # Reject a missing or empty experiment_name.
        experiment_root = self.universe.experiment.experiment
        experiment_label = getattr(experiment_root, "experiment_name", None)
        if not experiment_label:
            raise ValueError(
                "Missing mandatory experiment_name in experiment.yaml. "
                "Set experiment.experiment_name in your experiment config and recompile."
            )
        self.experiment_batch_label = experiment_label
        # The compiled token artifact IS the observation ABI (unit-3 Task-10 cut).
        # Layout is stable across levels, while level-authored meter and
        # affordance parameters can change compiled static identity. The encoder must
        # therefore consume this selected level's spec.
        self.token_spec = level.token_spec
        # Catalog order belongs to the compiled spec. Behaviour and spawn order can differ.
        catalogs = {
            schema.type_name: {context.context_ref: index for index, context in enumerate(schema.catalog_contexts)}
            for schema in self.token_spec.types
            if schema.uses_catalog
        }
        self._effect_indices: dict[str, int] = {}
        if "effect" in catalogs:
            self._effect_indices = {ref.removeprefix("effect:"): index for ref, index in catalogs["effect"].items()}
        self._effect_blocks: dict[str, list[int]] = {}
        effect_type = self.token_spec.get_type("effect")
        if effect_type is not None:
            for binding in effect_type.slot_bindings:
                scope = binding.filler_ref.split(":")[1]
                if scope not in self._effect_blocks:
                    self._effect_blocks[scope] = []
                self._effect_blocks[scope].append(binding.slot_index)
        self._item_indices: dict[str, int] = {}
        if "item" in catalogs:
            self._item_indices = {group.name: catalogs["item"][f"group:{group.key}"] for group in level.group_table.of_kind("item")}

        # Serialization width of the compiled token observation.
        self.observation_dim = self.token_spec.total_dims

        # Phases below are private helpers that mutate self in a fixed order.
        # __init__ reads as orchestration; each phase is
        # individually grokable.
        self._initialize_vfs_subsystem()
        self.runtime_registry = None  # the population attaches its registry

        # EFFECTS INTEGRATION: Use compiled effect catalog from UniverseCompiler
        from townlet.effects.delayed import DelayedCommands
        from townlet.effects.executor import CommandExecutor
        from townlet.effects.manager import EffectManager
        from townlet.effects.scheduler import Scheduler
        from townlet.effects.streams import CommandStreams

        # Use compiled catalog from CompiledUniverse
        effect_catalog = universe.compiled_effect_catalog
        # Note: Minimal configs without affordances have None catalog (expected behavior)
        # If affordances exist but catalog missing, compilation would have failed

        self.vfs_registry.program_literals.bind_programs(level.legality_program, level.interactions, effect_catalog)
        if level.spawn_program is not None:
            self.vfs_registry.program_literals.bind_programs(*(rule.when_ast for rule in level.spawn_program.items))
        self.command_executor = CommandExecutor()
        # Every command pipeline draws from its world's stream, whether or not the pack declares effects.
        self.command_streams = CommandStreams(world_ids=self.world_ids, training_seed=self._world_seed)
        # Every `delay` schedules here and runs from here, whether or not the pack declares effects.
        self.delayed_commands = DelayedCommands(
            scheduler=Scheduler(time_enabled=self.temporal_support_enabled, limits=level.execution_limits),
            command_executor=self.command_executor,
            streams=self.command_streams,
        )
        self.effect_manager = (
            EffectManager(
                catalog=effect_catalog,
                streams=self.command_streams,
                scheduler=self.delayed_commands.scheduler,
                command_executor=self.command_executor,
                device=str(self.device),
            )
            if effect_catalog is not None
            else None
        )

        # Each bounded variable's declared bounds for `fraction(x)`, every scope: float32 scalars,
        # so the expression scales a value exactly as the clamp does.
        self._variable_bounds_by_name: VariableBounds = self.vfs_registry.variable_bounds

        # Initialize affordance engine with AffordanceParamConfig directly
        # No RuntimeAffordanceConfig conversion needed - AffordanceEngine uses interactions field

        affordances_list = level.affordances.affordances

        self.affordance_name_to_id = {aff.name: aff.name for aff in affordances_list}

        all_affordance_names = [aff.name for aff in affordances_list]
        affordance_names_to_deploy = env_factory._resolve_deployable_affordances(
            all_affordance_names,
            self.enabled_affordances,
            self.affordance_name_to_id,
        )

        affordance_type = self.token_spec.get_type("affordance")
        slot_refs = () if affordance_type is None else tuple(binding.filler_ref for binding in affordance_type.slot_bindings)
        slots = {name: slot for slot, name in enumerate(slot_refs)}
        # Keep declaration order for ties between eligible co-located affordances.
        self._affordance_slot_names = slot_refs
        self._effect_affordance_slots = tuple(slots[name] for name in all_affordance_names)
        self.affordance_slots = {name: slots[name] for name in affordance_names_to_deploy}
        self.affordance_positions = torch.zeros(
            (self.num_agents, len(slot_refs), self.substrate.position_dim), dtype=self.substrate.position_dtype, device=self.device
        )
        self.affordance_deployed = torch.tensor([ref in self.affordance_slots for ref in slot_refs], dtype=torch.bool, device=self.device)
        self.affordance_names = all_affordance_names
        self.num_affordance_types = len(all_affordance_names)

        # Build composed action space from compiler-emitted runtime artifact
        self.action_space = self._build_action_space_from_runtime_artifact(level.runtime_action_space)
        self.action_dim = self.action_space.action_dim
        self.action_ids = level.runtime_action_space.action_ids
        self._movement_deltas = self._build_movement_deltas()
        # The movement actions, by id: the vocabulary the executor moves by and acted_movement() reads.
        self._movement_actions = self._movement_deltas.ne(0).any(dim=1)
        self.vtc_transition_schedule = level.transition_schedule
        self.vtc_transition_runner = VTCTransitionRunner(self.vtc_transition_schedule, device=self.device)
        self._terminal_literals = level.terminal_program.bind_literals(self.device)
        self._event_history = EventHistory(level.terminal_program, self.world_ids)
        self.measurement_runtime = MeasurementRuntime(level, self.num_agents, self.device)
        self._event_bindings = level.terminal_program.bindings
        self.vtc_action_write_program: VTCActionWriteProgram = self.vtc_transition_schedule.action_write_program
        self.vtc_interaction_progress_program: VTCInteractionProgressProgram = self.vtc_transition_schedule.interaction_progress_program
        self._interaction_durations = {
            rule.target_affordance_id: rule.duration_ticks for rule in self.vtc_interaction_progress_program.progress_rules
        }
        self._action_predicates = dict(level.legality_program.actions)
        self._availability_predicates = dict(level.legality_program.affordances)
        self._requirement_predicates = dict(level.legality_program.requirements)
        # A diagnostic seam (`check`): called with each affordance's resolving worlds and its
        # `requires` verdict there. It observes; the step runs the same without it.
        self.requirement_observer: Callable[[str, torch.Tensor, torch.Tensor], None] | None = None
        self._programs_read_actions = self.vtc_transition_schedule.transition_rule_program.reads_actions
        #: What each action's move becomes. None where there is no space to move in.
        self.movement_runner: MovementRunner | None = None
        movement = self.vtc_transition_schedule.movement_program
        if movement is not None:
            self._programs_read_actions |= movement.reads_actions
            self.movement_runner = MovementRunner(
                movement,
                Namespace.of_registry(level.vfs_variables, item_profiles={}),
                vectors=self._movement_deltas.float(),
                stride=self.substrate.stride,
                worlds=self.num_agents,
                device=self.device,
            )
        # Each custom action with a command list, by id, in authored order: the movement step runs
        # the list in the worlds where the action acted. One with `commands: []` is left out here.
        self._custom_action_lists = tuple(
            (self.action_ids[name], commands) for name, commands in level.interactions.custom_actions.items() if commands
        )
        # Only an action that writes needs its legality applied to the write program: one with
        # no writes (WAIT) is left out when the env is built, never skipped per tick.
        writing_actions = {action.id for action in level.runtime_action_space.actions if action.writes}
        self._gated_custom_writes = tuple(action_id for action_id in self._action_predicates if action_id in writing_actions)
        self._disabled_custom_writes = tuple(
            action.id for action in level.runtime_action_space.actions if action.source == "custom" and not action.enabled and action.writes
        )
        self._all_worlds_open = torch.ones(num_agents, dtype=torch.bool, device=self.device)
        self._no_worlds_open = torch.zeros_like(self._all_worlds_open)

        # Per-tick action-mask computation extracted from this class. The
        # builder is stateless; per-tick state is passed at call time.
        self.action_mask_builder = ActionMaskBuilder(
            action_space=self.action_space,
            device=self.device,
            substrate=self.substrate,
            movement_deltas=self._movement_deltas,
            action_ids=self.action_ids,
        )

        # State tensors (initialized in reset)
        self.positions = torch.zeros(
            (self.num_agents, self.substrate.position_dim),
            dtype=self.substrate.position_dtype,
            device=self.device,
        )
        # Velocity (delta position per step) in float coordinates
        self._velocity = torch.zeros(
            (self.num_agents, self.substrate.position_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.dones = torch.zeros(self.num_agents, dtype=torch.bool, device=self.device)
        self._terminal_winner = torch.full((self.num_agents,), -1, dtype=torch.int64, device=self.device)
        self._events_fired = torch.zeros((self.num_agents, len(self.level.terminal_program.entries)), dtype=torch.bool, device=self.device)
        self._previous_events = self._events_fired
        self._event_history.reset()
        self.measurement_runtime.reset()
        self.step_counts = torch.zeros(self.num_agents, dtype=torch.long, device=self.device)
        self.global_tick: int = 0  # HIGH-01: Track global time independently of agent 0
        self.intrinsic_weights = torch.ones(self.num_agents, dtype=torch.float32, device=self.device)  # Default: 1.0 (full exploration)
        self._last_reward_components: dict[str, torch.Tensor] = {}
        # Per-term drive telemetry of the last step (RewardStep.terms/fired/potentials); not a ledger.
        self._last_reward_terms: dict[str, torch.Tensor] = {}

        # Items + affordance engine wiring (depends on meters, vfs_registry,
        # effect_manager, command_executor — all set above).
        self._initialize_item_subsystem()
        self._initialize_affordance_engine(num_agents)

        # Required current runtime and parent claim are bound before stepping.
        self._exploration_bound = False
        self._manual_session: ManualPhysicalSession | None = None
        self._manual_close_prepared: WorldRecord | None = None
        self._exploration_runtime: ExplorationRuntime
        self._claim_vector_step: Callable[..., int]

        # Elapsed interaction progress does not depend on a repeating calendar.
        self.interaction_progress = torch.zeros(self.num_agents, dtype=torch.long, device=self.device)
        self.last_interaction_affordance: list[str | None] = [None] * self.num_agents
        self.last_interaction_position = torch.zeros(
            (self.num_agents, self.substrate.position_dim),
            dtype=self.substrate.position_dtype,
            device=self.device,
        )
        self.time_of_day = 0

        # Initialize positions only for the level's enabled affordances.
        self._place_episode_layout(self._current_vfs_context())

        # Built last: the token encoder reads the substrate, the meter columns, the
        # compiled affordance/effect declarations and the VFS registry, so every phase
        # above must have run.
        self._observation_encoder = build_token_observation_encoder(self)

    @property
    def affordance_layout(self) -> AffordanceLayout:
        return AffordanceLayout(self.affordance_positions, self.affordance_slots)

    def _build_token_publish_context(self) -> TokenPublishContext:
        """One tick's publisher inputs (token-obs spec §3).

        `vision_range` is the substrate's visibility radius argument: the level declares
        `None` under full observability (pass-all) and the normalized fraction under POMDP. That is
        the ONLY thing partial observability changes about the observation — the TokenSpec
        is identical (spec §3; POMDP does not shrink or reshape the tensor).
        """
        return TokenPublishContext(
            positions=self.positions,
            velocities=self._encode_velocity_observation(),
            affordance_positions=self.affordance_positions,
            affordance_deployed=self.affordance_deployed,
            vision_range=self.vision_range,
            agent_slots=None,
            item_slots=self._item_slot_batch(),
            effect_slots=self._effect_slot_batch(),
        )

    @env_guard
    def attach_runtime_registry(self, registry: AgentRuntimeRegistry) -> None:
        """Attach runtime registry for telemetry tracking."""
        self._participation_ingress()
        self.runtime_registry = registry

    def retain_parent_custody(self) -> AbstractContextManager[EnvParentCustody]:
        """Retain ENV exclusion through explicit parent execution and its consumer."""
        return self._env_custody.retain()

    @env_guard
    def set_exploration_runtime(self, *, exploration: ExplorationRuntime, claim_vector_step: Callable[..., int]) -> None:
        """Bind once before world role custody freezes; equal rebinding also refuses."""
        self._participation_ingress()
        if self._exploration_bound or self._manual_session is not None or self._world_phase != "fresh-unbound":
            raise ValueError("exploration runtime must bind once before world authority registration")
        if not isinstance(exploration, ExplorationRuntime) or not callable(claim_vector_step):
            raise TypeError("ENV requires a current exploration runtime and parent claim callback")
        self._exploration_runtime = exploration
        self._claim_vector_step = claim_vector_step
        self._exploration_bound = True

    @env_guard
    def bind_manual_execution(self, *, population_owner: object) -> ManualPhysicalSession:
        """Issue the sole manual driver after role binding, before bootstrap/reset."""
        self._require_phase("fresh-bound")
        if (
            self._manual_session is not None
            or self._exploration_bound
            or self._world_role_owners.get("population") is not population_owner
            or self._world_authority is None
            or self._world_bootstrap is not None
            or self._env_custody.scope is not None
        ):
            raise ValueError("manual execution requires the exact fresh bound population and no execution binding")
        session = ManualPhysicalSession._issue(self, population_owner)
        self._manual_session = session
        return session

    @env_guard
    def _step_manual(
        self,
        *,
        session: ManualPhysicalSession,
        accepted: WorldAcceptedEpisode,
        actions: torch.Tensor,
    ) -> ManualPhysicalStepResult:
        if type(session) is not ManualPhysicalSession or session is not self._manual_session:
            raise ValueError("manual physical entry requires this ENV's issued session")
        return session._step(accepted, actions)

    @env_guard
    def _retire_manual(
        self, *, session: ManualPhysicalSession, accepted: WorldAcceptedEpisode, world_ids: tuple[str, ...], reason: str
    ) -> WorldRecord:
        if type(session) is not ManualPhysicalSession or session is not self._manual_session:
            raise ValueError("manual retirement requires this ENV's issued session")
        return session._retire(accepted, world_ids, reason)

    def _apply_configured_affordance_positions(self, placement: ArenaPlacement) -> None:
        """Install the arena's fixed positions in their compiled affordance slots."""
        self._participation_ingress()
        for name, slot in self.affordance_slots.items():
            entry = placement.affordances[name]
            if isinstance(entry, FixedPlacement):
                self.affordance_positions[:, slot] = torch.tensor(entry.at, dtype=self.substrate.position_dtype, device=self.device)

    def _affordance_open_mask(self, affordance_name: str) -> torch.Tensor:
        """Return the read-only `[num_worlds]` mask of the affordance's ``available_when`` in each world.

        Position and ``requires`` are separate from availability and are checked by the
        interaction caller.
        """
        gate = self._availability_predicates.get(affordance_name)
        return self._all_worlds_open if gate is None else self._evaluate_legality(gate, live=~self.dones)

    def _affordance_requirement_mask(self, affordance_name: str, resolving: torch.Tensor) -> torch.Tensor:
        """Return the `[num_worlds]` mask of an affordance's ``requires`` over the current state.

        Checked as each interaction resolves, never part of the INTERACT mask. Only the
        ``resolving`` worlds are live for the domain check: a world not interacting here
        cannot fail another world's step.
        """
        gate = self._requirement_predicates.get(affordance_name)
        if gate is None:
            return resolving
        held = self._evaluate_legality(gate, live=resolving)
        if self.requirement_observer is not None:
            self.requirement_observer(affordance_name, resolving, held)
        return resolving & held

    def _evaluate_legality(self, gate: Gate, *, live: torch.Tensor) -> torch.Tensor:
        if gate is False:
            return self._no_worlds_open
        return gate.evaluate(
            live=live,
            collection_read=batch_collection_read(self.item_manager),
            registry=self.vfs_registry,
            positions=self.positions,
            layout=self.affordance_layout,
            substrate=self.substrate,
            draws=self._vfs_draws,
        )

    def _custom_action_open(self, action_id: int) -> torch.Tensor:
        return self._evaluate_legality(self._action_predicates[action_id], live=~self.dones)

    def _legal_vtc_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Suppress illegal custom writes without suppressing the world's other work."""
        for action_id in self._gated_custom_writes:
            actions = actions.masked_fill((actions == action_id) & ~self._custom_action_open(action_id), -1)
        for action_id in self._disabled_custom_writes:
            actions = actions.masked_fill(actions == action_id, -1)
        return actions

    def _acted_on_entry(self, actions: torch.Tensor) -> torch.Tensor:
        """Each world's chosen action where it acts this step, else -1.

        A world acts with its chosen action when it is live on entry and the action is legal
        at entry: the action mask of the step-entry state, taken before tick-scoped resets
        can change a predicate's read. The mask clears every row whose world is done, and
        it is built here from the same ``dones`` every caller reads its entry-live mask
        from, so legality at entry already implies liveness. Only a level whose rules or move
        functions read ``acted()``, or with a custom action that runs a command list, pays for the mask;
        elsewhere nothing reads the verdict.
        """
        if not self._programs_read_actions and not self._custom_action_lists:
            return torch.full_like(actions, -1)
        legal = self._build_action_masks().gather(1, actions.clamp(min=0).unsqueeze(1)).squeeze(1)
        return torch.where(legal & (actions >= 0), actions, torch.full_like(actions, -1))

    def _step_interactions(self, *, include_actions: bool) -> InteractionSlots:
        """This step's interactions and actions, as an expression context carries them."""
        executor = self._action_executor
        return InteractionSlots(
            executor.completed_slot,
            executor.interacted_slot,
            self.affordance_slots,
            ActionsTaken(executor.acted_action, self.action_ids, executor.moved) if include_actions else None,
            interrupted=executor.interrupted_slot,
            ticks=self.interaction_progress,
            durations=self._interaction_durations,
        )

    def _pre_action_availability(self, actions: torch.Tensor) -> dict[str, torch.Tensor] | None:
        """Snapshot gated affordances before even the generic INTERACT cost can change a read."""
        # Raw INTERACT intent also dispatches tracking for done lanes. It
        # must not trigger a later predicate read after tick-scoped resets.
        if not self._availability_predicates or not (actions == self.action_ids["INTERACT"]).any():
            return None
        return {name: self._affordance_open_mask(name) for name in self._availability_predicates}

    def _clock_hour(self) -> int:
        """The hour `global_tick` falls in: the one derivation of every hour the engine uses."""
        return (self.global_tick % int(self.day_length)) if self.enable_temporal_mechanics else 0

    def _publish_engine_tick(self) -> None:
        """Write `global_tick` into the registry's engine `tick` (the one temporal primitive).

        `tick` is a global like any other: one row per world. Every world steps in
        lockstep, so the engine writes the same instant into every row.
        """
        self._participation_ingress()
        self.vfs_registry.set_engine_value(
            "tick", torch.full((self.vfs_registry.num_worlds,), self.global_tick, dtype=torch.long, device=self.device)
        )

    @property
    def practice_stage(self) -> int:
        """The stage of the current or last episode. 0 on a level without a practice plan."""
        return self._practice_stage

    def _require_practice_stage(self, stage: int) -> int:
        """The stage an episode starts in. A level without a plan has exactly one, 0."""
        program = self.level.practice_program
        if program is not None:
            return program.require_stage(stage)
        if type(stage) is not int or stage != 0:
            raise ValueError(f"Level {self.level_name!r} declares no practice, so its only stage is 0, not {stage!r}")
        return stage

    def _publish_practice_settings(self) -> None:
        """Write the stage's settings into every world. The compiler refuses any authored write to them."""
        program = self.level.practice_program
        if program is None:
            return
        for setting in program.settings:
            self.vfs_registry.set_engine_value(
                setting.variable,
                torch.full(
                    (self.vfs_registry.num_worlds,),
                    setting.values[self._practice_stage],
                    dtype=storage_dtype(setting.type),
                    device=self.device,
                ),
            )

    def _build_action_space_from_runtime_artifact(self, runtime_action_space: RuntimeActionSpace) -> ComposedActionSpace:
        """Build ComposedActionSpace from compiler-emitted runtime actions."""
        actions = [
            ActionConfig(
                id=action.id,
                name=action.name,
                type=action.type,
                delta=list(action.delta) if action.delta is not None else None,
                enabled=action.enabled,
                description=action.description,
                icon=action.icon,
                source=action.source,
                source_affordance=action.source_affordance,
                writes=cast(Any, [dict(write) for write in action.writes]),
            )
            for action in runtime_action_space.actions
        ]
        return ComposedActionSpace(
            actions=actions,
            substrate_action_count=runtime_action_space.substrate_action_count,
            custom_action_count=runtime_action_space.custom_action_count,
            affordance_action_count=runtime_action_space.affordance_action_count,
            enabled_action_names=(
                set(runtime_action_space.enabled_action_names) if runtime_action_space.enabled_action_names is not None else None
            ),
        )

    def _initialize_vfs_subsystem(self) -> None:
        """Build the VFS variable registry and evaluator.

        Phase method of __init__. Writes:
        ``vfs_variables``, ``vfs_registry``,
        ``vfs_evaluator``, ``vfs_evaluation_marks``,
        Depends on ``self.metadata``, ``self.num_agents``,
        ``self.device``, ``self.universe``.
        """
        universe = self.universe
        self.vfs_variables: list[VariableDef] = list(self.level.vfs_variables)

        # The declared per-world arena sizes item tokens and state rows. Collection
        # membership never allocates an arena row. Row = world * capacity + slot.
        self.items_per_world = universe.group_table(self.level_name).rows("item")
        # Bind once. A fresh artifact lookup would detach another copy per tick.
        self.vfs_profiles = universe.compiled_vfs_profiles
        item_profiles = None
        if self.vfs_profiles is not None:
            item_profiles = self.vfs_profiles.item_profiles

        self.vfs_registry = VariableRegistry(
            variables=self.vfs_variables,
            num_agents=self.num_agents,
            device=self.device,
            items_per_world=self.items_per_world,
            num_affordances=self.metadata.affordance_count,
            day_length=self.level.settings.day_length if self.enable_temporal_mechanics else None,
            item_profiles=item_profiles,
        )

        self._profile_namespace = Namespace.of_registry(self.vfs_registry.variables.values(), item_profiles={})

        # VFS has no lifecycle counter: this is the fresh sequence-zero ENV projection.
        # Its domain is independent of ambient RNG.
        self.vfs_randomness = VFSRandomness(context=self._current_vfs_context())
        self.vfs_registry.draw_initial_values(self.vfs_randomness.instant(tick=0, device=self.device))
        self.vfs_evaluator: VFSEvaluator | None = None
        if self.vfs_profiles is not None:
            self.vfs_evaluator = VFSEvaluator(history_spec=universe.vfs_history_spec)
            self.vfs_evaluation_marks = universe.vfs_evaluation_marks
            for scope, profile, context in (
                ("global", self.vfs_profiles.global_profile, GLOBAL_EXPRESSION),
                ("agent", self.vfs_profiles.agent_profile, AGENT_EXPRESSION),
            ):
                if profile is not None and self.vfs_evaluation_marks and scope in self.vfs_evaluation_marks:
                    self.vfs_evaluator.bind_profile(
                        profile, self.vfs_evaluation_marks[scope], self.device, self._profile_namespace, context
                    )
        else:
            self.vfs_evaluation_marks = None

    def _initialize_item_subsystem(self) -> None:
        """Build the object manager and action handler — or leave
        every slot None when the universe has no items catalog.

        Phase method of __init__. Must run after meters
        are allocated (the action handler captures the meter index map) and
        after the effect manager + command executor exist.
        """
        self.item_manager: ItemManager | None = None
        self.item_handler: ItemActionHandler | None = None

        item_program = self.level.interactions.items
        if item_program is None or not (item_program.item_types or self.items_per_world):
            return

        if self.vfs_profiles is None or not self.vfs_profiles.item_profiles:
            raise ValueError(
                "items_catalog provided but compiled_vfs_profiles.item_profiles is missing. "
                "For each item type, declare a group with kind: item and the same name as the item id. "
                "Put its state in the group's members."
            )

        item_token = self.token_spec.get_type("item")
        token_capacity = 0 if item_token is None else item_token.capacity
        if token_capacity != self.items_per_world:
            # One compiled `item` slot per per-world arena row (slot = row - world * C);
            # anything else would drop or alias items in the observation.
            raise ValueError(
                f"Compiled item token capacity {token_capacity} disagrees with the per-world item arena "
                f"({self.items_per_world} rows); recompile the config pack"
            )
        self.item_manager = ItemManager(
            catalog=item_program,
            items_per_world=self.items_per_world,
            world_context=self.vfs_randomness.context,
            substrate=self.substrate,
            device=self.device,
            vfs_registry=self.vfs_registry,
            effect_manager=self.effect_manager,
            scheduler=self.delayed_commands.scheduler,
        )
        self.item_handler = ItemActionHandler(
            manager=self.item_manager,
            enabled=frozenset(action.name for action in self.action_space.actions if action.enabled),
            command_executor=self.command_executor,
            vfs_registry=self.vfs_registry,
            effect_manager=self.effect_manager,
            streams=self.command_streams,
            scheduler=self.delayed_commands.scheduler,
            agent_positions=lambda: self.positions,
            affordance_layout=lambda: self.affordance_layout,
            substrate=self.substrate,
        )

    def _initialize_affordance_engine(self, num_agents: int) -> None:
        """Build the affordance engine.

        Phase method of __init__. Must run after the
        item subsystem; depends on the VFS registry,
        interaction programs, command executor, and effect manager.
        """
        self.affordance_engine = AffordanceEngine(
            tuple(self.level.affordances.affordances),
            num_agents,
            self.device,
            vfs_registry=self.vfs_registry,
            programs=self.level.interactions.affordances,
            command_executor=self.command_executor,
            effect_manager=self.effect_manager,
            item_manager=self.item_manager or NullItemManager(),
            streams=self.command_streams,
            scheduler=self.delayed_commands.scheduler,
            agent_positions=lambda: self.positions,
            affordance_layout=lambda: self.affordance_layout,
            substrate=self.substrate,
        )

    def _build_movement_deltas(self) -> torch.Tensor:
        """Build movement delta tensor from action space (metadata-driven).

        Returns:
            [action_dim, position_dim] tensor of movement deltas
        """
        position_dim = self.substrate.position_dim

        # Fractional action directions retain their menu precision. The substrate
        # scales them in binary64, including the split-product wrap reduction.
        direction_dtype = self.substrate.position_dtype
        if direction_dtype.is_floating_point:
            direction_dtype = torch.float32
        # Initialize zero deltas for all actions
        deltas = torch.zeros(
            (self.action_dim, position_dim),
            device=self.device,
            dtype=direction_dtype,
        )

        # Fill in deltas from any action that declares a delta
        for action in self.action_space.actions:
            if action.type == "movement" and action.delta is not None:
                deltas[action.id] = torch.tensor(
                    action.delta,
                    device=self.device,
                    dtype=direction_dtype,
                )

        return deltas

    @env_guard
    def get_action_label_names(self) -> dict[int, str]:
        """Get action label names for current substrate.

        Returns:
            Dictionary mapping action indices to user-facing labels.

        Example:
            >>> env = VectorizedHamletEnv(...)
            >>> labels = env.get_action_label_names()
            >>> print(labels)
            {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT', 4: 'INTERACT', 5: 'WAIT'}
        """
        return dict(self.action_labels.get_all_labels())

    def get_action_names(self) -> dict[int, str]:
        """Canonical action names by index, unaffected by any label preset or custom labels."""
        return dict(self.action_names)

    def _reset_world_state(self) -> torch.Tensor:
        """Reset all environments and return the first observation of the episode.

        The observation describes the state the first action is taken in, exactly as
        `step()`'s observation describes the state the next action is taken in. Reset runs
        the tail of `step()`'s phase order from an empty world, at instant 0:

        1. world state: affordance layout, positions, velocity, meters, dones, step counts.
           The layout is drawn before any variable is set, so no stage of practice moves it;
        2. clock: `global_tick = 0`, registry `tick` written after `reset_episode_scoped`
           (tick is episode-lifetime, so an earlier write would be clobbered), hour 0. The
           practice stage's settings follow it, before anything reads the state;
        3. episode-scoped engine state: affordance tracking and overrides, effects,
           expression history, items and inventories;
        4. expressions: `_evaluate_vfs_profiles()` over that state (step: after the clock
           advance), so no expression shows its declared literal or, for a persistent
           one, the previous episode's value;
        5. item spawn, whose predicates read the evaluated expressions (step: respawn
           after evaluation);
        6. observation.
        """
        self._participation_ingress()
        self.positions = self._place_episode_layout(self._reset_draw_context())

        # At episode start, velocity is zero.
        self._velocity = torch.zeros(
            (self.num_agents, self.substrate.position_dim),
            dtype=torch.float32,
            device=self.device,
        )

        self.dones = torch.zeros(self.num_agents, dtype=torch.bool, device=self.device)
        self._terminal_winner = torch.full((self.num_agents,), -1, dtype=torch.int64, device=self.device)
        self._events_fired = torch.zeros((self.num_agents, len(self.level.terminal_program.entries)), dtype=torch.bool, device=self.device)
        self._previous_events = self._events_fired
        self._event_history.reset()
        self.measurement_runtime.reset()
        self.step_counts = torch.zeros(self.num_agents, dtype=torch.long, device=self.device)
        self.intrinsic_weights = torch.ones(self.num_agents, dtype=torch.float32, device=self.device)  # Reset to 1.0

        # 2. Clock at instant 0.
        self.global_tick = 0
        self.vfs_registry.reset_episode_scoped(self._vfs_draws())
        self._publish_engine_tick()
        self._publish_practice_settings()
        self.time_of_day = self._clock_hour()
        self.interaction_progress.zero_()
        self.last_interaction_affordance = [None] * self.num_agents
        self.last_interaction_position.zero_()

        # 3. Episode-scoped engine state.
        # Effects are episode-scoped: discard every active effect and all delayed work
        # (no hooks run) before anything in this episode can spawn one. Every world's command
        # stream restarts from the incoming episode's identity.
        self.command_streams.reset(self.vfs_randomness.context)
        self.delayed_commands.reset()
        if self.effect_manager is not None:
            self.effect_manager.reset(self.vfs_randomness.context)

        # Reset temporal history so temporal VFS ops don't leak across episodes
        if self.vfs_evaluator is not None:
            self.vfs_evaluator.reset()
        # Public reset has already installed the validated reservation's VFS projection.

        if self.item_manager is not None:
            self.item_manager.reset_state(self.vfs_randomness.context)

        # No interaction has happened at instant 0.
        self._action_executor.reset_interactions()

        # 4. Expressions over the instant-0 state.
        self._evaluate_vfs_profiles()

        # 5. Initial item spawn into every world (predicates read the evaluated
        # expressions; placement asks the substrate, so every substrate spawns).
        if self.item_manager is not None and self.level.spawn_program is not None:
            self.item_manager.spawn_initial_items(
                appearance_config=self.level.spawn_program,
                current_tick=self.global_tick,
            )

        return self._get_observations()

    @classmethod
    def from_universe(
        cls,
        universe: CompiledUniverse,
        *,
        level_name: str,
        num_agents: int,
        device: torch.device | str,
        world_roster: WorldRosterDeclaration,
        training_seed: int,
        lane_world_ids: tuple[str, ...],
    ) -> Self:
        """Instantiate environment using metadata from a compiled universe.

        Args:
            universe: CompiledUniverse with hierarchical configs
            level_name: Level to instantiate (e.g., \"L0_0_minimal\").
                Must be provided explicitly; no default level selection is performed.
            num_agents: Number of parallel agents
            device: PyTorch device (explicit)

        Returns:
            VectorizedHamletEnv instance
        """
        if level_name is None:
            raise ValueError("level_name must be explicit")
        return env_factory.from_universe(
            cls,
            universe,
            level_name=level_name,
            num_agents=num_agents,
            device=device,
            world_roster=world_roster,
            training_seed=training_seed,
            lane_world_ids=lane_world_ids,
        )

    def _get_observations(self) -> torch.Tensor:
        """Serialize this tick's compiled token observation, `[num_agents, total_dims]`."""
        self._participation_ingress()
        return self._encode_observations()

    def _encode_observations(self) -> torch.Tensor:
        """Internal fixed-state read, also used inside the participation guard."""
        return self._observation_encoder.encode(self.num_agents, self._build_token_publish_context())

    def _item_slot_batch(self) -> ItemSlotBatch | None:
        """Publish spatially located objects in their stable arena slots.

        Coordinates follow spatial placement. An explicitly projected member
        supplies a membership flag and slot, independently of placement.
        """
        manager = self.item_manager
        if manager is None or self.items_per_world == 0:
            return None
        dim = self.substrate.position_dim
        per_world = self.items_per_world
        projection = manager.catalog.projection
        projected_rows: list[dict[int, int]] = []
        if projection is not None:
            projected_rows = [
                {identifier: slot for slot, identifier in enumerate(row) if identifier >= 0}
                for row in manager.collections.slots(projection, owner_group=None).tolist()
            ]
        agent_positions: list[list[Any]] | None = None
        if dim > 0:
            agent_positions = self.positions.tolist()
        entry_worlds: list[int] = []
        entry_slots: list[int] = []
        entry_positions: list[list[Any]] = []
        entry_carried: list[bool] = []
        entry_owner: list[int] = []
        entry_groups: list[int] = []
        for world in range(self.num_agents):
            for item in manager.items_in_world(world):
                projected_slot = -1
                if projected_rows and item.instance_id in projected_rows[world]:
                    projected_slot = projected_rows[world][item.instance_id]
                origin = manager.spatial_origin(item)
                if origin is None:
                    continue
                if isinstance(origin, tuple):
                    position: list[Any] = list(origin)
                else:
                    position = []
                    if agent_positions is not None:
                        position = agent_positions[origin]
                entry_worlds.append(world)
                entry_slots.append(item.vfs_index - world * per_world)
                entry_positions.append(position)
                entry_carried.append(isinstance(origin, int))
                entry_owner.append(projected_slot)
                if self._item_indices:
                    entry_groups.append(self._item_indices[item.item_type])

        if not entry_slots:
            return None
        used = sorted(set(entry_slots))
        column_of = {slot: column for column, slot in enumerate(used)}
        k = len(used)
        n = self.num_agents
        slot_tensor = torch.tensor(used, dtype=torch.long, device=self.device)
        world_index = torch.tensor(entry_worlds, dtype=torch.long, device=self.device)
        column_index = torch.tensor([column_of[slot] for slot in entry_slots], dtype=torch.long, device=self.device)
        active = torch.zeros((n, k), dtype=torch.bool, device=self.device)
        active[world_index, column_index] = True
        positions = torch.zeros((n, k, dim), dtype=self.substrate.position_dtype, device=self.device)
        if dim > 0:
            positions[world_index, column_index] = torch.tensor(entry_positions, dtype=self.substrate.position_dtype, device=self.device)
        # Every world's row for a column is its own block's row for that slot.
        vfs_rows = torch.arange(n, device=self.device).unsqueeze(1) * per_world + slot_tensor.unsqueeze(0)
        carried_mask = torch.zeros((n, k), dtype=torch.bool, device=self.device)
        carried_mask[world_index, column_index] = torch.tensor(entry_carried, dtype=torch.bool, device=self.device)
        owner_slot = torch.full((n, k), -1, dtype=torch.long, device=self.device)
        owner_slot[world_index, column_index] = torch.tensor(entry_owner, dtype=torch.long, device=self.device)
        selectors = None
        if entry_groups:
            selectors = torch.zeros((n, k), dtype=torch.long, device=self.device)
            selectors[world_index, column_index] = torch.tensor(entry_groups, dtype=torch.long, device=self.device)
        return ItemSlotBatch(
            group_indices=selectors,
            slot_indices=slot_tensor,
            active=active,
            positions=positions,
            vfs_rows=vfs_rows,
            carried=carried_mask,
            owner_slot=owner_slot,
            source="item_manager",
        )

    def _effect_subject(self, effect: ActiveEffect) -> int | None:
        """A live subject's world-local token row. Collection projections have their own index."""
        if effect.scope == "item":
            manager = self.item_manager
            if manager is None:
                raise ValueError("An item effect requires a live item manager")
            item = manager.item_at_row(effect.target_entity_id)
            if item is None or item.instance_id != effect.item_instance_id or manager.world_of(item) != effect.world:
                raise ValueError(f"Effect {effect.effect_id!r} has lost its live subject in world {effect.world}")
            return item.vfs_index % self.items_per_world
        if effect.scope == "affordance":
            return self._effect_affordance_slots[effect.target_entity_id]
        if effect.scope == "agent":
            return 0
        return None

    def effect_records_for_lane(self, lane: int) -> tuple[RecordedEffect, ...]:
        """Operator evidence at the successor, independent of the worker's disclosure permissions."""
        if not 0 <= lane < self.num_agents:
            raise IndexError("Effect record requested outside the current batch")
        manager = self.effect_manager
        if manager is None:
            return ()
        records: list[RecordedEffect] = []
        for effect in sorted(manager.effects_in_world(lane), key=lambda row: row.instance_id):
            generation = None
            if effect.item_instance_id is not None:
                generation = effect.item_instance_id // self.num_agents
            records.append(
                {
                    "effect": effect.effect_id,
                    "instance": effect.instance_id[1],
                    "scope": effect.scope.value,
                    "subject_slot": self._effect_subject(effect),
                    "item_instance": generation,
                    "duration_remaining": effect.duration_remaining,
                    "elapsed_ticks": effect.elapsed_ticks,
                    "intensity": effect.intensity,
                }
            )
        return tuple(records)

    def _effect_slot_batch(self) -> EffectSlotBatch | None:
        """Compact within each world and scope without ordering by the subject or storage bucket."""
        manager = self.effect_manager
        effect_type = self.token_spec.get_type("effect")
        if manager is None or effect_type is None or effect_type.capacity == 0:
            return None
        # A subject can share a bucket with other effects. Iterating the store in bucket
        # order would reveal a hidden association even with both owner fields cleared.
        effects = [effect for effect in manager.get_all_active_effects() if effect.observable]
        if not effects:
            return None
        effects.sort(
            key=lambda effect: (
                effect.world,
                effect.effect_id,
                effect.duration_total,
                effect.duration_remaining,
                effect.intensity,
                effect.instance_id[1],
            )
        )
        counts: Counter[tuple[int, str]] = Counter()
        slots = []
        owners = []
        for effect in effects:
            scope = effect.scope.value
            block = self._effect_blocks[scope]
            key = effect.world, scope
            index = counts[key]
            if index >= len(block):
                raise TokenCapacityError("effect", len(block), index + 1, f"effect_manager scope {scope!r}")
            counts[key] += 1
            slots.append(block[index])
            owner = -1
            if manager.catalog.effects[effect.effect_id].subject_disclosure == "visible":
                subject = self._effect_subject(effect)
                if subject is None:
                    raise ValueError(f"Observable effect {effect.effect_id!r} requires a subject")
                owner = subject
            owners.append(owner)
        used = sorted(set(slots))
        column_of = {slot: column for column, slot in enumerate(used)}
        # Two transfers for the occupied rows regardless of world or effect count.
        worlds, columns, indices, subjects = torch.tensor(
            [
                (effect.world, column_of[slot], self._effect_indices[effect.effect_id], owner)
                for effect, slot, owner in zip(effects, slots, owners, strict=True)
            ],
            dtype=torch.long,
            device=self.device,
        ).unbind(1)
        values = torch.tensor(
            [(effect.duration_remaining / effect.duration_total, effect.intensity) for effect in effects],
            dtype=torch.float32,
            device=self.device,
        )
        shape = self.num_agents, len(used)
        effect_indices = torch.zeros(shape, dtype=torch.long, device=self.device)
        owner_slot = torch.full_like(effect_indices, -1)
        remaining_fraction = torch.zeros(shape, dtype=torch.float32, device=self.device)
        intensity = torch.zeros_like(remaining_fraction)
        active = torch.zeros(shape, dtype=torch.bool, device=self.device)
        effect_indices[worlds, columns] = indices
        owner_slot[worlds, columns] = subjects
        remaining_fraction[worlds, columns] = values[:, 0]
        intensity[worlds, columns] = values[:, 1]
        active[worlds, columns] = True
        encoded_duration = None
        if effect_type.has_dynamic_effect_duration:
            encoded_duration = torch.zeros_like(remaining_fraction)
            encoded_duration[worlds, columns] = torch.tensor(
                [encode_effect_duration(effect.duration_total) for effect in effects],
                dtype=torch.float32,
                device=self.device,
            )
        return EffectSlotBatch(
            slot_indices=torch.tensor(used, dtype=torch.long, device=self.device),
            effect_indices=effect_indices,
            remaining_fraction=remaining_fraction,
            encoded_duration=encoded_duration,
            intensity=intensity,
            active=active,
            owner_slot=owner_slot,
            source="effect_manager",
        )

    def _encode_velocity_observation(self) -> torch.Tensor | None:
        """Agent velocity (delta position per step), `[num_agents, position_dim]`; None when aspatial."""
        if self.substrate.position_dim == 0:
            return None
        return self._velocity

    @env_guard
    def get_action_masks(self) -> torch.Tensor:
        """Compute valid-action masks for the current tick.

        Delegates to :class:`ActionMaskBuilder`. Returns a
        ``[num_agents, action_dim]`` bool tensor where ``True`` is a valid
        action; semantics are documented on the builder.
        """
        self._participation_ingress()
        return self._build_action_masks()

    def _build_action_masks(self) -> torch.Tensor:
        return self.action_mask_builder.build(
            num_agents=self.num_agents,
            positions=self.positions,
            dones=self.dones if hasattr(self, "dones") else None,
            item_handler=self.item_handler,
            affordance_layout=self.affordance_layout,
            affordance_open=self._affordance_open_mask,
            gated_actions=self._action_predicates,
            custom_open=self._custom_action_open,
        )

    @env_guard
    def step(
        self,
        actions: torch.Tensor,  # [num_agents]
        *,
        vector_step: PreparedVectorStep,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """
        Execute one step for all agents.

        Clock contract: the step's action is taken at instant `global_tick` (k) — the
        registry `tick`, `time_of_day`, effects'
        `current_step` and the action executor all read k. Once the transition phases have
        committed, the clock advances to k+1 at ONE point (`global_tick`, then the registry
        `tick`); expressions, terminal conditions, item aging/respawn and the observation
        all describe that instant, because the observation describes the state the next
        action is taken in. `time_of_day` flips to k+1's hour last, after the reward
        calculator has read the hour the action was taken at.

        Args:
            actions: [num_agents] tensor of actions (0-4)

        Returns:
            observations: [num_agents, observation_dim]
            rewards: [num_agents]
            dones: [num_agents] bool
            info: dict with metadata and owned bool [num_agents, action_dim]
                successor_action_masks for this same committed observation/status
        """
        self._participation_ingress()
        if not self._exploration_bound or self._manual_session is not None:
            raise ValueError("ordinary ENV.step requires its real POP/runtime binding")
        if self._world_phase != "active":
            raise ValueError("world episode must be accepted and activated before stepping")
        accepted = self._world_accepted
        if accepted is None:
            raise ValueError("active world episode requires its current accepted token")
        self._accepted(accepted)
        self._check_committed_participation()
        predecessor = self._get_observations().detach().clone()
        actions = actions.detach().clone()
        active_on_entry = ~self.dones.detach().clone()
        vector_tick = self._env_custody.outcall(
            "claim",
            self._claim_vector_step,
            owner=self._world_role_owners["population"],
            prepared=vector_step,
            accepted=accepted,
            world_ids=self.world_ids,
            predecessor=predecessor,
            actions=actions,
            active_on_entry=active_on_entry,
        )
        # Claim is a genuine owner callback and may perform fail-closed cleanup.
        # No-decision episodes require this check too, before the first write.
        self._require_phase("active")
        self._accepted(accepted)
        self._check_committed_participation()
        return self._step_physical(
            accepted=accepted,
            predecessor=predecessor,
            actions=actions,
            active_on_entry=active_on_entry,
            vector_tick=vector_tick,
            manual_decision=None,
        )

    def _step_physical(
        self,
        *,
        accepted: WorldAcceptedEpisode,
        predecessor: torch.Tensor,
        actions: torch.Tensor,
        active_on_entry: torch.Tensor,
        vector_tick: int,
        manual_decision: WorldRecord | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """The shared physical kernel; a manual entry consumes its genuine decision."""
        if manual_decision is not None:
            if self._manual_session is None:
                raise ValueError("manual physical decision has no bound issuer")
            self._manual_session._claim(manual_decision, accepted, predecessor, actions, active_on_entry, vector_tick)
            return self._advance_physics(actions, active_on_entry, self._physical_reward)
        if self._manual_session is not None:
            raise ValueError("manual physical work requires its issued decision")

        def training_reward() -> tuple[torch.Tensor, IntrinsicStepHandoff]:
            intrinsic_context = IntrinsicTransitionContext(
                predecessor=predecessor,
                actions=actions,
                successor=self._get_observations(),
                active_on_entry=active_on_entry,
                vector_tick=vector_tick,
            )
            intrinsic_stamp = self._exploration_runtime.prepare_step_stamp(
                accepted=accepted,
                world_ids=self.world_ids,
                active_on_entry=active_on_entry,
                vector_tick=vector_tick,
            )
            intrinsic_transition = IntrinsicStepHandoff(intrinsic_context, intrinsic_stamp, accepted)
            rewards = self._reward_calculator._calculate_shaped_rewards(
                active_on_entry=active_on_entry,
                intrinsic_context=intrinsic_context,
                intrinsic_stamp=intrinsic_stamp,
                accepted=accepted,
            )
            return rewards, intrinsic_transition

        return self._advance_physics(actions, active_on_entry, training_reward)

    def _physical_reward(self) -> tuple[torch.Tensor, None]:
        return self._reward_calculator._calculate_manual_rewards(), None

    def _advance_physics(
        self,
        actions: torch.Tensor,
        active_on_entry: torch.Tensor,
        calculate_reward: Callable[[], tuple[torch.Tensor, IntrinsicStepHandoff | None]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        write_actions = actions
        if self._gated_custom_writes or self._disabled_custom_writes:
            write_actions = self._legal_vtc_actions(actions)
        availability = self._pre_action_availability(actions)
        acted = self._acted_on_entry(actions)
        selections = self._action_executor.bind_objects(actions)
        # The reward program's entry point: which worlds are live, and Phi(s) over the
        # committed entry state when the drive has potential terms.
        self._reward_calculator.begin_step(active_on_entry)
        self._world_revision += 1
        self.vfs_registry.reset_tick_scoped(self._vfs_draws(), live=active_on_entry)
        refusals_before = 0
        item_refusals_before: Counter[tuple[int, str]] = Counter()
        if self.item_manager is not None:
            item_refusals_before = self.item_manager.capacity_refusals()
        if self.effect_manager is not None:
            refusals_before = len(self.effect_manager.spawn_refusals)
        # 1. The action phases, with the engine's own steps at their phases: movement opens
        # MOVEMENT_PHASE and interaction resolution opens INTERACTION_PHASE, each before that
        # phase's rules and action writes.
        successful_interactions = self._run_action_phases(
            actions=actions,
            selections=selections,
            write_actions=write_actions,
            availability=availability,
            active_on_entry=active_on_entry,
            acted=acted,
        )

        executor = self._action_executor
        interaction = InteractionBatch(
            world_ids=self.world_ids,
            actor=0,
            entry_tick=self.global_tick,
            active=active_on_entry,
            attempted_action=torch.where(active_on_entry, actions, -1),
            slot_names=self._affordance_slot_names,
            resolved_slot=executor.interacted_slot.clone(),
            completed_slot=executor.completed_slot.clone(),
            interrupted_slot=executor.interrupted_slot.clone(),
            elapsed_ticks=executor.elapsed_ticks.clone(),
        )

        # 2. The tick phases: authored rules that run every step, then the rules that react
        # to what the tick wrote. Each phase snapshots and commits on its own.
        self._run_tick_phase(active_on_entry)
        self._run_after_tick_phase(active_on_entry)

        # 3.5. The effects tick: the engine step that opens ``after_effects``. Effects read and
        # write registry state after the rules of both tick phases, and the tick commits once
        # when it finishes, so the ``after_effects`` rules read bounded values.
        # Delayed work due at this tick runs before effects tick; the zero-delay work they
        # schedule drains after. A world whose agent is done is frozen: its effects and
        # delayed blocks write nothing, exactly as VTC rules are masked by activity.
        registry, items, positions, layout, substrate = (
            self.vfs_registry,
            self.item_manager,
            self.positions,
            self.affordance_layout,
            self.substrate,
        )
        delayed_ran = self.delayed_commands.advance(
            self.global_tick,
            vfs_registry=registry,
            effect_manager=self.effect_manager,
            item_manager=items,
            agent_positions=positions,
            affordance_layout=layout,
            substrate=substrate,
            live=active_on_entry,
        )
        if self.effect_manager is not None:
            self.effect_manager.tick(
                vfs_registry=registry,
                current_step=self.global_tick,
                item_manager=items,
                agent_positions=positions,
                affordance_layout=layout,
                substrate=substrate,
                live=active_on_entry,
            )
        drained = self.delayed_commands.drain(
            vfs_registry=registry,
            effect_manager=self.effect_manager,
            item_manager=items,
            agent_positions=positions,
            affordance_layout=layout,
            substrate=substrate,
            live=active_on_entry,
        )
        delayed_ran = delayed_ran or drained
        if self.effect_manager is not None or delayed_ran:
            self.vfs_registry.commit_worlds(active_on_entry)

        self._run_vtc_transition_phases(
            self.vtc_transition_runner.phases_after("after_tick"),
            active_mask=active_on_entry,
        )
        # Item state meets its declared bounds at clamp_and_validate, the last transition phase,
        # as every bounded registry variable just did.
        self.vfs_registry.clamp_item_state()

        # 3.6. Advance the clock to k+1: the transitions of instant k have committed.
        self.global_tick += 1  # HIGH-01: Track global time independently of agent 0
        self._publish_engine_tick()

        # Expiry can empty a collection slot. Apply it before committing this instant's
        # expressions and history so stored counts agree with the next action mask.
        if self.item_manager is not None:
            self.item_manager.tick(self.global_tick, live=active_on_entry)

        # 3.7. Evaluate VFS expressions over the committed state at the new instant: after
        # every transition phase that writes VFS variables (action writes, transition rules)
        # and after clamp_and_validate, so expressions never lag a transition write or
        # the clock.
        self._evaluate_vfs_profiles()

        # 4. Terminals see raw meters and the expressions just committed at 3.7.
        terminal = self.level.terminal_program.apply(registry=self.vfs_registry, active=active_on_entry, literals=self._terminal_literals)
        self._terminal_winner = terminal.winner
        self._previous_events, self._events_fired = self._events_fired, terminal.fired_all
        newly_terminal = terminal.winner >= 0
        self.dones = self.dones | newly_terminal

        # 5. Count eligible transitions, including the transition that ends a lane.
        self.step_counts += active_on_entry.to(dtype=self.step_counts.dtype)

        # 5.1. Respawn predicates read the expressions evaluated at 3.7.
        if self.item_manager is not None:
            self.item_manager.process_respawns(self.global_tick, live=active_on_entry)

        # 6. Calculate rewards (interoception-aware). The reward is the declared drive and
        # nothing else, and a world ends only on a declared terminal condition: the episode
        # step cap is the caller's truncation, which leaves the world live and bootstrappable.
        rewards, intrinsic_transition = calculate_reward()
        components = self._last_reward_components
        rewards = torch.where(active_on_entry, rewards, torch.zeros_like(rewards))
        for name, component in components.items():
            components[name] = torch.where(active_on_entry, component, torch.zeros_like(component))
        self.intrinsic_weights = torch.where(active_on_entry, self.intrinsic_weights, torch.zeros_like(self.intrinsic_weights))

        # Pin final samples before cancelling the completed worlds' pending work.
        self._cancel_terminal_effects(newly_terminal)

        # 7. time_of_day is DERIVED from global_tick — one temporal pipeline (token-obs
        # unit 2c). It flips to the new instant's hour only here: the reward calculator
        # (6) reads the hour the action was taken at, and from here on it gates the next
        # action, matching the registry tick and every expression in the observation.
        self.time_of_day = self._clock_hour()

        observations = self._get_observations()
        # Build only after all successor state and the next action's hour
        # have committed. Completed rows may be empty; a live row must be selectable.
        successor_action_masks = self._build_action_masks().clone()
        live_empty = ~self.dones & ~successor_action_masks.any(dim=1)
        if live_empty.any():
            agent_ids = torch.nonzero(live_empty, as_tuple=False).flatten().tolist()
            raise exhausted_mask(
                self,
                successor_action_masks,
                live_empty,
                phase="successor",
                message=f"nonterminal successor has no legal action: pack={self.config_pack_path}, "
                f"level={self.level_name}, tick={self.global_tick}, agents={agent_ids}",
            )

        item_refusals: tuple[dict[str, int | str], ...] = ()
        if self.item_manager is not None:
            delta = self.item_manager.capacity_refusals() - item_refusals_before
            item_refusals = tuple({"world": world, "group": group, "count": count} for (world, group), count in sorted(delta.items()))
        events = self._event_history.append(terminal, self.vfs_randomness.context.world_episode_seqs, self.global_tick)
        info = {
            "successor_action_masks": successor_action_masks,
            "item_group_capacity_refusals": item_refusals,
            "active_on_entry": active_on_entry.clone(),
            "newly_terminal": newly_terminal,
            "terminal": events["winner"],
            "terminals_fired": events["fired_all"],
            "events": events,
            "step_counts": self.step_counts.clone(),
            "positions": self.positions.clone(),
            "interaction": interaction,
            "successful_interactions": successful_interactions,  # {agent_idx: affordance_name}
            "reward_components": self._last_reward_components,  # the drive ledger
            "reward_terms": self._last_reward_terms,  # per-term telemetry, not part of the ledger
            "intrinsic_weight": self.intrinsic_weights,  # the authored intrinsic weight
            # Effect spawns this step refused at `max_active_effects`, each naming its world.
            "effect_spawn_refusals": (
                ()
                if self.effect_manager is None
                else tuple(refusal.to_dict() for refusal in self.effect_manager.spawn_refusals[refusals_before:])
            ),
        }
        if intrinsic_transition is not None:
            info["intrinsic_transition"] = intrinsic_transition

        self._advance_participation_witness(observations)
        return observations, rewards, self.dones, info

    def _cancel_terminal_effects(self, newly_terminal: torch.Tensor) -> None:
        if newly_terminal.any():
            self.measurement_runtime.capture(self, newly_terminal)
            for idx in torch.nonzero(newly_terminal, as_tuple=False).flatten():
                self.delayed_commands.scheduler.cancel(scope="agent", entity_id=int(idx))

    def _evaluate_vfs_profiles(self) -> None:
        """Evaluate global then agent profile expressions and commit them to the registry."""
        self._participation_ingress()
        if self.vfs_evaluator is not None and self.vfs_profiles is not None:
            # Get current VFS state from registry (meters included: they are registry state)
            # HIGH-02: Use proper VFS API instead of direct _storage access
            current_vfs_state = self._current_vfs_state()
            # One instant of history: seeded at the episode's first instant from this
            # pre-evaluation state, committed after both profiles.
            self.vfs_evaluator.begin_instant(current_vfs_state, self.device)

            frame = Frame(self.num_agents, ())
            namespace = self._profile_namespace
            # At the step's evaluation `dones` is still the entry mask (terminals run after
            # it); at reset every world is live. Only a live world's marked value raises.
            live = ~self.dones

            # Evaluate global profile
            global_profile = self.vfs_profiles.global_profile
            if global_profile is not None:
                marks = self.vfs_evaluation_marks.get("global", set()) if self.vfs_evaluation_marks else set()

                updated_vfs = self.vfs_evaluator.evaluate_global_profile(
                    profile=global_profile,
                    frame=frame,
                    namespace=namespace,
                    read_context=GLOBAL_EXPRESSION,
                    collection_read=None,
                    vfs_state=current_vfs_state,
                    marks=marks,
                    device=self.device,
                    agent_positions=self.positions,
                    affordance_layout=self.affordance_layout,
                    draws=self._vfs_draws(),
                    substrate=self.substrate,
                    variable_bounds=self._variable_bounds_by_name,
                    day_length=self.vfs_registry.day_length,
                    interactions=None,
                    live=live,
                )

                self._write_back_profile_expressions(VariableScope.GLOBAL, frame, updated_vfs)
                # Agent expressions may read globals: re-snapshot so they see this tick's
                # global expression values, not the pre-write-back snapshot.
                current_vfs_state = self._current_vfs_state()

            # Evaluate agent profile. Compiled agent profiles are
            # CompiledGlobalProfile — the same machinery, the same mark-and-sweep
            # static-skip in evaluate_global_profile, and the same expression-only
            # write-back filter (statics are storage, never re-written from a
            # dependency-chased initial, as for globals), but
            # expressions here already produce [num_agents]-shaped tensors from
            # agent-scope reads, so write-back is checked against that exact shape.
            agent_profile = self.vfs_profiles.agent_profile
            if agent_profile is not None:
                agent_marks = self.vfs_evaluation_marks.get("agent", set()) if self.vfs_evaluation_marks else set()
                updated_agent_vfs = self.vfs_evaluator.evaluate_global_profile(
                    profile=agent_profile,
                    frame=frame,
                    namespace=namespace,
                    read_context=AGENT_EXPRESSION,
                    collection_read=batch_collection_read(self.item_manager),
                    vfs_state=current_vfs_state,
                    marks=agent_marks,
                    device=self.device,
                    agent_positions=self.positions,
                    affordance_layout=self.affordance_layout,
                    draws=self._vfs_draws(),
                    substrate=self.substrate,
                    variable_bounds=self._variable_bounds_by_name,
                    day_length=self.vfs_registry.day_length,
                    interactions=self._step_interactions(include_actions=False),
                    live=live,
                )
                self._write_back_profile_expressions(VariableScope.AGENT, frame, updated_agent_vfs)

            # A world whose agent is done is frozen: its history does not advance.
            self.vfs_evaluator.commit_instant(self._current_vfs_state(), live=live)

    def _vfs_draws(self) -> DrawInstant:
        """Draw from the in-reset candidate or accepted per-world identity, never rows."""
        if self._world_phase == "resetting":
            expected = self._world_vfs_pending
            if expected is None:
                raise ValueError("reset-time VFS draws require a validated reservation projection")
        else:
            # A draw reads the accepted identity and the tick, and changes neither. Preparing the initial participation
            # may therefore draw for its legal mask. Every operation that writes refuses that window itself.
            self._check_usable()
            self._check_phase("active-awaiting-activation", "active", "boundary-pending", "closed-awaiting-release", "released-completed")
            expected = self._current_vfs_context()
        if self.vfs_randomness.context != expected:
            raise ValueError("VFS draw context contradicts ENV world identity")
        return self.vfs_randomness.instant(tick=self.global_tick, device=self.device)

    def _current_vfs_context(self) -> VFSWorldContext:
        """Pure projection of ENV's actual lane binding and accepted cursors."""
        return VFSWorldContext(
            training_seed=self._world_seed,
            world_ids=self.world_ids,
            world_episode_seqs=tuple(self._world_cursors[world_id] for world_id in self.world_ids),
        )

    @env_guard
    def vfs_random_state(self) -> dict[str, Any]:
        return self._vfs_random_state()

    def _vfs_random_state(self) -> dict[str, Any]:
        """Export owned current identity data, excluding provisional or failed attempts."""
        self._participation_ingress()
        if self._world_phase in ("resetting", "restoring", "quarantined"):
            raise ValueError("VFS native export requires a stable authoritative context")
        if self.vfs_randomness.context != self._current_vfs_context():
            raise ValueError("VFS native context contradicts ENV world identity")
        return self.vfs_randomness.state()

    @env_guard
    def restore_vfs_random_state(self, state: Mapping[str, Any]) -> None:
        """Validate/reinstall only the current projection; joint restore owns cursor changes."""
        self._require_phase("fresh-unbound", "fresh-bound", "bootstrap-ready", "released-completed")
        context = VFSRandomness.validate_state(state, expected=self._current_vfs_context())
        self.vfs_randomness = VFSRandomness(context=context)

    def _run_action_phases(
        self,
        *,
        actions: torch.Tensor,
        selections: tuple[ObjectSelection, ...],
        write_actions: torch.Tensor,
        availability: Mapping[str, torch.Tensor] | None,
        active_on_entry: torch.Tensor,
        acted: torch.Tensor,
    ) -> dict:
        """Run the phases that hold the tick's actions, each engine step at its own phase.

        Each run of phases snapshots and commits on its own, so an engine step between two
        runs reads the committed state and the next run reads what the engine step wrote.
        ``availability`` is the step-entry snapshot of gated affordances; this step's
        interaction slots are reset before the first phase, and ``acted`` (the step-entry
        verdict of ``_acted_on_entry``) recorded.
        """
        phases = self.vtc_transition_schedule.phase_graph.action_phases
        movement_at = phases.index(MOVEMENT_PHASE)
        interaction_at = phases.index(INTERACTION_PHASE)
        executor = self._action_executor
        previous_subject = executor.interacted_slot
        unfinished = self.interaction_progress
        executor.reset_interactions()
        executor.record_actions(acted)
        self._run_vtc_transition_phases(phases[:movement_at], actions=write_actions, active_mask=active_on_entry)
        executor.move(actions, selections)
        self._run_vtc_transition_phases(phases[movement_at:interaction_at], actions=write_actions, active_mask=active_on_entry)
        successful_interactions = executor.interact(actions, availability=availability)
        if self._interaction_durations:
            interrupted = active_on_entry & (unfinished > 0) & (executor.elapsed_ticks <= 1)
            executor.interrupted_slot = torch.where(interrupted, previous_subject, -1)
        self._run_vtc_transition_phases(phases[interaction_at:], actions=write_actions, active_mask=active_on_entry)
        return successful_interactions

    def _execute_actions(self, actions: torch.Tensor) -> dict:
        """Execute movement, interaction, and wait actions."""
        self._participation_ingress()
        return self._action_executor._execute_actions(actions)

    def _run_tick_phase(self, active_mask: torch.Tensor) -> None:
        """Run the ``tick`` phase's rules over the worlds live on entry to this step
        (``step()`` captures the mask once)."""
        self._run_vtc_transition_phases(("tick",), active_mask=active_mask)

    def _run_after_tick_phase(self, active_mask: torch.Tensor) -> None:
        """Run the ``after_tick`` phase's rules, which read what the ``tick`` phase committed."""
        self._run_vtc_transition_phases(("after_tick",), active_mask=active_mask)

    def _run_vtc_transition_phases(
        self,
        phases: tuple[str, ...],
        *,
        active_mask: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> None:
        """Execute generic compiled VTC transition phases and commit their writes."""
        self._participation_ingress()
        result = self.vtc_transition_runner.run_phases(
            phases,
            VTCTransitionContext(
                actions=actions,
                interactions=self._step_interactions(include_actions=True),
                vfs_state=self._current_vfs_state(),
                active_mask=active_mask,
                device=self.device,
                draws=self._vfs_draws(),
                variable_bounds=self._variable_bounds_by_name,
                day_length=self.vfs_registry.day_length,
            ),
        )
        self._commit_vtc_transition_state(result)

    def _read_engine_value(self, name: str) -> torch.Tensor:
        return self.vfs_registry.get(name, reader="engine")

    def _movement_context(self, frame: Frame, reads: dict[str, tuple[Symbol, torch.Tensor]]) -> ExpressionContext:
        """What a movement hook reads now. Positions are where each agent stands at that hook."""
        return ExpressionContext(
            frame,
            reads,
            self.device,
            self.positions,
            self.affordance_layout,
            None,
            None,
            None,
            substrate=self.substrate,
            variable_bounds=self._variable_bounds_by_name,
            interactions=self._step_interactions(include_actions=True),
            day_length=self.vfs_registry.day_length,
            collection_read=None,
        )

    def _commit_movement_writes(self, writes: HookWrites) -> None:
        """Hold what a movement hook wrote to its declared bounds and store it, as a phase does."""
        if writes.values:
            state = self.vtc_transition_runner.clamp_written_rows(writes.values, writes.cells)
            self._commit_vtc_transition_state(VTCTransitionState(state, frozenset(state)))

    def _commit_vtc_transition_state(self, state: VTCTransitionState) -> None:
        self._participation_ingress()
        # Authorize the complete selected operation before publishing any result.
        # The remaining snapshot values are reads, including immutable literals.
        targets = sorted(state.written_targets)
        for variable_id in targets:
            if variable_id not in state.vfs_state:
                raise KeyError(f"VTC write intent has no value for '{variable_id}'")
            self.vfs_registry.authorize_write(variable_id, writer="engine")
        for variable_id in targets:
            self.vfs_registry.set_engine_value(variable_id, state.vfs_state[variable_id])

    def _write_back_profile_expressions(
        self,
        scope: VariableScope,
        frame: Frame,
        updated_vfs: dict[str, torch.Tensor],
    ) -> None:
        """Commit only the current scope's computed variables.

        The evaluator can return static dependencies alongside expression results.
        The registry already holds their compiled storage roles. Looking up each
        result avoids scanning the entire profile and protects engine-written state.
        """
        self._participation_ingress()
        definitions = self.vfs_registry.variables
        for var_name, value in updated_vfs.items():
            if var_name not in definitions:
                raise KeyError(
                    f"{scope.value.capitalize()}-profile VFS write-back produced unknown variable id '{var_name}'.\n"
                    f"  Write source: {scope.value}_profile expression evaluation "
                    "(vfs_evaluator.evaluate_global_profile)."
                )
            definition = definitions[var_name]
            if definition.scope != scope or not definition.computed:
                continue
            self.vfs_registry.set_engine_value(var_name, frame.settle(value, 0).clone())

    def _current_vfs_state(self) -> dict[str, torch.Tensor]:
        """Return the engine-readable VFS registry snapshot."""
        return {var_name: self.vfs_registry.get(var_name, reader="engine") for var_name in self.vfs_registry.variables.keys()}

    def event_value(self, spelling: str) -> torch.Tensor:
        """Bind a checked event operand to this step's existing decision."""
        kind, index = self._event_bindings[spelling]
        if kind == "selected":
            return self._terminal_winner == index
        matched = self._events_fired[:, index]
        if kind == "rose":
            return matched & ~self._previous_events[:, index]
        return matched

    def events_for_lane(self, lane: int, *, steps: int) -> tuple[EventRecord, ...]:
        return self._event_history.records(lane, steps=steps)

    def terminal_for_lane(self, lane: int) -> str | None:
        """Read the terminal identity for this lane's most recent step."""
        index = int(self._terminal_winner[lane].item())
        if index < 0:
            return None
        return self.level.terminal_program.entries[index].id

    def _handle_interactions(self, interact_mask: torch.Tensor) -> dict:
        """Handle INTERACT actions with multi-tick accumulation."""
        self._participation_ingress()
        return self._action_executor._handle_interactions(interact_mask)

    def _handle_instant_interactions(self, interact_mask: torch.Tensor) -> dict:
        """Handle INTERACT action at affordances in instant mode."""
        self._participation_ingress()
        return self._action_executor._handle_instant_interactions(interact_mask)

    def _calculate_shaped_rewards(
        self,
        *,
        active_on_entry: torch.Tensor,
        intrinsic_context: IntrinsicTransitionContext,
        intrinsic_stamp: CuriosityStepStamp,
        accepted: WorldAcceptedEpisode,
    ) -> torch.Tensor:
        """Calculate canonical rewards for the exact accepted transition."""
        return self._reward_calculator._calculate_shaped_rewards(
            active_on_entry=active_on_entry,
            intrinsic_context=intrinsic_context,
            intrinsic_stamp=intrinsic_stamp,
            accepted=accepted,
        )

    @env_guard
    def affordance_map_for_world(self, *, lane: int) -> dict[str, list[int | float]]:
        """Project one world's deployed coordinates for the viewer or recorder."""
        self._participation_ingress()
        coordinates = self.affordance_positions[lane].cpu().tolist()
        return {name: coordinates[slot] for name, slot in self.affordance_slots.items()}

    def interaction_progress_fraction(self, *, lane: int) -> float:
        """Project the current interaction's completed fraction for display and recording."""
        ticks = int(self.interaction_progress[lane].item())
        affordance = self.last_interaction_affordance[lane]
        if ticks > 0 and affordance is not None:
            duration = self.affordance_engine.get_duration_ticks(affordance)
            if duration > 0:
                return ticks / duration
        return 0.0

    def _place_episode_layout(self, context: VFSWorldContext) -> torch.Tensor:
        """Install affordance coordinates in compiled slot order and return spawn positions."""
        self._participation_ingress()
        if self.level.arena is None:
            return torch.empty((len(context.world_ids), 0), device=self.device, dtype=self.substrate.position_dtype)
        arena = self.level.arena.arena
        entries = arena.placement.affordances
        random = sorted(
            (slot, entry.zone) for name, slot in self.affordance_slots.items() if isinstance(entry := entries[name], RandomPlacement)
        )
        if len(random) < len(entries):
            self._apply_configured_affordance_positions(arena.placement)
        slots = [slot for slot, _ in random]
        # Every reset derives the layout from its key; `resample: never` keys on seed and world ID only, so a
        # lane rebound to another world gets that world's layout, never the previous occupant's.
        if isinstance(arena, GridArena):
            fixed = tuple(tuple(int(c) for c in entry.at) for entry in entries.values() if isinstance(entry, FixedPlacement))
            positions, spawn = draw_grid_positions(
                arena, context, zones=[zone for _, zone in random], fixed_cells=fixed, device=self.device
            )
        else:
            positions, spawn = draw_continuous_positions(arena, context, count=len(slots), device=self.device)
        if slots:
            self.affordance_positions[:, slots] = positions
        return spawn

    def _reset_draw_context(self) -> VFSWorldContext:
        """The world identities this reset draws under: the reservation in flight, else the accepted episode."""
        if self._world_phase == "resetting" and self._world_vfs_pending is not None:
            return self._world_vfs_pending
        return self._current_vfs_context()

    def _initialize_world_identity(
        self, roster: WorldRosterDeclaration, seed: int, lane_ids: tuple[str, ...], count: int, resume_hash: str
    ) -> None:
        if not isinstance(roster, WorldRosterDeclaration):
            raise ValueError("ENV requires an authored WorldRosterDeclaration")
        ids = exact_world_ids(lane_ids)
        exact_integer(count, 1, "world count")
        exact_integer(seed, 0, "training seed")
        if len(ids) != count or set(ids) != set(roster.world_ids):
            raise ValueError("lane binding must contain the exact declared roster")
        self._world_roster, self._world_seed, self._world_ids = roster, seed, ids
        self._world_identity = world_execution_identity(resume_hash, roster, seed)
        self._world_phase, self._world_generation = "fresh-unbound", 0
        self._world_revision = 0
        self._world_role_owners: Mapping[str, object] = {}
        self._world_frozen: WorldRecord | None = None
        self._world_cursors = dict.fromkeys(ids, 0)
        self._world_records: WeakValueDictionary[int, WorldRecord] = WeakValueDictionary()
        self._close_preflight: list[WorldRecord] | None = None
        # Composition owns revocation/terminal transitions; the pure preparation
        # predicate must never grant currentness after either has been recorded.
        self._world_restore_revoked: WeakSet[WorldRecord] = WeakSet()
        self._world_restore_terminal = False
        self._world_restore_escrows: WeakKeyDictionary[WorldRecord, Any] = WeakKeyDictionary()
        self._world_restore_attempt: Any = None
        self._world_equal: dict[str, WorldRecord] = {}
        self._world_bindings: dict[int, dict[str, Any]] = {}
        self._world_authority: WorldBoundaryAuthority | None = None
        self._token_transfer: TokenTransferBoundary | None = None
        self._world_bootstrap: WorldRecord | None = None
        self._world_release: WorldRecord | None = None
        self._world_accepted: WorldAcceptedEpisode | None = None
        self._world_reset: WorldRecord | None = None
        self._world_reservation: WorldEpisodeReservation | None = None
        self._practice_stage = 0
        self._world_closure: WorldRecord | None = None
        self._world_last_closed: dict[str, Any] | None = None
        self._world_consumers: tuple[object, object] | None = None
        self._world_saved_binding: dict[str, Any] | None = None
        self._world_restored: tuple[WorldRecord, WorldRecord] | None = None
        self._world_vfs_pending: VFSWorldContext | None = None
        self._participation_busy = False
        self._participation_failed = False
        self._participation_pending: dict[str, Any] | None = None
        self._participation_committed: dict[str, Any] | None = None
        self._participation_reset_state: dict[str, Any] | None = None

    @property
    def world_ids(self) -> tuple[str, ...]:
        return self._world_ids

    @property
    @env_guard
    def accepted_episode_seqs(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self._world_cursors))

    @env_guard
    def accepted_binding_batches(self) -> tuple[int, ...]:
        """Return actual retained history references at an installed boundary."""
        self._require_phase("bootstrap-ready", "released-completed")
        if self._world_release is None:
            raise ValueError("accepted history export requires its installed boundary release")
        self._require_release(self._world_release)
        return tuple(sorted(self._world_bindings))

    @property
    @env_guard
    def world_phase(self) -> str:
        return self._world_phase

    @property
    def semantic_execution_identity(self) -> str:
        return self._world_identity

    def _require_phase(self, *phases: str) -> None:
        self._participation_ingress()
        self._check_phase(*phases)

    def _check_phase(self, *phases: str) -> None:
        if self._world_phase not in phases:
            raise ValueError(f"operation is unavailable in world phase {self._world_phase}")

    def _check_usable(self) -> None:
        if self._world_restore_terminal:
            raise ValueError("receiver is terminal after failed restore composition")

    def _record(self, kind: str, payload: Mapping[str, Any]) -> WorldRecord:
        result = WorldRecord(kind, self, self._world_generation, frozen_value(payload))
        self._world_records[id(result)] = result
        return result

    def _valid_record(self, record: Any, kind: str) -> None:
        if (
            not isinstance(record, WorldRecord)
            or record.kind != kind
            or record._owner is not self
            or record._generation != self._world_generation
            or self._world_records.get(id(record)) is not record
        ):
            raise ValueError("foreign, stale, changed or unissued world capability")

    def _equal_record(self, key: str, kind: str, payload: Mapping[str, Any]) -> WorldRecord:
        previous = self._world_equal.get(key)
        if previous is not None:
            if not same_value(previous.payload, payload):
                raise ValueError("changed content on a world operation retry")
            return previous
        result = self._record(kind, payload)
        self._world_equal[key] = result
        return result

    def _require_release(self, release: WorldRecord) -> None:
        self._valid_record(release, "release")
        if release is not self._world_release:
            raise ValueError("world operation requires the installed release")

    @env_guard
    def transfer_token_network(self, *, population: VectorizedPopulation, source_state: dict[str, torch.Tensor]) -> TokenRosterReport:
        with self._token_transfer_boundary(population) as transfer:
            return population._transfer_at_boundary(transfer, source_state)

    @env_guard
    def transfer_artifact(
        self, *, population: VectorizedPopulation, source: TransferArtifact, parameter_policy: ParameterPolicy, state_policy: StatePolicy
    ) -> TransferReport:
        """Dispatch an artifact transfer under the installed receiver's release."""
        with self._token_transfer_boundary(population) as transfer:
            return population._transfer_artifact_at_boundary(transfer, source, parameter_policy=parameter_policy, state_policy=state_policy)

    @contextmanager
    def _token_transfer_boundary(self, population: VectorizedPopulation) -> Iterator[TokenTransferBoundary]:
        from townlet.population.vectorized import VectorizedPopulation

        self._require_phase("bootstrap-ready", "released-completed")
        self._check_committed_participation()
        release = self._world_release
        if (
            release is None
            or self._world_role_owners.get("population") is not population
            or not isinstance(population, VectorizedPopulation)
            or population.env is not self
        ):
            raise ValueError("token transfer requires the destination population's installed release")
        self._require_release(release)
        transfer = TokenTransferBoundary(
            self, release, self._env_custody.active, population, population._native_owner_identities(), population._checkpoint_revision
        )
        self._token_transfer = transfer
        try:
            transfer.validate(role="population", owner=population)
            yield transfer
        except BaseException:
            if transfer.publishing:
                self._world_phase = "quarantined"
                population._failed_step = True
            raise
        finally:
            self._token_transfer = None

    @env_guard
    def bind_boundary_authority(self, *, owner: object, role_owners: Mapping[str, object]) -> WorldBoundaryAuthority:
        self._participation_ingress()
        if not isinstance(role_owners, Mapping) or set(role_owners) != _WORLD_ROLES or any(value is None for value in role_owners.values()):
            raise ValueError("boundary authority requires every actual role owner")
        if self._world_authority is not None:
            if self._world_authority._owner is not owner or any(
                role_owners[key] is not self._world_role_owners[key] for key in _WORLD_ROLES
            ):
                raise ValueError("world boundary authority is already bound")
            return self._world_authority
        self._require_phase("fresh-unbound")
        self._world_authority = WorldBoundaryAuthority(self, owner)
        self._world_role_owners = MappingProxyType(dict(role_owners))
        self._world_phase = "fresh-bound"
        return self._world_authority

    @env_guard
    def install_boundary_release(self, release: WorldRecord) -> WorldRecord:
        self._participation_ingress()
        self._check_committed_participation()
        self._valid_record(release, "release")
        if release is self._world_release:
            self._require_phase("bootstrap-ready", "released-completed")
            return release
        if release.release_kind == "bootstrap":
            self._require_phase("fresh-bound")
            if release is not self._world_bootstrap:
                raise ValueError("unissued bootstrap")
            phase = "bootstrap-ready"
        elif release.release_kind == "completed":
            self._require_phase("closed-awaiting-release")
            if release.closure is not self._world_closure:
                raise ValueError("release does not match current closure")
            phase = "released-completed"
        else:
            raise ValueError("restored releases install only with their prepared restore")
        self._world_release, self._world_phase = release, phase
        return release

    @env_guard
    def prepare_episode(self, *, batch_episode: int, release: WorldRecord, practice_stage: int) -> WorldEpisodeReservation:
        """Reserve the next batch at ``practice_stage``, which is 0 on a level that declares no practice."""
        return self._prepare_episode(batch_episode=batch_episode, release=release, practice_stage=practice_stage)

    def _prepare_episode(self, *, batch_episode: int, release: WorldRecord, practice_stage: int) -> WorldEpisodeReservation:
        self._require_phase("bootstrap-ready", "released-completed")
        self._check_committed_participation()
        self._require_release(release)
        exact_integer(batch_episode, 0, "batch episode")
        if batch_episode != release.next_batch_episode:
            raise ValueError("batch identity must be the released next batch")
        return WorldEpisodeReservation(
            self.world_ids,
            tuple(self._world_cursors[key] + 1 for key in self.world_ids),
            batch_episode,
            self._require_practice_stage(practice_stage),
            self,
            self._world_generation,
            release,
        )

    @env_guard
    def validate_episode_reservation(self, reservation: WorldEpisodeReservation) -> None:
        self._validate_episode_reservation(reservation)

    def _validate_episode_reservation(self, reservation: WorldEpisodeReservation) -> None:
        self._require_phase("bootstrap-ready", "released-completed")
        if not isinstance(reservation, WorldEpisodeReservation) or reservation._owner is not self:
            raise ValueError("reservation belongs to another world authority")
        if not isinstance(reservation.world_episode_seqs, tuple):
            raise ValueError("reservation sequences must be immutable")
        for sequence in reservation.world_episode_seqs:
            exact_integer(sequence, 1, "reserved sequence")
        self._require_release(reservation._release)
        expected = self._prepare_episode(
            batch_episode=reservation.batch_episode, release=reservation._release, practice_stage=reservation.practice_stage
        )
        if (
            reservation._generation != expected._generation
            or reservation.world_ids != expected.world_ids
            or reservation.world_episode_seqs != expected.world_episode_seqs
        ):
            raise ValueError("reservation identity or cursor disagrees")

    @env_guard
    def reset(self, *, reservation: WorldEpisodeReservation) -> WorldRecord:
        self._participation_ingress()
        self._check_committed_participation()
        previous = self._world_reservation
        duplicate = (
            isinstance(reservation, WorldEpisodeReservation)
            and previous is not None
            and type(reservation.batch_episode) is int
            and isinstance(reservation.world_episode_seqs, tuple)
            and all(type(sequence) is int for sequence in reservation.world_episode_seqs)
            and reservation._owner is previous._owner
            and reservation._generation == previous._generation
            and reservation._release is previous._release
            and reservation.batch_episode == previous.batch_episode
            and type(reservation.practice_stage) is int
            and reservation.practice_stage == previous.practice_stage
            and reservation.world_ids == previous.world_ids
            and reservation.world_episode_seqs == previous.world_episode_seqs
        )
        if self._world_reset is not None and duplicate:
            self._require_phase("active-awaiting-activation", "active", "closed-awaiting-release", "released-completed")
            return self._world_reset
        self._validate_episode_reservation(reservation)
        self._participation_pending = self._participation_committed = self._participation_reset_state = None
        self._participation_failed = False
        self._manual_close_prepared = None
        candidate = VFSWorldContext(
            training_seed=self._world_seed,
            world_ids=reservation.world_ids,
            world_episode_seqs=reservation.world_episode_seqs,
        )
        draws = VFSRandomness(context=candidate)
        self._world_phase = "resetting"
        try:
            # Project the exact candidate before any reset-time expression is evaluated.
            # Acceptance remains below; this provisional context grants no checkpoint right.
            self._world_vfs_pending = candidate
            self.vfs_randomness = draws
            self._practice_stage = reservation.practice_stage
            observation = self._reset_world_state()
            generation = self._world_generation + 1
            accepted = WorldAcceptedEpisode(
                reservation.world_ids, reservation.world_episode_seqs, reservation.batch_episode, self, generation
            )
            binding = {
                "batch_episode": accepted.batch_episode,
                "world_ids": list(accepted.world_ids),
                "world_episode_seqs": list(accepted.world_episode_seqs),
            }
            self._world_generation = generation
            receipt = self._record("reset", {"accepted": accepted, "observation": observation})
            self._world_cursors = dict(zip(accepted.world_ids, accepted.world_episode_seqs, strict=True))
            # A boundary's provenance is its own accepted binding; earlier ones are spent.
            self._world_bindings = {accepted.batch_episode: binding}
            self._world_accepted, self._world_reset, self._world_reservation = accepted, receipt, reservation
            self._world_restored = None
            self._world_frozen = None
            self._world_equal = {}
            self._world_closure, self._world_release = None, None
            self._world_phase = "active-awaiting-activation"
            self._participation_reset_state = self._participation_state()
            return receipt
        except BaseException:
            self._world_phase = "quarantined"
            raise
        finally:
            self._world_vfs_pending = None

    def _accepted(self, accepted: WorldAcceptedEpisode) -> None:
        if accepted is not self._world_accepted or accepted is None:
            raise ValueError("accepted episode must be this ENV's current token")

    def validate_accepted_episode(self, *, accepted: WorldAcceptedEpisode) -> None:
        """Authenticate current token identity; callers retain their phase checks."""
        self._check_usable()
        self._accepted(accepted)

    def _participation_ingress(self) -> None:
        """Synchronous cooperative fence, not an inter-thread lock."""
        self._check_usable()
        if self._participation_busy or self._participation_pending is not None:
            raise ValueError("initial participation owns the current operation window")

    def _finish_restore_attempt_failure(self, attempt: Any) -> None:
        from townlet.environment.restore_attempt import finish_restore_failure

        finish_restore_failure(env=self, attempt=attempt)

    def _participation_state(self) -> dict[str, Any]:
        """Own finite ENV state; builtin read purity covers unencoded manager state.

        No simulator export/evaluation or guessed item/effect/history schema is used.
        The supported mask/encoder graph reads those managers without mutation under
        fixed builtin configuration and single-owner quiescence.
        """
        names = (
            "positions",
            "_velocity",
            "dones",
            "step_counts",
            "intrinsic_weights",
            "interaction_progress",
            "last_interaction_position",
        )
        state: dict[str, Any] = {
            "tensors": {name: getattr(self, name) for name in names},
            "tick": self.global_tick,
            "hour": self.time_of_day,
            "affordance_positions": self.affordance_positions,
            "affordance_deployed": self.affordance_deployed,
            "last_interaction": self.last_interaction_affordance,
            "last_interaction_slot": self._action_executor.interacted_slot,
            "vfs": self._current_vfs_state(),
        }
        return {key: owned_value(value) for key, value in state.items()}

    def _quarantine_participation(self) -> None:
        self._participation_pending = None
        self._participation_failed = True
        self._world_phase = "quarantined"

    def _check_participation_state(self, expected: Mapping[str, Any]) -> None:
        if not same_value(expected, self._participation_state()):
            self._quarantine_participation()
            raise ValueError("initial participation physical/status evidence changed")

    def _invalidate_participation(self, expected: Mapping[str, Any] | None) -> None:
        self._participation_pending = None
        if expected is not None:
            try:
                self._check_participation_state(expected)
            except BaseException:
                # A failed read cannot certify a healthy replacement preparation.
                self._quarantine_participation()

    def _participation_reading(self, value: Any, *, width: int, dtype: torch.dtype) -> None:
        shape = (self.num_agents, width)
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or value.shape != shape
            or value.dtype != dtype
            or value.device != self.device
            or (dtype == torch.float32 and not bool(torch.isfinite(value).all()))
        ):
            raise ValueError("initial participation reading has invalid geometry, dtype or device")

    def _initial_participation_window(self, accepted: WorldAcceptedEpisode) -> None:
        self._accepted(accepted)
        if (
            self._world_phase != "active-awaiting-activation"
            or self._participation_failed
            or self._world_reset is None
            or self._world_reservation is None
            or self._participation_reset_state is None
            or self._world_frozen is not None
            or self._participation_committed is not None
            or "activation" in self._world_equal
        ):
            raise ValueError("initial participation requires an unactivated genuine reset")

    @env_guard
    def prepare_initial_participation(self, *, accepted: WorldAcceptedEpisode, intent: WorldOwnerReceipt) -> WorldRecord:
        """Stage an owner-issued pre-first-transition retirement without publishing it."""
        try:
            return self._prepare_initial_participation(accepted=accepted, intent=intent)
        except ValueError:
            raise  # Pure input refusals precede the guarded staging work below.
        except BaseException:
            self._invalidate_participation(self._participation_reset_state)
            raise

    def _prepare_initial_participation(self, *, accepted: WorldAcceptedEpisode, intent: WorldOwnerReceipt) -> WorldRecord:
        if self._participation_busy:
            raise ValueError("initial participation cannot reenter")
        self._initial_participation_window(accepted)
        proof = WorldReceiptIssuer.validate(intent, "initial_participation_intent", self._world_role_owners["population"])
        fields = proof.payload
        if set(fields) != {"accepted", "world_ids", "retired_world_ids", "population_revision"}:
            raise ValueError("initial participation intent requires exact fields")
        retired = fields["retired_world_ids"]
        if (
            fields["accepted"] is not accepted
            or type(fields["world_ids"]) is not tuple
            or fields["world_ids"] != self.world_ids
            or type(retired) is not tuple
            or any(type(key) is not str or not key for key in retired)
            or len(set(retired)) != len(retired)
            or tuple(key for key in self.world_ids if key in retired) != retired
        ):
            raise ValueError("initial participation intent identity or ordered subset disagrees")
        revision = exact_integer(fields["population_revision"], 0, "population revision")
        previous = self._participation_pending
        if previous is not None and previous["intent"] is not intent:
            raise ValueError("another initial participation intent is retained")
        reset_state, reset_record = self._participation_reset_state, self._world_reset
        assert reset_state is not None and reset_record is not None
        self._participation_busy = True
        try:
            if previous is not None:
                self._check_initial_preparation(previous)
                retained = previous["prepared"]
                if not isinstance(retained, WorldRecord):
                    raise ValueError("retained initial participation preparation is invalid")
                self._valid_record(retained, "prepared_initial_participation")
                return retained
            self._check_participation_state(reset_state)
            if self.global_tick != 0 or bool(self.step_counts.any()) or bool(self.dones.any()):
                self._quarantine_participation()
                raise ValueError("initial participation requires pristine reset activity and counts")
            observation = self._encode_observations().detach().clone()
            self._check_participation_state(reset_state)
            self._participation_reading(observation, width=self.observation_dim, dtype=torch.float32)
            if not same_value(observation, reset_record.observation):
                self._quarantine_participation()
                raise ValueError("initial participation reset observation changed")
            before = self._participation_state()
            # One genuine fixed-reset legal mask. Dones is read only at the builtin
            # builder's final clearing step, so derive retirement without a callback.
            legal = self._build_action_masks()
            self._check_participation_state(before)
            self._participation_reading(legal, width=self.action_dim, dtype=torch.bool)
            candidate_mask = legal.detach().clone()
            candidate_dones = torch.tensor([key in retired for key in self.world_ids], dtype=torch.bool, device=self.device)
            candidate_mask[candidate_dones] = False
            empty = ~candidate_dones & ~candidate_mask.any(dim=1)
            if bool(empty.any()):
                raise exhausted_mask(
                    self, candidate_mask, empty, phase="reset", message="initial participation leaves a live world without a legal action"
                )
            self._check_participation_state(before)
            self._initial_participation_window(accepted)
            candidate_state = owned_value(before)
            candidate_state["tensors"]["dones"] = candidate_dones.detach().clone()
            prepared = self._record(
                "prepared_initial_participation",
                {
                    "accepted": accepted,
                    "intent": intent,
                    "retired_world_ids": retired,
                    "observation": observation,
                    "action_masks": candidate_mask,
                },
            )
            self._participation_pending = {
                "prepared": prepared,
                "accepted": accepted,
                "intent": intent,
                "reset": self._world_reset,
                "reservation": self._world_reservation,
                "generation": self._world_generation,
                "revision": self._world_revision,
                "population_revision": revision,
                "retired": retired,
                "before": before,
                "candidate_state": candidate_state,
                "observation": observation,
                "mask": candidate_mask,
                "dones": candidate_dones,
            }
            return prepared
        except BaseException:
            self._invalidate_participation(self._participation_reset_state)
            raise
        finally:
            self._participation_busy = False

    def _check_initial_preparation(self, pending: Mapping[str, Any]) -> None:
        self._initial_participation_window(pending["accepted"])
        if (
            pending["reset"] is not self._world_reset
            or pending["reservation"] is not self._world_reservation
            or pending["generation"] != self._world_generation
            or pending["revision"] != self._world_revision
        ):
            raise ValueError("initial participation preparation is stale")
        self._check_participation_state(pending["before"])

    @env_guard
    def commit_initial_participation(self, *, prepared: WorldRecord, population_ready: WorldOwnerReceipt) -> WorldRecord:
        """Publish a single staged decision; every fallible operation precedes dones."""
        try:
            return self._commit_initial_participation(prepared=prepared, population_ready=population_ready)
        except ValueError:
            raise  # Exact input refusals leave existing healthy pending custody.
        except BaseException:
            pending = self._participation_pending
            if pending is not None:
                self._invalidate_participation(pending["before"])
            raise

    def _commit_initial_participation(self, *, prepared: WorldRecord, population_ready: WorldOwnerReceipt) -> WorldRecord:
        if self._participation_busy:
            raise ValueError("initial participation cannot reenter")
        self._valid_record(prepared, "prepared_initial_participation")
        pending = self._participation_pending
        if pending is None or pending["prepared"] is not prepared:
            raise ValueError("initial participation preparation is not pending")
        self._initial_participation_window(pending["accepted"])
        proof = WorldReceiptIssuer.validate(population_ready, "initial_participation_ready", self._world_role_owners["population"])
        fields = proof.payload
        if set(fields) != {"accepted", "intent", "prepared", "population_revision"}:
            raise ValueError("initial participation ready requires exact fields")
        exact_integer(fields["population_revision"], 0, "population revision")
        if (
            fields["accepted"] is not pending["accepted"]
            or fields["intent"] is not pending["intent"]
            or fields["prepared"] is not prepared
            or fields["population_revision"] != pending["population_revision"]
        ):
            raise ValueError("initial participation ready disagrees with retained preparation")
        self._participation_busy = True
        publishing = False
        try:
            self._check_initial_preparation(pending)
            observation = self._encode_observations()
            self._participation_reading(observation, width=self.observation_dim, dtype=torch.float32)
            if not same_value(observation, pending["observation"]):
                self._quarantine_participation()
                raise ValueError("initial participation physical observation changed")
            self._check_participation_state(pending["before"])
            self._check_initial_preparation(pending)
            self._participation_reading(pending["mask"], width=self.action_dim, dtype=torch.bool)
            if (
                bool(pending["mask"][pending["dones"]].any())
                or bool((~pending["dones"] & ~pending["mask"].any(dim=1)).any())
                or not same_value(pending["candidate_state"]["tensors"]["dones"], pending["dones"])
            ):
                raise ValueError("initial participation candidate changed")
            revision = self._world_revision + 1
            result = self._record(
                "initial_participation",
                {
                    "accepted": pending["accepted"],
                    "retired_world_ids": pending["retired"],
                    "observation": pending["observation"],
                    "action_masks": pending["mask"],
                },
            )
            committed = {
                "result": result,
                "accepted": pending["accepted"],
                "reset": pending["reset"],
                "generation": self._world_generation,
                "revision": revision,
                "retired": pending["dones"].detach().clone(),
                "state": pending["candidate_state"],
                "observation": pending["observation"],
            }
            candidate_dones = pending["dones"]
            self._check_initial_preparation(pending)
            # No property read, clone, issuer, callback or allocation after this cut.
            publishing = True
            self.dones = candidate_dones
            self._participation_committed = committed
            self._participation_pending = None
            self._world_revision = revision
            return result
        except BaseException:
            if publishing:
                self._quarantine_participation()
            else:
                self._invalidate_participation(pending["before"])
            raise
        finally:
            self._participation_busy = False

    def _check_participation_custody(self, committed: Mapping[str, Any], *, phase: str) -> None:
        if (
            phase not in ("active-awaiting-activation", "active", "boundary-pending", "closed-awaiting-release", "released-completed")
            or self._world_phase != phase
            or self._participation_failed
            or self._participation_pending is not None
            or self._participation_committed is not committed
            or committed["accepted"] is not self._world_accepted
            or committed["reset"] is not self._world_reset
            or committed["generation"] != self._world_generation
            or committed["revision"] != self._world_revision
        ):
            self._quarantine_participation()
            raise ValueError("initial participation lifecycle custody is stale or failed")
        self._valid_record(committed["result"], "initial_participation")

    def _check_committed_participation(self) -> None:
        committed = self._participation_committed
        if committed is None:
            return
        phase = self._world_phase
        previous_busy = self._participation_busy
        self._participation_busy = True
        try:
            self._check_participation_custody(committed, phase=phase)
            self._check_participation_state(committed["state"])
            retired = committed["retired"]
            if bool((~self.dones[retired]).any()) or bool(self.step_counts[retired].any()):
                self._quarantine_participation()
                raise ValueError("a sealed retired world cannot participate")
            observation = self._encode_observations()
            self._participation_reading(observation, width=self.observation_dim, dtype=torch.float32)
            self._check_participation_state(committed["state"])
            if not same_value(observation, committed["observation"]):
                self._quarantine_participation()
                raise ValueError("sealed current physical observation changed")
            # Encoding/state reads may return unchanged bytes after legitimate
            # abandonment. Physical equality never reinstates lifecycle authority.
            self._check_participation_custody(committed, phase=phase)
        finally:
            self._participation_busy = previous_busy

    def _advance_participation_witness(self, observation: torch.Tensor) -> None:
        committed = self._participation_committed
        if committed is not None:
            retired = committed["retired"]
            if bool((~self.dones[retired]).any()) or bool(self.step_counts[retired].any()):
                self._quarantine_participation()
                raise ValueError("a genuine step contradicted sealed retirement")
            state = self._participation_state()
            reading = observation.detach().clone()
            committed["state"], committed["observation"], committed["revision"] = state, reading, self._world_revision

    @env_guard
    def validate_initial_participation(
        self, *, accepted: WorldAcceptedEpisode, participation: WorldRecord, predecessor: torch.Tensor
    ) -> None:
        """Authenticate current sealed activity/physical reading before parent effects."""
        self._require_phase("active")
        self._validate_participation_reading(accepted=accepted, participation=participation, predecessor=predecessor)

    @env_guard
    def validate_initial_participation_reading(
        self, *, accepted: WorldAcceptedEpisode, participation: WorldRecord, predecessor: torch.Tensor
    ) -> None:
        """Validate retained observation custody for a query, without opening physics."""
        self._require_phase("active-awaiting-activation", "active", "closed-awaiting-release", "released-completed")
        self._validate_participation_reading(accepted=accepted, participation=participation, predecessor=predecessor)

    def _validate_participation_reading(
        self, *, accepted: WorldAcceptedEpisode, participation: WorldRecord, predecessor: torch.Tensor
    ) -> None:
        """Shared non-issuing read; public wrappers retain their fixed phase policies."""
        self._accepted(accepted)
        self._valid_record(participation, "initial_participation")
        committed = self._participation_committed
        if committed is None or committed["result"] is not participation or committed["accepted"] is not accepted:
            raise ValueError("initial participation requires the exact committed decision")
        self._participation_reading(predecessor, width=self.observation_dim, dtype=torch.float32)
        self._participation_busy = True
        try:
            self._check_committed_participation()
            if not same_value(committed["observation"], predecessor):
                raise ValueError("initial participation predecessor disagrees with current physical reading")
        finally:
            self._participation_busy = False

    @env_guard
    def activate_episode(
        self, *, accepted: WorldAcceptedEpisode, population_receipt: WorldOwnerReceipt, curiosity_receipt: WorldOwnerReceipt
    ) -> WorldRecord:
        self._require_phase("active-awaiting-activation", "active")
        self._accepted(accepted)
        self._check_committed_participation()
        for role, receipt in (("population", population_receipt), ("curiosity", curiosity_receipt)):
            WorldReceiptIssuer.validate(receipt, "activation", self._world_role_owners[role])
            if set(receipt.payload) != {"accepted"} or receipt.accepted is not accepted:
                raise ValueError("activation receipt identity disagrees")
        owners = (population_receipt.owner, curiosity_receipt.owner)
        if self._world_consumers is not None and any(a is not b for a, b in zip(owners, self._world_consumers, strict=True)):
            raise ValueError("episode consumers cannot change inside an ENV")
        # Initial participation has already validated its live rows. Manual sessions
        # that activate directly must satisfy the same first-decision contract.
        if self._world_phase == "active-awaiting-activation" and self._participation_committed is None:
            masks = self._build_action_masks()
            empty = ~self.dones & ~masks.any(dim=1)
            if bool(empty.any()):
                raise exhausted_mask(self, masks, empty, phase="reset", message="nonterminal reset has no legal action")
        result = self._equal_record(
            "activation", "activation", {"accepted": accepted, "population": population_receipt, "curiosity": curiosity_receipt}
        )
        self._world_consumers, self._world_phase = owners, "active"
        return result

    @contextmanager
    def episode_close_preflight(self) -> Iterator[None]:
        """Retire close capabilities issued by a refused joint preflight."""
        from townlet.exploration.rng_custody import process_rng_domain

        self._env_custody.check_process()
        with process_rng_domain().admission(lineage=None), self._env_custody.lock:
            if self._close_preflight is not None or self._env_custody.active is not None or self._env_custody.scope is not None:
                raise RuntimeError("nested episode close preflight")
            prior_manual = self._manual_close_prepared
            records: list[WorldRecord] = []
            self._close_preflight = records
            try:
                yield
            except BaseException:
                for record in records:
                    del self._world_records[id(record)]
                self._manual_close_prepared = prior_manual
                raise
            finally:
                self._close_preflight = None

    @env_guard
    def prepare_episode_close(
        self,
        *,
        accepted: WorldAcceptedEpisode,
        boundary_key: int,
        completion_content: Any,
        participated_world_ids: tuple[str, ...],
        dispositions: WorldOwnerReceipt,
    ) -> WorldRecord:
        self._require_phase("active", "closed-awaiting-release", "released-completed")
        self._accepted(accepted)
        self._check_committed_participation()
        if self._manual_session is not None and self._world_phase == "active":
            self._manual_session._check()
            self._manual_session._current(accepted)
        exact_integer(boundary_key, 0, "boundary key")
        participants = exact_world_ids(participated_world_ids)
        actual = {key for index, key in enumerate(self.world_ids) if int(self.step_counts[index]) > 0}
        if boundary_key != accepted.batch_episode or set(participants) != actual:
            raise ValueError("closure requires exactly the genuinely participated worlds")
        if self._world_consumers is None:
            raise ValueError("closure requires activated consumers")
        proof = WorldReceiptIssuer.validate(dispositions, "prepared_dispositions", self._world_consumers[1])
        if set(proof.payload) != {"accepted", "boundary_key", "completion_content", "participated_world_ids", "dispositions"}:
            raise ValueError("disposition receipt requires complete fields")
        exact_integer(proof.boundary_key, 0, "disposition boundary")
        expected = tuple((key, "completed" if key in actual else "retired_nonparticipating") for key in self.world_ids)
        if (
            proof.accepted is not accepted
            or proof.boundary_key != boundary_key
            or tuple(proof.participated_world_ids) != participants
            or not same_value(proof.completion_content, completion_content)
            or proof.dispositions != expected
        ):
            raise ValueError("committed dispositions disagree with the accepted episode")
        payload = {
            "accepted": accepted,
            "boundary_key": boundary_key,
            "completion_content": completion_content,
            "participated_world_ids": participants,
            "dispositions": dispositions,
            "revision": self._world_revision,
        }
        result = self._record("prepared_close", payload)
        if self._close_preflight is not None:
            self._close_preflight.append(result)
        if self._manual_session is not None:
            self._manual_close_prepared = result
        return result

    @env_guard
    def freeze_episode_close(self, prepared: WorldRecord) -> WorldRecord:
        if self._close_preflight is not None:
            raise ValueError("cannot freeze an uncommitted group preparation")
        self._require_phase("active", "boundary-pending", "closed-awaiting-release", "released-completed")
        self._check_committed_participation()
        self._valid_record(prepared, "prepared_close")
        self._accepted(prepared.accepted)
        if self._world_consumers is None:
            raise ValueError("closure requires activated consumers")
        proof = WorldReceiptIssuer.validate(prepared.dispositions, "prepared_dispositions", self._world_consumers[1])
        issuer = cast(WorldReceiptIssuer, proof._issuer)
        if issuer._provisional.get(id(proof)) is proof:
            raise ValueError("cannot freeze an uncommitted group preparation")
        if prepared.revision != self._world_revision or (self._world_frozen is not None and self._world_frozen is not prepared):
            raise ValueError("closure preparation is stale or another boundary is frozen")
        if self._world_frozen is prepared:
            return prepared
        self._world_frozen, self._world_phase = prepared, "boundary-pending"
        return prepared

    @env_guard
    def close_episode(self, prepared: WorldRecord, *, dispositions: WorldOwnerReceipt) -> WorldRecord:
        self._require_phase("boundary-pending", "closed-awaiting-release", "released-completed")
        self._check_committed_participation()
        self._valid_record(prepared, "prepared_close")
        if prepared is not self._world_frozen or prepared.revision != self._world_revision:
            raise ValueError("closure requires the frozen current preparation")
        WorldReceiptIssuer.validate(dispositions, "dispositions", self._world_role_owners["curiosity"])
        if not same_value(dispositions.payload, prepared.dispositions.payload):
            raise ValueError("committed bank disposition disagrees with prepared content")
        closure = self._equal_record("closure", "closure", {**prepared.payload, "dispositions": dispositions})
        if self._world_closure is not None:
            return closure
        accepted = prepared.accepted
        last = {
            "batch_episode": accepted.batch_episode,
            "world_ids": list(accepted.world_ids),
            "world_episode_seqs": list(accepted.world_episode_seqs),
            "completion_content": owned_value(prepared.completion_content),
            "participated_world_ids": list(prepared.participated_world_ids),
        }
        self._world_last_closed, self._world_saved_binding = last, world_binding(accepted.world_ids)
        self._world_closure, self._world_phase = closure, "closed-awaiting-release"
        return closure

    @env_guard
    def abandon_episode(self, *, accepted: WorldAcceptedEpisode, reason: str) -> WorldRecord:
        return self._abandon_episode(accepted=accepted, reason=reason)

    def _abandon_episode(self, *, accepted: WorldAcceptedEpisode, reason: str) -> WorldRecord:
        """ENV-owned cleanup also used beneath the original manual operation guard."""
        self._accepted(accepted)
        if reason == "runtime_failure" and accepted is self._world_accepted:
            # Fail-closed owner cleanup must work even while public entry is fenced.
            if self._participation_busy or self._participation_pending is not None or self._participation_failed:
                self._quarantine_participation()
                return self._equal_record("abandonment", "abandonment", {"accepted": accepted, "reason": reason})
        else:
            self._participation_ingress()
        if reason not in ("empty_participation", "runtime_failure"):
            raise ValueError("unknown episode abandonment reason")
        if self._world_phase == "quarantined":
            previous = self._world_equal.get("abandonment")
            if previous is None or previous.reason != reason:
                raise ValueError("different failed attempt cannot be retried")
            return previous
        self._require_phase("active", "active-awaiting-activation")
        if reason == "empty_participation":
            self._check_committed_participation()
            if bool((self.step_counts > 0).any()) or self._world_consumers is None:
                raise ValueError("empty abandonment requires activated empty owners")
            for owner in self._world_consumers:
                method = getattr(owner, "prepare_empty_episode_evidence", None)
                if not callable(method):
                    raise ValueError("owner lacks the required empty-episode proof")
                proof = self._env_custody.outcall("empty", method, owner=owner, accepted=accepted)
                evidence = WorldReceiptIssuer.validate(proof, "empty_episode", owner)
                if set(evidence.payload) != {"accepted", "participated_world_ids", "events"} or evidence.accepted is not accepted:
                    raise ValueError("empty-episode proof identity disagrees")
                if evidence.participated_world_ids or evidence.events:
                    raise ValueError("episode has participating owner state")
        result = self._equal_record("abandonment", "abandonment", {"accepted": accepted, "reason": reason})
        self._world_phase = "quarantined"
        return result

    @env_guard
    def checkpoint_world_state(
        self, *, kind: str, release: WorldRecord, retained_binding_batches: tuple[int, ...], initial: WorldRecord | None
    ) -> dict[str, Any]:
        self._require_release(release)
        self._participation_ingress()
        self._check_committed_participation()
        if not isinstance(retained_binding_batches, tuple):
            raise ValueError("retained history references require a tuple")
        for batch in retained_binding_batches:
            exact_integer(batch, 0, "retained batch")
        if tuple(sorted(set(retained_binding_batches))) != retained_binding_batches:
            raise ValueError("retained batch references must be sorted and unique")
        if kind == "INITIAL":
            self._require_phase("bootstrap-ready")
            self._valid_record(initial, "initial_snapshot")
            assert isinstance(initial, WorldRecord)
            if initial.release is not release or retained_binding_batches or any(self._world_cursors.values()) or self._world_bindings:
                raise ValueError("INITIAL requires pristine bootstrap and no accepted history")
        elif kind == "COMPLETED":
            self._require_phase("released-completed")
            if (
                initial is not None
                or self._world_last_closed is None
                or self._world_last_closed["batch_episode"] not in retained_binding_batches
            ):
                raise ValueError("completed snapshots require current closure provenance")
        else:
            raise ValueError("snapshot kind must be explicit INITIAL or COMPLETED")
        if any(batch not in self._world_bindings for batch in retained_binding_batches):
            raise ValueError("missing retained accepted-binding provenance")
        return {
            "schema": WORLD_LIFECYCLE_SCHEMA,
            "kind": kind,
            "next_batch_episode": release.next_batch_episode,
            "world_roster": self._world_roster.to_dict(),
            "manifest_digest": self._world_roster.manifest_digest,
            "roster_semantic_identity": self._world_roster.semantic_identity,
            "training_seed": self._world_seed,
            "execution_identity": self.semantic_execution_identity,
            "saved_lane_binding": owned_value(self._world_saved_binding),
            "destination_lane_binding": world_binding(self.world_ids),
            "accepted_episode_seqs": dict(self._world_cursors),
            "last_closed_episode": owned_value(self._world_last_closed),
            "completed_boundary_key": None if self._world_last_closed is None else self._world_last_closed["batch_episode"],
            "accepted_bindings": [owned_value(self._world_bindings[batch]) for batch in retained_binding_batches],
            "vfs_random_context": self._vfs_random_state(),
        }

    @env_guard
    def prepare_world_restore(
        self,
        *,
        kind: str,
        state: Mapping[str, Any],
        world_roster: WorldRosterDeclaration,
        destination_world_ids: tuple[str, ...],
        semantic_execution_identity: str,
    ) -> WorldRecord:
        self._require_phase("fresh-bound")
        if not isinstance(world_roster, WorldRosterDeclaration) or world_roster.to_dict() != self._world_roster.to_dict():
            raise ValueError("restore must preserve the original roster manifest")
        destination = exact_world_ids(destination_world_ids)
        if set(destination) != set(self.world_ids) or destination != self.world_ids:
            raise ValueError("restore destination must be the fresh ENV's actual binding")
        if semantic_execution_identity != self.semantic_execution_identity:
            raise ValueError("restore destination semantic identity disagrees")
        prepared = validate_world_snapshot(state, kind, world_roster, self._world_seed, semantic_execution_identity)
        # Validate saved producer order first, then explicitly project to this destination.
        context = VFSWorldContext(
            training_seed=self._world_seed,
            world_ids=destination,
            world_episode_seqs=tuple(prepared["accepted_episode_seqs"][world_id] for world_id in destination),
        )
        record = self._record(
            "prepared_restore",
            {
                "state": prepared,
                "destination_world_ids": destination,
                "destination_vfs_context": VFSRandomness(context=context).state(),
            },
        )
        self._env_custody._seal_prepared_restore(record)
        return record

    @env_guard
    def install_world_restore(self, *, prepared: WorldRecord, release: WorldRecord) -> WorldRecord:
        from townlet.environment.restore_attempt import consume_restore_route

        consume_restore_route(env=self, prepared=prepared, route="world")
        if self._world_restored is not None and self._world_restored == (prepared, release):
            self._require_phase("bootstrap-ready", "released-completed")
            assert self._world_release is not None
            return self._world_release
        self._require_phase("fresh-bound")
        self._valid_record(prepared, "prepared_restore")
        self._valid_record(release, "release")
        if release.release_kind != "restored" or release.restore is not prepared:
            raise ValueError("restore release does not name this preparation")
        state = prepared.state
        expected = VFSWorldContext(
            training_seed=self._world_seed,
            world_ids=self.world_ids,
            world_episode_seqs=tuple(state["accepted_episode_seqs"][world_id] for world_id in self.world_ids),
        )
        context = VFSRandomness.validate_state(prepared.destination_vfs_context, expected=expected)
        draws = VFSRandomness(context=context)
        self._world_phase = "restoring"
        try:
            self._world_generation += 1
            self._participation_pending = self._participation_committed = self._participation_reset_state = None
            self._participation_failed = False
            self._manual_close_prepared = None
            self._world_cursors = dict(state["accepted_episode_seqs"])
            self._world_bindings = {item["batch_episode"]: owned_value(item) for item in state["accepted_bindings"]}
            self._world_last_closed = owned_value(state["last_closed_episode"])
            self._world_saved_binding = owned_value(state["saved_lane_binding"])
            self.vfs_randomness = draws
            self._place_episode_layout(context)
            if state["kind"] == "INITIAL":
                installed = self._record("release", {"release_kind": "bootstrap", "next_batch_episode": state["next_batch_episode"]})
                self._world_bootstrap = installed
                phase = "bootstrap-ready"
            else:
                last = self._world_last_closed
                assert last is not None
                self._world_accepted = WorldAcceptedEpisode(
                    tuple(last["world_ids"]),
                    tuple(last["world_episode_seqs"]),
                    last["batch_episode"],
                    self,
                    self._world_generation,
                )
                self._world_closure = self._record("restored_closure", {"semantic_state": last})
                installed = self._record("release", {"release_kind": "completed", "next_batch_episode": state["next_batch_episode"]})
                phase = "released-completed"
            self._world_release = installed
            self._world_restored = (prepared, release)
            self._world_phase = phase
            return installed
        except BaseException:
            self._world_phase = "quarantined"
            raise
