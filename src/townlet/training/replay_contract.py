"""Owned replay transport, independent of storage and sampling implementations.

Constructors detach/clone tensors and copy receipt arrays; producer mutations
cannot rewrite history. Frozen fields prevent rebinding, not tensor mutation:
consumers own their transport and must not mutate it while a learner uses it.
No missing-mask inference is performed here. Explicitly unconstrained adapters
must supply their declared all-legal mask; constrained old history is archival.
"""

import sys
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, fields, replace
from functools import wraps
from os import getpid
from threading import RLock, current_thread
from typing import Any, Concatenate, Literal, NoReturn, cast
from weakref import ReferenceType, WeakKeyDictionary, ref

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from townlet.exploration import rng_custody
from townlet.exploration.rng_custody import RNGAdmission, RNGCurrentToken, RNGOperation, RNGParticipant, process_rng_domain


class HistoricalLegalityUnavailable(ValueError):  # noqa: N818 - approved public interface
    """Unknown historical legality belongs in the approved archive, not replay."""


class PreparedReplay:
    """Identity-only publication capability; material stays with its issuer."""

    __slots__ = ("__weakref__",)

    def __new__(cls) -> NoReturn:
        raise TypeError("Prepared replay capabilities are issued by their owner")

    def __init__(self) -> None:
        raise TypeError("Prepared replay capabilities cannot be reinitialized")

    def __reduce__(self) -> NoReturn:
        raise TypeError("Prepared replay capabilities cannot be copied or serialized")


class StagedReplayData:
    """Opaque owned data; installation requires separate live parent authority."""

    __slots__ = ("__weakref__",)

    def __new__(cls) -> NoReturn:
        raise TypeError("Native replay data is issued by its receiving owner")

    def __init__(self) -> None:
        raise TypeError("Native replay data cannot be reinitialized")

    def __reduce__(self) -> NoReturn:
        raise TypeError("Native replay data cannot be copied or serialized")


@dataclass(frozen=True)
class _NativeReplayData:
    revision: int
    configuration: tuple[int, torch.device]
    parent: ReferenceType[object]
    pid: int
    thread: object
    payload: object


class _ReplayPrefixStopError(Exception):
    """Internal planning stop; never a validation or publication result."""


def _archive_clone_stable(value: object, active: set[int]) -> bool:
    """Certify an ordinary clone graph without invoking its clone protocols."""
    value_type = type(value)
    if any(value_type is scalar for scalar in (type(None), bool, int, float, str, bytes)):
        return True
    if value_type is Tensor:
        # Exact native tensors can still carry per-instance detach overrides.
        # Base access avoids user lookup; any instance state makes this opaque.
        try:
            attributes = object.__getattribute__(value, "__dict__")
        except (AttributeError, TypeError):
            return False
        return type(attributes) is dict and not attributes
    if value_type is np.ndarray:
        dtype = cast(npt.NDArray[Any], value).dtype
        return not dtype.hasobject and dtype.kind in "biufc"
    if not any(value_type is container for container in (dict, list, tuple)):
        return False  # Includes OrderedDict, Mapping views and all subclasses.
    identity = id(value)
    if identity in active:
        return False
    active.add(identity)
    try:
        if value_type is dict:
            return all(
                _archive_clone_stable(key, active) and _archive_clone_stable(item, active)
                for key, item in cast(dict[object, object], value).items()
            )
        return all(_archive_clone_stable(item, active) for item in cast(list[object] | tuple[object, ...], value))
    finally:
        active.remove(identity)


class ReplayPrefix:
    """Run real validation, or record its possible effects without value work."""

    def __init__(self, *, planning: bool) -> None:
        self.planning = planning
        self.values: list[object] = []
        self.unknown = False
        self.complete = False

    def scalar(self, value: object, parse: Callable[[Any], Any]) -> Any:
        if self.planning and type(value) not in (int, float, bool, str, bytes, type(None)):
            self.values.append(value)
            self.unknown = isinstance(value, int | float | str)
            raise _ReplayPrefixStopError
        return parse(value)

    def opaque(self, value: object) -> None:
        if self.planning and type(value) not in (int, float, bool, str, bytes, type(None)):
            self.values.append(value)
            self.unknown = True
            raise _ReplayPrefixStopError

    def keys(self, record: Mapping[Any, object], expected: set[str] | frozenset[str]) -> None:
        if self.planning:
            keys = tuple(record)
            if any(type(key) not in (int, float, bool, str, bytes, type(None)) for key in keys):
                self.values.extend(keys)
                # An ordinary unexpected key proves refusal even if opaque keys
                # still require protected comparison or diagnostic rendering.
                unexpected = any(type(key) in (int, float, bool, str, bytes, type(None)) and key not in expected for key in keys)
                self.unknown = len(keys) == len(expected) and not unexpected
                raise _ReplayPrefixStopError

    def require(self, check: Callable[[], bool], message: str, values: tuple[object, ...]) -> None:
        self.values.extend(values)
        if not self.planning and not check():
            raise ValueError(message)

    def masks(self, masks: Tensor, dones: Tensor, *, action_dim: int) -> None:
        _successor_mask_metadata(masks, dones, action_dim=action_dim)
        self.require(lambda: not bool(((~dones) & ~masks.any(dim=-1)).any()), "nonterminal successor has no legal action", (masks, dones))

    def tensor(self, value: Tensor) -> Tensor:
        self.values.append(value)
        if self.planning:
            return value  # Metadata view only; no planned DTO escapes.
        return value.detach().clone()

    def archive(self, record: object, restore: Callable[[], Any]) -> Any:
        if not self.planning:
            return restore()
        from townlet.training.historical_checkpoint import APPROVAL_REFERENCE, REWARD_SEMANTICS

        if not isinstance(record, Mapping):
            raise _ReplayPrefixStopError
        keys = {"source_formats", "original_state", "source_digest", "archived_row_count", "reward_semantics", "approval_reference"}
        self.keys(record, keys)
        if set(record) != keys:
            raise _ReplayPrefixStopError
        clone_inputs = (record["source_formats"], record["original_state"])
        self.values.extend(clone_inputs)
        # Either entire clone graph can affect later metadata before validation.
        # Opaque cloning preserves possible continuation, never runtime refusal.
        if not all(_archive_clone_stable(value, set()) for value in clone_inputs):
            self.unknown = True
            raise _ReplayPrefixStopError
        for field, expected in (("reward_semantics", REWARD_SEMANTICS), ("approval_reference", APPROVAL_REFERENCE)):
            value = record[field]
            self.opaque(value)
            if value != expected:
                raise _ReplayPrefixStopError
        # State validation can succeed after the required copies; no value prediction.
        count = record["archived_row_count"]
        if type(count) is not int or count < 0:
            raise _ReplayPrefixStopError
        state = clone_inputs[1]
        if isinstance(state, Mapping):
            # _clone consumes items, normalizing Mapping inputs while cloning
            # their keys and values. Only exact string keys preserve this view;
            # nonplain keys could clone into or overwrite a metadata field.
            items = tuple(state.items())
            if all(type(key) is str for key, _ in items):
                metadata = dict(items)
                kind = metadata.get("replay_kind")
                count_fields = {"standard": "size", "prioritized": "size_current", "sequential": "num_transitions"}
                if type(kind) is str and kind in count_fields:
                    declared = metadata.get(count_fields[kind])
                    # Successful _validate_archive_state returns this declared
                    # exact integer unchanged. Earlier validation may refuse,
                    # but cannot make a mismatch reach the digest or later rows.
                    # Subclass metadata may change in _clone: keep it unknown.
                    if type(declared) is int and declared != count:
                        raise _ReplayPrefixStopError
        digest = record["source_digest"]
        self.opaque(digest)
        if type(digest) is not str:
            raise _ReplayPrefixStopError

    def finish(self) -> None:
        if self.planning:
            self.complete = True
            raise _ReplayPrefixStopError


def _cpu_archive_data(value: object, active: set[int]) -> bool:
    """Inspect canonical CPU data without invoking payload-defined Python methods."""
    if value is None or any(type(value) is kind for kind in (str, bytes, bytearray, bool, int, float)):
        return True
    if type(value) is Tensor:
        return not vars(value) and value.device.type == "cpu" and value.layout == torch.strided and not value.is_quantized
    if type(value) is np.ndarray:
        return value.dtype.fields is None and value.dtype.metadata is None and not value.dtype.hasobject
    if any(
        type(value) is scalar
        for scalar in (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
            np.bool_,
            np.float16,
            np.float32,
            np.float64,
        )
    ):
        return True
    if not any(type(value) is kind for kind in (tuple, list, dict, OrderedDict)) or id(value) in active:
        return False
    if type(value) is OrderedDict and vars(value):
        return False
    active.add(id(value))
    try:
        if type(value) is dict or type(value) is OrderedDict:
            # Builtin dict inspection does not dispatch through archive keys.
            return all(
                any(type(key) is kind for kind in (str, int, bool, bytes)) and _cpu_archive_data(item, active)
                for key, item in dict.items(value)
            )
        return all(_cpu_archive_data(item, active) for item in cast("tuple[object, ...] | list[object]", value))
    finally:
        active.remove(id(value))


def _ordinary_serializer_cpu_only(owner: "ReplayCustody") -> bool | None:
    """Return the location profile of the audited ordinary serializer, or decline it."""
    # An active Torch dispatch or function mode can intercept even exact native tensors.
    if torch._C._len_torch_dispatch_stack() or torch._C._len_torch_function_stack():
        return None
    data = vars(owner)
    flat = sys.modules.get("townlet.training.replay_buffer")
    per = sys.modules.get("townlet.training.prioritized_replay_buffer")
    if flat is not None and type(owner) is vars(flat).get("ReplayBuffer"):
        storage = vars(flat)["_STORAGE_FIELDS"]
        if type(data["size"]) is not int or type(data["has_wrapped"]) is not bool:
            return None
    elif per is not None and type(owner) is vars(per).get("PrioritizedReplayBuffer"):
        storage = vars(per)["_STORAGE_FIELDS"]
        if any(type(data[key]) is not int for key in ("size_current", "next_unit_id")):
            return None
        if any(
            not any(type(data[key]) is t for t in (int, float, np.float32, np.float64))
            for key in ("alpha", "beta", "beta_initial", "max_priority")
        ):
            return None
        if type(data["beta_annealing"]) is not bool:
            return None
        if any(
            type(data[key]) is not np.ndarray or data[key].dtype.metadata is not None or data[key].dtype != dtype
            for key, dtype in (("priorities", np.float32), ("unit_ids", np.int64))
        ):
            return None
        sampler = data["_sampler"]
        if type(sampler) is not vars(per)["_SamplerConfiguration"]:
            return None
        if any(type(object.__getattribute__(sampler, key)) is not str for key in ("origin", "mode", "objective_unit", "weight_rule")):
            return None
        rng = object.__getattribute__(sampler, "rng")
        if rng is not None and (
            type(rng) is not np.random.Generator or not any(type(rng.bit_generator) is t for t in vars(per)["_BIT_GENERATORS"].values())
        ):
            return None
    else:
        return None
    if any(type(data[key]) is not int for key in ("capacity", "position")) or type(data["legality_mode"]) is not str:
        return None
    if data["action_dim"] is not None and type(data["action_dim"]) is not int:
        return None
    cpu_only = True
    for name in storage:
        value = data[name]
        if value is None:
            continue
        if type(value) is not Tensor or vars(value) or value.layout != torch.strided or value.is_quantized or value.requires_grad:
            return None
        if value.device.type == "cuda":
            cpu_only = False
        elif value.device.type != "cpu":
            return None
    archives = data["_historical_archives"]
    if type(archives) is not tuple:
        return None
    if archives:
        if not cpu_only:
            return None
        from townlet.training.historical_checkpoint import HistoricalReplayArchive

        for archive in archives:
            if type(archive) is not HistoricalReplayArchive:
                return None
            if not all(_cpu_archive_data(object.__getattribute__(archive, field.name), set()) for field in fields(HistoricalReplayArchive)):
                return None
    return cpu_only


class ReplayCustody:
    """One process lease before one replay owner's mutation exclusion."""

    device: torch.device
    capacity: int
    action_dim: int | None
    actions: Tensor | None
    observations: Tensor | None
    legality_recorded: Tensor | None
    _local_cuda_contracts: Mapping[str, str]
    _historical_archives: tuple[object, ...]

    def _init_custody(self, device: torch.device) -> None:
        # Current full-member consumers migrate in their own producer packets.
        if not isinstance(device, torch.device) or device.type not in ("cpu", "cuda"):
            raise ValueError("replay custody requires an explicit CPU or CUDA torch.device")
        devices: tuple[int, ...] = ()
        if device.type == "cuda":
            index = device.index
            if type(index) is not int or index < 0:
                raise ValueError("CUDA replay custody requires an explicit initialized device index")
            devices = (index,)
        self._initialize_custody(device, devices)

    def _init_device_custody(self, device: torch.device) -> None:
        self._initialize_custody(device, ())

    def _initialize_custody(self, device: torch.device, cuda_devices: tuple[int, ...]) -> None:
        if not isinstance(device, torch.device) or device.type not in ("cpu", "cuda"):
            raise ValueError("replay custody requires an explicit CPU or CUDA torch.device")
        self._replay_lock = RLock()
        self._replay_revision = 0
        self._replay_healthy = True
        self._replay_scope: tuple[object, torch.device | None, str] | None = None
        self._replay_prepared: WeakKeyDictionary[PreparedReplay, tuple[int, RNGCurrentToken, object]] = WeakKeyDictionary()
        self._replay_native_data: WeakKeyDictionary[StagedReplayData, _NativeReplayData] = WeakKeyDictionary()
        self._replay_participant = process_rng_domain().register(
            owner=self, cuda_devices=cuda_devices, entrypoints=frozenset({"sample", "prepare", "install"})
        )

    @property
    def rng_participant(self) -> RNGParticipant:
        return self._replay_participant

    def _check_custody(self) -> None:
        if not self._replay_healthy:
            raise RuntimeError("Replay owner is quarantined after uncertain publication")

    @contextmanager
    def _owner_operation(self, *, mutation: bool) -> Iterator[None]:
        with self._replay_lock:
            self._check_custody()
            if self._replay_scope is not None:
                raise RuntimeError("Unrelated replay lifecycle reentry")
            if mutation:
                self._replay_revision += 1
            yield

    @contextmanager
    def _domain_operation(self, kind: str, lineage: RNGOperation | None) -> Iterator[RNGOperation]:
        with process_rng_domain().operation(participant=self._replay_participant, operation_kind=kind, lineage=lineage) as lease:
            yield lease

    @property
    def _effective_replay_device(self) -> torch.device:
        if self._replay_scope is None or self._replay_scope[0] is not current_thread() or self._replay_scope[1] is None:
            raise RuntimeError("Replay allocation was not included in this invocation plan")
        return self._replay_scope[1]

    def _replay_inventory(
        self, route: str, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        raise NotImplementedError("Device producer must supply its source-owned inventory")

    def _replay_children(self, value: object) -> tuple[object, ...]:
        if isinstance(value, Mapping):
            return tuple(item for pair in value.items() for item in pair)
        if type(value) in (tuple, list) and isinstance(value, (tuple, list)):
            return tuple(value)
        return ()

    @staticmethod
    def _replay_argument(args: tuple[object, ...], kwargs: Mapping[str, object], index: int, name: str) -> object:
        if len(args) > index:
            return args[index]
        return kwargs.get(name)

    def _push_action_dim(self, actions: Tensor, width: int | None, *, size: int, prefix: ReplayPrefix) -> int | None:
        action_dim = self.action_dim
        prefix.opaque(action_dim)
        if width is not None:
            if action_dim is not None and width != action_dim:
                raise ValueError("successor action width differs from current buffer action vocabulary")
            action_dim = width
            prefix.require(lambda: not bool((actions >= width).any()), "actions outside the declared action vocabulary", (actions,))
            if self.actions is not None:
                existing = self.actions
                prefix.require(
                    lambda: not bool((existing[:size] >= width).any()),
                    "existing unconstrained actions exceed the supplied action vocabulary",
                    (existing,),
                )
        return action_dim

    def _push_inventory(
        self, route: str, args: tuple[object, ...], kwargs: Mapping[str, object], retained: tuple[object, ...], *, size: int
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        arguments = cast(
            tuple[Any, ...],
            tuple(
                self._replay_argument(args, kwargs, i, name)
                for i, name in enumerate(("observations", "actions", "rewards", "next_observations", "dones"))
            ),
        )
        observations, actions, rewards, _, dones = arguments
        masks = self._replay_argument(args, kwargs, 5, "next_action_masks")
        prefix = ReplayPrefix(planning=True)
        width = self.action_dim
        try:
            if route == "push_recorded":
                if not isinstance(masks, Tensor) or masks.ndim != 2:
                    raise _ReplayPrefixStopError
                width = masks.shape[1]
                prefix.masks(masks, dones, action_dim=width)
            elif width is not None:
                prefix.opaque(width)
                prefix.values.append(dones)  # Public adapter allocates ones before validating transitions.
            batch = self._validate_push(*arguments, prefix=prefix)
            if route == "push_recorded":
                prefix.masks(cast(Tensor, masks), dones, action_dim=cast(int, width))
            self._push_action_dim(actions, width, size=size, prefix=prefix)
            if batch:
                self._push_commit_metadata(batch, prefix=prefix)
        except (_ReplayPrefixStopError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
            if prefix.unknown:
                return self.device, (*prefix.values, *arguments, *retained)
            return None, tuple(prefix.values)
        if not batch:
            return None, tuple(prefix.values)
        values = (*arguments, masks, *(getattr(rewards, name) for name in ("extrinsic", "intrinsic", "shaping")))
        return self.device, (*prefix.values, *values, *retained)

    def _push_commit_metadata(self, batch: int, *, prefix: ReplayPrefix) -> object:
        return None

    def _validate_push(
        self, observations: Tensor, actions: Tensor, rewards: Any, next_observations: Tensor, dones: Tensor, *, prefix: ReplayPrefix
    ) -> int:
        raise NotImplementedError("Producer must supply its ordered transition validation")

    def _serialized_validation(self, state: Mapping[str, Any], *, expected_obs_dim: int | None, prefix: ReplayPrefix) -> object:
        raise NotImplementedError("Producer must supply its ordered transport validation")

    def _transport_inventory(
        self, state: object, route: str, expected_obs_dim: object, *, count_field: str
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        prefix = ReplayPrefix(planning=True)
        try:
            self._serialized_validation(cast(Any, state), expected_obs_dim=cast(Any, expected_obs_dim), prefix=prefix)
        except (_ReplayPrefixStopError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
            pass
        values: tuple[object, ...] = tuple(prefix.values)
        if prefix.unknown:
            values = (*values, state)
        if route != "prepare_serialized" or not (prefix.complete or prefix.unknown):
            return None, values
        values = (*values, self._historical_archives)
        if isinstance(state, Mapping):
            version, count = state.get("format_version"), state.get(count_field)
            if (type(version) is not int or version != 4) and (prefix.unknown or (type(count) is int and count > 0)):
                return self.device, values
        return None, values

    def _sample_inventory(
        self,
        route: str,
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
        retained: tuple[object, ...],
        *,
        size: int,
        mode: str,
        with_replacement: bool,
        strict: bool,
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        count: object
        if route == "sample_batch":
            request = self._replay_argument(args, kwargs, 0, "request")
            if not isinstance(request, ReplayRequest):
                return None, ()
            if (request.sequence_mode, request.sequence_objective, request.sequence_length) != (
                "feedforward",
                "transition",
                1,
            ) or request.sampling_mode != mode:
                return None, ()
            if self.action_dim is None or self.legality_recorded is None:
                return None, ()
            count = request.batch_size
            if size < request.min_transitions or size == 0 or (not with_replacement and count > size):
                return None, (self.legality_recorded,)
        else:
            count = self._replay_argument(args, kwargs, 0, "batch_size")
        if strict:
            if type(count) is not int or count < 0:
                return None, ()
        elif not isinstance(count, (int, np.integer)) or isinstance(count, (bool, np.bool_)) or count <= 0:
            return None, ()
        if self.observations is None or (not with_replacement and count > size):
            return None, ()
        return self.device, retained

    def _completion_devices(self, sources: tuple[int, ...], device: torch.device | None) -> tuple[int, ...]:
        if device is not None and device.type == "cuda":
            index = device.index
            if type(index) is not int:
                raise ValueError("Replay effective CUDA device is not concrete")
            return tuple(sorted({*sources, index}))
        return sources

    def _collect_replay_cuda_devices(self, value: object, result: set[int]) -> None:
        if isinstance(value, Tensor):
            if value.device.type == "cuda":
                index = value.device.index
                if type(index) is not int or index < 0:
                    raise ValueError("Retained replay CUDA tensors require concrete device metadata")
                result.add(index)
            return
        for child in self._replay_children(value):
            self._collect_replay_cuda_devices(child, result)

    def _replay_cuda_devices(self, values: tuple[object, ...]) -> tuple[int, ...]:
        # A self-recursive closure also retains the registered owner until a
        # later cyclic collection, which can invalidate an unrelated preparation.
        result: set[int] = set()
        for value in values:
            self._collect_replay_cuda_devices(value, result)
        return tuple(sorted(result))

    def _flat_install_inventory(self, candidate: object, archives: tuple[object, ...]) -> tuple[torch.device | None, tuple[object, ...]]:
        if type(candidate) is not PreparedReplay or candidate not in self._replay_prepared:
            return None, ()
        # Installation reads the selected storage and merges retained archives before replacing live rows.
        return None, (self._prepared_payload(candidate), archives)

    def _device_plan(
        self, route: str, args: tuple[object, ...], kwargs: Mapping[str, object], *, admitted: bool
    ) -> tuple[torch.device | None, tuple[int, ...]]:
        device, values = self._replay_inventory(route, args, kwargs)
        if admitted and route != "load_prepared":
            values = (
                *values,
                *(record[2] for record in self._replay_prepared.values()),
                *(record.payload for record in self._replay_native_data.values()),
            )
        return device, self._replay_cuda_devices(values)

    def _quarantine_replay(self) -> None:
        self._replay_healthy = False
        self._replay_revision += 1

    @contextmanager
    def _serialization_exclusion(self) -> Iterator[None]:
        """Reject unclassified serializer inputs before inspecting device metadata after poison."""
        domain = process_rng_domain()
        flat = sys.modules.get("townlet.training.replay_buffer")
        per = sys.modules.get("townlet.training.prioritized_replay_buffer")
        ordinary_owner = False
        if (flat is not None and type(self) is vars(flat).get("ReplayBuffer")) or (
            per is not None and type(self) is vars(per).get("PrioritizedReplayBuffer")
        ):
            data = vars(self)
            ordinary_owner = (
                type(data) is dict and all(type(key) is str for key in data) and all(not callable(value) for value in data.values())
            )
        if not ordinary_owner:
            with domain._serialization_health() as healthy:
                if not healthy:
                    raise RuntimeError("Post-poison serialization requires an exact ordinary replay owner")
                yield
            return
        with self._owner_operation(mutation=False):
            if _ordinary_serializer_cpu_only(self) is True:
                # Holding owner exclusion keeps the inner inventory on its CPU-only branch.
                yield
                return
        with domain._serialization_health() as healthy:
            if not healthy:
                # Hold the same owner from classification through the final copy. READY
                # permission and device completion are still checked by the local CUDA gate.
                with self._owner_operation(mutation=False):
                    if _ordinary_serializer_cpu_only(self) is None:
                        raise RuntimeError("Post-poison replay serialization requires ordinary owned data")
                    yield
            else:
                yield

    @contextmanager
    def _local_operation(self, route: str, args: tuple[object, ...], kwargs: Mapping[str, object], *, mutation: bool) -> Iterator[None]:
        effective: torch.device | None
        if self._replay_scope is not None and self._replay_scope[0] is current_thread():
            raise RuntimeError("Unrelated replay lifecycle reentry")
        while True:
            with self._owner_operation(mutation=False):
                device, sources = self._device_plan(route, args, kwargs, admitted=False)
                if not sources and (device is None or device.type == "cpu"):
                    if mutation:
                        self._replay_revision += 1
                    self._replay_scope = (current_thread(), device, route)
                    try:
                        yield
                    finally:
                        self._replay_scope = None
                    return
            contract = getattr(rng_custody, self._local_cuda_contracts[route])
            with process_rng_domain().local_cuda_access(participant=self._replay_participant, contract=contract) as gate:
                if device is not None and device.type == "cuda":
                    effective = torch.device("cuda", gate.resolve_cuda(device=device))
                else:
                    effective = device
                for index in sources:
                    gate.resolve_cuda(device=torch.device("cuda", index))
                with self._owner_operation(mutation=False):
                    selected, actual = self._device_plan(route, args, kwargs, admitted=False)
                    if selected != device:
                        continue
                    devices = self._completion_devices(actual, effective)
                    self._replay_scope = (current_thread(), effective, route)
                    try:
                        with gate.complete(cuda_devices=devices):
                            if mutation:
                                self._replay_revision += 1
                            yield
                    finally:
                        if gate.completion_failed():
                            self._quarantine_replay()
                        self._replay_scope = None
                    return

    def _admitted_device_plan(
        self, gate: RNGAdmission, route: str, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[torch.device | None, tuple[int, ...], RNGCurrentToken | None]:
        token = None
        if route == "load_prepared":
            candidate = self._replay_argument(args, kwargs, 0, "candidate")
            if type(candidate) is PreparedReplay and candidate in self._replay_prepared:
                revision, token, _ = self._replay_prepared[candidate]
                if revision != self._replay_revision or process_rng_domain()._install_token_stale(
                    gate=gate, participant=self._replay_participant, token=token
                ):
                    return None, (), None
        device, sources = self._device_plan(route, args, kwargs, admitted=True)
        return device, sources, token

    @contextmanager
    def _device_operation(
        self, kind: str, lineage: RNGOperation | None, route: str, args: tuple[object, ...], kwargs: Mapping[str, object], *, mutation: bool
    ) -> Iterator[RNGOperation]:
        effective: torch.device | None
        if self._replay_scope is not None and self._replay_scope[0] is current_thread():
            raise RuntimeError("Unrelated replay lifecycle reentry")
        domain = process_rng_domain()
        with domain.admission(lineage=lineage) as gate:
            while True:
                with self._owner_operation(mutation=False):
                    device, sources, _ = self._admitted_device_plan(gate, route, args, kwargs)
                if device is not None and device.type == "cuda":
                    effective = torch.device("cuda", gate.resolve_cuda(device=device))
                else:
                    effective = device
                for index in sources:
                    gate.resolve_cuda(device=torch.device("cuda", index))
                with self._owner_operation(mutation=False):
                    selected, actual, install_token = self._admitted_device_plan(gate, route, args, kwargs)
                    if selected != device:
                        continue
                    devices = self._completion_devices(actual, effective)
                    if lineage is None:
                        gate.enroll(participant=self._replay_participant, cuda_devices=devices)
                    invocation = domain.device_invocation(
                        participant=self._replay_participant, operation_kind=kind, lineage=lineage, cuda_devices=devices
                    )
                    if lineage is None and devices and install_token is not None:
                        domain._guard_released_install(invocation, install_token)
                    entered = False
                    try:
                        with ExitStack() as work:
                            try:
                                lease = work.enter_context(invocation)
                            except ValueError as error:
                                if lineage is not None:
                                    raise RuntimeError("CUDA replay requires idle preflight for its requested inventory") from error
                                raise
                            entered = True
                            self._replay_scope = (current_thread(), effective, route)
                            if mutation:
                                self._replay_revision += 1
                            yield lease
                    finally:
                        if entered and invocation.completion_failed():
                            self._quarantine_replay()
                        self._replay_scope = None
                    return

    @contextmanager
    def cuda_preflight(self, *, anticipated_devices: tuple[torch.device, ...]) -> Iterator[None]:
        with replay_cuda_preflight(owners=(self,), anticipated_devices=anticipated_devices):
            yield

    def _issue_replay(self, payload: object, lease: RNGOperation) -> PreparedReplay:
        handle = object.__new__(PreparedReplay)
        token = process_rng_domain().current_token(participant=self._replay_participant, operation=lease)
        self._replay_prepared[handle] = (self._replay_revision, token, payload)
        return handle

    def _issue_native_replay_data(self, payload: object, *, parent_plan: object) -> StagedReplayData:
        from townlet.population.vectorized import validate_native_population_data

        validate_native_population_data(plan=parent_plan, owner=self)
        handle = object.__new__(StagedReplayData)
        self._replay_native_data[handle] = _NativeReplayData(
            self._replay_revision, (self.capacity, self.device), ref(parent_plan), getpid(), current_thread(), payload
        )
        return handle

    def _native_replay_payload(self, data: object, *, parent_plan: object) -> object:
        from townlet.population.vectorized import validate_native_population_data

        self._check_custody()
        if type(data) is not StagedReplayData or data not in self._replay_native_data:
            raise ValueError("Native replay data is foreign, fabricated or consumed")
        record = self._replay_native_data[data]
        if record.pid != getpid() or record.thread is not current_thread():
            raise ValueError("Native replay data belongs to another process or thread")
        if record.parent() is not parent_plan:
            raise ValueError("Native replay data belongs to another parent plan")
        if record.revision != self._replay_revision or record.configuration != (self.capacity, self.device):
            raise ValueError("Native replay receiving owner changed after staging")
        validate_native_population_data(plan=parent_plan, owner=self)
        return record.payload

    def _publish_native_replay_data(self, data: StagedReplayData, publish: Callable[[], None]) -> None:
        # Consumption precedes any assignment: partial publication is terminal,
        # never an apparently reusable data record after a failed callback.
        del self._replay_native_data[data]
        try:
            publish()
        except BaseException:
            self._quarantine_replay()
            raise
        self._replay_revision += 1

    def _prepared_payload(self, handle: object) -> object:
        if not isinstance(handle, PreparedReplay) or handle not in self._replay_prepared:
            raise ValueError("Prepared replay is foreign, fabricated or already consumed")
        return self._replay_prepared[handle][2]

    def _validate_replay(self, handle: PreparedReplay, lease: RNGOperation) -> None:
        recorded = self._replay_prepared.get(handle)
        if recorded is None:
            raise ValueError("Prepared replay is foreign, fabricated or already consumed")
        revision, token, _ = recorded
        if revision != self._replay_revision:
            raise ValueError("Prepared replay destination changed")
        process_rng_domain().validate_current(token=token, operation=lease)

    def _publish_replay(self, handle: PreparedReplay, publish: Callable[[], None]) -> None:
        try:
            publish()
        except BaseException:
            self._replay_healthy = False
            self._replay_revision += 1
            raise
        del self._replay_prepared[handle]
        self._replay_revision += 1


def _required_lineage(arguments: Mapping[str, object]) -> RNGOperation | None:
    try:
        lineage = arguments["lineage"]
    except KeyError:
        raise TypeError("Missing required keyword-only argument: 'lineage'") from None
    if lineage is not None and not isinstance(lineage, RNGOperation):
        raise ValueError("RNG operation lineage is foreign or expired")
    return lineage


@contextmanager
def replay_cuda_preflight(*, owners: tuple[ReplayCustody, ...], anticipated_devices: tuple[torch.device, ...]) -> Iterator[None]:
    if type(owners) is not tuple or not all(isinstance(owner, ReplayCustody) for owner in owners):
        raise ValueError("Replay preflight requires a tuple of replay owners")
    if type(anticipated_devices) is not tuple or not all(
        isinstance(device, torch.device) and device.type in ("cpu", "cuda") for device in anticipated_devices
    ):
        raise ValueError("Replay preflight requires explicit CPU/CUDA device metadata")
    pinned = tuple(sorted({id(owner): owner for owner in owners}.values(), key=id))
    with process_rng_domain().admission(lineage=None) as gate:
        for owner in pinned:
            gate.enroll(participant=owner.rng_participant, cuda_devices=())
        # Check all source inventories before a requested selector can initialize CUDA.
        # Resolution runs outside owner locks; the locked pass below rechecks the
        # actual material before publishing the union for the preflight body.
        for owner in pinned:
            with owner._owner_operation(mutation=False):
                owner._device_plan("preflight", (), {}, admitted=True)
        resolved = {
            gate.resolve_cuda(device=device)
            for device in (*anticipated_devices, *(owner.device for owner in pinned))
            if device.type == "cuda"
        }
        with ExitStack() as locks:
            for owner in pinned:
                locks.enter_context(owner._owner_operation(mutation=False))
            for owner in pinned:
                _, sources = owner._device_plan("preflight", (), {}, admitted=True)
                gate.enroll(participant=owner.rng_participant, cuda_devices=tuple(sorted({*resolved, *sources})))
            yield


def replay_local[Owner: ReplayCustody, Result, **Arguments](
    *, mutation: bool, ordinary_serialization: bool
) -> Callable[[Callable[Concatenate[Owner, Arguments], Result]], Callable[Concatenate[Owner, Arguments], Result]]:
    """Reserve post-poison ordinary-data classification for the audited serializers."""

    def decorate(method: Callable[Concatenate[Owner, Arguments], Result]) -> Callable[Concatenate[Owner, Arguments], Result]:
        @wraps(method)
        def guarded(self: Owner, /, *args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
            exclusion: AbstractContextManager[None] = nullcontext()
            if ordinary_serialization:
                exclusion = ReplayCustody._serialization_exclusion(self)
            with exclusion, self._local_operation(method.__name__, args, kwargs, mutation=mutation):
                return method(self, *args, **kwargs)

        return guarded

    return decorate


def replay_device_sample[Owner: ReplayCustody, Result, **Arguments](
    method: Callable[Concatenate[Owner, Arguments], Result],
) -> Callable[Concatenate[Owner, Arguments], Result]:
    @wraps(method)
    def guarded(self: Owner, /, *args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        with self._device_operation("sample", _required_lineage(kwargs), method.__name__, args, kwargs, mutation=True):
            return method(self, *args, **kwargs)

    return guarded


def replay_device_prepare[Owner: ReplayCustody, **Arguments](
    method: Callable[Concatenate[Owner, Arguments], object],
) -> Callable[Concatenate[Owner, Arguments], PreparedReplay]:
    @wraps(method)
    def guarded(self: Owner, /, *args: Arguments.args, **kwargs: Arguments.kwargs) -> PreparedReplay:
        with self._device_operation("prepare", _required_lineage(kwargs), method.__name__, args, kwargs, mutation=False) as lease:
            return self._issue_replay(method(self, *args, **kwargs), lease)

    return guarded


def replay_read[Owner: ReplayCustody, Result, **Arguments](
    method: Callable[Concatenate[Owner, Arguments], Result],
) -> Callable[Concatenate[Owner, Arguments], Result]:
    @wraps(method)
    def guarded(self: Owner, /, *args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        with self._owner_operation(mutation=False):
            return method(self, *args, **kwargs)

    return guarded


def replay_mutation[Owner: ReplayCustody, Result, **Arguments](
    method: Callable[Concatenate[Owner, Arguments], Result],
) -> Callable[Concatenate[Owner, Arguments], Result]:
    @wraps(method)
    def guarded(self: Owner, /, *args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        with self._owner_operation(mutation=True):
            return method(self, *args, **kwargs)

    return guarded


def replay_sample[Owner: ReplayCustody, Result, **Arguments](
    method: Callable[Concatenate[Owner, Arguments], Result],
) -> Callable[Concatenate[Owner, Arguments], Result]:
    @wraps(method)
    def guarded(self: Owner, /, *args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        with self._domain_operation("sample", _required_lineage(kwargs)):
            with self._owner_operation(mutation=True):
                return method(self, *args, **kwargs)

    return guarded


def replay_prepare[Owner: ReplayCustody, **Arguments](
    method: Callable[Concatenate[Owner, Arguments], object],
) -> Callable[Concatenate[Owner, Arguments], PreparedReplay]:
    @wraps(method)
    def guarded(self: Owner, /, *args: Arguments.args, **kwargs: Arguments.kwargs) -> PreparedReplay:
        with self._domain_operation("prepare", _required_lineage(kwargs)) as lease:
            with self._owner_operation(mutation=False):
                return self._issue_replay(method(self, *args, **kwargs), lease)

    return guarded


def _integer(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _successor_mask_metadata(masks: Tensor, dones: Tensor, *, action_dim: int) -> None:
    _integer("action_dim", action_dim, 1)
    if not isinstance(masks, Tensor) or masks.dtype != torch.bool:
        raise ValueError("next_action_masks/legal must be a bool tensor")
    if not isinstance(dones, Tensor) or dones.dtype != torch.bool:
        raise ValueError("dones must be a bool tensor")
    if masks.shape != (*dones.shape, action_dim) or masks.device != dones.device:
        raise ValueError("successor masks shape/device must match dones and action_dim")


def replay_row_selector(indices: Tensor, *, transport: bool) -> Callable[[Tensor], Tensor]:
    """Gather retained columns with one copy of the draw per storage device."""
    device_indices = {indices.device: indices}

    def select(rows: Tensor) -> Tensor:
        device = rows.device
        if device not in device_indices:
            device_indices[device] = indices.to(device)
        selected = rows[device_indices[device]]
        if transport and device != indices.device:
            return selected.to(indices.device)
        return selected

    return select


def validate_successor_masks(masks: Tensor, dones: Tensor, *, action_dim: int) -> None:
    """Validate actual successor sets; only terminal rows may have no action."""
    ReplayPrefix(planning=False).masks(masks, dones, action_dim=action_dim)


@dataclass(frozen=True, slots=True)
class ReplayRequest:
    batch_size: int
    sequence_length: int
    min_transitions: int
    sampling_mode: str
    sequence_mode: str
    sequence_objective: str

    def __post_init__(self) -> None:
        _integer("batch_size", self.batch_size, 1)
        _integer("sequence_length", self.sequence_length, 1)
        _integer("min_transitions", self.min_transitions, 0)
        for name in ("sampling_mode", "sequence_mode", "sequence_objective"):
            _text(name, getattr(self, name))


ReadinessReason = Literal["ready", "warmup", "batch_unavailable", "window_unavailable", "capacity_window_impossible"]


@dataclass(frozen=True, slots=True)
class ReplayReadiness:
    ready: bool
    retained_transitions: int
    sampleable_units: int
    reason: ReadinessReason

    def __post_init__(self) -> None:
        _integer("retained_transitions", self.retained_transitions, 0)
        _integer("sampleable_units", self.sampleable_units, 0)
        if type(self.ready) is not bool or self.reason not in (
            "ready",
            "warmup",
            "batch_unavailable",
            "window_unavailable",
            "capacity_window_impossible",
        ):
            raise ValueError("ready/reason must describe a recognized readiness result")
        if self.ready != (self.reason == "ready") or (self.ready and self.sampleable_units == 0):
            raise ValueError("ready must agree with reason and a nonempty sampleable population")


@dataclass(frozen=True, slots=True)
class SamplingReceipt:
    """Ordered proposal evidence; weights are not renormalized by this DTO.

    Indices identify sampler units, not necessarily contiguous storage slots.
    Sampling laws and objective-specific weight validation belong to samplers.
    """

    indices: npt.NDArray[np.int64]
    weights: npt.NDArray[np.float64]
    population_size: int
    conditional_draw_probabilities: npt.NDArray[np.float64]
    mode: str
    objective_unit: str
    weight_rule: str

    def __post_init__(self) -> None:
        _integer("population_size", self.population_size, 1)
        for name in ("mode", "objective_unit", "weight_rule"):
            _text(name, getattr(self, name))
        size = None
        for name, dtype in (("indices", np.int64), ("weights", np.float64), ("conditional_draw_probabilities", np.float64)):
            value = getattr(self, name)
            if not isinstance(value, np.ndarray) or value.dtype != dtype or value.ndim != 1 or value.size == 0:
                raise ValueError(f"{name} must be a nonempty 1D ndarray[{np.dtype(dtype)}]")
            if size is not None and value.size != size:
                raise ValueError(f"{name} shape must match receipt indices")
            size = value.size
            if not np.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"{name} must be finite and nonnegative")
            if name != "indices" and (value <= 0).any():
                raise ValueError(f"{name} must be positive")
            if name == "conditional_draw_probabilities" and (value > 1).any():
                raise ValueError("conditional_draw_probabilities must be <= 1")
            owned = value.copy()
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    """Real rows are the prefix defined by lengths; loss_mask may select anchors.

    Optional reward components stay independent and never recompose rewards.
    Padded rows carry transport only and are not validated as experience.
    """

    legality_recorded: Tensor
    observations: Tensor
    actions: Tensor
    rewards: Tensor
    rewards_extrinsic: Tensor | None
    rewards_intrinsic: Tensor | None
    rewards_shaping: Tensor | None
    next_observations: Tensor
    dones: Tensor
    next_action_masks: Tensor
    loss_mask: Tensor
    lengths: Tensor
    unit_ids: Tensor
    weights: Tensor
    sampling: SamplingReceipt

    def __post_init__(self) -> None:
        obs = self.observations
        if not isinstance(obs, Tensor) or obs.ndim not in (2, 3) or any(d <= 0 for d in obs.shape):
            raise ValueError("observations shape must be nonempty [B,D] or [B,L,D]")
        shape, device = obs.shape[:-1], obs.device
        b, length = shape[0], shape[1] if obs.ndim == 3 else 1
        for name in ("lengths", "unit_ids", "weights"):
            value = getattr(self, name)
            if not isinstance(value, Tensor) or value.shape != (b,) or value.device != device:
                raise ValueError(f"{name} shape/device must be [B] on observations device")
            if name == "weights":
                if value.dtype != torch.float64 or not torch.isfinite(value).all() or (value <= 0).any():
                    raise ValueError("weights must be finite positive float64 values")
            elif value.dtype != torch.int64 or (value < (1 if name == "lengths" else 0)).any():
                raise ValueError(f"{name} must be int64 with valid nonnegative indices/positive lengths")
        if (self.lengths > length).any():
            raise ValueError("lengths exceed real transport capacity")
        real = torch.arange(length, device=device)[None, :] < self.lengths[:, None]
        if obs.ndim == 2:
            real = real[:, 0]
        for name in (
            "actions",
            "rewards",
            "rewards_extrinsic",
            "rewards_intrinsic",
            "rewards_shaping",
            "dones",
            "legality_recorded",
            "loss_mask",
        ):
            value = getattr(self, name)
            if value is None and name in ("rewards_extrinsic", "rewards_intrinsic", "rewards_shaping"):
                continue
            if not isinstance(value, Tensor) or value.shape != shape or value.device != device:
                raise ValueError(f"{name} shape/device must match transition rows")
            expected = torch.bool
            if name == "actions":
                expected = torch.int64
            if name.startswith("rewards"):
                if value.dtype != torch.float32 or not torch.isfinite(value[real]).all():
                    raise ValueError(f"{name} must have finite real float32 values")
            elif value.dtype != expected:
                raise ValueError(f"{name} must have dtype {expected}")
        for name in ("observations", "next_observations"):
            value = getattr(self, name)
            if not isinstance(value, Tensor) or value.shape != obs.shape or value.device != device or value.dtype != obs.dtype:
                raise ValueError(f"{name} shape/dtype/device must match observations")
            if value.dtype != torch.float32 or not torch.isfinite(value[real]).all():
                raise ValueError(f"{name} must contain finite real float32 observations")
        masks = self.next_action_masks
        if not isinstance(masks, Tensor) or masks.ndim != len(shape) + 1 or masks.shape[:-1] != shape or masks.shape[-1] < 1:
            raise ValueError("next_action_masks shape must be [*transition_rows,A] with A>0")
        if masks.dtype != torch.bool or masks.device != device:
            raise ValueError("next_action_masks must be bool on observations device")
        if not self.legality_recorded[real].all():
            raise HistoricalLegalityUnavailable("unrecorded real successor legality: preserve in approved historical archive")
        if (self.loss_mask & ~real).any() or not self.loss_mask.reshape(b, -1).any(dim=1).all():
            raise ValueError("loss_mask must select real rows and at least one row per unit")
        if obs.ndim == 3 and (self.dones[:, :-1] & real[:, 1:]).any():
            raise ValueError("real recurrent rows cannot continue after a terminal")
        if ((self.actions[real] < 0) | (self.actions[real] >= masks.shape[-1])).any():
            raise ValueError("actions outside action vocabulary")
        validate_successor_masks(masks[real], self.dones[real], action_dim=masks.shape[-1])
        if not isinstance(self.sampling, SamplingReceipt) or len(self.sampling.indices) != b:
            raise ValueError("sampling receipt shape must match [B]")
        if not np.array_equal(self.weights.detach().cpu().numpy(), self.sampling.weights):
            raise ValueError("weights must agree with sampling receipt")
        object.__setattr__(self, "sampling", replace(self.sampling))
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                object.__setattr__(self, field.name, value.detach().clone())
