"""Causal producer custody controls; parent/ENV/runner qualification is separate."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import sys
import weakref
from contextlib import contextmanager
from copy import copy, deepcopy
from pathlib import Path
from threading import Event, Thread
from typing import Any

import pytest
import torch

from tests.test_townlet.regressions.bac.test_initial_participation_population import begin, close, prepare_close
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import (
    IDS,
    equal,
    make_parent,
    observe_runtime,
)
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import (
    compiled as compiled,
)
from townlet.exploration.rng_custody import process_rng_domain
from townlet.exploration.world_curiosity_state import OwnedWorldBackend, ServiceClock, SharedWorldBackend
from townlet.training.state import BatchedAgentState


class Controller:
    """A genuinely registered component controller, not POP role authority."""

    def __init__(self) -> None:
        self.participant = process_rng_domain().register(owner=self, cuda_devices=(), entrypoints=frozenset({"component"}))

    def invocation(self) -> Any:
        return process_rng_domain().device_invocation(
            participant=self.participant, operation_kind="component", lineage=None, cuda_devices=()
        )


@contextmanager
def bound(owner: Any, controller: Controller) -> Any:
    with owner.retain_parent_custody() as scope:
        invocation = controller.invocation()
        with invocation as operation:
            with scope.bind_operation(operation=operation):
                yield scope
        assert invocation.completion_failed() is False


@contextmanager
def bound_world(rig: Any, controller: Controller) -> Any:
    """Bind the real ENV and runtime to the same component operation."""
    with rig.env.retain_parent_custody() as env_scope, rig.runtime.retain_parent_custody() as runtime_scope:
        invocation = controller.invocation()
        with invocation as operation, env_scope.bind_operation(operation=operation), runtime_scope.bind_operation(operation=operation):
            yield
        assert invocation.completion_failed() is False


def restore_initial(runtime: Any, state: Any) -> None:
    prepared = runtime.prepare_restore(state=state, mode="initial", accepted=None, parent_restore=None, validate_parent_restore=None)
    runtime.install_restore(prepared=prepared)


@pytest.mark.parametrize("family", ["none", "count_based", "rnd", "adaptive_rnd", "icm"])
@pytest.mark.parametrize("scope", ["shared", "per_world"])
def test_fixture_standalone_initial_restore(compiled: Any, family: str, scope: str) -> None:
    """Positive fixture control: retained-custody changes must preserve ordinary restore."""
    rig = make_parent(compiled, family, scope)
    state = rig.runtime.checkpoint_state()
    restore_initial(rig.runtime, state)
    equal(rig.runtime.checkpoint_state(), state)
    rig.enter()
    assert rig.runtime.begin_episode(accepted=rig.record.accepted) is not None
    assert rig.bank.begin_episode(accepted=rig.record.accepted) is not None


@pytest.mark.parametrize("family", ["none", "count_based", "rnd", "adaptive_rnd", "icm"])
@pytest.mark.parametrize("scope", ["shared", "per_world"])
@pytest.mark.parametrize("participation", ["all", "one"])
def test_bound_component_reward_service_retry(compiled: Any, monkeypatch: Any, family: str, scope: str, participation: str) -> None:
    """Missing explicit BANK lineage prevents genuine reward/service under the controller."""
    rig = make_parent(compiled, family, scope)
    begin(rig, retired=() if participation == "all" else IDS[1:])
    controller = Controller()
    observed = observe_runtime(monkeypatch, rig)
    candidate = rig.candidate()
    prepared = rig.population.prepare_vector_step(**candidate)
    with bound_world(rig, controller):
        observations, rewards, dones, info = rig.env.step(candidate["actions"], vector_step=prepared)
        kwargs, reward = observed["reward"][-1]
        handoff = info["intrinsic_transition"]
        service = dict(context=handoff.context, stamp=handoff.stamp, accepted=handoff.accepted)
        assert all(service[key] is kwargs[key] for key in service)
        first = rig.runtime.admit_and_service(**service)
        again = rig.runtime.admit_and_service(**service)
        assert first == again
        assert torch.equal(reward.eligible, candidate["active_on_entry"])
        assert torch.isfinite(reward.raw).all()
        epsilon = rig.runtime.epsilon_tensor(batch_size=len(IDS), device="cpu")
        assert torch.equal(epsilon, torch.full((len(IDS),), rig.runtime.epsilon))
        active = candidate["active_on_entry"]
        state = BatchedAgentState(
            observations[active],
            handoff.context.actions[active],
            rewards[active],
            dones[active],
            epsilon[active],
            reward.raw[active],
            info["step_counts"][active],
            observations.device,
            info,
        )
        masks = info["successor_action_masks"][active]
        actions = rig.runtime.select_actions(torch.zeros(masks.shape), state, masks)
        assert actions.shape == (int(active.sum()),) and masks.gather(1, actions[:, None]).all()
        if scope == "per_world" and participation == "one":
            assert all(not receipt.eligible and receipt.clock is None for receipt in first[1:])
        if family in ("rnd", "adaptive_rnd", "icm"):
            assert first[0].clock == ServiceClock(rig.bank.policy.service_clock_unit, 1)
        assert rig.runtime.begin_episode(accepted=rig.record.accepted) is not None
    assert not rig.runtime._operation_active
    assert not rig.bank._entered


def test_direct_bank_controller_and_unrelated_runtime_refusal(compiled: Any) -> None:
    """A BANK controller binds only its BANK; unrelated runtime cannot adopt ambient lineage."""
    rig = make_parent(compiled)
    rig.enter()
    controller = Controller()
    with bound(rig.bank, controller):
        assert rig.bank.begin_episode(accepted=rig.record.accepted) is not None
        assert rig.bank.snapshot_world(world_id=IDS[0])
        with pytest.raises(RuntimeError):
            rig.runtime.epsilon_tensor(batch_size=1, device="cpu")
    assert rig.runtime.epsilon_tensor(batch_size=1, device="cpu").shape == (1,)


def test_retained_scope_requires_binding_and_expires(compiled: Any) -> None:
    """Idle retention cannot confer draw authority and an exited scope cannot be reused."""
    rig = make_parent(compiled)
    controller = Controller()
    with rig.runtime.retain_parent_custody() as scope:
        with pytest.raises(RuntimeError):
            rig.runtime.epsilon_tensor(batch_size=1, device="cpu")
        with pytest.raises((TypeError, RuntimeError)):
            copy(scope)
        with pytest.raises((TypeError, RuntimeError)):
            deepcopy(scope)
        with pytest.raises((TypeError, RuntimeError)):
            pickle.dumps(scope)
        with pytest.raises(RuntimeError):
            with rig.runtime.retain_parent_custody():
                pytest.fail("nested custody entered")
        with pytest.raises(RuntimeError):
            with rig.bank.retain_parent_custody():
                pytest.fail("runtime delegated BANK custody was borrowed")
        with pytest.raises(ValueError):
            with scope.bind_operation(operation=object()):
                pytest.fail("forged lineage entered")
        with controller.invocation() as operation:
            with scope.bind_operation(operation=operation):
                with pytest.raises(RuntimeError):
                    with scope.bind_operation(operation=operation):
                        pytest.fail("binding reentered")
    with controller.invocation() as operation:
        with pytest.raises(RuntimeError):
            with scope.bind_operation(operation=operation):
                pytest.fail("expired custody entered")


def test_scope_wrong_thread_refuses_without_waiting(compiled: Any) -> None:
    """A stolen handle must refuse immediately even while its issuer holds domain custody."""
    rig = make_parent(compiled)
    controller = Controller()
    errors: list[BaseException] = []
    finished = Event()
    with rig.runtime.retain_parent_custody() as scope:
        with controller.invocation() as operation:

            def misuse() -> None:
                try:
                    with scope.bind_operation(operation=operation):
                        pass
                except BaseException as error:
                    errors.append(error)
                finally:
                    finished.set()

            thread = Thread(target=misuse, daemon=True)
            thread.start()
            assert finished.wait(2), "wrong-thread handle waited on retained domain"
    thread.join(2)
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)


def test_runtime_contender_does_not_take_lock_before_domain(compiled: Any, monkeypatch: Any) -> None:
    """The old runtime-before-domain order enters the observed lock while domain is held."""
    rig = make_parent(compiled)
    actual = rig.runtime._lock
    lock_attempted, started, finished = Event(), Event(), Event()
    errors: list[BaseException] = []

    class ObservedLock:
        def __enter__(self) -> Any:
            lock_attempted.set()
            return actual.__enter__()

        def __exit__(self, *args: Any) -> Any:
            return actual.__exit__(*args)

    monkeypatch.setattr(rig.runtime, "_lock", ObservedLock())

    def contender() -> None:
        started.set()
        try:
            rig.runtime.epsilon_tensor(batch_size=1, device="cpu")
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    with process_rng_domain().admission(lineage=None):
        thread = Thread(target=contender, daemon=True)
        thread.start()
        assert started.wait(2)
        assert not lock_attempted.wait(0.2), "contender acquired runtime side before domain admission"
        assert not finished.is_set()
    thread.join(2)
    assert finished.is_set() and not errors


@pytest.mark.parametrize("owner_name", ["runtime", "bank"])
def test_contender_waits_until_parent_consumer_and_scope_exit(compiled: Any, monkeypatch: Any, owner_name: str) -> None:
    """Child return and parent completion alone must not release retained exclusion."""
    rig = make_parent(compiled)
    controller = Controller()
    started, finished = Event(), Event()
    errors: list[BaseException] = []
    parent_exit, blocked = [False], []
    complete = process_rng_domain()._complete

    def completion(devices: tuple[int, ...]) -> None:
        complete(devices)
        if parent_exit[0]:
            blocked.append(not finished.wait(0.1))

    monkeypatch.setattr(process_rng_domain(), "_complete", completion)

    def contender() -> None:
        started.set()
        try:
            getattr(rig, owner_name).checkpoint_state()
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    with rig.runtime.retain_parent_custody() as scope:
        invocation = controller.invocation()
        with invocation as operation:
            with scope.bind_operation(operation=operation):
                rig.runtime.checkpoint_state()
            thread = Thread(target=contender, daemon=True)
            thread.start()
            assert started.wait(2)
            assert not finished.wait(0.1), "child return released custody"
            parent_exit[0] = True
        assert invocation.completion_failed() is False
        parent_exit[0] = False
        assert blocked == [True]
        assert not finished.wait(0.1), "parent completion released custody before consumer decision"
    thread.join(2)
    assert finished.is_set() and not errors


def test_restore_after_retention_does_not_resurrect_scope(compiled: Any) -> None:
    """Publishing a prepared BANK dictionary must not restore expired delegated authority."""
    rig = make_parent(compiled)
    controller = Controller()
    with bound(rig.runtime, controller):
        state = rig.runtime.checkpoint_state()
    restore_initial(rig.runtime, state)
    assert rig.bank.checkpoint_state()
    with bound(rig.runtime, controller):
        assert rig.runtime.checkpoint_state()


@pytest.mark.parametrize("method", ["prepare_restore", "prepare_private_initialization", "install_restore"])
@pytest.mark.parametrize("owner_name", ["runtime", "bank"])
def test_bound_cohort_entry_refuses_before_callbacks(compiled: Any, monkeypatch: Any, method: str, owner_name: str) -> None:
    """Bound cohort routes must refuse before parsing, reporting or cadence callbacks."""
    rig = make_parent(compiled)
    controller = Controller()
    callbacks: list[str] = []
    monkeypatch.setattr(rig.runtime, "_report", lambda *a, **k: callbacks.append("report"))
    monkeypatch.setattr(rig.bank, "_report", lambda *a, **k: callbacks.append("bank-report"))
    monkeypatch.setattr(rig.runtime, "_validate_parent_cadence", lambda **k: callbacks.append("cadence"))
    kwargs = {
        "prepare_restore": dict(state=None, mode="initial", accepted=None, parent_restore=None, validate_parent_restore=None),
        "prepare_private_initialization": dict(
            state=None, initialization="fresh_private", parent_restore=None, validate_parent_restore=None
        ),
        "install_restore": dict(prepared=None),
    }
    owner = getattr(rig, owner_name)
    with bound(owner, controller):
        with pytest.raises(RuntimeError):
            getattr(owner, method)(**kwargs[method])
        assert callbacks == []


def callback_attacks(rig: Any, calls: list[str], label: str) -> None:
    """Real controller callbacks must be unable to start peer public BANK work."""
    assert rig.bank._entered is False
    revision = rig.bank.mutation_revision
    rng = torch.get_rng_state().clone()
    for method, kwargs in (
        ("begin_episode", dict(accepted=rig.record.accepted)),
        ("snapshot_world", dict(world_id=IDS[0])),
        ("checkpoint_state", {}),
    ):
        with pytest.raises(RuntimeError):
            getattr(rig.bank, method)(**kwargs)
        assert rig.bank.mutation_revision == revision
        assert torch.equal(torch.get_rng_state(), rng)
        calls.append(label + ":" + method)
    assert isinstance(rig.runtime.epsilon, float)
    with pytest.raises(RuntimeError):
        rig.runtime.epsilon_tensor(batch_size=1, device="cpu")


@pytest.mark.parametrize("parent_bound", [False, True])
def test_real_commit_callbacks_cannot_borrow_bank_authority(compiled: Any, monkeypatch: Any, parent_bound: bool) -> None:
    """Scope-wide BANK binding would admit report/commit peers while BANK is inactive."""
    rig = make_parent(compiled, "count_based", "per_world")
    begin(rig, retired=IDS[1:])
    rig.population.step_population(rig.env)  # Exactly one replay row; learning remains unready.
    prepared = prepare_close(rig)
    controller = Controller()
    report, validate, commit = rig.runtime._report, rig.runtime._validate_committed_batch, rig.runtime.commit_batch_episode
    calls: list[str] = []
    validating: list[Any] = []
    bank_validate = rig.bank._validate

    def accepted_validator(**kwargs: Any) -> None:
        validating.append(kwargs["accepted"])
        bank_validate(**kwargs)

    def report_callback(value: Any) -> None:
        if value.operation == "runtime_parent_commit":
            before = len(validating)
            callback_attacks(rig, calls, "report")
            assert len(validating) == before
        report(value)

    def committed_callback(**kwargs: Any) -> None:
        before = len(validating)
        callback_attacks(rig, calls, "commit")
        assert len(validating) == before
        validate(**kwargs)

    def held_commit(**kwargs: Any) -> None:
        if parent_bound:
            with bound(rig.runtime, controller):
                commit(**kwargs)
        else:
            commit(**kwargs)

    monkeypatch.setattr(rig.bank, "_validate", accepted_validator)
    monkeypatch.setattr(rig.runtime, "_report", report_callback)
    monkeypatch.setattr(rig.runtime, "_validate_committed_batch", committed_callback)
    monkeypatch.setattr(rig.runtime, "commit_batch_episode", held_commit)
    close(rig, prepared, release=True)
    assert calls == [
        f"{where}:{method}" for where in ("report", "commit") for method in ("begin_episode", "snapshot_world", "checkpoint_state")
    ]
    begin(rig, retired=IDS[1:], batch=1)  # Real healthy continuation, with no second learner step.
    assert rig.runtime.begin_episode(accepted=rig.record.accepted) is not None


def test_standalone_cadence_and_idle_cohort_gap_keep_public_guard(compiled: Any, monkeypatch: Any) -> None:
    """The consumed permit must span both prepare phases without authorizing idle-gap peers."""
    rig = make_parent(compiled)
    state = rig.runtime.checkpoint_state()
    cadence, cohort = rig.runtime._validate_parent_cadence, rig.bank._replacement_cohort
    calls: list[str] = []

    def refuse_peer(label: str) -> None:
        revision = rig.bank.mutation_revision
        with pytest.raises(RuntimeError):
            rig.bank.checkpoint_state()
        assert rig.bank.mutation_revision == revision
        calls.append(label)

    def cadence_callback(**kwargs: Any) -> None:
        refuse_peer("cadence")
        cadence(**kwargs)

    def replacement(archived: bool, *, disposable: Any) -> Any:
        assert rig.bank._entered is False
        refuse_peer("idle")
        return cohort(archived, disposable=disposable)

    monkeypatch.setattr(rig.runtime, "_validate_parent_cadence", cadence_callback)
    monkeypatch.setattr(rig.bank, "_replacement_cohort", replacement)
    restore_initial(rig.runtime, state)
    assert calls.count("idle") == 1 and calls.count("cadence") >= 3
    equal(rig.runtime.checkpoint_state(), state)
    assert rig.bank.checkpoint_state()  # No stale delegation survives publication.


@pytest.mark.parametrize("attack", ["wrong_method", "twice", "admission_failure"])
def test_forwarding_permit_is_single_use_and_cleared(compiled: Any, monkeypatch: Any, attack: str) -> None:
    """An intercepted genuine forward cannot redirect or replay its one public-call permit."""
    rig = make_parent(compiled)
    original = rig.bank.snapshot_world

    def intercept(**kwargs: Any) -> Any:
        if attack == "wrong_method":
            return rig.bank.checkpoint_state()
        if attack == "twice":
            original(**kwargs)
            return original(**kwargs)
        admission = rig.bank._admission

        @contextmanager
        def refuse(kind: str) -> Any:
            raise RuntimeError("injected admission failure")
            yield  # pragma: no cover

        with monkeypatch.context() as patch:
            patch.setattr(rig.bank, "_admission", refuse)
            try:
                return original(**kwargs)
            finally:
                assert rig.bank._admission is not admission

    with monkeypatch.context() as patch:
        patch.setattr(rig.bank, "snapshot_world", intercept)
        with pytest.raises(RuntimeError):
            rig.runtime.snapshot_world(world_id=IDS[0])
    assert rig.runtime.snapshot_world(world_id=IDS[0])
    assert rig.bank.snapshot_world(world_id=IDS[0])


@pytest.mark.parametrize("family", ["none", "count_based", "rnd", "adaptive_rnd", "icm"])
def test_standalone_private_initialization_after_retention(compiled: Any, family: str) -> None:
    """Cohort restriction must not remove genuine standalone private initialization."""
    source = make_parent(compiled, family, "shared")
    target = make_parent(compiled, family, "per_world")
    state = source.runtime.checkpoint_state()
    controller = Controller()
    with bound(target.runtime, controller):
        assert target.runtime.epsilon_tensor(batch_size=1, device="cpu").shape == (1,)
    prepared = target.runtime.prepare_private_initialization(
        state=state, initialization="fresh_private", parent_restore=None, validate_parent_restore=None
    )
    target.runtime.install_restore(prepared=prepared)
    target.enter()
    assert target.runtime.begin_episode(accepted=target.record.accepted) is not None


def test_scope_forgery_expired_lineage_and_pid_refuse(compiled: Any, monkeypatch: Any) -> None:
    """Neither class resemblance, historical lineage nor a changed PID confers authority."""
    import townlet.exploration.parent_custody as custody

    rig = make_parent(compiled)
    controller = Controller()
    with controller.invocation() as expired:
        pass
    with rig.runtime.retain_parent_custody() as scope:
        with pytest.raises(ValueError):
            with scope.bind_operation(operation=expired):
                pytest.fail("expired lineage admitted")
        forged = object.__new__(type(scope))
        with pytest.raises(RuntimeError):
            with forged.bind_operation(operation=expired):
                pytest.fail("unissued scope admitted")
        actual_pid = custody.os.getpid()
        with monkeypatch.context() as patch:
            patch.setattr(custody.os, "getpid", lambda: actual_pid + 1)
            with pytest.raises(RuntimeError):
                with scope.bind_operation(operation=expired):
                    pytest.fail("wrong-process scope admitted")
        with pytest.raises(RuntimeError):
            rig.runtime.epsilon_tensor(batch_size=1, device="cpu")
        with controller.invocation() as operation:
            with scope.bind_operation(operation=operation):
                assert rig.runtime.epsilon_tensor(batch_size=1, device="cpu").shape == (1,)


def test_scope_releases_owner_pin(compiled: Any) -> None:
    """Only C1 lifetime: real isolated owners collect before retention and after scope expiry."""
    from townlet.config.exploration_policy import ExplorationRuntime
    from townlet.environment.vectorized_env import WorldReceiptIssuer

    rig = make_parent(compiled)

    def isolated_runtime() -> Any:
        return ExplorationRuntime(
            policy=rig.bank.policy,
            descriptor=rig.bank.descriptor,
            device=rig.bank.device,
            validate_accepted_episode=rig.env.validate_accepted_episode,
            issuer_factory=lambda owner: WorldReceiptIssuer(owner=owner),
            report_allocation=rig.reports.append,
            validate_committed_batch=rig.runtime._validate_committed_batch,
            validate_parent_cadence=rig.runtime._validate_parent_cadence,
        )

    runtime = isolated_runtime()
    baseline = (weakref.ref(runtime), weakref.ref(runtime._bank))
    del runtime
    gc.collect()
    assert all(reference() is None for reference in baseline)
    runtime = isolated_runtime()
    runtime_ref, bank_ref = weakref.ref(runtime), weakref.ref(runtime._bank)
    with runtime.retain_parent_custody() as scope:
        del runtime
        gc.collect()
        assert runtime_ref() is not None and bank_ref() is not None
    gc.collect()
    assert runtime_ref() is None and bank_ref() is None
    with pytest.raises(RuntimeError):
        with scope.bind_operation(operation=object()):
            pytest.fail("expired pin reused")


def test_partial_retention_failure_releases_domain_and_runtime(compiled: Any, monkeypatch: Any) -> None:
    """A BANK acquisition failure must unwind already-held runtime/domain custody."""
    rig = make_parent(compiled)
    failure = RuntimeError("BANK lock acquisition")

    class FailingLock:
        def __enter__(self) -> Any:
            raise failure

        def __exit__(self, *args: Any) -> None:
            pytest.fail("unacquired lock exited")

    with monkeypatch.context() as patch:
        patch.setattr(rig.bank, "_lock", FailingLock())
        with pytest.raises(RuntimeError) as raised:
            with rig.runtime.retain_parent_custody():
                pytest.fail("partial acquisition entered")
        assert raised.value is failure
    done, errors = Event(), []

    def contender() -> None:
        try:
            rig.runtime.checkpoint_state()
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    thread = Thread(target=contender, daemon=True)
    thread.start()
    thread.join(2)
    assert done.is_set() and not errors


@pytest.mark.parametrize("owner_name", ["runtime", "bank"])
def test_ordinary_contender_survives_scope_expiration(compiled: Any, monkeypatch: Any, owner_name: str) -> None:
    """A foreign lookup spanning real scope exit must wait/admit instead of raising KeyError."""
    import townlet.exploration.parent_custody as custody

    rig = make_parent(compiled)
    owner = getattr(rig, owner_name)
    lookup = custody._lookup
    captured, release, finished = Event(), Event(), Event()
    errors: list[BaseException] = []
    results: list[Any] = []

    def paused_lookup(candidate: Any) -> Any:
        scope = lookup(candidate)
        if candidate is owner and custody.current_thread() is thread and scope is not None:
            captured.set()
            if not release.wait(5):
                raise TimeoutError("issuer did not release captured scope")
        return scope

    def contender() -> None:
        try:
            results.append(owner.checkpoint_state())
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    thread = Thread(target=contender, daemon=True)
    monkeypatch.setattr(custody, "_lookup", paused_lookup)
    try:
        with rig.runtime.retain_parent_custody():
            thread.start()
            assert captured.wait(2), "contender did not capture actual issued scope"
    finally:
        release.set()
    thread.join(2)
    assert finished.is_set() and not errors, repr(errors)
    assert len(results) == 1 and results[0]


def test_install_has_no_postpublication_invalidation(compiled: Any, monkeypatch: Any) -> None:
    """BANK installation must be followed only by preallocated runtime assignments."""
    rig = make_parent(compiled)
    state = rig.runtime.checkpoint_state()
    prepared = rig.runtime.prepare_restore(state=state, mode="initial", accepted=None, parent_restore=None, validate_parent_restore=None)
    calls: list[bool] = []

    def forbidden_invalidation() -> None:
        calls.append(True)
        raise RuntimeError("postpublication runtime invalidation")

    with monkeypatch.context() as patch:
        patch.setattr(rig.runtime, "_invalidate", forbidden_invalidation)
        rig.runtime.install_restore(prepared=prepared)
    assert calls == []
    equal(rig.runtime.checkpoint_state(), state)


def test_empty_cpu_and_refusals_never_touch_cuda(compiled: Any, monkeypatch: Any) -> None:
    """Empty declared inventory remains CUDA-lazy across scopes and completion."""
    rig = make_parent(compiled)
    controller = Controller()

    class NoCUDA:
        def __getattribute__(self, name: str) -> Any:
            pytest.fail("CPU route accessed CUDA: " + name)

    monkeypatch.setitem(torch.__dict__, "cuda", NoCUDA())
    with bound(rig.runtime, controller):
        assert rig.runtime.epsilon_tensor(batch_size=0, device="cpu").numel() == 0
        with pytest.raises(ValueError):
            rig.runtime.epsilon_tensor(batch_size=-1, device="cpu")
        assert rig.runtime.checkpoint_state()


class CompletionTrace:
    """Observe genuine handles and inject only after the real CPU completion call."""

    def __init__(self, rig: Any, monkeypatch: Any, fail_phase: str | None, failure: BaseException | None):
        self.phase = "native"
        self.events: list[tuple[str, tuple[int, ...]]] = []
        self.bank_handles: list[Any] = []
        domain = process_rng_domain()
        complete, invoke, admission = domain._complete, domain.device_invocation, rig.bank._admission

        def invocation(**kwargs: Any) -> Any:
            handle = invoke(**kwargs)
            if kwargs["participant"] is rig.bank._rng_participant:
                self.bank_handles.append(handle)
            return handle

        def completion(devices: tuple[int, ...]) -> None:
            complete(devices)
            self.events.append((self.phase, devices))
            if self.phase == fail_phase:
                assert failure is not None
                raise failure

        @contextmanager
        def bank_admission(kind: str) -> Any:
            previous = self.phase
            self.phase = "native"
            try:
                with admission(kind) as operation:
                    try:
                        yield operation
                    finally:
                        self.phase = "bank"
            finally:
                self.phase = previous

        monkeypatch.setattr(domain, "device_invocation", invocation)
        monkeypatch.setattr(domain, "_complete", completion)
        monkeypatch.setattr(rig.bank, "_admission", bank_admission)


def poison_case(name: str) -> None:
    if os.environ.get("BAC_PARENT_C1_POISON_CASE") != name:
        pytest.skip("requires fresh root-qualified poison child: " + name)


def poison_witness(request: Any, role: str, trace: CompletionTrace, parent: bool | None, same_error: bool, latch: bool) -> None:
    """Actual child facts only; the root launcher independently verifies ancestry."""
    manifest = Path(os.environ["BAC_QUAL_MANIFEST"])
    paths = [Path(__file__).resolve(), manifest.resolve()]
    modules = (
        "townlet.config.exploration_policy",
        "townlet.exploration.scoped_curiosity",
        "townlet.exploration.parent_custody",
        "townlet.exploration.rng_custody",
    )
    paths.extend(Path(sys.modules[name].__file__).resolve() for name in modules)
    stat = Path("/proc/self/stat").read_text()
    record = dict(
        schema="bac-parent-c1-poison-self-v1",
        role=role,
        node=request.node.nodeid,
        pid=os.getpid(),
        ppid=os.getppid(),
        start_ticks=int(stat[stat.rfind(")") + 2 :].split()[19]),
        orig_argv=sys.orig_argv,
        cmdline=Path("/proc/self/cmdline").read_bytes().decode().split("\0")[:-1],
        manifest=str(manifest.resolve()),
        source_root=os.environ["BAC_QUAL_ROOT"],
        expected_commit=os.environ["BAC_QUAL_SHA"],
        expected_tree=os.environ["BAC_QUAL_TREE"],
        runtime_profile=dict(
            executable=sys.executable,
            torch_origin=str(Path(torch.__file__).resolve()),
            torch_version=str(torch.__version__),
            intra_op=torch.get_num_threads(),
            inter_op=torch.get_num_interop_threads(),
            anomaly_enabled=torch.is_anomaly_enabled(),
        ),
        sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        facts=dict(
            bank_completion_failed=[handle.completion_failed() for handle in trace.bank_handles],
            parent_completion_failed=parent,
            same_error_identity=same_error,
            completion_uncertain=latch,
            completion_events=trace.events,
            assertions_reached=True,
        ),
    )
    destination = Path(os.environ["BAC_QUAL_OUTPUT"]) / ("parent-c1-" + role + ".json")
    with destination.open("x") as stream:
        json.dump(record, stream, sort_keys=True)
        stream.write("\n")


def test_body_error_clean_completion_preserves_identity(compiled: Any, monkeypatch: Any) -> None:
    """Body failure alone must not be relabeled as own completion uncertainty."""
    rig = make_parent(compiled)
    rig.enter()
    error = RuntimeError("body only")
    validate = rig.bank._validate

    def body(**kwargs: Any) -> None:
        validate(**kwargs)
        raise error

    trace = CompletionTrace(rig, monkeypatch, None, None)
    monkeypatch.setattr(rig.bank, "_validate", body)
    with pytest.raises(RuntimeError) as raised:
        rig.bank.begin_episode(accepted=rig.record.accepted)
    assert raised.value is error
    assert trace.events == [("bank", ())]
    assert len(trace.bank_handles) == 1 and trace.bank_handles[0].completion_failed() is False
    assert rig.bank._completion_uncertain is False


@pytest.mark.parametrize("collision", ["same", "distinct"])
def test_body_and_completion_failure_identity(compiled: Any, monkeypatch: Any, request: Any, collision: str) -> None:
    """The same error object still means True when actual own completion also fails."""
    poison_case("body_" + collision)
    rig = make_parent(compiled)
    rig.enter()
    body_error = RuntimeError("body")
    sync_error = body_error if collision == "same" else RuntimeError("completion")
    validate = rig.bank._validate

    def body(**kwargs: Any) -> None:
        validate(**kwargs)
        raise body_error

    trace = CompletionTrace(rig, monkeypatch, "bank", sync_error)
    monkeypatch.setattr(rig.bank, "_validate", body)
    with pytest.raises(BaseException) as raised:
        rig.bank.begin_episode(accepted=rig.record.accepted)
    if collision == "same":
        assert raised.value is body_error
    else:
        assert isinstance(raised.value, BaseExceptionGroup)
        assert raised.value.exceptions == (body_error, sync_error)
    assert trace.events == [("bank", ())]
    assert len(trace.bank_handles) == 1 and trace.bank_handles[0].completion_failed() is True
    assert rig.bank._completion_uncertain is True
    assert rig.bank._entered is False and rig.bank._lineage is None
    poison_witness(request, "body_" + collision, trace, None, raised.value is body_error, rig.bank._completion_uncertain)


def test_child_true_outer_false_retains_bank_uncertainty(compiled: Any, monkeypatch: Any, request: Any) -> None:
    """A successful controller completion cannot erase its child's failed own phase."""
    poison_case("child_true_parent_false")
    rig = make_parent(compiled)
    rig.enter()
    controller, error = Controller(), RuntimeError("BANK completion")
    trace = CompletionTrace(rig, monkeypatch, "bank", error)
    with rig.runtime.retain_parent_custody() as scope:
        invocation = controller.invocation()
        with pytest.raises(RuntimeError) as raised:
            with invocation as operation:
                try:
                    with scope.bind_operation(operation=operation):
                        rig.runtime.begin_episode(accepted=rig.record.accepted)
                finally:
                    trace.phase = "parent"
        assert raised.value is error
        assert invocation.completion_failed() is False
        assert trace.events == [("bank", ()), ("parent", ())]
        assert len(trace.bank_handles) == 1 and trace.bank_handles[0].completion_failed() is True
        assert rig.bank._completion_uncertain is True
        poison_witness(request, "child_true_parent_false", trace, invocation.completion_failed(), raised.value is error, True)


def test_child_false_outer_true_preserves_bank_health(compiled: Any, monkeypatch: Any, request: Any) -> None:
    """A copied reward child's sealed False must survive a later controller failure."""
    poison_case("child_false_parent_true")
    rig = make_parent(compiled, "count_based", "per_world")
    begin(rig, retired=IDS[1:])
    controller, error = Controller(), RuntimeError("controller completion")
    observed = observe_runtime(monkeypatch, rig)
    candidate = rig.candidate()
    prepared = rig.population.prepare_vector_step(**candidate)
    trace = CompletionTrace(rig, monkeypatch, "parent", error)
    with rig.env.retain_parent_custody() as env_scope, rig.runtime.retain_parent_custody() as scope:
        invocation = controller.invocation()
        with pytest.raises(RuntimeError) as raised:
            with invocation as operation:
                with env_scope.bind_operation(operation=operation), scope.bind_operation(operation=operation):
                    _, _, _, info = rig.env.step(candidate["actions"], vector_step=prepared)
                    handoff = info["intrinsic_transition"]
                    rig.runtime.admit_and_service(context=handoff.context, stamp=handoff.stamp, accepted=handoff.accepted)
                    reward = observed["reward"][-1][1]
                    owned_reward = reward.raw
                    owned_reward.fill_(123)
                    assert not torch.equal(reward.raw, owned_reward)
                trace.phase = "parent"
        assert raised.value is error and invocation.completion_failed() is True
        assert len(trace.bank_handles) == 3
        assert all(handle.completion_failed() is False for handle in trace.bank_handles)
        assert trace.events == [("bank", ()), ("native", ()), ("native", ()), ("bank", ()), ("bank", ()), ("parent", ())]
        assert rig.bank._completion_uncertain is False
        poison_witness(request, "child_false_parent_true", trace, invocation.completion_failed(), raised.value is error, False)


def test_install_completion_failure_cannot_restore_healthy_latch(compiled: Any, monkeypatch: Any, request: Any) -> None:
    """Dictionary publication must retain the current invocation and monotonic outcome latch."""
    poison_case("install_completion")
    rig = make_parent(compiled)
    state = rig.runtime.checkpoint_state()
    prepared = rig.runtime.prepare_restore(state=state, mode="initial", accepted=None, parent_restore=None, validate_parent_restore=None)
    error = RuntimeError("install completion")
    trace = CompletionTrace(rig, monkeypatch, "bank", error)
    with pytest.raises(RuntimeError) as raised:
        rig.runtime.install_restore(prepared=prepared)
    assert raised.value is error
    assert trace.events == [("bank", ())]
    assert len(trace.bank_handles) == 1 and trace.bank_handles[0].completion_failed() is True
    assert rig.bank._completion_uncertain is True
    assert rig.bank._entered is False and rig.bank._lineage is None
    poison_witness(request, "install_completion", trace, None, raised.value is error, rig.bank._completion_uncertain)


def diagnostic_api(owner: Any) -> Any:
    method = getattr(owner, "failure_diagnostic_state", None)
    assert callable(method), "missing producer failure_diagnostic_state API"
    return method


def diagnostic_as_reference(state: dict[str, Any], runtime: bool) -> dict[str, Any]:
    """Test comparison only: never feed this normalization to a production loader."""
    result = deepcopy(state)
    assert result.pop("failure_reason") == "runtime_failure"
    if runtime:
        assert result["schema"] == "exploration-runtime-failure-diagnostic-v1"
        result["schema"] = "exploration-runtime-state-v1"
        result["bank"] = diagnostic_as_reference(result["bank"], False)
    else:
        assert result["schema"] == "curiosity-bank-failure-diagnostic-v1"
        result["schema"] = "curiosity-bank-state-v2"
    return result


def diagnostic_step(rig: Any) -> None:
    """Real ENV reward and BANK service; no raw provider mutation or forged stamp."""
    candidate = rig.candidate()
    prepared = rig.population.prepare_vector_step(**candidate)
    _, _, _, info = rig.env.step(candidate["actions"], vector_step=prepared)
    handoff = info["intrinsic_transition"]
    rig.runtime.admit_and_service(context=handoff.context, stamp=handoff.stamp, accepted=handoff.accepted)


def observe_diagnostic_children(rig: Any, monkeypatch: Any) -> list[str]:
    """Transparent real native capture observers, never substitute provider state."""
    calls: list[str] = []

    def observe(owner: Any, method: str, label: str) -> None:
        original = getattr(owner, method)

        def capture(instance: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(instance, *args, **kwargs)
            calls.append(label)
            return result

        monkeypatch.setattr(owner, method, capture)

    if rig.bank.scope == "shared":
        observe(SharedWorldBackend, "call", "shared")
    else:
        observe(OwnedWorldBackend, "snapshot_with_capture", "private")
    return calls


@pytest.mark.parametrize("family", ["none", "count_based", "rnd", "adaptive_rnd", "icm"])
@pytest.mark.parametrize("scope", ["shared", "per_world"])
def test_failure_diagnostic_full_current_payload(compiled: Any, monkeypatch: Any, family: str, scope: str) -> None:
    """Omitted gradients/RNG/cache/step or a cached checkpoint must lose this comparison."""
    rig = make_parent(compiled, family, scope)
    begin(rig, retired=IDS[1:])
    diagnostic_step(rig)
    reference = rig.runtime.checkpoint_state()
    assert reference["bank"]["step"] is not None
    assert reference["bank"]["bank_phase"] == "live_episode"
    assert len(reference["bank"]["worlds"]) == len(IDS)
    rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason="runtime_failure")
    runtime_capture, bank_capture = diagnostic_api(rig.runtime), diagnostic_api(rig.bank)
    children = observe_diagnostic_children(rig, monkeypatch)
    trace = CompletionTrace(rig, monkeypatch, None, None)
    revision = rig.bank.mutation_revision
    runtime_revision = rig.runtime._revision
    state = runtime_capture()
    expected_children = ["shared"] if scope == "shared" else ["private"] * len(IDS)
    assert children == expected_children
    equal(diagnostic_as_reference(state, True), reference)
    assert rig.bank.mutation_revision > revision and rig.runtime._revision > runtime_revision
    assert len(trace.bank_handles) == 1 and trace.bank_handles[0].completion_failed() is False
    assert rig.bank._failed and not rig.bank._completion_uncertain
    children.clear()
    bank_state = bank_capture()
    assert children == expected_children
    equal(diagnostic_as_reference(bank_state, False), reference["bank"])
    # Returned transport is owned; changing it cannot rewrite the next actual capture.
    state["cadence"].clear()
    state["bank"]["worlds"].clear()
    equal(diagnostic_as_reference(runtime_capture(), True), reference)
    with pytest.raises(RuntimeError, match="quarantined"):
        rig.runtime.checkpoint_state()
    with pytest.raises(RuntimeError, match="quarantined"):
        rig.bank.snapshot_world(world_id=IDS[0])
    with pytest.raises(RuntimeError, match="quarantined"):
        rig.runtime.begin_episode(accepted=rig.record.accepted)


@pytest.mark.parametrize("scope", ["shared", "per_world"])
def test_failure_diagnostic_retains_completion_history(compiled: Any, monkeypatch: Any, scope: str) -> None:
    """The diagnostic must retain real committed completion before the next begin clears it."""
    rig = make_parent(compiled, "adaptive_rnd", scope)
    begin(rig, retired=IDS[1:])
    rig.population.step_population(rig.env)
    prepared = prepare_close(rig)
    capture = diagnostic_api(rig.runtime)
    commit = rig.runtime.commit_batch_episode
    stop = RuntimeError("stop close after actual committed diagnostic")
    captured: list[dict[str, Any]] = []

    def committed(**kwargs: Any) -> Any:
        commit(**kwargs)
        reference = rig.runtime.checkpoint_state()
        assert reference["bank"]["completion"] is not None
        assert reference["cadence"]["last_committed"] is not None
        rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason="runtime_failure")
        state = capture()
        equal(diagnostic_as_reference(state, True), reference)
        captured.append(state)
        raise stop

    monkeypatch.setattr(rig.runtime, "commit_batch_episode", committed)
    with pytest.raises(RuntimeError) as raised:
        close(rig, prepared, release=True)
    assert raised.value is stop and len(captured) == 1


@pytest.mark.parametrize("owner_name", ["runtime", "bank"])
@pytest.mark.parametrize("reason", ["healthy", "empty_participation"])
def test_failure_diagnostic_requires_runtime_failure(compiled: Any, monkeypatch: Any, owner_name: str, reason: str) -> None:
    """A broad allow-failed switch must not admit healthy or different quarantine states."""
    rig = make_parent(compiled)
    begin(rig, retired=IDS[1:])
    if reason != "healthy":
        rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason=reason)
    method = diagnostic_api(getattr(rig, owner_name))
    children = observe_diagnostic_children(rig, monkeypatch)
    with pytest.raises((ValueError, RuntimeError)):
        method()
    assert children == []
    if reason == "healthy":
        assert rig.runtime.checkpoint_state()["schema"] == "exploration-runtime-state-v1"
    else:
        with pytest.raises(RuntimeError, match="quarantined"):
            rig.runtime.checkpoint_state()


@pytest.mark.parametrize("owner_name", ["runtime", "bank"])
def test_failure_diagnostic_refuses_unauthenticated_quarantine(compiled: Any, monkeypatch: Any, owner_name: str) -> None:
    """Actual retained quarantine must still authenticate against the accepted producer."""
    rig = make_parent(compiled)
    begin(rig, retired=IDS[1:])
    rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason="runtime_failure")
    method = diagnostic_api(getattr(rig, owner_name))
    validate = rig.bank._validate
    failure = RuntimeError("accepted producer refuses diagnostic")
    validated: list[Any] = []

    def refusal(**kwargs: Any) -> None:
        validate(**kwargs)
        validated.append(kwargs["accepted"])
        raise failure

    monkeypatch.setattr(rig.bank, "_validate", refusal)
    children = observe_diagnostic_children(rig, monkeypatch)
    with pytest.raises(RuntimeError) as raised:
        method()
    assert raised.value is failure and validated == [rig.record.accepted]
    assert children == [] and rig.bank._failed and not rig.bank._completion_uncertain


@pytest.mark.parametrize("owner_name", ["runtime", "bank"])
@pytest.mark.parametrize("method", ["prepare_restore", "prepare_private_initialization", "install_restore"])
def test_failure_diagnostic_is_not_restore_transport(compiled: Any, monkeypatch: Any, owner_name: str, method: str) -> None:
    """Unmodified diagnostics must refuse before candidate materialization or registration."""
    source, target = make_parent(compiled), make_parent(compiled)
    begin(source, retired=IDS[1:])
    diagnostic_step(source)
    source.runtime.quarantine_episode(accepted=source.record.accepted, reason="runtime_failure")
    state = diagnostic_api(getattr(source, owner_name))()
    original = target.runtime.checkpoint_state()
    events: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        events.append("candidate")
        pytest.fail("diagnostic reached candidate materialization/registration")

    with monkeypatch.context() as patch:
        patch.setattr(target.bank, "_replacement_cohort", forbidden)
        patch.setattr(target.bank, "_report_transport", forbidden)
        patch.setattr(target.runtime, "_report_extra", forbidden)
        kwargs = {
            "prepare_restore": dict(state=state, mode="live_episode", accepted=None, parent_restore=None, validate_parent_restore=None),
            "prepare_private_initialization": dict(
                state=state, initialization="fresh_private", parent_restore=None, validate_parent_restore=None
            ),
            "install_restore": dict(prepared=state),
        }
        with pytest.raises((ValueError, RuntimeError, TypeError)):
            getattr(getattr(target, owner_name), method)(**kwargs[method])
    assert events == []
    equal(target.runtime.checkpoint_state(), original)
    restore_initial(target.runtime, original)


@pytest.mark.parametrize("parent_bound", [False, True])
def test_failure_diagnostic_callbacks_cannot_borrow_authority(compiled: Any, monkeypatch: Any, parent_bound: bool) -> None:
    """The new diagnostic must not expose a forwarding permit to accepted callbacks."""
    rig = make_parent(compiled)
    begin(rig, retired=IDS[1:])
    rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason="runtime_failure")
    capture = diagnostic_api(rig.runtime)
    bank_capture = diagnostic_api(rig.bank)
    validate = rig.bank._validate
    calls: list[bool] = []

    def callback(**kwargs: Any) -> None:
        validate(**kwargs)
        revision = rig.bank.mutation_revision
        for peer in (capture, bank_capture, rig.bank.checkpoint_state):
            with pytest.raises(RuntimeError):
                peer()
            assert rig.bank.mutation_revision == revision
        calls.append(True)

    monkeypatch.setattr(rig.bank, "_validate", callback)
    if parent_bound:
        with bound(rig.runtime, Controller()):
            state = capture()
    else:
        state = capture()
    assert calls == [True] and state["failure_reason"] == "runtime_failure"
    assert not rig.runtime._operation_active and not rig.bank._entered


def test_failure_diagnostic_own_completion_uncertainty_refuses_reinspection(compiled: Any, monkeypatch: Any, request: Any) -> None:
    """Actual failed diagnostic completion must latch uncertainty and prohibit fresh reads."""
    poison_case("diagnostic_completion")
    rig = make_parent(compiled, "rnd", "per_world")
    begin(rig, retired=IDS[1:])
    diagnostic_step(rig)
    rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason="runtime_failure")
    capture = diagnostic_api(rig.runtime)
    diagnostic_api(rig.bank)
    failure = RuntimeError("diagnostic own completion")
    children = observe_diagnostic_children(rig, monkeypatch)
    trace = CompletionTrace(rig, monkeypatch, "bank", failure)
    with pytest.raises(RuntimeError) as raised:
        capture()
    assert raised.value is failure and children == ["private"] * len(IDS)
    assert len(trace.bank_handles) == 1 and trace.bank_handles[0].completion_failed() is True
    assert rig.bank._completion_uncertain and rig.bank._failed
    children.clear()
    for owner in (rig.runtime, rig.bank):
        with pytest.raises((ValueError, RuntimeError)):
            diagnostic_api(owner)()
    assert children == []
    poison_witness(request, "diagnostic_completion", trace, None, raised.value is failure, rig.bank._completion_uncertain)


@pytest.mark.parametrize("owner_name", ["runtime", "bank"])
def test_failure_diagnostic_refuses_pending_completion(compiled: Any, monkeypatch: Any, owner_name: str) -> None:
    """A real uncommitted completion cannot be exported by bypassing local quarantine."""
    rig = make_parent(compiled)
    begin(rig, retired=IDS[1:])
    rig.population.step_population(rig.env)
    prepared = prepare_close(rig)
    assert prepared is not None and rig.bank._prepared is not None
    rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason="runtime_failure")
    capture = diagnostic_api(getattr(rig, owner_name))
    children = observe_diagnostic_children(rig, monkeypatch)
    with pytest.raises((ValueError, RuntimeError), match="pending"):
        capture()
    assert children == [] and rig.bank._failed


@pytest.mark.parametrize("scope", ["shared", "per_world"])
def test_failure_diagnostic_preserves_native_local_failure_contract(compiled: Any, monkeypatch: Any, scope: str) -> None:
    """Private healthy=False snapshots remain exportable; failed shared calls still refuse."""
    rig = make_parent(compiled, "rnd", scope)
    begin(rig, retired=IDS[1:])
    diagnostic_step(rig)
    # Establish the new API before the deliberate failure, so RED is an absent API.
    capture = diagnostic_api(rig.runtime)
    error = RuntimeError("native capture body failure with clean completion")
    owner_type = OwnedWorldBackend if scope == "per_world" else SharedWorldBackend
    method = "snapshot_with_capture" if scope == "per_world" else "call"
    original = getattr(owner_type, method)
    observed: list[bool] = []

    def fail_after_capture(instance: Any, callback: Any, *, lineage: Any) -> Any:
        def failure(provider: Any) -> Any:
            callback(provider)
            observed.append(True)
            raise error

        return original(instance, failure, lineage=lineage)

    with monkeypatch.context() as patch:
        patch.setattr(owner_type, method, fail_after_capture)
        with pytest.raises(RuntimeError) as raised:
            rig.runtime.checkpoint_state()
        assert raised.value is error and observed == [True]
    assert not rig.bank._completion_uncertain
    rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason="runtime_failure")
    if scope == "shared":
        with pytest.raises(RuntimeError):
            capture()
    else:
        state = capture()
        assert state["schema"] == "exploration-runtime-failure-diagnostic-v1"
        assert state["bank"]["worlds"][0]["backend"]["healthy"] is False
        assert all(row["backend"]["healthy"] is True for row in state["bank"]["worlds"][1:])
        assert state["bank"]["step"] is not None
    assert rig.bank._failed and not rig.bank._completion_uncertain
    with pytest.raises(RuntimeError, match="quarantined"):
        rig.runtime.checkpoint_state()


def generic_api(owner: Any) -> Any:
    method = getattr(owner, "diagnostic_state", None)
    assert callable(method), "missing producer diagnostic_state API"
    return method


def generic_reference(state: dict[str, Any], runtime: bool, reason: str | None) -> dict[str, Any]:
    result = deepcopy(state)
    assert result.pop("failure_reason") == reason
    if runtime:
        assert result["schema"] == "exploration-runtime-diagnostic-v1"
        result["schema"] = "exploration-runtime-state-v1"
        result["bank"] = generic_reference(result["bank"], False, reason)
    else:
        assert result["schema"] == "curiosity-bank-diagnostic-v1"
        result["schema"] = "curiosity-bank-state-v2"
    return result  # Comparison only; never supplied to a loader.


@pytest.mark.parametrize("family", ["none", "count_based", "rnd", "adaptive_rnd", "icm"])
@pytest.mark.parametrize("scope", ["shared", "per_world"])
@pytest.mark.parametrize("phase", ["initial", "available", "runtime_failure"])
def test_generic_diagnostic_full_payload(compiled: Any, monkeypatch: Any, family: str, scope: str, phase: str) -> None:
    rig = make_parent(compiled, family, scope)
    if phase != "initial":
        begin(rig, retired=IDS[1:])
        diagnostic_step(rig)
    reference = rig.runtime.checkpoint_state()
    reason = None
    if phase == "runtime_failure":
        reason = phase
        rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason=reason)
    capture = generic_api(rig.runtime)
    children = observe_diagnostic_children(rig, monkeypatch)
    state = capture()
    assert len(children) == (1 if scope == "shared" else len(IDS))
    equal(generic_reference(state, True, reason), reference)
    equal(generic_reference(generic_api(rig.bank)(), False, reason), reference["bank"])
    state["bank"]["worlds"].clear()
    equal(generic_reference(capture(), True, reason), reference)
    if reason is None:
        with pytest.raises((ValueError, RuntimeError)):
            rig.runtime.failure_diagnostic_state()
        equal(rig.runtime.checkpoint_state(), reference)
    else:
        equal(diagnostic_as_reference(rig.runtime.failure_diagnostic_state(), True), reference)
        with pytest.raises(RuntimeError, match="quarantined"):
            rig.runtime.checkpoint_state()


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("owner_name", ["runtime", "bank"])
def test_generic_diagnostic_restore_refusal(compiled: Any, monkeypatch: Any, failed: bool, owner_name: str) -> None:
    source, target = make_parent(compiled), make_parent(compiled)
    begin(source, retired=IDS[1:])
    if failed:
        source.runtime.quarantine_episode(accepted=source.record.accepted, reason="runtime_failure")
    state = generic_api(getattr(source, owner_name))()
    before = target.runtime.checkpoint_state()

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("generic diagnostic reached materialization")

    with monkeypatch.context() as patch:
        patch.setattr(target.bank, "_replacement_cohort", forbidden)
        patch.setattr(target.bank, "_report_transport", forbidden)
        patch.setattr(target.runtime, "_report_extra", forbidden)
        for method, kwargs in (
            ("prepare_restore", dict(state=state, mode="initial", accepted=None, parent_restore=None, validate_parent_restore=None)),
            (
                "prepare_private_initialization",
                dict(state=state, initialization="fresh_private", parent_restore=None, validate_parent_restore=None),
            ),
            ("install_restore", dict(prepared=state)),
        ):
            with pytest.raises((ValueError, RuntimeError, TypeError)):
                getattr(getattr(target, owner_name), method)(**kwargs)
        if owner_name == "bank":
            wrapped = deepcopy(before)
            wrapped["bank"] = state
            with pytest.raises((ValueError, RuntimeError)):
                restore_initial(target.runtime, wrapped)
    equal(target.runtime.checkpoint_state(), before)


@pytest.mark.parametrize("kind", ["pending", "empty_participation", "auth"])
def test_generic_diagnostic_refusal_controls(compiled: Any, monkeypatch: Any, kind: str) -> None:
    rig = make_parent(compiled)
    begin(rig, retired=IDS[1:])
    if kind == "pending":
        rig.population.step_population(rig.env)
        assert prepare_close(rig) is not None and rig.bank._prepared is not None
    else:
        reason = "runtime_failure" if kind == "auth" else kind
        rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason=reason)
    capture = generic_api(rig.runtime)
    validate = rig.bank._validate

    def refusal(**kwargs: Any) -> None:
        validate(**kwargs)
        raise RuntimeError("diagnostic accepted producer refusal")

    if kind == "auth":
        monkeypatch.setattr(rig.bank, "_validate", refusal)
    children = observe_diagnostic_children(rig, monkeypatch)
    for method in (capture, generic_api(rig.bank)):
        with pytest.raises((ValueError, RuntimeError)):
            method()
    assert children == []


@pytest.mark.parametrize("parent_bound", [False, True])
def test_generic_diagnostic_callback_guard(compiled: Any, monkeypatch: Any, parent_bound: bool) -> None:
    rig = make_parent(compiled)
    begin(rig, retired=IDS[1:])
    rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason="runtime_failure")
    capture, peer = generic_api(rig.runtime), generic_api(rig.bank)
    validate, calls = rig.bank._validate, []

    def callback(**kwargs: Any) -> None:
        validate(**kwargs)
        for method in (capture, peer):
            with pytest.raises(RuntimeError):
                method()
        calls.append(True)

    monkeypatch.setattr(rig.bank, "_validate", callback)
    if parent_bound:
        with bound(rig.runtime, Controller()):
            assert capture()["failure_reason"] == "runtime_failure"
    else:
        assert capture()["failure_reason"] == "runtime_failure"
    assert calls == [True]


def test_generic_diagnostic_completion_uncertainty(compiled: Any, monkeypatch: Any, request: Any) -> None:
    poison_case("generic_diagnostic_completion")
    rig = make_parent(compiled)
    capture = generic_api(rig.runtime)
    error = RuntimeError("generic diagnostic completion")
    trace = CompletionTrace(rig, monkeypatch, "bank", error)
    with pytest.raises(RuntimeError) as raised:
        capture()
    assert raised.value is error and rig.bank._completion_uncertain
    assert len(trace.bank_handles) == 1 and trace.bank_handles[0].completion_failed() is True
    children = observe_diagnostic_children(rig, monkeypatch)
    with pytest.raises((ValueError, RuntimeError)):
        capture()
    assert children == []
    poison_witness(request, "generic_diagnostic_completion", trace, None, raised.value is error, rig.bank._completion_uncertain)


@pytest.mark.parametrize("scope", ["shared", "per_world"])
def test_generic_diagnostic_native_failure_contract(compiled: Any, monkeypatch: Any, scope: str) -> None:
    rig = make_parent(compiled, "rnd", scope)
    begin(rig, retired=IDS[1:])
    capture = generic_api(rig.runtime)
    owner, method = (OwnedWorldBackend, "snapshot_with_capture") if scope == "per_world" else (SharedWorldBackend, "call")
    original, error = getattr(owner, method), RuntimeError("generic native local failure")

    def intercept(instance: Any, callback: Any, *, lineage: Any) -> Any:
        def fail(provider: Any) -> Any:
            callback(provider)
            raise error

        return original(instance, fail, lineage=lineage)

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, intercept)
        with pytest.raises(RuntimeError) as raised:
            rig.runtime.checkpoint_state()
        assert raised.value is error
    rig.runtime.quarantine_episode(accepted=rig.record.accepted, reason="runtime_failure")
    if scope == "shared":
        with pytest.raises(RuntimeError):
            capture()
    else:
        state = capture()
        assert state["bank"]["worlds"][0]["backend"]["healthy"] is False
        assert state["failure_reason"] == "runtime_failure"
    assert not rig.bank._completion_uncertain
