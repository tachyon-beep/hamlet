"""Unit tests for Scheduler (delay support)."""

import pytest

from tests.test_townlet.helpers.execution_limits import declared_limits
from townlet.effects.scheduler import UNDELAYED, Scheduler


def test_schedule_and_drain_due():
    sched = Scheduler(time_enabled=True, limits=declared_limits())
    sched.schedule(commands=["a"], delay_ticks=0, world=0)

    due = sched.drain_due()
    assert len(due) == 1
    assert due[0].commands == ["a"]


def test_advance_drains_future_tick():
    sched = Scheduler(time_enabled=True, limits=declared_limits())
    sched.schedule(commands=["a"], delay_ticks=2, world=0)

    assert sched.drain_due() == []  # nothing at tick 0
    due = sched.advance(2)
    assert len(due) == 1
    assert due[0].due_tick == 2


def test_schedule_respects_the_declared_delay():
    sched = Scheduler(time_enabled=True, limits=declared_limits(max_delay_ticks=7))
    sched.schedule(commands=[], delay_ticks=7, world=0)
    with pytest.raises(
        ValueError, match=r"world 2 at tick 0.*8 ticks exceeds `execution_limits.max_delay_ticks` 7 declared at effects.yaml:1"
    ):
        sched.schedule(commands=[], delay_ticks=8, world=2)


def test_schedule_disabled_time():
    sched = Scheduler(time_enabled=False, limits=declared_limits())
    with pytest.raises(RuntimeError):
        sched.schedule(commands=[], delay_ticks=1, world=0)


def test_schedule_caps_total_items():
    sched = Scheduler(time_enabled=True, limits=declared_limits(max_pending_per_world=25))
    # Fill cap
    for i in range(25):
        sched.schedule(commands=[i], delay_ticks=0, world=0)

    with pytest.raises(RuntimeError, match=r"world 0 at tick 0.*`execution_limits.max_pending_per_world` 25 declared at effects.yaml:1"):
        sched.schedule(commands=["overflow"], delay_ticks=0, world=0)


def test_cancel_by_scope_entity():
    sched = Scheduler(time_enabled=True, limits=declared_limits())
    sched.schedule(commands=["a"], delay_ticks=1, scope="agent", entity_id=5, world=5)
    sched.schedule(commands=["b"], delay_ticks=1, scope="agent", entity_id=6, world=6)

    sched.cancel(scope="agent", entity_id=5)

    due = sched.advance(1)
    cmds = [item.commands for item in due]
    assert cmds == [["b"]]


def test_capacity_tracks_cancellation_drain_reset_and_restored_branches():
    sched = Scheduler(time_enabled=True, limits=declared_limits(max_pending_per_world=1))

    def enqueue(world: int) -> None:
        sched.schedule([], 1, scope="agent", entity_id=world, effect_instance=(str(world), 0), world=world)

    enqueue(0)
    enqueue(1)
    snapshot = {tick: list(entries) for tick, entries in sched.pending.items()}
    sched.cancel("agent", 0)
    enqueue(0)
    sched.cancel_effect_instance(("0", 0))
    enqueue(0)
    with pytest.raises(RuntimeError, match="max_pending_per_world"):
        enqueue(1)
    assert [item.world for item in sched.advance(1)] == [1, 0]
    enqueue(0)
    sched.reset()
    enqueue(0)
    sched.restore_pending(snapshot)
    for world in (0, 1):
        with pytest.raises(RuntimeError, match="max_pending_per_world"):
            enqueue(world)
    assert [item.world for item in sched.advance(1)] == [0, 1]
    enqueue(1)


@pytest.mark.parametrize("invalid", [False, -1, 0.5])
def test_pending_work_needs_a_world(invalid):
    scheduler = Scheduler(time_enabled=True, limits=declared_limits())
    with pytest.raises(ValueError, match="world"):
        scheduler.schedule([], 0, world=invalid)
    assert not scheduler.pending


def test_a_long_scheduling_chain_keeps_both_ends():
    chain = UNDELAYED
    for tick in range(20):
        chain = chain.then("effects.yaml:9", tick).then("effects.yaml:9", tick)
    steps = chain.steps()
    assert steps[0] == "delay at effects.yaml:9 in tick 0 (x2)" and steps[-1] == "delay at effects.yaml:9 in tick 19 (x2)"
    assert steps[4] == "(12 more)" and len(steps) == 9
