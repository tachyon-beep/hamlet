"""Unit tests for Scheduler (delay support)."""

import pytest

from townlet.effects.scheduler import MAX_DELAY_TICKS, MAX_SCHEDULED_ITEMS, Scheduler


def test_schedule_and_drain_due():
    sched = Scheduler(time_enabled=True)
    sched.schedule(commands=["a"], delay_ticks=0, world=0)

    due = sched.drain_due()
    assert len(due) == 1
    assert due[0].commands == ["a"]


def test_advance_drains_future_tick():
    sched = Scheduler(time_enabled=True)
    sched.schedule(commands=["a"], delay_ticks=2, world=0)

    assert sched.drain_due() == []  # nothing at tick 0
    due = sched.advance(2)
    assert len(due) == 1
    assert due[0].due_tick == 2


def test_schedule_respects_max_delay():
    sched = Scheduler(time_enabled=True)
    with pytest.raises(ValueError):
        sched.schedule(commands=[], delay_ticks=MAX_DELAY_TICKS + 1, world=0)


def test_schedule_disabled_time():
    sched = Scheduler(time_enabled=False)
    with pytest.raises(RuntimeError):
        sched.schedule(commands=[], delay_ticks=1, world=0)


def test_schedule_caps_total_items():
    sched = Scheduler(time_enabled=True)
    # Fill cap
    for i in range(MAX_SCHEDULED_ITEMS):
        sched.schedule(commands=[i], delay_ticks=0, world=0)

    with pytest.raises(RuntimeError):
        sched.schedule(commands=["overflow"], delay_ticks=0, world=0)


def test_cancel_by_scope_entity():
    sched = Scheduler(time_enabled=True)
    sched.schedule(commands=["a"], delay_ticks=1, scope="agent", entity_id=5, world=5)
    sched.schedule(commands=["b"], delay_ticks=1, scope="agent", entity_id=6, world=6)

    sched.cancel(scope="agent", entity_id=5)

    due = sched.advance(1)
    cmds = [item.commands for item in due]
    assert cmds == [["b"]]


def test_capacity_tracks_cancellation_drain_reset_and_restored_branches(monkeypatch):
    monkeypatch.setattr("townlet.effects.scheduler.MAX_SCHEDULED_ITEMS", 1)
    sched = Scheduler(time_enabled=True)

    def enqueue(world: int) -> None:
        sched.schedule([], 1, scope="agent", entity_id=world, effect_instance=(str(world), 0), world=world)

    enqueue(0)
    enqueue(1)
    snapshot = {tick: list(entries) for tick, entries in sched.pending.items()}
    sched.cancel("agent", 0)
    enqueue(0)
    sched.cancel_effect_instance(("0", 0))
    enqueue(0)
    with pytest.raises(RuntimeError, match="exceed cap"):
        enqueue(1)
    assert [item.world for item in sched.advance(1)] == [1, 0]
    enqueue(0)
    sched.reset()
    enqueue(0)
    sched.restore_pending(snapshot)
    for world in (0, 1):
        with pytest.raises(RuntimeError, match="exceed cap"):
            enqueue(world)
    assert [item.world for item in sched.advance(1)] == [0, 1]
    enqueue(1)


@pytest.mark.parametrize("invalid", [False, -1, 0.5])
def test_pending_work_needs_a_world(invalid):
    scheduler = Scheduler(time_enabled=True)
    with pytest.raises(ValueError, match="world"):
        scheduler.schedule([], 0, world=invalid)
    assert not scheduler.pending
