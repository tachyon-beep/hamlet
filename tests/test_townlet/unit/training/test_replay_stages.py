"""Retained examples keep their collection stage, and draws use only the eligible ones."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import replace

import numpy as np
import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.regressions.fixtures.replay_trace import (
    BUFFERS,
    CPU,
    RECORDING,
    add_rows,
    buffer_trace,
    draw,
    generators,
    learn_from,
    new_buffer,
    new_request,
    rows,
    sequence_policy,
)
from townlet.training.replay_stages import StageRuns
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer

NAMES = sorted(BUFFERS)
PRIORITIZED = [name for name in NAMES if "prioritized" in name]
SEQUENTIAL = [name for name in NAMES if name.startswith("sequential")]
MIXED = ((4, 0), (5, 1), (3, 0), (6, 1), (3, 2), (4, 0), (5, 1), (4, 0))  # 34 rows through a buffer of 24.


def fill(name, buffer, plan, *, start=0):
    for count, stage in plan:
        add_rows(name, buffer, start, count, collected_stage=stage)
        start += count
    return start


def contents(name, buffer):
    """Each retained reward, which names its row, with its collection stage, in the order a draw indexes them."""
    if name.startswith("sequential"):
        return [(reward, episode["collected_stage"]) for episode in buffer.episodes for reward in episode["rewards"].tolist()]
    return list(zip(buffer.rewards[: len(buffer)].tolist(), buffer.collected_stage[: len(buffer)].tolist(), strict=True))


def drawn(name, buffer, request, times=40):
    """Real rewards from many draws, without the padding of recurrent batches."""
    found = []
    for _ in range(times):
        batch, _ = draw(name, buffer, request)
        if name.startswith("sequential"):
            found.extend(row[:length] for row, length in zip(batch.rewards.tolist(), batch.lengths.tolist(), strict=True))
        else:
            found.extend([value] for value in batch.rewards.tolist())
    return found


def priorities(name, buffer):
    if name.startswith("sequential"):
        return np.concatenate([domain.priorities for domain in buffer._priority.domains]), buffer._priority.max_priority
    return buffer.priorities[: len(buffer)].copy(), buffer.max_priority


def learned(name, *, capacity=24, plan=MIXED):
    """A mixed-stage buffer whose priorities have already moved."""
    buffer = new_buffer(name, capacity=capacity)
    fill(name, buffer, plan)
    for _ in range(3):
        batch, _ = draw(name, buffer, new_request(name))
        learn_from(name, buffer, batch)
    return buffer


@pytest.mark.parametrize("name", NAMES)
def test_one_stage_draws_exactly_what_replay_drew_before_stages(name):
    expected = json.loads(RECORDING.read_text())["buffers"][name]
    actual = buffer_trace(name, collected_stage=0)
    assert len(actual) == len(expected) > 10
    for mine, recorded in zip(actual, expected, strict=True):
        for field in ("indices", "units", "rewards", "population", "generators"):
            assert mine[field] == recorded[field], field
        for field in ("weights", "probabilities"):
            assert np.array(mine[field]) == pytest.approx(np.array(recorded[field]), rel=1e-6), field


@pytest.mark.parametrize("name", NAMES)
def test_restricted_draw_matches_a_buffer_holding_only_the_eligible_rows(name):
    """The comparison buffer has no table, so it draws along the unrestricted path."""
    torch.manual_seed(3)
    buffer, request = learned(name), new_request(name)
    alone = new_buffer(name)
    eligible = [index for index, (_, stage) in enumerate(contents(name, buffer)) if stage == 1]
    if name.startswith("sequential"):
        for episode in buffer.episodes:
            if episode["collected_stage"] == 1:
                add_rows(name, alone, int(episode["rewards"][0]), len(episode["rewards"]), collected_stage=0)
    else:
        for index in eligible:
            add_rows(name, alone, int(buffer.rewards[index]), 1, collected_stage=0)
    if name.startswith("prioritized"):
        alone.priorities[: len(eligible)] = buffer.priorities[eligible]
        alone._sampler = copy.deepcopy(buffer._sampler)
    elif name.startswith("sequential_prioritized"):
        draw(name, alone, request)
        policy, _ = buffer._configuration()
        (domain,) = buffer._priority.domains
        windows = buffer._windows(buffer.episodes, domain.sequence_length, policy.sequence_mode)
        chosen = domain.priorities[[episode["collected_stage"] == 1 for episode, _, _ in windows]]
        alone._priority = replace(
            alone._priority,
            rng=copy.deepcopy(buffer._priority.rng),
            domains=(replace(alone._priority.domains[0], priorities=chosen),),
        )
    buffer.set_eligible_stages((False, True, False))
    assert buffer.readiness(request).eligible_transitions == alone.readiness(request).eligible_transitions == len(eligible) > 0

    python, torch_state = random.getstate(), torch.get_rng_state()
    left = [draw(name, buffer, request)[1] for _ in range(6)]
    random.setstate(python)
    torch.set_rng_state(torch_state)
    right = [draw(name, alone, request)[1] for _ in range(6)]
    for mine, reference in zip(left, right, strict=True):
        for field in ("rewards", "population", "weights", "probabilities", "generators"):
            assert mine[field] == reference[field], field


@pytest.mark.parametrize("name", NAMES)
def test_advance_and_retreat_leave_old_examples_unused_then_usable(name):
    torch.manual_seed(1)
    buffer, request = new_buffer(name, capacity=64), new_request(name)
    fill(name, buffer, ((6, 0), (5, 0)))
    first = contents(name, buffer)
    buffer.set_eligible_stages((False, True))
    fill(name, buffer, ((6, 1), (4, 1)), start=11)
    assert {value for row in drawn(name, buffer, request) for value in row} == set(map(float, range(11, 21)))
    buffer.set_eligible_stages((True, False))
    assert {value for row in drawn(name, buffer, request) for value in row} == set(map(float, range(11)))
    buffer.set_eligible_stages((True, True))
    assert buffer.eligible_stages is None
    assert {value for row in drawn(name, buffer, request) for value in row} == set(map(float, range(21)))
    assert contents(name, buffer)[:11] == first


@pytest.mark.parametrize("name", NAMES)
def test_no_eligible_example_refuses_without_spending_a_draw(name):
    buffer, request = learned(name, plan=((6, 0), (7, 0))), new_request(name)
    buffer.set_eligible_stages((False, True))
    before, state = generators(name, buffer), buffer.serialize()
    ready = buffer.readiness(request)
    assert (ready.ready, ready.reason, ready.retained_transitions) == (False, "no_eligible_examples", 13)
    assert (ready.eligible_transitions, ready.sampleable_units) == (0, 0)
    with pytest.raises(ValueError):
        buffer.sample_batch(request, lineage=None)
    assert generators(name, buffer) == before
    assert_checkpoint_equal(buffer.serialize(), state, "buffer")
    empty = new_buffer(name)
    empty.set_eligible_stages((False, True))
    assert empty.readiness(request).reason == "warmup"


@pytest.mark.parametrize("name", NAMES)
def test_warmup_counts_only_eligible_examples(name):
    buffer = new_buffer(name, capacity=64)
    fill(name, buffer, ((9, 0), (4, 1)))
    request = new_request(name, minimum=5)
    assert buffer.readiness(request).ready
    buffer.set_eligible_stages((False, True))
    ready = buffer.readiness(request)
    assert (ready.reason, ready.retained_transitions, ready.eligible_transitions) == ("warmup", 13, 4)
    fill(name, buffer, ((4, 1),), start=13)
    assert buffer.readiness(request).ready


@pytest.mark.parametrize("name", NAMES)
def test_eviction_keeps_each_survivor_with_its_own_stage(name):
    torch.manual_seed(2)
    buffer, history, start = new_buffer(name, capacity=11), {}, 0
    for count, stage in ((4, 0), (3, 1), (5, 0), (2, 2), (4, 1), (4, 1), (3, 0), (11, 2), (3, 1), (4, 0)):
        fill(name, buffer, ((count, stage),), start=start)
        history.update({float(row): stage for row in range(start, start + count)})
        start += count
        held = contents(name, buffer)
        assert held and all(history[reward] == stage for reward, stage in held)
        if not name.startswith("sequential"):
            assert {reward for reward, _ in held} == set(map(float, range(max(0, start - 11), start)))
        for active in range(3):
            table = tuple(stage == active for stage in range(3))
            buffer.set_eligible_stages(table)
            request = new_request(name, batch=1, minimum=1, length=2)
            usable = {reward for reward, stage in held if stage == active}
            assert buffer.readiness(request).eligible_transitions == len(usable)
            if name.endswith("full"):  # One row left by eviction cannot fill a two-row window.
                whole = [episode for episode in buffer.episodes if episode["collected_stage"] == active and len(episode["rewards"]) > 1]
                usable = {reward for episode in whole for reward in episode["rewards"].tolist()}
            if usable:
                assert {value for row in drawn(name, buffer, request, 60) for value in row} == usable
        buffer.set_eligible_stages(None)


@pytest.mark.parametrize("name", SEQUENTIAL)
def test_restricted_windows_stay_inside_one_eligible_episode(name):
    buffer, episodes, start = new_buffer(name, capacity=64), {}, 0
    for number, count in enumerate((5, 4, 6, 3, 5, 4)):
        add_rows(name, buffer, start, count, collected_stage=number % 2)
        episodes.update({float(row): number for row in range(start, start + count)})
        start += count
    buffer.set_eligible_stages((True, False))
    windows = drawn(name, buffer, new_request(name))
    assert {episodes[window[0]] for window in windows} == {0, 2, 4}
    lengths = {len(window) for window in windows}
    assert max(lengths) == 3 and (len(lengths) == 1 or name.endswith("prefix"))
    for window in windows:
        assert window == [window[0] + step for step in range(len(window))]
        assert len({episodes[value] for value in window}) == 1


@pytest.mark.parametrize("seed", range(4))
def test_runs_agree_with_a_scan_of_every_row(seed):
    choose, capacity = np.random.default_rng(seed), 13
    runs, column, position, size = StageRuns(()), np.zeros(capacity, dtype=np.int64), 0, 0
    for _ in range(60):
        count, stage = int(choose.integers(1, capacity + 1)), int(choose.integers(0, 3))
        runs.append(count, stage, evicted=max(0, size + count - capacity))
        column[(position + np.arange(count)) % capacity] = stage
        position, size = (position + count) % capacity, min(capacity, size + count)
        oldest = (position - size) % capacity
        assert runs.column(oldest=oldest).tolist() == column[:size].tolist()
        assert runs.highest == column[:size].max()
        for table in ((True, False, False), (False, True, True), (False, False, True)):
            expected = np.flatnonzero(np.array(table)[column[:size]])
            slots = runs.eligible_slots(table, oldest=oldest, capacity=capacity)
            assert slots.count == runs.eligible_rows(table) == expected.size
            if expected.size:
                assert slots.slots(np.arange(expected.size)).tolist() == expected.tolist()
                assert slots.gather(np.arange(capacity)).tolist() == expected.tolist()
        rebuilt = StageRuns.from_column(column[:size], oldest=oldest)
        assert list(rebuilt._runs) == list(runs._runs)


@pytest.mark.parametrize("name", PRIORITIZED)
def test_identity_rule_changes_no_bit(name):
    buffer = learned(name)
    before = buffer.serialize()
    buffer.remap_priorities(lambda priority, stage, maximum: priority, active_stage=1)
    assert_checkpoint_equal(buffer.serialize(), before, "buffer")


@pytest.mark.parametrize("name", PRIORITIZED)
def test_reset_rule_maps_every_example_and_the_running_maximum(name):
    buffer = learned(name)
    buffer.set_eligible_stages((False, True, False))
    assert priorities(name, buffer)[1] > 2
    buffer.remap_priorities(lambda priority, stage, maximum: torch.ones_like(priority), active_stage=1)
    values, maximum = priorities(name, buffer)
    assert values.tolist() == [1.0] * len(values) and maximum == 1.0


@pytest.mark.parametrize("name", PRIORITIZED)
def test_stage_rule_sees_each_stage_and_treats_the_maximum_as_active(name):
    buffer = learned(name)
    buffer.set_eligible_stages((False, True, False))
    before, maximum = priorities(name, buffer)
    if name.startswith("sequential"):
        policy, _ = buffer._configuration()
        windows = buffer._windows(buffer.episodes, 3, policy.sequence_mode)
        stages = np.array([episode["collected_stage"] for episode, _, _ in windows])
    else:
        stages = np.array([stage for _, stage in contents(name, buffer)])
    assert set(stages) == {0, 1, 2}
    seen = []

    def rule(priority, stage, running):
        seen.append((priority.dtype, running))
        return priority * torch.tensor([0.5, 0.25, 0.125], dtype=torch.float64)[stage]

    buffer.remap_priorities(rule, active_stage=1)
    after, new_maximum = priorities(name, buffer)
    assert seen == [(torch.float64, maximum)]
    assert after.tolist() == (before * np.array([0.5, 0.25, 0.125])[stages]).tolist()
    assert new_maximum == max(maximum * 0.25, after.max())
    fill(name, buffer, ((4, 1),), start=100)
    draw(name, buffer, new_request(name))
    assert priorities(name, buffer)[0].max() == pytest.approx(new_maximum)


def _bad(value):
    def rule(priority, stage, maximum):
        priority[len(priority) // 2] = value
        return priority

    return rule


REFUSED = {
    "nan": (_bad(float("nan")), "finite positive"),
    "infinite": (_bad(float("inf")), "finite positive"),
    "zero": (_bad(0.0), "finite positive"),
    "negative": (_bad(-1.0), "finite positive"),
    "bad_maximum": (lambda p, s, m: torch.cat((p[:-1], p.new_tensor([float("nan")]))), "finite positive"),
    "short": (lambda p, s, m: p[:-1], "one float64 priority per example"),
    "float32": (lambda p, s, m: p.float(), "one float64 priority per example"),
    "array": (lambda p, s, m: p.numpy(), "one float64 priority per example"),
    "raises": (lambda p, s, m: p.fill_(9.0) / 0 + {}["missing"], "missing"),
}


@pytest.mark.parametrize("fault", sorted(REFUSED))
@pytest.mark.parametrize("name", PRIORITIZED)
def test_refused_rule_leaves_the_buffer_unchanged(name, fault):
    buffer = learned(name)
    before, (rule, message) = buffer.serialize(), REFUSED[fault]
    with pytest.raises((ValueError, KeyError), match=message):
        buffer.remap_priorities(rule, active_stage=1)
    assert_checkpoint_equal(buffer.serialize(), before, "buffer")


@pytest.mark.parametrize("value", [1e300, 1e-300])
def test_flat_rule_must_survive_float32_storage(value):
    buffer = learned("prioritized_without_replacement")
    before = buffer.serialize()
    with pytest.raises(ValueError, match="float32"):
        buffer.remap_priorities(lambda p, s, m: torch.full_like(p, value), active_stage=0)
    assert_checkpoint_equal(buffer.serialize(), before, "buffer")


@pytest.mark.parametrize("lowered", [False, True], ids=["priorities_kept", "priorities_far_below_one"])
@pytest.mark.parametrize("name", NAMES)
def test_restore_keeps_stages_and_the_next_draw_but_never_the_table(name, lowered):

    torch.manual_seed(4)
    live, request = learned(name), new_request(name)
    live.set_eligible_stages((False, True, False))
    if lowered and name in PRIORITIZED:
        live.remap_priorities(lambda p, s, m: p * 1e-9, active_stage=1)
    state = live.serialize()
    assert not any("eligible" in key for key in state)
    restored = new_buffer(name)
    restored.set_eligible_stages((False, False, True))
    restored.load_from_serialized(state, lineage=None)
    assert restored.eligible_stages is None
    assert contents(name, restored) == contents(name, live)
    restored.set_eligible_stages((False, True, False))
    traces = []
    python, torch_state = random.getstate(), torch.get_rng_state()
    for buffer in (live, restored):
        random.setstate(python)
        torch.set_rng_state(torch_state)
        trace = []
        for step in range(4):
            batch, record = draw(name, buffer, request)
            learn_from(name, buffer, batch)
            add_rows(name, buffer, 200 + 4 * step, 4, collected_stage=step % 3)
            trace.append(record)
        traces.append(trace)
    assert traces[0] == traces[1]
    assert_checkpoint_equal(restored.serialize(), live.serialize(), "buffer")


@pytest.mark.parametrize("name", NAMES)
def test_stage_and_table_are_checked_before_anything_changes(name):
    buffer = new_buffer(name)
    fill(name, buffer, ((4, 0), (4, 2)))
    before = buffer.serialize()
    for stage in (True, -1, 1.0, None, 2**31):
        with pytest.raises(ValueError, match="collected_stage"):
            add_rows(name, buffer, 8, 2, collected_stage=stage)
    with pytest.raises(TypeError, match="collected_stage"):
        add_rows(name, buffer, 8, 2)
    for table in ((), [True, False, True], (1, 0, 1)):
        with pytest.raises(ValueError, match="nonempty tuple"):
            buffer.set_eligible_stages(table)
    for table in ((False, True), (True, True)):
        with pytest.raises(ValueError, match="retains an example from stage 2"):
            buffer.set_eligible_stages(table)
    assert buffer.eligible_stages is None
    buffer.set_eligible_stages((True, False, True))
    with pytest.raises(ValueError, match="outside the 3 declared stage"):
        add_rows(name, buffer, 8, 2, collected_stage=3)
    assert_checkpoint_equal(buffer.serialize(), before, "buffer")


@pytest.mark.parametrize("name", ["uniform", "prioritized_with_replacement", "sequential_uniform_full"])
def test_callers_that_name_no_stage_collect_the_only_stage(name):
    buffer, data = new_buffer(name), rows(0, 3)
    if name.startswith("sequential"):
        policy = sequence_policy(name)
        buffer = SequentialReplayBuffer.for_replay(24, CPU, options=policy, action_dim=3, legality_mode="unconstrained")

    def store():
        if name.startswith("sequential"):
            buffer.store_episode(data)
        else:
            buffer.push(data["observations"], data["actions"], data["rewards"], data["next_observations"], data["dones"])

    store()
    assert contents(name, buffer) == [(0.0, 0), (1.0, 0), (2.0, 0)]
    buffer.set_eligible_stages((True, False))
    with pytest.raises(ValueError, match="name their collection stage"):
        store()
    assert len(contents(name, buffer)) == 3


@pytest.mark.parametrize("name", NAMES)
def test_restore_refuses_missing_or_malformed_stages(name):
    source, target = learned(name), learned(name, plan=((6, 1), (5, 1)))
    before = target.serialize()

    def damage(value):
        state = copy.deepcopy(source.serialize())
        holder = state["episodes"][0] if name.startswith("sequential") else state
        if value is None:
            del holder["collected_stage"]
        elif name.startswith("sequential"):
            holder["collected_stage"] = value
        else:
            holder["collected_stage"][0] = value
        return state

    for value in (None, -1):
        with pytest.raises(ValueError):
            target.load_from_serialized(damage(value), lineage=None)
    old = source.serialize()
    obsolete = (old["format_version"] - 1,)
    if name.startswith("sequential"):
        # The two recurrent formats share one sequence of numbers, so the number below a current one may be current too.
        obsolete = (17, 18, 20)
    for version in obsolete:
        old["format_version"] = version
        with pytest.raises(ValueError, match="version"):
            target.load_from_serialized(old, lineage=None)
    assert_checkpoint_equal(target.serialize(), before, "buffer")
