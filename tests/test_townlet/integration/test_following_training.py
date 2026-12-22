"""The training feed shows what the learner did in the chosen world, and training never notices it."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.feed_run import read_feed, train
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL, offer_pack
from tests.test_townlet.helpers.transactions import transaction_pack
from tests.test_townlet.helpers.viewer_client import play_episode
from tests.test_townlet.integration.test_interaction_reporting import OWNED_BATCHES, RESTARTS, SWITCHES, _follow, _pack
from townlet.demo import training_feed
from townlet.demo.database import read_attempt_history
from townlet.demo.decision_record import DecisionCapture
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.demo.training_feed import FeedReader, FeedWriter, feed_path, request_world
from townlet.environment.action_mask_builder import ActionMaskBuilder
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.vectorized import VectorizedPopulation

TICKS = 32


def _offers(root: Path, monkeypatch: pytest.MonkeyPatch, *, follow: str, ticks: int = 12) -> tuple[list[dict], list[dict]]:
    seen = _follow(monkeypatch, (RESTARTS, SWITCHES))
    train(_pack(root / "run", time_limit=ticks), root, level=OFFER_LEVEL, follow=follow, max_episodes=1)
    return seen, read_feed(root)[1]


def test_a_fall_through_shows_the_refused_offer_and_the_one_that_resolved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """World w1 loses its unfinished Job on the tick that Bed completes. World w0 never stops working at Job."""
    seen, entries = _offers(tmp_path, monkeypatch, follow="w1")
    assert [entry["tick"] for entry in entries] == list(range(12))
    refused = entries[3]
    assert refused["refused_offers"] == ["Job"]
    assert refused["interaction"] == {"resolved": "Bed", "completed": True, "interrupted": "Job", "elapsed_ticks": 1}
    assert refused["events"]["world_id"] == "w1"
    # Bed is used up, so the next attempt refuses both offers and resolves nothing.
    assert entries[4]["refused_offers"] == ["Job", "Bed"] and entries[4]["interaction"]["resolved"] is None
    assert [entry["refused_offers"] for entry in entries if entry["tick"] not in (3, 4)] == [[]] * 10
    for entry, tick in zip(entries, seen, strict=True):
        assert entry["interaction"] == tick["facts"][1]
        assert entry["reward"] == tick["rewards"][1]
        assert entry["successor"]["observation"] == tick["observations"][1].tolist()
    for entry, following in zip(entries, entries[1:], strict=False):
        assert following["entry"]["observation"] == entry["successor"]["observation"]
        assert following["entry"]["action_masks"] == entry["successor"]["action_masks"]


def test_two_interrupted_attempts_are_four_ticks_two_interruptions_and_no_completion(tmp_path: Path, monkeypatch) -> None:
    _, entries = _offers(tmp_path, monkeypatch, follow="w0", ticks=6)
    job, bed = entries[-1]["offers"]
    assert (job["name"], job["interaction_ticks"], job["interruptions"], job["completions"]) == ("Job", 4, 2, 0)
    assert (bed["name"], bed["interaction_ticks"], bed["interruptions"], bed["completions"]) == ("Bed", 0, 0, 0)
    # A world without places has no occupancy to report.
    assert (job["occupied_ticks"], job["arrivals"]) == (None, None)


def test_places_are_read_before_and_after_the_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = offer_pack(tmp_path / "pack", spatial=True)
    edit_yaml(pack / "levels" / OFFER_LEVEL / "run.yaml", lambda doc: doc["run"]["identity"].update(worlds=2, episodes=1))
    # Four cells, of which two hold an offer.
    small = [{"size": 2, "boundary": "clamp"}] * 2
    edit_yaml(pack / "levels" / OFFER_LEVEL / "arena.yaml", lambda doc: doc["arena"].update(axes=small))
    moves = []
    step = VectorizedPopulation.step_population

    def observe(population, env):
        before = env.positions[1].tolist()
        result = step(population, env)
        moves.append((before, env.positions[1].tolist()))
        return result

    monkeypatch.setattr(VectorizedPopulation, "step_population", observe)
    train(pack, tmp_path, level=OFFER_LEVEL, follow="w1")
    _, entries = read_feed(tmp_path)
    assert [(entry["entry"]["position"], entry["position"]) for entry in entries] == moves[: len(entries)]
    assert any(before != after for before, after in moves)
    for offer in entries[-1]["offers"]:
        place = entries[-1]["layout"][offer["name"]]
        assert offer["occupied_ticks"] == sum(after == place for _, after in moves[: len(entries)])
        assert offer["arrivals"] == sum(after == place != before for before, after in moves[: len(entries)])
    assert sum(offer["arrivals"] for offer in entries[-1]["offers"]) > 0


def test_the_acting_model_is_the_one_before_the_update_it_causes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    acting = []
    step = VectorizedPopulation.step_population

    def observe(population, env):
        before = population.clock_ledger.optimizer_updates, float(population.current_epsilons[1]), population.current_obs[1].tolist()
        result = step(population, env)
        acting.append((*before, result.info["q_values"][1], population.clock_ledger.optimizer_updates))
        return result

    monkeypatch.setattr(VectorizedPopulation, "step_population", observe)
    train(transaction_pack(tmp_path / "pack", worlds=2), tmp_path, level="L0", follow="w1")
    _, entries = read_feed(tmp_path)
    assert [
        (entry["entry"]["optimizer_updates"], entry["entry"]["epsilon"], entry["entry"]["observation"], entry["entry"]["q_values"])
        for entry in entries
    ] == [reading[:4] for reading in acting]
    assert any(before != after for before, *_, after in acting)


def test_every_decision_counts_once_in_the_standing_of_its_attempt(tmp_path: Path) -> None:
    train(transaction_pack(tmp_path / "pack", worlds=2), tmp_path, level="L0", follow="w1")
    reader, entries = read_feed(tmp_path)
    assert [(entry["batch_episode"], entry["tick"]) for entry in entries] == [(batch, tick) for batch in range(3) for tick in range(TICKS)]
    payments = [entry["reward"] for entry in entries]
    assert any(payments)
    for index, entry in enumerate(entries):
        # The episode's payment so far. An episode starts from nothing.
        assert entry["episode_reward"] == pytest.approx(sum(payments[index - entry["tick"] : index + 1]))
    state = reader.state
    assert (state.attempt, state.accepted, state.retained, state.withdrawn, state.ended) == (3, 3, 3, 0, "complete")
    assert (state.latest, state.dropped) == (3 * TICKS - 1, 0)
    recorded = [record.attempt_id for record in read_attempt_history(tmp_path / "metrics.db", limit=None)]
    assert [entry["attempt"] for entry in entries] == [attempt for attempt in recorded for _ in range(TICKS)]
    assert [reader.slot(entry["cursor"]).attempt for entry in entries] == [entry["batch_episode"] + 1 for entry in entries]
    assert [entry["attempt_first"] for entry in entries] == [entry["cursor"] - entry["tick"] for entry in entries]


def test_a_payment_that_could_not_be_recorded_counts_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The capture fails after it has read the payment, on the first tick that pays."""
    delivered: list[float] = []
    leave, effects = DecisionCapture.leave, VectorizedHamletEnv.effect_records_for_lane
    paying = [False]

    def watch(capture: DecisionCapture, **state: Any) -> Any:
        delivered.append(float(state["rewards"][capture.lane]))
        paying[0] = delivered[-1] != 0.0 and len([payment for payment in delivered if payment]) == 1
        return leave(capture, **state)

    def fail(env: VectorizedHamletEnv, lane: int) -> Any:
        if paying[0]:
            raise RuntimeError("no reading")
        return effects(env, lane)

    monkeypatch.setattr(DecisionCapture, "leave", watch)
    monkeypatch.setattr(VectorizedHamletEnv, "effect_records_for_lane", fail)
    train(transaction_pack(tmp_path / "pack", worlds=2), tmp_path, level="L0", follow="w1", max_episodes=1)
    reader = FeedReader(feed_path(tmp_path / "metrics.db"))
    missed = next(cursor for cursor, payment in enumerate(delivered) if payment)
    assert reader.read(missed) == "not recorded" and missed < TICKS - 1
    for cursor in range(missed + 1, TICKS):
        _, entry = reader.read(cursor)
        assert entry["episode_reward"] == pytest.approx(sum(delivered[: cursor + 1]))
    reader.close()


def test_a_retried_tick_has_the_same_name_and_another_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = transaction_pack(tmp_path / "pack", worlds=2)
    step = VectorizedPopulation.step_population
    with monkeypatch.context() as patch:

        def shutdown(population, env):
            result = step(population, env)
            if population.clock_ledger.vector_ticks == TICKS + 5:
                runners[0].should_shutdown = True
            return result

        runners: list[DemoRunner] = []
        initialise = DemoRunner.__init__
        patch.setattr(DemoRunner, "__init__", lambda self, *args, **kwargs: (runners.append(self), initialise(self, *args, **kwargs))[1])
        patch.setattr(VectorizedPopulation, "step_population", shutdown)
        train(pack, tmp_path, level="L0", follow="w1")
    reader, before = read_feed(tmp_path)
    assert (reader.state.accepted, reader.state.withdrawn, reader.state.withdrawn_reason) == (1, 2, "shutdown")
    assert len(before) == TICKS + 5
    assert [reader.state.standing(reader.slot(cursor).attempt) for cursor in (0, TICKS - 1, TICKS)] == ["retained", "retained", "withdrawn"]
    train(pack, tmp_path, level="L0", follow="w1")
    assert reader.replaced()
    _, after = read_feed(tmp_path)
    logical = ("batch_episode", "tick", "events", "action", "entry", "reward", "successor")
    assert [{key: entry[key] for key in logical} for entry in before[TICKS:]] == [
        {key: entry[key] for key in logical} for entry in after[:5]
    ]
    assert {entry["attempt"] for entry in before[TICKS:]}.isdisjoint(entry["attempt"] for entry in after)
    assert after[0]["episode_reward"] == after[0]["reward"]


def test_another_world_is_followed_from_the_next_batch_in_a_new_feed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = transaction_pack(tmp_path / "pack", worlds=2)
    step = VectorizedPopulation.step_population
    readers: list[FeedReader] = []

    def switch(population, env):
        if population.clock_ledger.vector_ticks == 5:
            readers.append(FeedReader(feed_path(tmp_path / "metrics.db")))
            request_world(tmp_path / "metrics.db", "w0")
        if population.clock_ledger.vector_ticks == TICKS + 5:
            request_world(tmp_path / "metrics.db", "nowhere")
        return step(population, env)

    monkeypatch.setattr(VectorizedPopulation, "step_population", switch)
    train(pack, tmp_path, level="L0", follow="w1")
    old, (new, entries) = readers[0], read_feed(tmp_path)
    assert old.refresh().ended == "complete" and old.replaced() and old.state.latest == TICKS - 1
    assert (old.identity.world_id, new.identity.world_id) == ("w1", "w0")
    assert old.identity.feed_id != new.identity.feed_id
    assert [(entry["batch_episode"], entry["events"]["world_id"]) for entry in entries] == [(1, "w0")] * TICKS + [(2, "w0")] * TICKS
    assert not (tmp_path / "metrics.db.feed-request").exists()


def test_a_small_feed_drops_the_oldest_decisions_and_says_so(tmp_path: Path) -> None:
    pack = transaction_pack(tmp_path / "pack", worlds=2)
    train(pack, tmp_path, level="L0", follow="w1", limit=training_feed.MIN_FEED_BYTES)
    reader, entries = read_feed(tmp_path)
    assert feed_path(tmp_path / "metrics.db").stat().st_size == training_feed.MIN_FEED_BYTES
    assert 0 < reader.state.first and reader.state.latest == 3 * TICKS - 1
    assert reader.read(0) == "overwritten"
    assert [entry["cursor"] for entry in entries] == list(range(reader.state.first, 3 * TICKS))


def _hold(path: str, ready: Any) -> None:
    """Child process: open the feed and read it until it is stopped or killed."""
    reader = FeedReader(Path(path))
    ready.set()
    while True:
        reader.refresh()
        reader.read(max(reader.state.first, 0))


def _evidence(runner: DemoRunner, choices: list) -> dict[str, Any]:
    checkpoint = runner._last_native_checkpoint
    with closing(sqlite3.connect(runner.db_path)) as connection:
        batches = [json.loads(row[0]) for row in connection.execute(OWNED_BATCHES)]
        episodes = connection.execute("SELECT * FROM episodes ORDER BY episode_id").fetchall()
    return {
        "choices": choices,
        "batches": batches,
        "episodes": [(row[0], *row[2:]) for row in episodes],
        **{
            name: checkpoint[name]
            for name in ("population_state", "curriculum_state", "vfs_persistent_state", "vfs_random_state", "native_boundary")
        },
    }


def _draw_availability(pack: Path) -> None:
    """Have each world draw on each tick whether each offer is available."""

    def gates(document: Any) -> None:
        for offer in document["affordances"]["affordances"]:
            offer["available_when"] = "uniform(0.0, 1.0) < 0.5"

    edit_yaml(pack / "levels" / OFFER_LEVEL / "affordances.yaml", gates)


def _entry_masks(monkeypatch: pytest.MonkeyPatch, lane: int) -> list[tuple[dict[str, bool], bool]]:
    """What the policy's own request for its entry mask read about each offer, and whether it left INTERACT legal."""
    seen: list[tuple[dict[str, bool], bool]] = []
    masks, build = VectorizedHamletEnv.get_action_masks, ActionMaskBuilder.build

    def entry(env: VectorizedHamletEnv) -> torch.Tensor:
        read: dict[str, bool] = {}

        def spy(builder: ActionMaskBuilder, **state: Any) -> torch.Tensor:
            offered = state["affordance_open"]

            def is_open(name: str) -> torch.Tensor:
                found = offered(name)
                read[name] = bool(found[lane])
                return found

            return build(builder, **{**state, "affordance_open": is_open})

        with monkeypatch.context() as patch:
            patch.setattr(ActionMaskBuilder, "build", spy)
            result = masks(env)
        seen.append((read, bool(result[lane, env.action_ids["INTERACT"]])))
        return result

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(VectorizedHamletEnv, "get_action_masks", entry)
    return seen


def _assert_reported(reported: list[dict[str, bool]], masked: list[tuple[dict[str, bool], bool]]) -> None:
    # Both offers are always in reach here, so availability alone decides whether INTERACT is legal.
    assert [(row, any(row.values())) for row in reported] == masked and len(masked) > 4
    assert len({tuple(row.values()) for row in reported}) > 1, "nothing was drawn"


def test_training_reports_the_drawn_availability_that_the_entry_mask_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = _pack(tmp_path / "run")
    _draw_availability(pack)
    masked = _entry_masks(monkeypatch, 1)
    train(pack, tmp_path, level=OFFER_LEVEL, follow="w1", max_episodes=1)
    _assert_reported([{offer["name"]: offer["available"] for offer in entry["offers"]} for entry in read_feed(tmp_path)[1]], masked)


def test_a_world_draws_the_same_availability_alone_and_beside_neighbours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """From the mask that opens an episode on, world w0 reads the same draws whatever the others do."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    build = VectorizedHamletEnv._build_action_masks
    drawn: dict[int, dict[tuple[int, int], list[bool]]] = {1: {}, 3: {}}
    windows = []

    def read(env: VectorizedHamletEnv) -> torch.Tensor:
        if not bool(env.dones[0]):
            now = env.vfs_randomness.context.world_episode_seqs[0], env.global_tick
            offers = [bool(env._affordance_open_mask(name)[0]) for name in env.affordance_slots]
            # Every mask of one instant reads one draw, inside the opening window and after it.
            assert drawn[env.num_agents].setdefault(now, offers) == offers
            windows.append((now[1], env._participation_busy))
        return build(env)

    monkeypatch.setattr(VectorizedHamletEnv, "_build_action_masks", read)
    for worlds in drawn:
        pack = _pack(tmp_path / f"run{worlds}", episodes=3)
        _draw_availability(pack)
        edit_yaml(pack / "levels" / OFFER_LEVEL / "run.yaml", lambda doc, n=worlds: doc["run"]["identity"].update(worlds=n))
        train(pack, tmp_path / f"run{worlds}", level=OFFER_LEVEL, follow=None)
    alone, beside = drawn[1], drawn[3]
    shared = alone.keys() & beside.keys()
    assert {(episode, 0) for episode in (1, 2, 3)} <= shared and len(shared) > 12
    assert {now: alone[now] for now in shared} == {now: beside[now] for now in shared}
    assert len({tuple(offers) for offers in alone.values()}) > 1, "nothing was drawn"
    assert {tick for tick, busy in windows if busy} == {0}


def test_policy_play_reports_the_drawn_availability_that_the_entry_mask_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = _pack(tmp_path / "run")
    _draw_availability(pack)
    masked = _entry_masks(monkeypatch, 0)
    server = LiveInferenceServer(
        tmp_path, OFFER_LEVEL, config_dir=pack, world_roster=WorldRosterDeclaration(("w0", "w1")), source_run_id="fresh"
    )
    server._initialize_components()
    frames = [message for message in play_episode(server) if message["type"] == "state_update"]
    _assert_reported([{offer["name"]: offer["available"] for offer in frame["offers"]} for frame in frames], masked)


@pytest.mark.parametrize("family", ["transactions", "offers", "lottery"])
def test_training_is_bitwise_the_same_whoever_watches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """The learner's inputs, draws, samples, updates and results do not move for any reader or feed failure."""
    if family == "transactions":
        level, pack = "L0", transaction_pack(tmp_path / "pack", worlds=2)
    else:
        level, pack = OFFER_LEVEL, _pack(tmp_path / "offers")
    if family == "lottery":
        _draw_availability(pack)
    step = VectorizedPopulation.step_population

    def run(name: str, *, follow: str | None, reader: str | None = None) -> dict[str, Any]:
        root, choices, children = tmp_path / name, [], []

        def observe(population, env):
            if reader == "switch" and population.clock_ledger.vector_ticks == 3:
                request_world(root / "metrics.db", "w0")
            elif reader is not None and population.clock_ledger.vector_ticks == 3:
                context = multiprocessing.get_context("spawn")
                ready = context.Event()
                child = context.Process(target=_hold, args=(str(feed_path(root / "metrics.db")), ready), daemon=True)
                child.start()
                children.append(child)
                assert ready.wait(60)
                os.kill(child.pid, signal.SIGSTOP if reader == "stalled" else signal.SIGKILL)
            result = step(population, env)
            choices.append((result.actions.tolist(), result.rewards.tolist(), result.info["q_values"], result.observations.tolist()))
            return result

        with monkeypatch.context() as patch:
            patch.setattr(VectorizedPopulation, "step_population", observe)
            runner = train(pack, root, level=level, follow=follow, limit=training_feed.MIN_FEED_BYTES)
        for child in children:
            child.kill()
            child.join()
        assert len(children) == (reader in ("stalled", "killed"))
        return _evidence(runner, choices)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError("no space")

    alone = run("alone", follow=None)
    assert not feed_path(tmp_path / "alone/metrics.db").exists()
    runs = {"feed": run("feed", follow="w1")}
    runs.update({reader: run(reader, follow="w1", reader=reader) for reader in ("stalled", "killed", "switch")})
    for owner, method in ((FeedWriter, "append"), (FeedWriter, "__init__"), (DecisionCapture, "enter"), (DecisionCapture, "leave")):
        with monkeypatch.context() as patch:
            patch.setattr(owner, method, broken)
            runs[f"{owner.__name__}.{method}"] = run(f"broken-{method}-{owner.__name__}", follow="w1")
    for name, watched in runs.items():
        assert watched.keys() == alone.keys()
        assert_checkpoint_equal(watched, alone)
        assert watched["choices"] == alone["choices"], name
    if family == "transactions":
        assert runs["feed"]["population_state"]["clock_ledger"]["optimizer_updates"] > 0
        assert read_feed(tmp_path / "switch")[0].identity.world_id == "w0"
    reader, _ = read_feed(tmp_path / "feed")
    assert reader.state.latest > 3


def test_a_decision_that_cannot_be_captured_leaves_a_hole_and_keeps_the_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    leave, step, payments = DecisionCapture.leave, VectorizedPopulation.step_population, []

    def observe(population, env):
        result = step(population, env)
        payments.append(float(result.rewards[1]))
        return result

    def fail_once(capture, **readings):
        if capture.env.global_tick == 4:
            raise RuntimeError("unreadable")
        return leave(capture, **readings)

    monkeypatch.setattr(DecisionCapture, "leave", fail_once)
    monkeypatch.setattr(VectorizedPopulation, "step_population", observe)
    pack = transaction_pack(tmp_path / "pack", worlds=2, episodes=1)
    train(pack, tmp_path, level="L0", follow="w1")
    reader = FeedReader(feed_path(tmp_path / "metrics.db"))
    assert (reader.state.latest, reader.state.dropped) == (TICKS - 1, 1)
    assert reader.read(3) == "not recorded"
    assert payments[3] != 0.0
    assert reader.read(TICKS - 1)[1]["episode_reward"] == pytest.approx(sum(payments))
    assert "could not record a decision: RuntimeError: unreadable" in caplog.text


def test_following_an_unknown_world_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    pack = transaction_pack(tmp_path / "pack", worlds=2)
    with pytest.raises(ValueError, match="no world 'w7' to follow. Its worlds are w0, w1"):
        train(pack, tmp_path, level="L0", follow="w7")
    assert not (tmp_path / "metrics.db").exists()


def test_a_launch_without_a_feed_removes_the_previous_one(tmp_path: Path) -> None:
    pack = transaction_pack(tmp_path / "pack", worlds=2)
    train(pack, tmp_path, level="L0", follow="w1", max_episodes=1)
    assert feed_path(tmp_path / "metrics.db").exists()
    train(pack, tmp_path, level="L0", follow=None)
    assert not feed_path(tmp_path / "metrics.db").exists()
