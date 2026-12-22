"""A connection is told of everything that its commands do not name: decisions it will not receive, and what became of the rest."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from tests.test_townlet.helpers.feed_run import SteppedTraining, train
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL
from tests.test_townlet.helpers.viewer_client import AsgiWebSocket, Message
from tests.test_townlet.integration.test_interaction_reporting import RESTARTS, SWITCHES, _follow, _pack
from tests.test_townlet.integration.test_viewer_sources import EPISODE, _at, _join, _server, _ticks, offers  # noqa: F401
from townlet.demo import live_inference
from townlet.demo.attempts import accept_attempt, open_attempt, withdraw_attempt
from townlet.demo.database import DemoDatabase, read_attempt_history
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.training_feed import FeedReader, FeedWriter


def _cursors(messages: list[Message]) -> list[int]:
    """Every cursor that the messages account for, shown or named in a gap."""
    named = []
    for message in messages:
        if message["type"] == "state_update":
            named.append(message["cursor"])
        elif message["type"] == "gap":
            named.extend(range(message["first_cursor"], message["last_cursor"] + 1))
    return named


async def _hold_next(client: AsgiWebSocket) -> None:
    """Make the next decision minutes away, without pausing."""
    client.command("speed", value=0.001)
    await client.until("source")


@pytest.mark.asyncio
@pytest.mark.parametrize("discarded", [3, 27])
async def test_a_returning_spectator_learns_which_episodes_were_discarded_and_why(
    offers: Path,  # noqa: F811
    tmp_path: Path,
    discarded: int,
) -> None:
    train(offers, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    lost = [f"aa{number:030}" for number in range(discarded)]
    with DemoDatabase(tmp_path / "metrics.db") as database:
        for attempt in lost:
            open_attempt(database.conn, attempt_id=attempt, batch_episode=1, world_episodes=(7, 8))
            withdraw_attempt(database.conn, attempt_id=attempt, ticks=2, reason="failure")
        # Many more attempts have been accepted since.
        for number in range(1, 41):
            open_attempt(database.conn, attempt_id=f"bb{number:030}", batch_episode=number, world_episodes=(number, number))
            accept_attempt(database.conn, attempt_id=f"bb{number:030}", ticks=2)
        database.conn.execute("DELETE FROM attempts WHERE status='accepted' AND batch_episode=1")
        database.conn.commit()
        FeedWriter(live_inference.feed_path(tmp_path / "metrics.db"), _identity(tmp_path)).publish(attempt=1)
        for view, reason in (("operator", "failure"), ("participant", None)):
            async with _server(tmp_path, offers, view=view, watch_world="w1") as server:
                client, source = await _join(server)
                assert source["kind"] == "training"
                told = (await client.until("connected"))[:-1]
                gaps = [message for message in told if message["type"] == "gap"]
                unlisted = (None, None, "earlier withdrawn attempts are not listed")
                assert [(gap["first_cursor"], gap["last_cursor"], gap["reason"]) for gap in gaps] == [unlisted] * (discarded > 20)
                statuses = [message for message in told if message["type"] == "status"]
                assert [message["attempt"] for message in statuses] == lost[-20:]
                assert {(row["status"], row["world_episode"], row["reason"]) for row in statuses} == {("withdrawn", 8, reason)}
                await client.close()


def _identity(root: Path) -> Any:
    from townlet.demo.run_identity import read_training_run
    from townlet.demo.training_feed import MIN_FEED_BYTES, FeedIdentity

    return FeedIdentity("feed", read_training_run(root / "metrics.db").run_id, OFFER_LEVEL, "w1", 1, MIN_FEED_BYTES)


@pytest.mark.asyncio
async def test_a_trainer_that_can_no_longer_record_is_not_complete(
    offers: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    append, full = FeedWriter.append, asyncio.Event()

    def fail(writer: FeedWriter, *args: Any, **kwargs: Any) -> None:
        if full.is_set():
            raise OSError(28, "No space left on device")
        append(writer, *args, **kwargs)

    monkeypatch.setattr(FeedWriter, "append", fail)
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w0") as training:
        async with _server(tmp_path, offers) as server:
            training.allow(2)
            client, source = await _join(server)
            await client.until(_at(1))
            full.set()
            await asyncio.to_thread(training.allow, 1)
            (ended,) = await client.until("source")
            assert (ended["source_id"], ended["ended"]) == (source["source_id"], "unrecorded")
            assert training._thread.is_alive()
            client.command("follow", kind="training", world_id="w1")
            assert "no longer recorded" in (await client.until("refused"))[-1]["reason"]
            # Whoever comes now is not sent to a feed that will show nothing more.
            late, other = await _join(server)
            assert other["kind"] != "training"
            await late.close()
            # What became of the decisions that were shown is still told.
            await asyncio.to_thread(training.finish)
            statuses = []
            while not statuses or statuses[-1] != "retained":
                statuses.append((await client.until("status"))[-1]["status"])
            assert statuses in (["accepted", "retained"], ["retained"])
            await client.quiet()
            await client.close()
    assert [row.status for row in read_attempt_history(tmp_path / "metrics.db", limit=None)] == ["retained"] * 2


@pytest.mark.asyncio
async def test_a_failed_change_of_world_keeps_the_present_feed(
    offers: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    initialise = FeedWriter.__init__

    def fail(writer: FeedWriter, path: Path, identity: Any) -> None:
        if identity.world_id == "w0":
            raise OSError(28, "No space left on device")
        initialise(writer, path, identity)

    monkeypatch.setattr(FeedWriter, "__init__", fail)
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w1") as training:
        async with _server(tmp_path, offers) as server:
            training.allow(1)
            client, source = await _join(server)
            await client.until(_at(0))
            client.command("follow", kind="training", world_id="w0")
            await client.until("source")
            await asyncio.to_thread(training.allow, EPISODE + 2)
            messages = await client.until(_at(1, episode=2))
            assert {message["source_id"] for message in messages} == {source["source_id"]}
            assert not [message for message in messages if message["type"] == "source" and message["ended"]]
            await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("world", ["w0", "w1"], ids=["the same world", "a change that waits for the trainer"])
async def test_following_the_present_training_again_leaves_nothing_out(offers: Path, tmp_path: Path, world: str) -> None:  # noqa: F811
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w0") as training:
        async with _server(tmp_path, offers, step_delay=0.2) as server:
            training.allow(1)
            client, source = await _join(server)
            await client.until(_at(0))
            await _hold_next(client)
            await asyncio.to_thread(training.allow, 5)
            # The new pace holds from the next decision on, so that one can still come at once.
            messages = await client.until(_at(1))
            for paused in (False, True):
                if paused:
                    client.command("pause")
                    messages += await client.until("source")
                client.command("follow", kind="training", world_id=world)
                messages += await client.until("source")
                again = messages[-1]
                assert (again["source_id"], again["playback"]) == (source["source_id"], {"paused": paused, "speed": 0.001})
                await client.quiet()
            client.command("speed", value=1000)
            client.command("resume")
            assert _cursors(messages + await client.until(_at(5))) == [1, 2, 3, 4, 5]
            await client.close()


@pytest.mark.asyncio
async def test_following_the_present_policy_play_or_recording_again_leaves_nothing_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _follow(monkeypatch, (RESTARTS, SWITCHES))
    pack = _pack(tmp_path / "run", recorded_lane=1)
    train(pack, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    async with _server(tmp_path, pack) as server:
        client, source = await _join(server)
        await client.until("state_update")
        client.command("pause")
        await client.until(lambda message: message["type"] == "source" and message["playback"]["paused"])
        shown = max(json.loads(text).get("cursor", -1) for text in client.texts)
        # Another connection takes the shared play further.
        other, _ = await _join(server)
        other.command("speed", value=1000)
        await other.until(lambda message: message["type"] == "state_update" and message["cursor"] >= shown + 4)
        await other.close()
        client.command("follow", kind="checkpoint", world_id="w0")
        assert (await client.until("source"))[-1]["source_id"] == source["source_id"]
        client.command("step")
        assert _cursors(await client.until("state_update")) == [shown + 1]

        target = {"kind": "recording", "world_id": "w1", "episode": 0}
        client.command("follow", **target)
        await client.until(lambda message: message["type"] == "state_update" and message["source_id"].startswith("recording"))
        client.command("step")
        await client.until("state_update")
        client.command("follow", **target)
        await client.until("source")
        client.command("step")
        assert _cursors(await client.until("state_update")) == [2]
        await client.close()


@pytest.mark.asyncio
async def test_a_change_of_world_leaves_out_none_of_the_new_worlds_decisions(offers: Path, tmp_path: Path) -> None:  # noqa: F811
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w1") as training:
        async with _server(tmp_path, offers) as server:
            training.allow(2)
            client, source = await _join(server)
            await client.until(_at(1))
            client.command("follow", kind="training", world_id="w0")
            await client.until("source")
            # While the view is held, the trainer changes worlds and goes well into the next episode.
            client.command("pause")
            await client.until("source")
            await asyncio.to_thread(training.allow, EPISODE - 2 + 5)
            client.command("resume")
            messages = await client.until(_at(4, episode=2))
            old = [message for message in messages if message.get("source_id") == source["source_id"]]
            new = [message for message in messages if message.get("source_id") != source["source_id"]]
            assert _cursors(old) == list(range(2, EPISODE)) and _cursors(new) == [0, 1, 2, 3, 4]
            assert _ticks(new) == [(2, tick) for tick in range(5)]
            await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [False, True])
async def test_a_save_after_a_change_of_world_is_told_for_the_old_worlds_decisions(
    offers: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, paused: bool  # noqa: F811
) -> None:
    from townlet.demo.runner import DemoRunner

    publish = DemoRunner._publish_checkpoint

    def skip_first(runner: DemoRunner, *args: Any, **kwargs: Any) -> Any:
        # The first episode is not saved until the second is.
        return None if runner.current_episode == 1 else publish(runner, *args, **kwargs)

    monkeypatch.setattr(DemoRunner, "_publish_checkpoint", skip_first)
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w1") as training:
        async with _server(tmp_path, offers) as server:
            training.allow(1)
            client, source = await _join(server)
            attempt = (await client.until(_at(0)))[-1]["decision"]["attempt"]
            client.command("follow", kind="training", world_id="w0")
            await client.until("source")
            if paused:
                client.command("pause")
                await client.until("source")
            await asyncio.to_thread(training.allow, EPISODE)
            messages = await client.until("status")
            assert (messages[-1]["attempt"], messages[-1]["status"]) == (attempt, "accepted")
            if not paused:
                messages = await client.until(lambda message: message["type"] == "source" and message["world_id"] == "w0")
            following = messages[-1]["source_id"]
            assert (following == source["source_id"]) is paused
            await asyncio.to_thread(training.finish)
            status = (await client.until(lambda message: message.get("attempt") == attempt))[-1]
            assert (status["type"], status["status"], status["source_id"]) == ("status", "retained", following)
            assert (status["world_episode"], status["reason"]) == (1, None)
            if paused:
                assert (status["first_cursor"], status["last_cursor"]) == (0, EPISODE - 1)
                assert status["totals"]["accepted"] == 0.0
            else:
                assert (status["first_cursor"], status["last_cursor"], status["totals"]) == (None, None, None)
            await client.close()


@pytest.mark.asyncio
async def test_an_idle_connection_opens_nothing_again(offers: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    train(offers, tmp_path, level=OFFER_LEVEL, follow="w0", max_episodes=1)
    opened: list[str] = []
    initialise = FeedReader.__init__

    def count(reader: FeedReader, path: Path) -> None:
        opened.append("feed")
        initialise(reader, path)

    monkeypatch.setattr(FeedReader, "__init__", count)

    def counted(name: str) -> Any:
        real = getattr(live_inference, name)
        return lambda *args, **kwargs: (opened.append(name), real(*args, **kwargs))[1]

    for name in ("read_withdrawn_attempts", "read_named_attempts", "read_attempt_history"):
        monkeypatch.setattr(live_inference, name, counted(name))
    renewals = []
    renew = LiveInferenceServer._renew
    monkeypatch.setattr(LiveInferenceServer, "_renew", lambda server, session: (renewals.append(1), renew(server, session))[1])
    async with _server(tmp_path, offers, step_delay=0.01) as server:
        client, source = await _join(server)
        # Training has ended, so this connection plays the save and looks out for a new feed.
        assert source["kind"] == "checkpoint"
        while len(renewals) < 50:
            await client.receive_json()
        assert opened == ["feed"]
        with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w0") as training:
            await client.until(lambda message: message["type"] == "source" and message["kind"] == "training")
            training.allow(1)
            await client.until("state_update")
            opened.clear()
            await client.quiet(0.5)
            # SteppedTraining's own look at the feed is over by now.
            assert opened == []
            await client.close()


@pytest.mark.asyncio
async def test_a_participant_cannot_ask_about_fields_that_its_rows_leave_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _follow(monkeypatch, (RESTARTS, SWITCHES))
    pack = _pack(tmp_path / "run", recorded_lane=1)
    train(pack, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    async with _server(tmp_path, pack) as operator, _server(tmp_path, pack, view="participant", watch_world="w1") as limited:
        client, _ = await _join(operator)
        client.command("pause")
        for filters, count in (({"stage": 0}, 1), ({"stage": 1}, 0), ({"reason": "periodic"}, 1), ({"reason": "other"}, 0)):
            client.command("list_recordings", filters=filters)
            assert len((await client.until("recordings_list"))[-1]["recordings"]) == count
        await client.close()

        participant, _ = await _join(limited)
        participant.command("pause")
        answers = set()
        for filters in (
            {"stage": 0},
            {"stage": 1},
            {"stage": "x"},
            {"reason": "periodic"},
            {"reason": "other"},
            {"limit": 1, "reason": None},
        ):
            participant.command("list_recordings", filters=filters)
            answers.add(json.dumps((await participant.until("refused"))[-1]))
        (answer,) = answers
        assert "Ask the operator" in answer and "stage" not in answer
        for filters, count in (({}, 1), ({"limit": 1}, 1), ({"min_reward": 1e9}, 0), ({"max_reward": 1e9}, 1)):
            participant.command("list_recordings", filters=filters)
            rows = (await participant.until("recordings_list"))[-1]["recordings"]
            assert len(rows) == count and all("total_reward" in row for row in rows)
        await participant.close()
