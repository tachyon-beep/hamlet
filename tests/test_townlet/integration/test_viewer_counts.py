"""A recorded episode counts what the live feed counted, and stepping through either never goes back to its start."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.feed_run import train
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL, offer_pack
from tests.test_townlet.helpers.transactions import transaction_pack
from tests.test_townlet.helpers.viewer_client import AsgiWebSocket, Message, play_episode
from tests.test_townlet.integration.test_interaction_reporting import _follow
from tests.test_townlet.integration.test_viewer_sources import _join, _server
from townlet.environment import reward_ledger
from townlet.recording.replay import ReplayManager

# Job is at (1, 0) and Bed at (3, 0). Everyone starts at (0, 0).
STAYS = ("WAIT",) * 9
#: Job holds the actor after decisions 1, 2, 3 and 5: four ticks and two arrivals. Then once at Bed.
RETURNS = ("WAIT", "RIGHT", "WAIT", "WAIT", "RIGHT", "LEFT", "RIGHT", "RIGHT", "WAIT")
#: The first decision already ends at Job.
LANDS = ("RIGHT", "WAIT", "RIGHT", "LEFT", "RIGHT", "RIGHT", "WAIT", "LEFT", "LEFT")


def _record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan: tuple[str, ...]) -> Path:
    """Train one episode in which world w1 follows ``plan`` while it is both recorded and fed to viewers."""
    _follow(monkeypatch, (STAYS, plan))
    pack = offer_pack(tmp_path / "run", spatial=True)
    level = pack / "levels" / OFFER_LEVEL

    def places(document: Any) -> None:
        document["arena"].update(axes=[{"size": 4, "boundary": "clamp"}, {"size": 2, "boundary": "clamp"}])
        document["arena"]["placement"]["affordances"] = {name: {"type": "fixed", "at": [x, 0]} for name, x in (("Job", 1), ("Bed", 3))}
        document["arena"]["spawn"] = {"type": "fixed", "at": [0, 0]}

    recording = {
        "output_dir": "recordings",
        "max_queue_size": 100,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
        "lane": 1,
    }

    def run(document: Any) -> None:
        document["run"]["identity"].update(worlds=2, episodes=1)
        document["run"]["envelope"].update(checkpoint_interval=1, recording=recording)

    edit_yaml(level / "arena.yaml", places)
    edit_yaml(level / "run.yaml", run)
    edit_yaml(level / "level.yaml", lambda doc: doc["level"]["episode"].update(time_limit=len(plan)))
    train(pack, tmp_path, level=OFFER_LEVEL, follow="w1", max_episodes=1)
    return pack


async def _frame(client: AsgiWebSocket, at: int, command: str, **fields: Any) -> Message:
    client.command(command, **fields)
    return (await client.until(lambda message: message["type"] == "state_update" and message["cursor"] == at))[-1]


def _counts(frame: Message) -> dict[str, tuple[Any, ...]]:
    names = ("occupied_ticks", "arrivals", "interaction_ticks", "interruptions", "completions")
    return {row["name"]: tuple(row[name] for name in names) for row in frame["offers"]}


async def _both(pack: Path, root: Path) -> tuple[list[Message], list[Message]]:
    """The episode as the feed shows it and as its recording does. The recording is also visited out of order."""
    async with _server(root, pack) as server:
        client, _ = await _join(server)
        client.command("pause")
        shown = []
        for kind, fields in (("training", {}), ("recording", {"episode": 0})):
            client.command("follow", kind=kind, world_id="w1", **fields)
            await client.until(lambda message, kind=kind: message["type"] == "source" and message["kind"] == kind)
            client.command("pause")
            frames = [await _frame(client, 0, "seek", cursor=0)]
            for cursor in range(1, len(RETURNS)):
                frames.append(await _frame(client, cursor, "step"))
            assert {frame["decision"]["world_id"] for frame in frames} == {"w1"}
            assert {frame["source_id"].startswith("recording") for frame in frames} == {kind == "recording"}
            shown.append(frames)
        live, recorded = shown
        # Back, forward and to the start again.
        for cursor in (5, 2, 8, 0, 7, 0):
            again = await _frame(client, cursor, "seek", cursor=cursor)
            assert (again["offers"], again["cumulative_total_reward"]) == (
                recorded[cursor]["offers"],
                recorded[cursor]["cumulative_total_reward"],
            )
        await client.close()
    return live, recorded


@pytest.mark.asyncio
async def test_a_recording_and_the_feed_count_the_same_at_every_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = await asyncio.to_thread(_record, tmp_path, monkeypatch, RETURNS)
    live, recorded = await _both(pack, tmp_path)
    for fed, replayed in zip(live, recorded, strict=True):
        assert _counts(replayed) == _counts(fed)
        assert {row["uncounted"] for row in (*fed["offers"], *replayed["offers"])} == {None}
        assert replayed["cumulative_total_reward"] == fed["cumulative_total_reward"]
    # Four ticks and two arrivals are different facts.
    assert [_counts(frame)["Job"][:2] for frame in recorded] == [(0, 0), (1, 1), (2, 1), (3, 1), (3, 1), (4, 2), (4, 2), (4, 2), (4, 2)]
    assert _counts(recorded[-1])["Bed"][:2] == (2, 1)


@pytest.mark.asyncio
async def test_an_arrival_that_the_recording_cannot_tell_is_not_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The recording holds where each decision ended. The first one ended at Job and may have begun there."""
    pack = await asyncio.to_thread(_record, tmp_path, monkeypatch, LANDS)
    live, recorded = await _both(pack, tmp_path)
    assert _counts(live[-1])["Job"][:2] == (4, 3)
    for fed, replayed in zip(live, recorded, strict=True):
        job, bed = (next(row for row in replayed["offers"] if row["name"] == name) for name in ("Job", "Bed"))
        assert job["arrivals"] is None and "where the episode began" in job["uncounted"]
        assert bed["uncounted"] is None
        expected = _counts(fed)
        assert _counts(replayed) == {**expected, "Job": (expected["Job"][0], None, *expected["Job"][2:])}


@pytest.mark.asyncio
async def test_a_recorded_decision_is_read_without_the_ones_before_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Steps(list):
        scans = 0

        def __iter__(self):
            Steps.scans += 1
            return super().__iter__()

        def __getitem__(self, index):
            assert not isinstance(index, slice), "a frame went through the steps before it"
            return super().__getitem__(index)

    pack = await asyncio.to_thread(_record, tmp_path, monkeypatch, RETURNS)
    read = ReplayManager.read_episode

    def watched(manager: ReplayManager, episode_id: int) -> dict | None:
        episode = read(manager, episode_id)
        assert episode is not None
        return {**episode, "steps": Steps(episode["steps"])}

    monkeypatch.setattr(ReplayManager, "read_episode", watched)
    async with _server(tmp_path, pack) as server:
        source = server._open_recording(0, "w1")
        opened = Steps.scans
        # The last frame also lists the episode's events.
        for cursor in range(len(RETURNS) - 1):
            assert source.read(cursor).message["cursor"] == cursor
        assert Steps.scans == opened


@pytest.mark.asyncio
async def test_policy_play_adds_each_payment_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = transaction_pack(tmp_path / "pack", worlds=2)
    await asyncio.to_thread(train, pack, tmp_path, level="L0", follow=None, max_episodes=1)
    sizes: list[int] = []
    accumulate = reward_ledger.accumulate

    def watched(values: Any) -> float:
        values = tuple(values)
        sizes.append(len(values))
        return accumulate(values)

    async with _server(tmp_path, pack, level="L0", viewer_overrides={"epsilon": 1.0}) as server:
        monkeypatch.setattr(reward_ledger, "accumulate", watched)
        messages = play_episode(server)
    frames, end = [row for row in messages if row["type"] == "state_update"], messages[-1]
    assert len(frames) == end["steps"] == 32 and any(frame["reward"] for frame in frames)
    # A total is held in a few parts, however many payments it has.
    assert max(sizes) <= 5
    for index, frame in enumerate(frames):
        assert frame["cumulative_total_reward"] == accumulate(row["reward"] for row in frames[: index + 1])
    assert end["total_reward"] == frames[-1]["cumulative_total_reward"]
    for part in ("extrinsic", "intrinsic", "shaping", "adjustment"):
        assert end[f"{part}_reward"] == accumulate(frame[f"{part}_reward"] for frame in frames)
