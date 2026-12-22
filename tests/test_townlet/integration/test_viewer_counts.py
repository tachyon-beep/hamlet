"""A recorded episode counts what the live feed counted, and stepping through either never goes back to its start."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import lz4.frame
import msgpack
import pytest

from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.feed_run import read_feed, train
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL, offer_pack
from tests.test_townlet.helpers.transactions import transaction_pack
from tests.test_townlet.helpers.viewer_client import AsgiWebSocket, Message, play_episode
from tests.test_townlet.integration.test_interaction_reporting import _follow
from tests.test_townlet.integration.test_viewer_sources import _join, _server
from townlet.environment import reward_ledger
from townlet.recording.recorder import EpisodeRecorder
from townlet.recording.replay import ReplayManager

# Job is one step from the origin and Bed three.
STAYS = ("WAIT",) * 9
#: From the origin, Job holds the actor after decisions 1, 2, 3 and 5: four ticks and two arrivals. Then twice at Bed.
RETURNS = ("WAIT", "RIGHT", "WAIT", "WAIT", "RIGHT", "LEFT", "RIGHT", "RIGHT", "WAIT")
#: From the origin, the first decision walks to Job.
WALKS_IN = ("RIGHT", *STAYS[1:])

CONTINUOUS = {"dimensions": 1, "movement_delta": 1.0, "interaction_radius": 0.4, "distance_metric": "euclidean"}


def _pack(root: Path, space: str, *, start: int | None = 0, ticks: int = 9, episodes: int = 1) -> Path:
    """Two worlds, of which the second is recorded. ``start`` is how far from the origin everyone begins, if not anywhere."""
    pack = offer_pack(root, spatial=space != "nowhere")
    level = pack / "levels" / OFFER_LEVEL

    def places(document: Any) -> None:
        rest: list[int] = []
        if space == "grid":
            rest = [0]
            document["arena"].update(axes=[{"size": 4, "boundary": "clamp"}, {"size": 2, "boundary": "clamp"}])
        else:
            for grid_only in ("axes", "blocked", "structure_disclosure", "max_structure_regions"):
                del document["arena"][grid_only]
            document["arena"].update(bounds=[[0.0, 3.0]], boundary="clamp")
        fixed = {name: {"type": "fixed", "at": [x, *rest]} for name, x in (("Job", 1), ("Bed", 3))}
        document["arena"]["placement"]["affordances"] = fixed
        document["arena"]["spawn"] = {"type": "random", "zone": None, "avoid_affordances": False}
        if start is not None:
            document["arena"]["spawn"] = {"type": "fixed", "at": [start, *rest]}

    recording = {
        "output_dir": "recordings",
        "max_queue_size": 100,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
        "lane": 1,
    }

    def run(document: Any) -> None:
        document["run"]["identity"].update(worlds=2, episodes=episodes)
        document["run"]["envelope"].update(checkpoint_interval=1, recording=recording)

    if space != "nowhere":
        edit_yaml(level / "arena.yaml", places)
    if space == "continuous":
        edit_yaml(pack / "stratum.yaml", lambda doc: doc["stratum"].update(substrate={"type": "continuous", "continuous": CONTINUOUS}))
    edit_yaml(level / "run.yaml", run)
    edit_yaml(level / "level.yaml", lambda doc: doc["level"]["episode"].update(time_limit=ticks))
    return pack


def _record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan: tuple[str, ...], *, space: str = "grid", start: int = 0) -> Path:
    """Train one episode in which world w1 follows ``plan`` while it is both recorded and fed to viewers."""
    _follow(monkeypatch, (STAYS, plan))
    pack = _pack(tmp_path / "run", space, start=start)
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


def _assert_alike(live: list[Message], recorded: list[Message]) -> None:
    for fed, replayed in zip(live, recorded, strict=True):
        assert _counts(replayed) == _counts(fed)
        assert [row["uncounted"] for row in replayed["offers"]] == [row["uncounted"] for row in fed["offers"]]
        assert replayed["entry"]["position"] == fed["entry"]["position"]
        assert replayed["cumulative_total_reward"] == fed["cumulative_total_reward"]


@pytest.mark.asyncio
@pytest.mark.parametrize("space", ["grid", "continuous"])
async def test_a_recording_and_the_feed_count_the_same_at_every_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, space: str
) -> None:
    pack = await asyncio.to_thread(_record, tmp_path, monkeypatch, RETURNS, space=space)
    live, recorded = await _both(pack, tmp_path)
    _assert_alike(live, recorded)
    assert {row["uncounted"] for row in recorded[-1]["offers"]} == {None}
    # Four ticks and two arrivals are different facts.
    assert [_counts(frame)["Job"][:2] for frame in recorded] == [(0, 0), (1, 1), (2, 1), (3, 1), (3, 1), (4, 2), (4, 2), (4, 2), (4, 2)]
    assert _counts(recorded[-1])["Bed"][:2] == (2, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("space", ["grid", "continuous"])
@pytest.mark.parametrize(("start", "plan", "arrivals"), [(1, STAYS, 0), (0, WALKS_IN, 1)], ids=["began there", "walked in"])
async def test_a_first_decision_that_ends_at_an_offer_arrived_only_if_it_began_elsewhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, space: str, start: int, plan: tuple[str, ...], arrivals: int
) -> None:
    pack = await asyncio.to_thread(_record, tmp_path, monkeypatch, plan, space=space, start=start)
    live, recorded = await _both(pack, tmp_path)
    _assert_alike(live, recorded)
    assert recorded[0]["entry"]["position"][0] == start and recorded[0]["successor"]["position"][0] == 1
    assert [_counts(frame)["Job"][:2] for frame in recorded] == [(tick, arrivals) for tick in range(1, 10)]


@pytest.mark.asyncio
async def test_a_world_without_places_has_no_start_and_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = await asyncio.to_thread(_record, tmp_path, monkeypatch, STAYS, space="nowhere")
    live, recorded = await _both(pack, tmp_path)
    _assert_alike(live, recorded)
    for row in recorded[-1]["offers"]:
        assert (row["occupied_ticks"], row["arrivals"], row["uncounted"]) == (None, None, "This world has no places.")
    assert recorded[0]["entry"]["position"] is None
    assert _payload(tmp_path, 0)["start_position"] is None


def _payload(root: Path, episode: int) -> dict[str, Any]:
    (path,) = root.rglob(f"episode_{episode:06d}.msgpack.lz4")
    payload: dict[str, Any] = msgpack.unpackb(lz4.frame.decompress(path.read_bytes()), raw=False)
    return payload


def test_each_episode_records_once_where_its_own_world_began_also_after_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    begun: list[int] = []
    begin = EpisodeRecorder.begin_episode

    def counted(recorder: EpisodeRecorder, episode: int, **where: Any) -> None:
        begun.append(episode)
        begin(recorder, episode, **where)

    monkeypatch.setattr(EpisodeRecorder, "begin_episode", counted)
    # Everyone moves on the first tick, so a position read too late would differ.
    _follow(monkeypatch, *[(("LEFT", "RIGHT") * 2, ("RIGHT", "LEFT") * 2)] * 4)
    pack = _pack(tmp_path / "run", "continuous", start=None, ticks=4, episodes=4)
    starts = []
    for launch in (2, 4):
        train(pack, tmp_path, level=OFFER_LEVEL, follow="w1", max_episodes=launch)
        entries = [entry for entry in read_feed(tmp_path)[1] if entry["tick"] == 0]
        assert len(entries) == 2
        for episode, entry in enumerate(entries, start=launch - 2):
            payload = _payload(tmp_path, episode)
            assert payload["metadata"]["world_id"] == "w1"
            assert payload["start_position"] == entry["entry"]["position"] != payload["steps"][0]["position"]
            starts.append(payload["start_position"][0])
    assert begun == [0, 1, 2, 3] and len(set(starts)) == 4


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
