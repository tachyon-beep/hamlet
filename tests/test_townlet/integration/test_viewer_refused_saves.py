"""A save that cannot be served costs a viewer one message. The policy that it was watching plays on."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.feed_run import train
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL
from tests.test_townlet.helpers.viewer_client import AsgiWebSocket, Message
from tests.test_townlet.integration.test_interaction_reporting import WAIT, _follow
from tests.test_townlet.integration.test_viewer_sources import _join, _server, offers
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import read_training_run
from townlet.training import checkpoint_utils
from townlet.training.checkpoint_utils import CHECKPOINT_FORMAT_VERSION, persist_checkpoint_digest
from townlet.training.load_modes import publications, run_directory

__all__ = ["offers"]

EPISODE_TICKS = 40


class Saves:
    """The saves of a finished run, put where the viewer looks for them one at a time."""

    def __init__(self, pack: Path, root: Path) -> None:
        for episodes in (1, 2):
            train(pack, root, level=OFFER_LEVEL, follow=None, max_episodes=episodes)
        self.folder = run_directory(root / "models", read_training_run(root / "metrics.db").run_id)
        kept = root / "kept"
        self.folder.rename(kept)
        self.folder.mkdir()
        self.waiting = [path for _, path in sorted(publications(kept).items())]
        assert len(self.waiting) >= 4

    def publish(self) -> Path:
        """Put the next save in place, as the trainer does: its digest first."""
        source = self.waiting.pop(0)
        place = self.folder / source.name
        shutil.copy2(source.with_suffix(".pt.sha256"), place.with_suffix(".pt.sha256"))
        shutil.copy2(source, self.folder / "arriving")
        (self.folder / "arriving").rename(place)
        return place

    def publish_misfit(self, field: str = "level_name", value: Any = "elsewhere") -> Path:
        """An intact save, of another level unless the caller names another field."""
        source = self.waiting[0]
        checkpoint = torch.load(source, weights_only=False)
        checkpoint[field] = value
        torch.save(checkpoint, source)
        persist_checkpoint_digest(source)
        return self.publish()

    def publish_part(self) -> tuple[Path, bytes]:
        """The first half of a save that is still being copied, and the whole of it."""
        source = self.waiting[0]
        whole = source.read_bytes()
        source.write_bytes(whole[: len(whole) // 2])
        return self.publish(), whole


def _never(document: Any) -> None:
    for condition in document["terminals"]["conditions"]:
        condition["when"] = "money < -1000.0"


@pytest.fixture
def saves(offers: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Saves:
    # Nothing but the time limit ends an episode.
    edit_yaml(offers / "levels" / OFFER_LEVEL / "terminals.yaml", _never)
    waits = ((WAIT,) * EPISODE_TICKS,) * 2
    _follow(monkeypatch, waits, waits)
    edit_yaml(offers / "levels" / OFFER_LEVEL / "level.yaml", lambda doc: doc["level"]["episode"].update(time_limit=EPISODE_TICKS))
    return Saves(offers, tmp_path)


async def _until(client: AsgiWebSocket, wanted: str | Callable[[Message], bool]) -> list[Message]:
    """Policy play never falls silent, so a message that does not come has to be given up on."""
    return await asyncio.wait_for(client.until(wanted), 30)


async def _episodes(client: AsgiWebSocket, count: int) -> list[Message]:
    messages: list[Message] = []
    for _ in range(count):
        messages += await _until(client, "episode_end")
    return messages


def _of(messages: list[Message], kind: str) -> list[Message]:
    return [message for message in messages if message["type"] == kind]


@pytest.mark.asyncio
async def test_automatic_loading_plays_on_past_saves_it_cannot_serve(
    offers: Path, tmp_path: Path, saves: Saves, monkeypatch: pytest.MonkeyPatch
) -> None:
    decoded: list[Path] = []
    decode = checkpoint_utils.read_checkpoint
    monkeypatch.setattr(checkpoint_utils, "read_checkpoint", lambda path, **options: decoded.append(path) or decode(path, **options))  # type: ignore[func-returns-value]
    saves.publish()
    async with _server(tmp_path, offers) as server:
        client, source = await _join(server)
        client.command("toggle_auto_checkpoint")
        await _until(client, "auto_checkpoint_mode")

        misfit = saves.publish_misfit()
        messages = await _until(client, "save_refused") + await _episodes(client, 4)
        (told,) = _of(messages, "save_refused")
        assert told["model"] == misfit.stem and told["episode"] > 0
        assert "Checkpoint level mismatch" in told["reason"]
        assert {message["source_id"] for message in _of(messages, "state_update")} == {source["source_id"]}
        assert decoded.count(misfit) == 1

        part, whole = saves.publish_part()
        messages = await _until(client, "save_refused") + await _episodes(client, 4)
        (told,) = _of(messages, "save_refused")
        assert told["model"] == part.stem and "digest mismatch" in told["reason"]
        # More of it arrives. That is the same save with the same fault.
        part.write_bytes(whole[:-10])
        assert not _of(await _episodes(client, 4), "save_refused")
        assert {message["type"] for message in messages}.isdisjoint({"refused", "model_loaded"})

        # Somebody who joins now is told as well.
        late, _ = await _join(server)
        assert (await _until(late, "save_refused"))[-1] == told
        await late.close()

        # The copy is complete, under the digest that it always had.
        part.write_bytes(whole)
        loaded = (await _until(client, "model_loaded"))[-1]
        assert loaded["model"] == part.stem
        assert server.current_checkpoint_path == part
        after = saves.publish()
        assert (await _until(client, "model_loaded"))[-1]["model"] == after.stem
        late, _ = await _join(server)
        assert not _of(await _until(late, "state_update"), "save_refused")
        await late.close()
        await client.close()


@pytest.mark.asyncio
async def test_a_refresh_checks_the_save_before_it_ends_the_open_episode(offers: Path, tmp_path: Path, saves: Saves) -> None:
    saves.publish()
    async with _server(tmp_path, offers) as server:
        client, source = await _join(server)
        client.command("pause")
        before = (await _until(client, lambda message: message["type"] == "source" and message["playback"]["paused"]))[-1]
        assert before["source_id"] == source["source_id"]
        # Step until the view shows the newest decision of an episode that has only begun.
        shown = {}
        while not shown or server._served is None or shown["decision"]["tick"] != server._served.steps - 1:
            client.command("step")
            shown = (await _until(client, "state_update"))[-1]
        episode = server._served
        attempt, tick = shown["decision"]["attempt"], shown["decision"]["tick"]
        assert tick < EPISODE_TICKS // 2

        for publish in (saves.publish_misfit, lambda: saves.publish_part()[0]):
            refused = publish()
            client.command("refresh_checkpoint")
            assert (await _until(client, "save_refused"))[-1]["model"] == refused.stem
            assert server._served is episode, shown["events"]
            client.command("step")
            shown = (await _until(client, "state_update"))[-1]
            tick += 1
            assert (shown["source_id"], shown["decision"]["attempt"], shown["decision"]["tick"]) == (source["source_id"], attempt, tick)

        # Asking again brings no second message about the same save.
        client.command("refresh_checkpoint")
        await client.quiet()

        valid = saves.publish()
        client.command("refresh_checkpoint")
        assert (await _until(client, "model_loaded"))[-1]["model"] == valid.stem
        assert server._served is not episode
        client.command("resume")
        await _until(client, lambda message: message["type"] == "source" and message["source_id"] != source["source_id"])
        await client.close()


@pytest.mark.asyncio
async def test_a_participant_learns_of_a_refused_save_but_not_the_reason(offers: Path, tmp_path: Path, saves: Saves) -> None:
    saves.publish()
    async with _server(tmp_path, offers, view="participant", watch_world="w0") as server:
        client, _ = await _join(server)
        saves.publish_misfit()
        client.command("refresh_checkpoint")
        told = (await _until(client, "save_refused"))[-1]
        assert told.keys() == {"type", "protocol", "episode", "reason"} and told["reason"] is None
        await client.close()


@pytest.mark.asyncio
async def test_a_bad_first_save_leaves_the_fresh_policy_playing(offers: Path, tmp_path: Path, saves: Saves) -> None:
    async with _server(tmp_path, offers) as server:
        client, source = await _join(server)
        assert source["kind"] == "fresh_policy"
        saves.publish_misfit("version", CHECKPOINT_FORMAT_VERSION - 1)
        client.command("follow", kind="checkpoint", world_id="w0")
        messages = await _until(client, "refused")
        (told,) = _of(messages, "save_refused")
        assert "Unsupported checkpoint version" in told["reason"]
        assert "cannot be served" in messages[-1]["reason"]
        assert (await _until(client, "state_update"))[-1]["source_id"] == source["source_id"]
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [RuntimeError, ValueError])
async def test_an_engine_fault_while_a_good_save_is_installed_is_not_blamed_on_the_save(
    offers: Path, tmp_path: Path, saves: Saves, monkeypatch: pytest.MonkeyPatch, fault: type[Exception]
) -> None:
    saves.publish()
    async with _server(tmp_path, offers) as server:
        client, _ = await _join(server)

        def broken(**_: Any) -> None:
            raise fault("the engine broke")

        assert server.env is not None
        monkeypatch.setattr(server.env, "install_view", broken)
        saves.publish()
        client.command("refresh_checkpoint")
        messages = await _until(client, "refused")
        assert (messages[-1]["command"], messages[-1]["reason"]) == ("refresh_checkpoint", "the engine broke")
        assert not _of(messages, "save_refused")
        client.command("toggle_auto_checkpoint")
        messages = await _until(client, "refused")
        assert messages[-1]["reason"] == "Policy play stopped: the engine broke"
        await client.close()


@pytest.mark.asyncio
async def test_a_viewer_does_not_start_on_a_save_that_it_cannot_serve(offers: Path, tmp_path: Path, saves: Saves) -> None:
    """Nothing is playing yet that could go on, and the launch itself can be at fault."""
    saves.publish_misfit()
    with pytest.raises(ValueError, match="Checkpoint level mismatch"):
        async with _server(tmp_path, offers):
            pass


def test_the_shared_store_can_hold_a_file_that_is_no_save(offers: Path, tmp_path: Path, saves: Saves) -> None:
    """Its name says nothing about its place in the run, so no later save can be told apart either."""

    async def look(server: LiveInferenceServer) -> list[bool]:
        return [await server._load_next_checkpoint() for _ in range(3)]

    saves.publish()

    async def scenario() -> None:
        async with _server(tmp_path, offers) as server:
            told: list[Message] = []

            async def tell(message: Message) -> None:
                told.append(message)

            server._broadcast_to_clients = tell  # type: ignore[method-assign]
            stray = saves.folder / "checkpoint_ep00100.pt"
            stray.write_bytes(b"")
            assert await look(server) == [False] * 3
            (message,) = told
            assert (message["model"], message["episode"]) == (None, None) and stray.name in message["reason"]
            stray.unlink()
            saves.publish()
            assert await server._load_next_checkpoint()

    asyncio.run(scenario())
