"""Each viewer connection follows its own source at its own pace and receives only what its view allows.

The offers pack is described in ``test_interaction_reporting``. World w1 meets a fall-through at tick 3. The
requirements read ``shift`` and ``beds``, which the agent does not observe.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import shutil
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.command_pack import edit_yaml, effect, member, spawn
from tests.test_townlet.helpers.feed_run import SteppedTraining, read_feed, train
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL, offer_pack
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, compile_pack, copy_counters, edit
from tests.test_townlet.helpers.transactions import transaction_pack
from tests.test_townlet.helpers.viewer_client import AsgiWebSocket, Message
from tests.test_townlet.integration.test_interaction_reporting import EPISODES, RESTARTS, SWITCHES, _follow, _pack
from townlet.demo.database import read_attempt_history
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import read_training_run
from townlet.demo.training_feed import MIN_FEED_BYTES
from townlet.demo.viewer_frames import ParticipantView, ViewedLevel
from townlet.substrate.description import describe_continuous
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.inspection import possible_writers
from townlet.vfs.schema import agent_state_roster

EPISODE = 12


@asynccontextmanager
async def _server(root: Path, pack: Path, *, level: str = OFFER_LEVEL, **options: Any) -> AsyncIterator[LiveInferenceServer]:
    run = read_training_run(root / "metrics.db")
    server = LiveInferenceServer(
        root / "models",
        level,
        config_dir=pack,
        world_roster=run.world_roster,
        source_run_id=run.run_id,
        source_db_path=root / "metrics.db",
        **{"step_delay": 0.0, **options},
    )
    server.device = torch.device("cpu")
    await server.startup()
    try:
        yield server
    finally:
        await server.shutdown()


async def _join(server: LiveInferenceServer, **options: Any) -> tuple[AsgiWebSocket, Message]:
    client = AsgiWebSocket(server.app, **options)
    await client.connect()
    source = await client.receive_json()
    assert source["type"] == "source"
    return client, source


def _ticks(messages: list[Message]) -> list[tuple[int, int]]:
    return [(row["decision"]["world_episode"], row["decision"]["tick"]) for row in messages if row["type"] == "state_update"]


def _at(tick: int, episode: int = 1) -> Callable[[Message], bool]:
    return lambda message: message["type"] == "state_update" and _ticks([message]) == [(episode, tick)]


@pytest.fixture
def offers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _follow(monkeypatch, *EPISODES)
    pack = _pack(tmp_path / "run", episodes=2)
    edit_yaml(pack / "groups.yaml", lambda doc: agent_members(doc).append(member("strain", 0.8125, bounds=[0.0, 1.0])))
    # CUT, the first decision in world w1, starts an effect that the agent does not observe.
    budget = {"global": 0, "agent": 1, "item": 0, "affordance": 0}
    declared = {"max_active_effects": budget, "effect_definitions": [effect("undertow", duration=9)]}
    edit_yaml(pack / "effects.yaml", lambda doc: doc["effects"].update(declared))
    edit_yaml(pack / "actions.yaml", lambda doc: doc["actions"]["custom_actions"][-1]["commands"].append(spawn("undertow")))
    meter = {"format": {"kind": "plain", "decimals": 2}, "color": None, "critical_below": None, "critical_above": None}
    shown = {name: {**meter, "label": label} for name, label in (("energy", "Energy left"), ("strain", "Concealed load"))}
    display = {
        "presentation": {"version": "1.0", "meters": shown, "affordances": {"Bed": {"label": "Rest corner", "icon": "B", "color": None}}}
    }
    (pack / "display.yaml").write_text(yaml.safe_dump(display))
    return pack


@pytest.mark.asyncio
async def test_one_viewer_pauses_and_steps_while_another_follows_and_a_third_joins(offers: Path, tmp_path: Path) -> None:
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w1") as training:
        async with _server(tmp_path, offers) as server:
            training.allow(1)
            follower, source = await _join(server)
            assert (source["kind"], source["world_id"], source["lane"], source["worlds"]) == ("training", "w1", 1, ["w0", "w1"])
            assert source["playback"] == {"paused": False, "speed": 1.0} and source["withheld"] is False
            stepper, _ = await _join(server)
            await follower.until(_at(0))
            await stepper.until(_at(0))
            stepper.command("pause")
            (paused,) = await stepper.until("source")
            assert paused["source_id"] == source["source_id"] and paused["playback"]["paused"] is True

            training.allow(4)
            assert _ticks(await follower.until(_at(4))) == [(1, tick) for tick in range(1, 5)]
            await stepper.quiet()
            stepper.command("step")
            (only,) = await stepper.until("state_update")
            assert _ticks([only]) == [(1, 1)] and (only["cursor"], only["latest_cursor"]) == (1, 4)
            await stepper.quiet()

            late, late_source = await _join(server)
            assert late_source["retained_range"] == {"first": 0, "last": 4}
            assert (await late.receive_json())["type"] == "connected"
            assert _ticks(await late.until("state_update")) == [(1, 4)]
            late.command("seek", cursor=0)
            assert _ticks(await late.until(_at(4))) == [(1, tick) for tick in range(5)]

            # Two steps asked for at the newest decision are two decisions, however late they come.
            stepper.command("seek", cursor=4)
            await stepper.until(_at(4))
            stepper.command("step")
            stepper.command("step")
            await stepper.quiet()
            training.allow(3)
            assert _ticks(await stepper.until(_at(6))) == [(1, 5), (1, 6)]
            await stepper.quiet()
            stepper.command("resume")
            await stepper.until(_at(7))
            for client in (follower, stepper, late):
                await client.close()
            assert not server.clients


@pytest.mark.asyncio
async def test_a_displayed_payment_moves_between_totals_and_is_never_in_two(offers: Path, tmp_path: Path, monkeypatch) -> None:
    from townlet.demo.runner import DemoRunner

    save = DemoRunner._publish_checkpoint
    held = asyncio.Event()
    loop = asyncio.get_running_loop()

    def hold(runner: DemoRunner, *args: Any, **kwargs: Any) -> Any:
        if runner.current_episode == 1:
            asyncio.run_coroutine_threadsafe(asyncio.wait_for(held.wait(), 60), loop).result(60)
        return save(runner, *args, **kwargs)

    monkeypatch.setattr(DemoRunner, "_publish_checkpoint", hold)
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w0") as training:
        async with _server(tmp_path, offers) as server:
            training.allow(8)
            client, source = await _join(server)
            first = (await client.until(_at(7)))[-1]
            assert first["decision"]["status"] == "observed"
            assert first["totals"] == {"provisional": first["cumulative_total_reward"], "accepted": 0.0, "retained": 0.0}
            await asyncio.to_thread(training.allow, 1)
            paid = (await client.until(_at(8)))[-1]
            total = paid["cumulative_total_reward"]
            # The wage and the ending are paid by the decision that ends the world.
            assert paid["reward"] >= 7.0 and paid["completion_reason"] == "authored_terminal"
            await asyncio.to_thread(training.allow, 3)
            accepted = (await client.until("status"))[-1]
            assert accepted == {
                "type": "status",
                "protocol": "7.1.0",
                "source_id": source["source_id"],
                "attempt": paid["decision"]["attempt"],
                "status": "accepted",
                "world_episode": 1,
                "reason": None,
                "first_cursor": 0,
                "last_cursor": 8,
                "totals": {"provisional": 0.0, "accepted": total, "retained": 0.0},
            }
            held.set()
            retained = (await client.until("status"))[-1]
            assert (retained["status"], retained["totals"]) == ("retained", {"provisional": 0.0, "accepted": 0.0, "retained": total})

            # The next attempt is cut off. Its payment leaves every total.
            await asyncio.to_thread(training.allow, 2)
            await client.until(_at(1, episode=2))
            assert training.runner is not None
            training.runner.should_shutdown = True
            await asyncio.to_thread(training.allow, 1)
            withdrawn = (await client.until("status"))[-1]
            assert withdrawn["status"] == "withdrawn" and set(withdrawn["totals"].values()) == {0.0}
            assert (withdrawn["first_cursor"], withdrawn["world_episode"], withdrawn["reason"]) == (9, 2, "shutdown")
            await client.close()


@pytest.mark.asyncio
async def test_a_relaunch_names_the_discarded_attempt_before_the_retry(offers: Path, tmp_path: Path) -> None:
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w0") as training:
        training.allow(3)
    (lost,) = [attempt for attempt in read_attempt_history(tmp_path / "metrics.db", limit=None) if attempt.status == "withdrawn"]
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w0") as training:
        async with _server(tmp_path, offers) as server:
            training.allow(1)
            client, source = await _join(server)
            status = await client.receive_json()
            assert (status["type"], status["attempt"], status["status"]) == ("status", lost.attempt_id, "withdrawn")
            assert (status["source_id"], status["first_cursor"], status["totals"]) == (source["source_id"], None, None)
            # Without cursors, the episode and the reason are what tells a returning spectator what was discarded.
            assert (status["world_episode"], status["reason"]) == (1, "shutdown")
            retry = (await client.until("state_update"))[-1]["decision"]
            assert (retry["world_episode"], retry["tick"], retry["status"]) == (1, 0, "observed")
            assert retry["attempt"] != lost.attempt_id
            await client.close()


@pytest.mark.asyncio
async def test_another_world_is_a_new_source_and_needs_everyone_to_leave_the_old_one(offers: Path, tmp_path: Path) -> None:
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w1") as training:
        async with _server(tmp_path, offers, step_delay=0.2) as server:
            training.allow(6)
            client, source = await _join(server)
            other, _ = await _join(server)
            await client.until("state_update")
            client.command("follow", kind="training", world_id="w0")
            refused = (await client.until("refused"))[-1]
            assert refused["command"] == "follow" and "Another connection is following world 'w1'" in refused["reason"]
            await other.close()
            # At this speed the next decision is minutes away, so the feed changes first.
            client.command("speed", value=0.001)
            client.command("follow", kind="training", world_id="w0")
            client.command("seek", cursor=0)
            assert _ticks(await client.until(_at(0)))[-1] == (1, 0)
            await asyncio.to_thread(training.allow, EPISODE - 6 + 1)
            # Decisions that this connection had not been sent are named, not skipped in silence.
            messages = await client.until(lambda message: message["type"] == "source" and message["world_id"] == "w0")
            (gap,) = [message for message in messages if message["type"] == "gap"]
            assert (gap["source_id"], gap["first_cursor"], gap["reason"]) == (source["source_id"], 1, "the source changed")
            assert gap["last_cursor"] > gap["first_cursor"]
            assert messages[-1]["source_id"] != source["source_id"] and messages[-1]["lane"] == 0
            assert _ticks(await client.until("state_update")) == [(2, 0)]
            await client.close()


@pytest.mark.asyncio
async def test_a_viewer_that_falls_behind_a_small_feed_is_told_what_it_missed(tmp_path: Path) -> None:
    pack = transaction_pack(tmp_path / "pack", worlds=2)
    with SteppedTraining(pack, tmp_path, level="L0", follow="w1", limit=MIN_FEED_BYTES) as training:
        async with _server(tmp_path, pack, level="L0") as server:
            training.allow(1)
            client, _ = await _join(server)
            await client.until(_at(0))
            client.command("pause")
            await client.until("source")
            await asyncio.to_thread(training.allow, 90)
            client.command("step")
            messages = [message for message in await client.until("state_update") if message["type"] in ("gap", "state_update")]
            gap, frame = messages
            assert (gap["first_cursor"], gap["reason"]) == (1, "overwritten") and gap["last_cursor"] > 1
            assert frame["cursor"] == gap["last_cursor"] + 1
            client.command("seek", cursor=0)
            refused = (await client.until("refused"))[-1]
            assert "Decision 0 is not available" in refused["reason"]
            await client.close()


@pytest.mark.asyncio
async def test_a_client_that_stops_reading_delays_nobody(offers: Path, tmp_path: Path) -> None:
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w1") as training:
        async with _server(tmp_path, offers) as server:
            training.allow(1)
            stalled = AsgiWebSocket(server.app, unread=1)
            await stalled.connect()
            follower, _ = await _join(server)
            await follower.until(_at(0))
            # The stalled client also sends commands. Its replies wait for it.
            for _ in range(200):
                stalled.command("pause")
            for tick in range(1, EPISODE):
                await asyncio.wait_for(asyncio.to_thread(training.allow, 1), 10)
                assert _ticks(await follower.until("state_update")) == [(1, tick)] if tick < 11 else True
            assert len(server.clients) == 2
            backlog = [len(client._outbox) for client in server.clients]
            assert max(backlog) <= 64
            await follower.close()
            await stalled.close()


@pytest.mark.asyncio
async def test_a_hidden_reason_reaches_the_operator_and_no_byte_of_it_the_participant(offers: Path, tmp_path: Path) -> None:
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w1") as training:
        training.allow(6)
        async with _server(tmp_path, offers) as operator, _server(tmp_path, offers, view="participant", watch_world="w1") as limited:
            client, _ = await _join(operator)
            await client.until("state_update")
            client.command("seek", cursor=0)
            messages = await client.until(_at(5))
            switch = next(message for message in messages if _at(3)(message))
            assert switch["resolution"] == {
                "attempted": "INTERACT",
                "resolved": "Bed",
                "fell_through": [{"offer": "Job", "reason": "shift > 0"}],
            }
            everything = "".join(client.texts)
            hidden = ("shift", "beds", "strain", "0.8125", "Concealed load", "undertow")
            assert all(secret in everything for secret in hidden)
            await client.close()

            participant, source = await _join(limited)
            assert (source["view"], source["withheld"], source["worlds"]) == ("participant", True, ["w1"])
            await participant.until("state_update")
            participant.command("seek", cursor=0)
            shown = next(message for message in await participant.until(_at(5)) if _at(3)(message))
            assert shown["resolution"] == {"attempted": "INTERACT", "resolved": "Bed", "fell_through": None}
            # What the agent itself observed, chose and received is all there.
            for role in ("entry", "successor"):
                assert shown[role]["observation"] == switch[role]["observation"]
                assert shown[role]["action_masks"] == switch[role]["action_masks"]
            assert (shown["last_action"], shown["reward"], shown["totals"]) == (switch["last_action"], switch["reward"], switch["totals"])
            # The terms of the reward are the author's, not the agent's.
            assert switch["reward_inputs"]["terms"] and not {"reward_inputs", "extrinsic_reward", "active_effects"} & shown.keys()
            assert shown["agent_meters"] == {"agent_0": {"meters": {"energy": switch["agent_meters"]["agent_0"]["meters"]["energy"]}}}
            # No command widens the view.
            for command, fields in (
                ("follow", {"kind": "training", "world_id": "w0"}),
                ("follow", {"kind": "recording", "world_id": "w0", "episode": 0}),
                ("list_recordings", {}),
                ("view", {"value": "operator"}),
            ):
                participant.command(command, **fields)
                assert (await participant.until("refused"))[-1]["command"] == command
            everything = "".join(participant.texts)
            assert "Rest corner" in everything
            for secret in (*hidden, str(tmp_path)):
                assert secret not in everything, secret
            await participant.close()


def _plant(value: Any) -> Any:
    """Add an unknown field, plain and nested, to every object however deep it lies."""
    if isinstance(value, dict):
        return {**{name: _plant(entry) for name, entry in value.items()}, "PLANTED": "PLANTED", "PLANTED_OBJECT": {"PLANTED": [1]}}
    return [_plant(entry) for entry in value] if isinstance(value, list | tuple) else value


def _objects(value: Any, path: str = "") -> set[str]:
    """Where every object of a message lies."""
    if isinstance(value, dict):
        return {path}.union(*(_objects(entry, f"{path}.{name}") for name, entry in value.items()))
    return set().union(*(_objects(entry, f"{path}[]") for entry in value)) if isinstance(value, list | tuple) else set()


@pytest.mark.asyncio
@pytest.mark.parametrize("spatial", [False, True], ids=["no places", "a grid"])
async def test_a_field_nobody_allowed_reaches_no_participant(tmp_path: Path, request: pytest.FixtureRequest, spatial: bool) -> None:
    """Every message the operator receives, with an unknown field in every object. The participant's copy does not change."""
    if not spatial:
        offers = request.getfixturevalue("offers")
    else:
        offers = offer_pack(tmp_path / "grid", spatial=True)
        small = [{"size": 2, "boundary": "clamp"}] * 2
        edit_yaml(offers / "levels" / OFFER_LEVEL / "arena.yaml", lambda doc: doc["arena"].update(axes=small))
    recording = {
        "output_dir": "recordings",
        "max_queue_size": 100,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
        "lane": 1,
    }

    def run(document: Any) -> None:
        document["run"]["identity"].update(worlds=2)
        document["run"]["envelope"].update(checkpoint_interval=1, recording=recording)

    edit_yaml(offers / "levels" / OFFER_LEVEL / "run.yaml", run)
    seen: list[Message] = []
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w1", max_episodes=1) as training:
        training.allow(2)
        async with _server(tmp_path, offers, watch_world="w1") as server:
            server._audience = lambda message: seen.append(copy.deepcopy(message)) or message  # type: ignore[method-assign,func-returns-value]
            client, _ = await _join(server)
            await client.until("state_update")
            await asyncio.to_thread(training.finish)
            await client.until("status")
            client.command("follow", kind="recording", world_id="w0", episode=0)
            await client.until("refused")
            client.command("list_recordings")
            await client.until("recordings_list")
            client.command("follow", kind="recording", world_id="w1", episode=0)
            await client.until("state_update")
            client.command("follow", kind="fresh_policy", world_id="w1")
            await client.until("gap")
            await client.until("episode_end")
            client.command("refresh_checkpoint")
            await client.until("model_loaded")
            assert server.current_checkpoint_path is not None
            (server.current_checkpoint_path.parent / "checkpoint_ep00100.pt").touch()
            client.command("refresh_checkpoint")
            await client.until("save_refused")
            client.command("toggle_auto_checkpoint")
            await client.until("auto_checkpoint_mode")
            await client.close()
        assert server.viewed is not None
        view = ParticipantView(server.viewed, "w1")
    assert {message["type"] for message in seen} == view._rules.keys()
    # An episode that an authored stop ended, whatever this policy did.
    end = next(message for message in seen if message["type"] == "episode_end")
    events = next(message for message in seen if message["type"] == "state_update")["events"]
    seen.append({**end, "terminal_id": "paid", "events": [{**events, "terminal_id": "paid", "matched": ["paid", "unselected"]}]})
    assert view(seen[-1])["events"] == [{**events, "terminal_id": "paid", "matched": ["paid"]}]
    # Other events are withheld, so a decision or an episode without an ending does not claim that none matched.
    update = next(message for message in seen if message["type"] == "state_update")
    assert view({**update, "events": {**events, "matched": ["unselected"]}})["events"]["matched"] is None
    assert view({**end, "terminal_id": None, "events": [{**events, "matched": ["unselected"]}]})["events"] is None
    planted = [_plant(message) for message in seen]
    for message, tampered in zip(seen, planted, strict=True):
        shown = json.dumps(view(tampered))
        assert "PLANTED" not in shown, message["type"]
        assert shown == json.dumps(view(message))
    # The messages did reach every kind of object that a participant's copy holds.
    objects = set().union(*(_objects(view(message)) for message in seen))
    for path in (".decision", ".events", ".interaction", ".offers[]", ".entry.observation[]", ".totals", ".substrate", ".recordings[]"):
        assert path in objects, path
    assert (".grid.affordances[]" in objects and ".grid.agents[]" in objects) == spatial
    assert (".presentation.meters.energy.format" in objects) != spatial


@pytest.mark.asyncio
@pytest.mark.parametrize("vision", ["partial", "global"])
async def test_what_the_agent_cannot_see_is_withheld_and_not_shown_as_absent(tmp_path: Path, vision: str) -> None:
    """Two rooms with walls between them. The agent starts in one and sees one cell around it, and Job is in the other."""
    pack = offer_pack(tmp_path / "run", spatial=True)
    level = pack / "levels" / OFFER_LEVEL
    shutil.copy(Path("configs/test/two_rooms/levels") / OFFER_LEVEL / "arena.yaml", level / "arena.yaml")
    edit_yaml(
        level / "level.yaml", lambda doc: doc["level"].update(active_vision=vision, vision_range=0.1 if vision == "partial" else None)
    )
    recording = {
        "output_dir": "recordings",
        "max_queue_size": 100,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
        "lane": 0,
    }
    edit_yaml(level / "run.yaml", lambda doc: doc["run"]["envelope"].update(checkpoint_interval=1, recording=recording))
    walls, job = [[3, 0], [3, 2]], {"name": "Job", "label": "Job", "coordinates": [5, 1]}
    with SteppedTraining(pack, tmp_path, level=OFFER_LEVEL, follow="w0", max_episodes=1) as training:
        training.allow(1)
        async with _server(tmp_path, pack) as operator, _server(tmp_path, pack, view="participant") as limited:
            shown = {}
            for name, server in (("operator", operator), ("participant", limited)):
                client, _ = await _join(server)
                messages = await client.until("state_update")
                source = [message for message in messages if message["type"] == "source"][-1]
                (connected,) = [message for message in messages if message["type"] == "connected"]
                shown[name] = source, connected, messages[-1]
                await client.close()
        await asyncio.to_thread(training.finish)
    source, connected, frame = shown["operator"]
    assert job in source["offers"] and len(source["offers"]) == 2
    assert connected["substrate"]["blocked"] == frame["substrate"]["blocked"] == frame["grid"]["blocked"] == walls
    assert {offer["type"] for offer in frame["grid"]["affordances"]} == {"Job", "Bed"}

    async with _server(tmp_path, pack, view="participant") as server:
        client, _ = await _join(server)
        client.command("follow", kind="recording", world_id="w0", episode=0)
        messages = await client.until(lambda message: message["type"] == "state_update" and message["source_id"].startswith("recording"))
        replayed = messages[-1]
        await client.close()
    source, connected, frame = shown["participant"]
    places = [source["offers"], connected["substrate"]["blocked"], frame["substrate"]["blocked"], frame["grid"]["blocked"]]
    if vision == "global":
        assert places == [shown["operator"][0]["offers"], walls, walls, walls]
        assert frame["grid"]["affordances"] == shown["operator"][2]["grid"]["affordances"]
        assert replayed["grid"]["affordances"] is not None and replayed["grid"]["blocked"] == walls
    else:
        assert places == [None] * 4
        full = shown["operator"][2]
        seen = {row["name"]: row["value"] for row in full["successor"]["observation"]}
        expected = {name for name in ("Bed", "Job") if seen[f"affordance[{name}].presence"]}
        assert "Job" not in expected and {offer["type"] for offer in frame["grid"]["affordances"]} == expected
        # The policy is given a row for Job and for each wall region. The readings are all there and name neither.
        for role in ("entry", "successor"):
            assert [row["value"] for row in frame[role]["observation"]] == [row["value"] for row in full[role]["observation"]]
            names = {told["name"]: row["name"] for told, row in zip(full[role]["observation"], frame[role]["observation"], strict=True)}
            assert re.fullmatch(r"affordance\[\d+\]\.presence", names["affordance[Job].presence"])
            assert "structure[0].presence" in names.values()
            assert names["variable_element[energy].value_0"] == "variable_element[energy].value_0"
        assert "Job" not in json.dumps(frame) and "region:" not in json.dumps(frame)
        # The recording does not say what the agent saw.
        assert replayed["grid"]["affordances"] is None and replayed["grid"]["blocked"] is None


@pytest.mark.parametrize(
    ("pack", "level", "row", "owner", "hidden"),
    [
        ("configs/test/item_profile_rows", "L0_items", "variable_element[battery.charge[1]].presence", None, "battery"),
        ("configs/reference/orbital_foundry", "L0", "variable_element[output[1]].presence", "affordance[PALLAS].presence", "output[1]"),
    ],
    ids=["an item's variable", "an offer's variable"],
)
def test_a_variable_that_belongs_to_something_unseen_is_not_named(pack: str, level: str, row: str, owner: str | None, hidden: str) -> None:
    viewed = ViewedLevel(UniverseCompiler().compile(Path(pack), write_cache=False), level, {"kind": "aspatial", "rank": 0}, action_names={})
    view = ParticipantView(viewed, "w0")
    names = [observed.name for observed in viewed.observed_values]

    def shown(*present: str) -> list[Message]:
        reading = {"observation": viewed.named([float(name in present) for name in names]), "action_masks": [], "position": None}
        rows = view._reading(reading, view._seen(reading["observation"]))["observation"]
        assert [entry["value"] for entry in rows] == [float(name in present) for name in names]
        return rows

    assert hidden not in json.dumps(shown())
    named = {entry["name"] for entry in shown(row, *([owner] if owner else []))}
    assert row in named and "variable_element[0].presence" not in named


def test_a_continuous_space_is_described_by_named_fields_only(offers: Path) -> None:
    compiled = UniverseCompiler().compile(offers, write_cache=False)
    space = describe_continuous(
        [(0.0, 1.0)], "clamp", "euclidean", 0.1, 0.2, action_discretization={"num_directions": 8, "num_magnitudes": 2}
    )
    view = ParticipantView(ViewedLevel(compiled, OFFER_LEVEL, space, action_names={}), "w0")
    assert view._substrate(_plant(space)) == space


@pytest.mark.asyncio
async def test_the_operator_reads_the_declared_writers_and_the_participant_does_not(offers: Path, tmp_path: Path) -> None:
    train(offers, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    declared = possible_writers(UniverseCompiler().compile(offers, write_cache=False), OFFER_LEVEL)
    job = next(row for row in declared if (row["variable"], row["writer"], row["kind"]) == ("shift", "Job", "affordance"))
    assert "shift" in job["reads"]
    for view, expected in (("operator", declared), ("participant", None)):
        async with _server(tmp_path, offers, view=view) as server:
            client, source = await _join(server)
            assert source["dependencies"] == expected and source["withheld"] is (view == "participant")
            await client.close()


@pytest.mark.asyncio
async def test_a_stopping_server_sends_what_is_known_and_waits_for_nobody(offers: Path, tmp_path: Path) -> None:
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w1", max_episodes=1) as training:
        training.allow(3)
        async with _server(tmp_path, offers, step_delay=60.0) as server:
            stalled = AsgiWebSocket(server.app, unread=1)
            await stalled.connect()
            follower, source = await _join(server)
            await follower.until("state_update")
            paused, _ = await _join(server)
            await paused.until("state_update")
            paused.command("pause")
            await paused.until("source")
            # The server cannot run meanwhile, so it has told nobody of the end when it is asked to stop.
            training.finish()
            started = asyncio.get_running_loop().time()
            await server.drain(1.0)
            assert asyncio.get_running_loop().time() - started < 1.3
            left = []
            while (message := await follower._next())["type"] == "websocket.send":
                left.append(json.loads(message["text"]))
            assert (message["type"], message["code"]) == ("websocket.close", 1001)
            # At this pace the next decision was a minute away. The rest arrive at once and none is left out.
            frames = [row for row in left if row["type"] == "state_update"]
            assert [row["cursor"] for row in frames] == list(range(3, frames[-1]["latest_cursor"] + 1))
            assert {row["decision"]["status"] for row in frames} == {"retained"}
            assert [row["status"] for row in left if row["type"] == "status"][-1] == "retained"
            assert [row["ended"] for row in left if row["type"] == "source"][-1] == "complete"
            assert not [row for row in left if row["type"] == "gap"]
            held = []
            while (message := await paused._next())["type"] == "websocket.send":
                held.append(json.loads(message["text"]))
            assert message["code"] == 1001 and "state_update" not in {row["type"] for row in held}
            assert [row["status"] for row in held if row["type"] == "status"][-1] == "retained"
            late = AsgiWebSocket(server.app)
            assert await late.handshake() == {"type": "websocket.close", "code": 1001, "reason": ""}
            await stalled.close()


@pytest.mark.asyncio
async def test_policy_play_ends_with_its_server(offers: Path, tmp_path: Path) -> None:
    train(offers, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    async with _server(tmp_path, offers) as server:
        client, source = await _join(server)
        assert (source["kind"], source["ended"]) == ("checkpoint", None)
        # The level declares no practice, so its decisions name no stage.
        assert (await client.until("state_update"))[-1]["decision"]["stage"] is None
        client.command("pause")
        await client.until("source")
        await server.drain(1.0)
        left = []
        while (message := await client._next())["type"] == "websocket.send":
            left.append(json.loads(message["text"]))
        assert message["code"] == 1001
        assert [(row["source_id"], row["ended"]) for row in left if row["type"] == "source"][-1] == (source["source_id"], "complete")


@pytest.mark.asyncio
async def test_a_participant_never_sees_another_worlds_training(offers: Path, tmp_path: Path) -> None:
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w0") as training:
        training.allow(3)
        async with _server(tmp_path, offers, view="participant", watch_world="w1") as server:
            client, source = await _join(server)
            assert source["world_id"] == "w1" and source["kind"] != "training"
            client.command("follow", kind="training", world_id="w1")
            assert "does not show world 'w1' now" in (await client.until("refused"))[-1]["reason"]
            await client.until("state_update")
            for message in map(json.loads, client.texts):
                assert message.get("world_id", "w1") == "w1" and message.get("decision", {}).get("world_id", "w1") == "w1"
            await client.close()
        # The request did not move the feed either.
        training.finish()
    async with _server(tmp_path, offers) as server:
        reader = server._open_training()[0]
        assert reader.world_id == "w0"
        reader.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("world", "episodes"), [("w1", [0]), ("w0", [])])
async def test_a_participant_replays_only_its_own_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: str, episodes: list[int]
) -> None:
    _follow(monkeypatch, (RESTARTS, SWITCHES))
    pack = _pack(tmp_path / "run", recorded_lane=1)
    train(pack, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    async with _server(tmp_path, pack, view="participant", watch_world=world) as server:
        client, _ = await _join(server)
        client.command("pause")
        client.command("list_recordings")
        rows = (await client.until("recordings_list"))[-1]["recordings"]
        assert [row["episode_id"] for row in rows] == episodes
        client.command("follow", kind="recording", world_id="w1", episode=0)
        if episodes:
            client.command("seek", cursor=3)
            frame = (await client.until(_at(3)))[-1]
            assert frame["resolution"]["resolved"] == "Bed" and frame["resolution"]["fell_through"] is None
            # The recording keeps every state value. Only the exposed ones leave the server.
            assert set(frame["agent_meters"]["agent_0"]["meters"]) == {"energy", "health", "money"}
            assert "shift" not in "".join(client.texts)
        else:
            assert "follows only world 'w0'" in (await client.until("refused"))[-1]["reason"]
        await client.close()


@pytest.mark.asyncio
async def test_policy_play_takes_a_decision_only_when_somebody_needs_one(offers: Path, tmp_path: Path) -> None:
    train(offers, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    async with _server(tmp_path, offers) as server:
        stepper, source = await _join(server)
        assert (source["kind"], source["world_id"], source["retained_range"]) == ("checkpoint", "w0", None)
        stepper.command("pause")
        await stepper.until(lambda message: message["type"] == "source" and message["playback"]["paused"])
        log = server._logs["w0"]
        await stepper.quiet()
        shown = log.range()[1]
        for expected in (1, 2):
            stepper.command("step")
            # A step into a new episode also announces it.
            frame = (await stepper.until("state_update"))[-1]
            await stepper.quiet()
            assert (frame["cursor"], log.range()[1]) == (shown + expected, shown + expected)
        assert frame["decision"]["status"] == "observed" and frame["decision"]["optimizer_updates"] == server.current_optimizer_updates

        # A second viewer moves on through the same episode. The first keeps its place.
        runner, _ = await _join(server)
        finished = await runner.until("episode_end")
        assert finished[-1]["source_id"] == source["source_id"]
        assert finished[-1]["steps"] == _ticks(finished)[-1][1] + 1
        stepper.command("step")
        frame = (await stepper.until("state_update"))[-1]
        assert frame["cursor"] == shown + 3
        await runner.close()
        await stepper.close()


@pytest.mark.asyncio
async def test_two_worlds_of_policy_play_are_two_sources(offers: Path, tmp_path: Path) -> None:
    train(offers, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    async with _server(tmp_path, offers) as server:
        first, source = await _join(server)
        await first.until("state_update")
        second, _ = await _join(server)
        second.command("follow", kind="checkpoint", world_id="w1")
        messages = await second.until(lambda message: message["type"] == "state_update" and message["decision"]["world_id"] == "w1")
        assert messages[-1]["source_id"] != source["source_id"]
        # A world that joins an open episode is shown from the start of the next one.
        assert (messages[-1]["cursor"], messages[-1]["decision"]["tick"]) == (0, 0)
        assert [message["type"] for message in messages[-2:]] != ["gap", "state_update"]
        first.command("follow", kind="fresh_policy", world_id="w0")
        assert "no longer has the fresh policy" in (await first.until("refused"))[-1]["reason"]
        await first.close()
        await second.close()


@pytest.mark.asyncio
async def test_the_first_save_can_be_followed_by_somebody_who_watches_training(offers: Path, tmp_path: Path) -> None:
    """The server started before any save. Nobody watches policy play, so only the request can look for one."""
    with SteppedTraining(offers, tmp_path, level=OFFER_LEVEL, follow="w0") as training:
        async with _server(tmp_path, offers) as server:
            client, source = await _join(server)
            assert source["kind"] == "training"
            client.command("follow", kind="checkpoint", world_id="w0")
            assert "No save has been published yet" in (await client.until("refused"))[-1]["reason"]
            await asyncio.to_thread(training.finish)
            client.command("follow", kind="checkpoint", world_id="w0")
            answer = await client.until(lambda message: message["type"] == "refused" or message.get("kind") == "checkpoint")
            assert answer[-1]["type"] == "source", answer[-1]
            assert (await client.until("state_update"))[-1]["checkpoint_episode"] > 0
            await client.close()


@pytest.mark.asyncio
async def test_a_new_save_is_a_new_source(offers: Path, tmp_path: Path) -> None:
    train(offers, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    async with _server(tmp_path, offers) as server:
        client, source = await _join(server)
        await client.until("state_update")
        await asyncio.to_thread(train, offers, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=2)
        client.command("refresh_checkpoint")
        messages = await client.until(lambda message: message["type"] == "source" and message["source_id"] != source["source_id"])
        assert messages[-1]["kind"] == "checkpoint"
        after = await client.until("state_update")
        assert after[-1]["source_id"] == messages[-1]["source_id"] and after[-1]["cursor"] == 0
        assert after[-1]["checkpoint_episode"] == 2
        await client.close()


@pytest.mark.asyncio
async def test_a_world_without_a_stored_scalar_is_watched_recorded_and_replayed(tmp_path: Path) -> None:
    """Its agent state has no column at all. Nothing may need a meter to exist."""
    pack = copy_counters(tmp_path)
    count = {"id": "served", "expression": None, "type": "int", "lifetime": "episode", "initial_value": 0, "bounds": None}
    count.update(readable_by=["engine"], writable_by=["engine"], exposed_to=[])
    edit_yaml(pack / "groups.yaml", lambda doc: agent_members(doc).__setitem__(slice(None), [count]))
    edit(pack, f"{LEVEL_FILES}/terminals.yaml", "served >= 1.0", "served >= 1")
    affordances = pack / LEVEL_FILES / "affordances.yaml"
    affordances.write_text(affordances.read_text().replace('value: "1.0"', 'value: "1"'))
    criteria = {"periodic": {"interval": 1}}
    record = {"output_dir": "recordings", "max_queue_size": 100, "compression": "lz4", "criteria": criteria, "lane": 1}
    edit_yaml(pack / LEVEL_FILES / "run.yaml", lambda doc: doc["run"]["envelope"].update(recording=record))
    assert not agent_state_roster(compile_pack(pack).get_level(LEVEL).vfs_variables)

    train(pack, tmp_path, level=LEVEL, follow="w1", max_episodes=1)
    _, entries = read_feed(tmp_path)
    async with _server(tmp_path, pack, level=LEVEL) as server:
        client, _ = await _join(server)
        client.command("pause")
        client.command("follow", kind="recording", world_id="w1", episode=0)
        await client.until(lambda message: message["type"] == "source" and message["kind"] == "recording")
        client.command("speed", value=1000)
        client.command("resume")
        frames = [m for m in await client.until(_at(len(entries) - 1)) if m["type"] == "state_update"]
        assert [frame["reward"] for frame in frames] == [entry["reward"] for entry in entries]
        assert [[agent["x"], agent["y"]] for frame in frames for agent in frame["grid"]["agents"]] == [
            entry["position"] for entry in entries
        ]
        assert all(frame["agent_meters"] == {"agent_0": {"meters": {}}} for frame in frames)
        await client.close()


@pytest.mark.asyncio
async def test_a_recording_is_followed_by_world_and_episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _follow(monkeypatch, (RESTARTS, SWITCHES))
    pack = _pack(tmp_path / "run", recorded_lane=1)
    train(pack, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    async with _server(tmp_path, pack) as server:
        client, _ = await _join(server)
        client.command("pause")
        client.command("list_recordings")
        (row,) = (await client.until("recordings_list"))[-1]["recordings"]
        assert (row["world_id"], row["episode_id"], row["lane"]) == ("w1", 0, 1)
        client.command("follow", kind="recording", world_id="w1", episode=0)
        source, frame = (await client.until("state_update"))[-2:]
        assert source["kind"] == "recording" and source["retained_range"] == {"first": 0, "last": EPISODE - 1}
        assert source["playback"]["paused"] is True and frame["cursor"] == 0
        assert (frame["episode_id"], frame["decision"]["status"], frame["decision"]["world_episode"]) == (0, "retained", 1)
        (attempt,) = read_attempt_history(tmp_path / "metrics.db", limit=None)
        assert frame["decision"]["attempt"] == attempt.attempt_id
        await client.quiet()
        client.command("seek", cursor=3)
        (switch,) = await client.until("state_update")
        # The recording does not hold what refused the attempt. It says so instead of claiming that nothing did.
        assert switch["resolution"] == {"attempted": "INTERACT", "resolved": "Bed", "fell_through": None}
        assert [(offer["interaction_ticks"], offer["interruptions"], offer["completions"]) for offer in switch["offers"]] == [
            (2, 1, 0),
            (1, 0, 1),
        ]
        assert switch["totals"]["retained"] == switch["cumulative_total_reward"]
        # No speed drops a decision.
        client.command("speed", value=1000)
        client.command("resume")
        assert [message["cursor"] for message in await client.until(_at(11)) if message["type"] == "state_update"] == list(range(4, 12))
        await client.quiet()
        client.command("step")
        assert "has ended" in (await client.until("refused"))[-1]["reason"]
        for fields, reason in (
            ({"world_id": "w1"}, "'episode'"),
            ({"episode": 0}, "'world_id'"),
            ({"world_id": "w0", "episode": 0}, "no recording of episode 0 in world 'w0'"),
            ({"world_id": "w1", "episode": 7}, "no recording of episode 7"),
        ):
            client.command("follow", kind="recording", **fields)
            assert reason in (await client.until("refused"))[-1]["reason"]
        await client.close()


@pytest.mark.asyncio
async def test_training_cannot_be_followed_without_a_feed(offers: Path, tmp_path: Path) -> None:
    train(offers, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    async with _server(tmp_path, offers) as server, _server(tmp_path, offers, view="participant") as limited:
        for viewer, reason in ((server, "--watch-world"), (limited, "Ask the operator")):
            client, source = await _join(viewer)
            assert source["kind"] == "checkpoint"
            client.command("follow", kind="training", world_id="w0")
            assert reason in (await client.until("refused"))[-1]["reason"]
            await client.close()


def test_the_view_and_the_watched_world_are_checked_at_launch(offers: Path, tmp_path: Path) -> None:
    train(offers, tmp_path, level=OFFER_LEVEL, follow=None, max_episodes=1)
    for options, reason in (({"view": "audience"}, "operator, participant"), ({"watch_world": "w9"}, "no world 'w9'")):

        async def launch(options: dict[str, Any] = options) -> None:
            async with _server(tmp_path, offers, **options):
                raise AssertionError("the launch was accepted")

        with pytest.raises(ValueError, match=reason):
            asyncio.run(launch())


def test_messages_are_json_that_a_browser_can_read(offers: Path, tmp_path: Path) -> None:
    """A learner that has diverged has scores that JSON cannot write. They arrive as null."""
    seen: list[Message] = []
    train(offers, tmp_path, level=OFFER_LEVEL, follow="w1", max_episodes=1)
    from tests.test_townlet.helpers.feed_run import read_feed

    _, entries = read_feed(tmp_path)
    compiled = UniverseCompiler().compile(offers, write_cache=False)
    level = ViewedLevel(compiled, OFFER_LEVEL, {"kind": "aspatial", "rank": 0}, action_names={})
    entries[0]["entry"]["q_values"][0] = float("nan")
    seen.append(level.decision(entries[0], run_id="run", attempt="a", status="observed", stage=0))
    assert json.loads(json.dumps(seen[0], allow_nan=False))["entry"]["q_values"][0] is None
