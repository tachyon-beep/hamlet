"""Per-agent command semantics.

Broadcast writes: a scalar `modify: bar.X` rebound the bar to a stride-0 broadcast view, so
the next per-agent write to the same bar landed on every agent (`[0.4, 0.4, 0.4]`). A bar
write now copies into the existing tensor, and the executor checks after every command that no bar was rebound or left as a broadcast view.

Collapsed conditions: the `if` and `switch` commands collapsed a per-agent condition with
`.any()` and ran the branch for every agent (all three agents were penalised when one was low).
They are now masked execution: the condition is evaluated per agent and the branch runs
with it as a write mask. A scalar condition is the degenerate mask.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.execution_limits import STARTING_LIMITS, declared_limits
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.scheduler import Scheduler, SchedulingChain
from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.schema import VariableDef

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "test" / "effects_smoke"
LEVEL = "L0_effects"

SCHEMA = {
    "health": "float",
    "energy": "float",
    "level": "float",
    "counter": "float",
}


def _modify(path: str, value: str) -> CommandNode:
    return CommandNode(type=CommandType.MODIFY, path=path, value_expr=value)


def _if(condition: str, then: list[CommandNode], otherwise: list[CommandNode] | None = None) -> CommandNode:
    return CommandNode(type=CommandType.IF, condition_expr=condition, then_commands=then, else_commands=otherwise or [])


def _compile(node: CommandNode, schema: dict[str, str] = SCHEMA) -> CommandNode:
    return command_compiler(schema).compile_command(node)


def _scalar(var_id: str, *, scope: str) -> VariableDef:
    return VariableDef(
        computed=False,
        bounds=None,
        id=var_id,
        scope=scope,
        type="scalar",
        lifetime="episode",
        default=0.0,
        readable_by=["engine"],
        writable_by=["engine"],
    )


def _bars() -> dict[str, torch.Tensor]:
    return {"health": torch.tensor([1.0, 0.1, 1.0]), "energy": torch.tensor([1.0, 1.0, 1.0])}


def _no_broadcast_stride(tensor: torch.Tensor) -> bool:
    return all(stride != 0 for stride, size in zip(tensor.stride(), tensor.shape, strict=True) if size > 1)


# -- A bar write copies into the existing tensor --------------------------------------


def test_scalar_modify_then_per_agent_modify_hits_one_agent() -> None:
    """Under S1, a bare bar write from agent 1's pipeline is world 1's row only."""
    scalar = _compile(_modify("health", "0.3"))
    indexed = _compile(_modify("health", "health + 0.1"))
    store, bars = meter_registry({"health": torch.tensor([1.0, 1.0, 1.0])})
    original = bars["health"]
    context = ExecutionContext(vfs_registry=store, target_index=1)
    executor = CommandExecutor()

    executor.execute(scalar, context)
    assert bars["health"] is original
    assert _no_broadcast_stride(bars["health"])
    assert torch.allclose(bars["health"], torch.tensor([1.0, 0.3, 1.0]))

    executor.execute(indexed, context)
    assert torch.allclose(bars["health"], torch.tensor([1.0, 0.4, 1.0]))


def test_scalar_modify_writes_through_a_column_view_of_the_meter_matrix() -> None:
    """Meters are registry rows; the write must land in the registry's agent state matrix."""
    store, bars = meter_registry({"health": torch.ones(3), "energy": torch.ones(3)})
    meters = store.agent_state()
    for world in range(len(next(iter(bars.values())))):
        CommandExecutor().execute(_compile(_modify("health", "0.3")), ExecutionContext(vfs_registry=store, target_index=world))
    assert torch.allclose(meters[:, 0], torch.tensor([0.3, 0.3, 0.3]))
    assert meters[:, 1].tolist() == [1.0, 1.0, 1.0]
    assert bars["health"].data_ptr() == meters.data_ptr()


# -- if/switch are masked execution -------------------------------------------------------


def test_if_runs_then_and_else_per_agent() -> None:
    command = _compile(
        _if(
            "health < 0.5",
            then=[_modify("energy", "energy - 0.5")],
            otherwise=[_modify("energy", "energy + 0.1")],
        )
    )
    store, bars = meter_registry(_bars())
    for world in range(len(next(iter(bars.values())))):
        CommandExecutor().execute(command, ExecutionContext(vfs_registry=store, target_index=world))
    assert torch.allclose(bars["energy"], torch.tensor([1.1, 0.5, 1.1]))


def test_if_masks_an_indexed_write_by_the_targets_row() -> None:
    """An agent-scoped effect attached to a healthy agent does not penalise it because another agent is low."""
    command = _compile(_if("health < 0.5", then=[_modify("energy", "energy - 0.5")]))
    store, bars = meter_registry(_bars())
    executor = CommandExecutor()
    executor.execute(command, ExecutionContext(vfs_registry=store, self_index=0, target_index=0))
    assert bars["energy"].tolist() == [1.0, 1.0, 1.0]
    executor.execute(command, ExecutionContext(vfs_registry=store, self_index=1, target_index=1))
    assert bars["energy"].tolist() == [1.0, 0.5, 1.0]


def test_if_masks_a_bare_agent_vfs_write_by_row() -> None:
    mood = _scalar("mood", scope="agent")
    registry, _ = meter_registry(_bars(), variables=[mood])
    command = _compile(_if("health < 0.5", then=[_modify("mood", "1.0")]), {"health": "float", "mood": "float"})
    executor = CommandExecutor()
    executor.execute(command, ExecutionContext(vfs_registry=registry, target_index=0))
    executor.execute(command, ExecutionContext(vfs_registry=registry, target_index=1))
    assert registry.get("mood", reader="engine").tolist() == [0.0, 1.0, 0.0]


def test_nested_if_intersects_masks() -> None:
    inner = _if("energy > 0.5", then=[_modify("energy", "0.0")])
    command = _compile(_if("health < 0.5", then=[inner]))
    store, bars = meter_registry({"health": torch.tensor([0.1, 0.1, 1.0]), "energy": torch.tensor([1.0, 0.2, 1.0])})
    for world in range(len(next(iter(bars.values())))):
        CommandExecutor().execute(command, ExecutionContext(vfs_registry=store, target_index=world))
    assert torch.allclose(bars["energy"], torch.tensor([0.0, 0.2, 1.0]))


def test_scalar_condition_is_the_degenerate_mask() -> None:
    command = _compile(
        _if("health < 0.5", then=[_modify("energy", "0.0")], otherwise=[_modify("energy", "0.5")]),
    )
    store, bars = meter_registry(_bars())
    executor = CommandExecutor()
    # Each pipeline is bound to its agent's world: its bare bar write is that row only.
    executor.execute(command, ExecutionContext(vfs_registry=store, target_index=1))
    assert bars["energy"].tolist() == [1.0, 0.0, 1.0]
    executor.execute(command, ExecutionContext(vfs_registry=store, target_index=0))
    assert bars["energy"].tolist() == [0.5, 0.0, 1.0]


def test_partial_mask_writes_a_global_in_the_live_worlds_only() -> None:
    """A global has one row per world (S1), so a per-agent mask is a per-world mask on it."""
    counter = _scalar("counter", scope="global")
    command = _compile(_if("health < 0.5", then=[_modify("counter", "1.0")]))
    registry, _ = meter_registry(_bars(), variables=[counter])
    for world in range(3):
        CommandExecutor().execute(command, ExecutionContext(vfs_registry=registry, target_index=world))
    assert registry.get("counter", reader="engine").tolist() == [0.0, 1.0, 0.0]


def test_whole_batch_mask_writes_a_global_target() -> None:
    counter = _scalar("counter", scope="global")
    command = _compile(_if("health < 2.0", then=[_modify("counter", "1.0")]))
    registry, _ = meter_registry(_bars(), variables=[counter])
    for world in range(3):
        CommandExecutor().execute(command, ExecutionContext(vfs_registry=registry, target_index=world))
    assert registry.get("counter", reader="engine").tolist() == [1.0, 1.0, 1.0]


def test_switch_selects_a_case_per_agent_first_match_wins() -> None:
    command = _compile(
        CommandNode(
            type=CommandType.SWITCH,
            switch_expr="level",
            cases=[
                ("1.0", [_modify("energy", "0.1")]),
                ("2.0", [_modify("energy", "0.2")]),
                ("level", [_modify("energy", "0.3")]),  # matches everyone; only agents no earlier case took
            ],
            default_commands=[_modify("energy", "0.9")],
        )
    )
    store, bars = meter_registry({"level": torch.tensor([1.0, 2.0, 3.0, 2.0]), "energy": torch.zeros(4)})
    for world in range(len(next(iter(bars.values())))):
        CommandExecutor().execute(command, ExecutionContext(vfs_registry=store, target_index=world))
    assert torch.allclose(bars["energy"], torch.tensor([0.1, 0.2, 0.3, 0.2]))


def test_switch_default_runs_for_the_agents_no_case_took() -> None:
    command = _compile(
        CommandNode(
            type=CommandType.SWITCH,
            switch_expr="level",
            cases=[("1.0", [_modify("energy", "0.1")])],
            default_commands=[_modify("energy", "0.9")],
        )
    )
    store, bars = meter_registry({"level": torch.tensor([1.0, 2.0, 3.0]), "energy": torch.zeros(3)})
    for world in range(len(next(iter(bars.values())))):
        CommandExecutor().execute(command, ExecutionContext(vfs_registry=store, target_index=world))
    assert torch.allclose(bars["energy"], torch.tensor([0.1, 0.9, 0.9]))


def test_spawn_effect_under_a_mask_is_the_target_agents_decision() -> None:
    spawned: list[int] = []

    class Manager:
        current_step = 0
        catalog = SimpleNamespace(get=lambda effect_id: SimpleNamespace(scope="agent"))
        scheduler = Scheduler(time_enabled=False, limits=declared_limits())

        def spawn_effect(self, **kwargs: object) -> None:
            spawned.append(int(kwargs["target_entity_id"]))  # type: ignore[call-overload]

    spawn = CommandNode(type=CommandType.SPAWN_EFFECT, effect_id="weak", target="target", intensity=1.0)
    command = _compile(_if("health < 0.5", then=[spawn]))
    executor = CommandExecutor()
    store, _ = meter_registry(_bars())
    for agent in range(3):
        executor.execute(command, ExecutionContext(vfs_registry=store, effect_manager=Manager(), self_index=agent, target_index=agent))
    assert spawned == [1]


class _RecordingScheduler(Scheduler):
    """The real scheduler, keeping each (world, tick, operation) it charges."""

    def __init__(self) -> None:
        super().__init__(time_enabled=True, limits=declared_limits())
        self.charges: list[tuple[int, int, str]] = []

    def charge(self, world: int, tick: int, operation: str, chain: Sequence[CommandNode], scheduled_by: SchedulingChain) -> None:
        self.charges.append((world, tick, operation))
        super().charge(world, tick, operation, chain, scheduled_by)


def test_delay_under_a_partial_mask_carries_the_mask_to_the_delayed_block() -> None:
    delay = CommandNode(type=CommandType.DELAY, delay_ticks_expr="1", delay_commands=[_modify("energy", "0.0")])
    command = _compile(_if("health < 0.5", then=[delay]))
    scheduler = _RecordingScheduler()
    store, bars = meter_registry(_bars())
    CommandExecutor().execute(
        command, ExecutionContext(vfs_registry=store, scheduler=scheduler, target_index=1, write_mask=torch.tensor([False, True, False]))
    )
    # The `if` and the `delay` it chose. Enqueueing is part of the delay's own dispatch.
    assert scheduler.charges == [(1, 0, "dispatch"), (1, 0, "dispatch")]
    assert [len(items) for items in scheduler.pending.values()] == [1]
    scheduler.charges.clear()
    (delivered,) = scheduler.advance(1)
    mask = delivered.context_overrides["write_mask"]
    assert mask.tolist() == [False, True, False]
    # The scheduler rebuilds the delayed context from these overrides (manager
    # _execute_scheduled_items pops write_mask); the delayed block then writes only the
    # agents that satisfied the condition when it was scheduled.
    CommandExecutor().execute_commands(
        delivered.commands, ExecutionContext(vfs_registry=store, scheduler=scheduler, target_index=1, write_mask=mask, current_tick=1)
    )
    assert scheduler.charges == [(1, 1, "deliver delay"), (1, 1, "dispatch")]
    assert bars["energy"].tolist() == [1.0, 0.0, 1.0]


# -- Masked if, end to end through the compiled pack --------------------------------------


def _pack(tmp_path: Path, on_tick: list[dict]) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    (pack / "effects.yaml").write_text(
        yaml.safe_dump(
            {
                "effects": {
                    "execution_limits": STARTING_LIMITS,
                    "version": "1.0",
                    "max_active_effects": {"global": 0, "agent": 1, "item": 0, "affordance": 0},
                    "traits": {},
                    "effect_definitions": [
                        {
                            "id": "crisis",
                            "scope": "agent",
                            "duration": 5,
                            "reapply_policy": "renew",
                            "observable": False,
                            "subject_disclosure": None,
                            "on_spawn": [],
                            "on_tick": on_tick,
                            "on_despawn": [],
                            "on_interrupt": [],
                        }
                    ],
                }
            },
            sort_keys=False,
        )
    )
    return pack


def test_if_on_a_per_agent_condition_penalises_only_the_low_agent(tmp_path: Path, monkeypatch) -> None:
    """Health [1.0, 0.1, 1.0]; only agent 1 loses 0.5 energy."""
    pack = _pack(tmp_path, [{"if": "health < 0.5", "then": [{"modify": "energy", "value": "energy - 0.5"}], "else": []}])
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=("left", "low", "right"))
    health, energy = env.vfs_registry.agent_state_columns["health"], env.vfs_registry.agent_state_columns["energy"]
    execute = env._action_executor.move

    def spawn_crisis(actions, selections):
        env.vfs_registry.agent_state()[1, health] = 0.1
        # S1: each world gets its own crisis; the condition holds in world 1 only.
        for agent in range(3):
            env.effect_manager.spawn_effect(
                "crisis",
                target_entity_id=agent,
                intensity=1.0,
                current_step=env.global_tick,
                vfs_registry=env.vfs_registry,
                agent_positions=env.positions,
                item_manager=env.item_manager,
            )
        return execute(actions, selections)

    monkeypatch.setattr(env._action_executor, "move", spawn_crisis)
    step("WAIT")

    after = env.vfs_registry.agent_state()[:, energy]
    assert after[0].item() == pytest.approx(after[2].item())
    assert after[1].item() == pytest.approx(after[0].item() - 0.5)
