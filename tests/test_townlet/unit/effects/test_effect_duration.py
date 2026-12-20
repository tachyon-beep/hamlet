"""An effect owns one positive tick count per admitted spawn or renewal."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode
from townlet.agent.token_input import TokenInputAssembler
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    assert_checkpoint_identity,
    assert_checkpoint_layout_hash,
    attach_universe_metadata,
)
from townlet.universe.behavior_check import check
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import TokenIdentity, TokenSubject, twin_groups
from townlet.universe.errors import CompilationError
from townlet.world.expression.domain import ExpressionDomainError

LEVEL = "L0_effects"
WORLDS = ("left", "right")


def _pack(tmp_path: Path, duration: object, **overrides: object) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/effects_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    effect = data["effects"]["effect_definitions"][0]
    effect.update(duration=duration, on_tick=[], **overrides)
    data["effects"]["max_active_effects"][effect["scope"]] = 4
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return pack


def _duration_location(pack: Path) -> str:
    path = pack / "effects.yaml"
    line = next(i for i, text in enumerate(path.read_text().splitlines(), 1) if "duration:" in text)
    return f"{path}:{line}"


def _spawn(env, world: int, intensity: float):
    return env.effect_manager.spawn_effect("energy_regen", world, intensity, env.global_tick, vfs_registry=env.vfs_registry, world=world)


def _expanded_effects(env, observations):
    spec = env.token_spec
    layout = spec.compact_layout().get_type("effect")
    rows = observations[:, layout.start : layout.end].reshape(len(WORLDS), layout.capacity, layout.compact_row_width)
    return TokenInputAssembler(spec).expand_type("effect", rows)


def _enable_actions(pack: Path, **programs: list[dict]) -> None:
    actions = yaml.safe_load((pack / "actions.yaml").read_text())
    level_path = pack / "levels" / LEVEL / "level.yaml"
    level = yaml.safe_load(level_path.read_text())
    for name, commands in programs.items():
        actions["actions"]["custom_actions"].append(
            {"name": name, "description": name, "when": "true", "source_affordance": None, "writes": [], "commands": commands}
        )
        level["level"]["enabled_actions"]["custom"].append(name)
    (pack / "actions.yaml").write_text(yaml.safe_dump(actions))
    level_path.write_text(yaml.safe_dump(level))


def test_spawn_and_renew_sample_the_target_once_and_publish_the_new_total_after_cache_reload(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "day_count + intensity", on_spawn=[{"modify": "day_count", "value": "day_count + 1.0"}])
    _enable_actions(
        pack,
        START=[{"spawn_effect": "energy_regen", "target": "target", "intensity": 4.0}],
        RENEW=[{"spawn_effect": "energy_regen", "target": "target", "intensity": 7.0}],
        FIXED=[{"spawn_effect": "buff_replace", "target": "target", "intensity": 1.0}],
    )
    cold = UniverseCompiler().compile(pack, use_cache=False)
    cache = tmp_path / "effects.msgpack"
    cold.save_to_cache(cache)
    warm = CompiledUniverse.load_from_cache(cache)
    checkpoint = {"version": CHECKPOINT_FORMAT_VERSION}
    attach_universe_metadata(checkpoint, cold, LEVEL)
    assert assert_checkpoint_identity(checkpoint, warm, LEVEL)

    for universe in (cold, warm):
        env, step = start_vector_action_episode(universe, level=LEVEL, worlds=WORLDS)
        assert env.effect_manager is not None
        first = step(torch.tensor([env.action_ids["WAIT"], env.action_ids["START"]]))
        (effect,) = env.effect_manager.effects_in_world(1)
        assert (effect.duration_total, effect.elapsed_ticks, effect.duration_remaining) == (4, 1, 3)
        assert env.vfs_registry.get("day_count", reader="engine").tolist() == [0.0, 1.0]
        # The same compact rows carry a literal effect in one world and an expression in the other.
        second = step(torch.tensor([env.action_ids["FIXED"], env.action_ids["RENEW"]]))
        (renewed,) = env.effect_manager.effects_in_world(1)
        assert renewed is effect
        assert (effect.duration_total, effect.duration_remaining) == (8, 7)
        assert (effect.intensity, effect.elapsed_ticks) == (4.0, 2)
        assert env.vfs_registry.get("day_count", reader="engine").tolist() == [0.0, 1.0]
        schema = env.token_spec.get_type("effect")
        assert schema is not None
        features = schema.payload_features
        total = 1 + features.index("duration")
        remaining = 1 + features.index("remaining_fraction")
        old_rows = _expanded_effects(env, first.observations)
        new_rows = _expanded_effects(env, second.observations)
        assert not old_rows[0].any()
        for row, ticks, fraction in ((old_rows[1, 0], 4, 3 / 4), (new_rows[1, 0], 8, 7 / 8), (new_rows[0, 0], 15, 14 / 15)):
            assert row[total].item() == pytest.approx(math.log1p(ticks) / (1 + math.log1p(ticks)))
            assert row[remaining].item() == pytest.approx(fraction)


@pytest.mark.parametrize("duration", [True, 2.0, 0, -1, 1 << 63])
def test_duration_literals_are_positive_signed_integer_ticks(tmp_path: Path, duration: object) -> None:
    pack = _pack(tmp_path, duration)
    with pytest.raises(CompilationError, match="duration") as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    assert all(issue.location == _duration_location(pack) for issue in refusal.value.issues)


@pytest.mark.parametrize(("duration", "ticks"), [("2.0", 2), (2**63 - 1, 2**63 - 1), ("9223372036854775807", 2**63 - 1)])
def test_integral_counts_are_kept_exactly(tmp_path: Path, duration: int | str, ticks: int) -> None:
    universe = UniverseCompiler().compile(_pack(tmp_path, duration), use_cache=False)
    env, _ = start_named_action_episode(universe, level=LEVEL, worlds=WORLDS)
    effect = _spawn(env, 1, 1.0)
    assert type(effect.duration_total) is int
    assert (effect.duration_total, effect.duration_remaining) == (ticks, ticks)


@pytest.mark.parametrize("duration", ["missing_ticks", "duration_remaining", "elapsed_ticks", "item.condition", "2 seconds"])
def test_duration_refusals_name_the_effect_at_the_duration_line(tmp_path: Path, duration: str) -> None:
    pack = _pack(tmp_path, duration)
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(issue.location == _duration_location(pack) and "energy_regen" in issue.message for issue in refusal.value.issues)


@pytest.mark.parametrize("duration", ["true", "position", "0", "-1", "1.5", "1.9999999", "1 / 0", "1e30", "9223372036854775807 + 1"])
def test_invalid_live_counts_are_located_domain_errors_even_after_reload(tmp_path: Path, duration: str) -> None:
    pack = _pack(tmp_path, duration)
    cold = UniverseCompiler().compile(pack, use_cache=False)
    for universe in (cold, CompiledUniverse.from_dict(cold.to_dict())):
        env, _ = start_named_action_episode(universe, level=LEVEL, worlds=WORLDS)
        assert env.effect_manager is not None
        with pytest.raises(ExpressionDomainError) as refusal:
            _spawn(env, 1, 2.0)
        assert refusal.value.worlds == (1,)
        assert _duration_location(pack) in refusal.value.site
        assert "energy_regen" in refusal.value.site and "duration" in refusal.value.site
        assert env.effect_manager.get_all_active_effects() == []
        assert env.effect_manager.next_instance_ids == [0, 0]


@pytest.mark.parametrize("policy", ["renew", "merge", "replace", "stack"])
def test_only_new_or_renewed_timers_draw_once_on_their_own_stream(tmp_path: Path, policy: str) -> None:
    pack = _pack(tmp_path, "where(uniform() < 0.5, 4, 6)", reapply_policy=policy)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=WORLDS)
    assert env.effect_manager is not None
    streams = env.effect_manager.streams
    left = streams.world_rng(0, torch.device("cpu"))
    right = streams.world_rng(1, torch.device("cpu"))
    untouched = left.get_state()
    control = torch.Generator()
    seen = set()

    def draw() -> int:
        # Each duration gets a distinct event, with exactly one uniform draw.
        assert right.initial_seed() not in seen
        seen.add(right.initial_seed())
        control.manual_seed(right.initial_seed())
        duration = 4 if torch.rand(1, generator=control).item() < 0.5 else 6
        assert torch.equal(right.get_state(), control.get_state())
        return duration

    original = _spawn(env, 1, 1.0)
    assert original.duration_total == draw()
    step("WAIT")
    assert torch.equal(right.get_state(), control.get_state())
    again = _spawn(env, 1, 2.0)
    if policy == "merge":
        assert again is original
        assert again.intensity == 3.0
        assert again.duration_remaining == original.duration_total - 1
    else:
        assert again.duration_remaining == draw()
        assert (again is original) == (policy == "renew")
        if policy == "stack":
            for _ in range(2):
                assert _spawn(env, 1, 1.0).duration_total == draw()
            assert _spawn(env, 1, 1.0) is None
    assert torch.equal(right.get_state(), control.get_state())
    assert torch.equal(left.get_state(), untouched)
    assert len(seen) == {"merge": 1, "renew": 2, "replace": 2, "stack": 4}[policy]


@pytest.mark.parametrize("scope", ["global", "affordance"])
def test_shared_targets_use_the_spawning_world_even_when_the_entity_index_differs(tmp_path: Path, scope: str) -> None:
    pack = _pack(tmp_path, "day_count + intensity", scope=scope, subject_disclosure="visible" if scope == "affordance" else None)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, _ = start_named_action_episode(universe, level=LEVEL, worlds=WORLDS)
    env.vfs_registry.set("day_count", torch.tensor([-10.0, 6.0]), writer="engine")
    assert env.effect_manager is not None
    effect = env.effect_manager.spawn_effect("energy_regen", 0, 2.0, 0, vfs_registry=env.vfs_registry, world=1)
    assert effect is not None
    assert (effect.world, effect.duration_total) == (1, 8)


def test_item_duration_reads_the_bound_item_before_on_spawn(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/items_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    item_effect = next(effect for effect in data["effects"]["effect_definitions"] if effect["id"] == "item_degradation")
    item_effect["duration"] = "item.condition + intensity"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    env, _ = start_named_action_episode(UniverseCompiler().compile(pack, use_cache=False), level="L0_smoke", worlds=WORLDS)
    assert env.item_manager is not None and env.effect_manager is not None
    registry = env.vfs_registry
    item = next(i for i in env.item_manager.worlds[1].active.values() if registry.get_item_profile_for_index(i.vfs_index) == "apple")
    registry.write_item("apple", "condition", 7.0, item.vfs_index, writer="engine")
    effect = env.effect_manager.spawn_effect(
        "item_degradation", item.vfs_index, 2.0, 0, vfs_registry=registry, item_manager=env.item_manager
    )
    assert effect is not None
    assert (effect.world, effect.duration_total) == (1, 9)
    assert registry.read_item("apple", "condition", item.vfs_index, reader="engine") == 2.0


@pytest.mark.parametrize("policy", ["renew", "replace"])
def test_bad_reapplication_leaves_the_previous_timer_and_hooks_untouched(tmp_path: Path, policy: str) -> None:
    pack = _pack(tmp_path, "intensity", reapply_policy=policy, on_interrupt=[{"modify": "day_count", "value": "12.0"}])
    env, step = start_named_action_episode(UniverseCompiler().compile(pack, use_cache=False), level=LEVEL, worlds=WORLDS)
    assert env.effect_manager is not None
    original = _spawn(env, 1, 5.0)
    step("WAIT")
    with pytest.raises(ExpressionDomainError):
        _spawn(env, 1, 2.5)
    assert env.effect_manager.get_all_active_effects() == [original]
    assert (original.duration_total, original.duration_remaining) == (5, 4)
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [0.0, 0.0]


def test_a_masked_spawn_neither_draws_nor_raises_and_a_live_row_ignores_unselected_poison(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "where(day_count > 0.0, day_count, 1 / 0) + where(uniform() < 0.5, 1, 2)")
    env, _ = start_named_action_episode(UniverseCompiler().compile(pack, use_cache=False), level=LEVEL, worlds=WORLDS)
    env.vfs_registry.set("day_count", torch.tensor([0.0, 5.0]), writer="engine")
    manager = env.effect_manager
    assert manager is not None
    rng = manager.streams.world_rng(0, torch.device("cpu"))
    before = rng.get_state()
    command = CommandNode(type=CommandType.SPAWN_EFFECT, effect_id="energy_regen", target="target", intensity=1.0)
    for world in range(2):
        context = ExecutionContext(
            target_index=world, effect_manager=manager, vfs_registry=env.vfs_registry, write_mask=torch.tensor([False, True])
        )
        CommandExecutor().execute(command, context)
    assert torch.equal(rng.get_state(), before)
    assert manager.effects_in_world(0) == []
    (right,) = manager.effects_in_world(1)
    assert right.duration_total in {6, 7}
    with pytest.raises(ExpressionDomainError) as refusal:
        _spawn(env, 0, 1.0)
    assert refusal.value.worlds == (0,)


def test_durations_preserve_fixed_network_width_and_checkpoint_only_the_checked_formula(tmp_path: Path) -> None:
    compiler = UniverseCompiler()
    literal = compiler.compile(_pack(tmp_path / "literal", 10), use_cache=False)
    dynamic = compiler.compile(_pack(tmp_path / "dynamic", "intensity + 1"), use_cache=False)
    other = compiler.compile(_pack(tmp_path / "other", "intensity + 2"), use_cache=False)
    respelled = compiler.compile(_pack(tmp_path / "respelled", "(intensity+1)"), use_cache=False)
    fixed_level, dynamic_level = literal.get_level(LEVEL), dynamic.get_level(LEVEL)
    assert fixed_level.token_type_schema_hash == dynamic_level.token_type_schema_hash
    assert fixed_level.token_spec.fixed_total_dims == dynamic_level.token_spec.fixed_total_dims
    old = fixed_level.token_spec.compact_layout().get_type("effect")
    new = dynamic_level.token_spec.compact_layout().get_type("effect")
    assert old is not None and new is not None
    assert "duration" not in old.dynamic_features
    assert new.dynamic_features == (*old.dynamic_features, "duration")
    checkpoint = {"version": CHECKPOINT_FORMAT_VERSION}
    attach_universe_metadata(checkpoint, dynamic, LEVEL)
    with pytest.raises(ValueError, match="layout_hash"):
        assert_checkpoint_layout_hash(checkpoint, literal, LEVEL)
    assert assert_checkpoint_identity(checkpoint, respelled, LEVEL)
    with pytest.raises(ValueError, match="effects_hash"):
        assert_checkpoint_identity(checkpoint, other, LEVEL)
    payload = dynamic.to_dict()
    del payload["effect_expressions"]["effects:effect_definitions[0].duration"]
    with pytest.raises(ValueError, match="effect_expressions"):
        CompiledUniverse.from_dict(payload)


def _twins(tmp_path: Path, first: int | str, second: int | str, *, distinction: str) -> Path:
    pack = tmp_path / "twins"
    shutil.copytree("configs/test/effect_twins", pack, ignore=shutil.ignore_patterns(".compiled"))
    brain = yaml.safe_load((pack / "brain.yaml").read_text())
    data = yaml.safe_load((pack / "effects.yaml").read_text())
    effects = data["effects"]
    left, right = effects["effect_definitions"]
    left["duration"], right["duration"] = first, second
    if distinction != "learned":
        brain["brain"]["encoder"]["slot_identity"] = "none"
    if distinction == "trait":
        effects["traits"] = {"protective": [right["id"]]}
    elif distinction == "scope":
        right["scope"] = "global"
        effects["max_active_effects"]["global"] = 1
    elif distinction == "policy":
        right["reapply_policy"] = "stack"
    elif distinction == "hidden":
        right["observable"] = False
    elif distinction == "history":
        brain["brain"]["memory"] = {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0}
        path = pack / "levels" / LEVEL / "learner.yaml"
        data_learner = yaml.safe_load(path.read_text())
        data_learner["learner"]["replay"].update(
            type="sequential_uniform", sequence_mode="fixed_full", retention_mode="whole_episode", sequence_objective="window_mean"
        )
        data_learner["learner"]["update"]["sequence_length"] = 4
        path.write_text(yaml.safe_dump(data_learner))
        effects["effect_definitions"].append({**left, "id": "focus", "duration": "intensity * 10"})
    (pack / "brain.yaml").write_text(yaml.safe_dump(brain, sort_keys=False))
    (pack / "effects.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return pack


@pytest.mark.parametrize(("first", "second"), [(10, "10"), (10, "intensity * 10"), ("intensity * 10", 10), ("10", "11")])
def test_expression_duration_cannot_prove_effect_identity(tmp_path: Path, first: int | str, second: int | str) -> None:
    pack = _twins(tmp_path, first, second, distinction="none")
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = refusal.value.issues
    assert issue.code == "TOKEN-IDENTITY"
    assert issue.location is not None and issue.location.startswith(str(pack / "effects.yaml"))
    assert "Effect 'warmth' and Effect 'fullness'" in issue.message
    assert "duration expression" in issue.message and "slot_identity: learned" in issue.message and "trait" in issue.message


@pytest.mark.parametrize("distinction", ["trait", "learned", "scope", "policy", "hidden"])
def test_mixed_timers_keep_real_identity_distinctions(tmp_path: Path, distinction: str) -> None:
    pack = _twins(tmp_path, 10, "intensity * 10", distinction=distinction)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    assert CompiledUniverse.from_dict(universe.to_dict()).get_level(LEVEL).binding_degradations == ()


def test_literal_timers_distinguish_only_as_far_as_the_projected_float32(tmp_path: Path) -> None:
    universe = UniverseCompiler().compile(_twins(tmp_path / "distinct", 10, 11, distinction="none"), use_cache=False)
    assert universe.get_level(LEVEL).binding_degradations == ()
    with pytest.raises(CompilationError, match="TOKEN-IDENTITY"):
        UniverseCompiler().compile(_twins(tmp_path / "same", 2**50, 2**50 + 1, distinction="none"), use_cache=False)


def test_one_expression_can_match_either_literal_without_making_them_twins(tmp_path: Path) -> None:
    universe = UniverseCompiler().compile(_twins(tmp_path, 10, 11, distinction="history"), use_cache=False)
    for compiled in (universe, CompiledUniverse.from_dict(universe.to_dict())):
        records = compiled.get_level(LEVEL).binding_degradations
        assert {(r.kind, r.members) for r in records} == {
            ("history_only", ("focus", "warmth")),
            ("history_only", ("focus", "fullness")),
        }
        assert all("when their timers match" in r.line for r in records)
    reports = check(universe, level_name=LEVEL, ticks=1, seed=1).history_only_twins
    assert len(reports) == 2
    assert all("when their timers match" in report.text for report in reports)


def test_duration_identity_witnesses_cover_the_catalog_without_a_cross_product() -> None:
    identities = tuple(
        TokenIdentity(TokenSubject("effect", str(i), None), ("effect",), literal_duration=(1.0 / i if i % 2 else None)) for i in range(256)
    )
    groups = twin_groups(identities)
    assert {member for group in groups for member in group} == set(identities)
    assert sum(map(len, groups)) <= 2 * len(identities)
    for group in groups:
        assert len({i.literal_duration for i in group if i.literal_duration is not None}) <= 1


@pytest.mark.parametrize("delay", [0, 1])
@pytest.mark.parametrize("due_work", [False, True])
def test_spawns_hooks_and_refusals_use_the_executing_tick(tmp_path: Path, delay: int, due_work: bool) -> None:
    delayed = {"delay": str(delay), "do": [{"modify": "day_count", "value": "day_count + 1"}]}
    pack = _pack(tmp_path, "tick + 3", on_spawn=[delayed], reapply_policy="stack")
    path = pack / "stratum.yaml"
    data = yaml.safe_load(path.read_text())
    data["stratum"]["temporal_support"] = "enabled"
    path.write_text(yaml.safe_dump(data))
    # The fifth stack exceeds the declared four slots in each world.
    spawns: list[dict] = [{"spawn_effect": "energy_regen", "target": "target", "intensity": 1.0} for _ in range(5)]
    _enable_actions(pack, FOCUS=[{"delay": "1", "do": spawns}] if due_work else spawns)
    env, step = start_named_action_episode(UniverseCompiler().compile(pack, use_cache=False), level=LEVEL, worlds=WORLDS)
    assert env.effect_manager is not None
    step("WAIT")
    step("FOCUS" if due_work else "WAIT")
    result = step("WAIT" if due_work else "FOCUS")
    assert [r["step"] for r in result.info["effect_spawn_refusals"]] == [2, 2]
    effects = env.effect_manager.effects_in_world(0)
    assert [(e.spawn_step, e.duration_total, e.duration_remaining, e.elapsed_ticks) for e in effects] == [(2, 5, 4, 1)] * 4
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == ([0.0, 0.0] if delay else [4.0, 4.0])
    step("WAIT")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [4.0, 4.0]
    assert env.delayed_commands.scheduler.pending == {}
    assert [(e.duration_remaining, e.elapsed_ticks) for e in effects] == [(3, 2)] * 4
