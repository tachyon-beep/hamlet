"""Use one T2 sample for lane progress and adaptive RND across real training boundaries."""

from math import nextafter
from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, build_compiled_parent, step_named_actions
from townlet.config.world_roster import WorldRosterDeclaration

LEVEL = "L0_goal"
WORLDS = ("winner", "other")


def _pack(tmp_path, *, scope, fail_at_limit):
    pack = copytree(Path("configs/test/terminal_goal"), tmp_path / "goal", ignore=ignore_patterns(".compiled"))
    level = pack / "levels" / LEVEL
    docs = read_level_documents(level)
    docs["run"]["identity"]["worlds"] = 2
    docs["level"]["episode"]["time_limit"] = 3
    docs["level"]["progress_measure"] = "goals"
    docs["learner"]["intrinsic"] = declare_intrinsic(
        "adaptive_rnd", scope=scope, initial_weight=0.8, min_weight=0.1, target=0.5, measure_window=2, threshold=0.25, decay_rate=0.5
    ).model_dump()
    write_level_documents(level, docs)
    (level / "measures.yaml").write_text("""measures:
  goals:
    source: {terminal: goal, stat: rate}
    aggregate: {over: worlds, by: mean}
    empty: -42
    select: "true"
    perspective: actor
    better: higher
""")
    if fail_at_limit:
        path = level / "terminals.yaml"
        terminals = yaml.safe_load(path.read_text())
        terminals["terminals"]["conditions"][1]["when"] = "fuel <= 1.0"
        path.write_text(yaml.safe_dump(terminals, sort_keys=False))
    return pack


def _episode(parent, batch, ticks):
    parent.enter(batch)
    for _ in range(ticks):
        step_named_actions(parent, ("ADVANCE", "WAIT"))
    return parent.complete()


def _adaptive(parent, world):
    state = parent.runtime.snapshot_world(world_id=world)
    if state["scope"] == "shared":
        native = state["backend"]
    else:
        native = state["backend"]["backend"]
    return native["measure_history"], native["current_intrinsic_weight"]


def test_same_tick_success_and_failure_gate_private_weights_across_resume(tmp_path):
    pack = _pack(tmp_path, scope="per_world", fail_at_limit=True)
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    endings = _episode(source, 0, 3)
    assert [event.outcome.survival_time for event in endings] == [3, 3]
    assert [event.outcome.terminal for event in endings] == ["goal", "out_of_fuel"]
    assert [event.progress_value for event in endings] == [1.0, 0.0]
    assert _adaptive(source, "winner") == ([1.0], 0.8)
    assert _adaptive(source, "other") == ([0.0], 0.8)

    restored = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    restored.restore_completed(source.completed_transport())
    for parent in (source, restored):
        _episode(parent, 1, 3)
        infos = [parent.population.curriculum.get_stage_info(i) for i in range(2)]
        assert [info["measure_total"] for info in infos] == [2.0, 0.0]
        assert [info["episodes_at_stage"] for info in infos] == [2, 2]
        assert _adaptive(parent, "winner") == ([1.0, 1.0], 0.4)
        assert _adaptive(parent, "other") == ([0.0, 0.0], 0.8)


@pytest.mark.parametrize("scope", ["shared", "per_world"])
def test_cut_has_no_sample_and_cap_contributes_zero(tmp_path, scope):
    pack = _pack(tmp_path, scope=scope, fail_at_limit=False)
    parent = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    cuts = _episode(parent, 0, 1)
    assert [event.outcome.reason for event in cuts] == ["budget", "budget"]
    for i, world in enumerate(WORLDS):
        assert _adaptive(parent, world) == ([], 0.8)
        info = parent.population.curriculum.get_stage_info(i)
        assert info["measure_value"] is None and info["episodes_at_stage"] == 0
    endings = _episode(parent, 1, 3)
    assert [event.outcome.reason for event in endings] == ["authored_terminal", "cap"]
    assert [event.progress_value for event in endings] == [1.0, 0.0]
    for i, world in enumerate(WORLDS):
        expected = [1.0, 0.0][i]
        info = parent.population.curriculum.get_stage_info(i)
        assert info["measure_value"] == expected and info["episodes_at_stage"] == 1
        history = [1.0, 0.0] if scope == "shared" else [expected]
        assert _adaptive(parent, world) == (history, 0.8)


def test_lower_final_variable_controls_learning_independently_of_success(tmp_path):
    pack = _pack(tmp_path, scope="per_world", fail_at_limit=True)
    level = pack / "levels" / LEVEL
    docs = read_level_documents(level)
    docs["level"]["progress_measure"] = "effort"
    write_level_documents(level, docs)
    (level / "measures.yaml").write_text("""measures:
  effort:
    source: {variable: progress, stat: final}
    aggregate: {over: worlds, by: mean}
    empty: -42
    select: "true"
    perspective: actor
    better: lower
""")
    parent = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    for batch in (0, 1):
        endings = _episode(parent, batch, 3)
        assert [event.progress_value for event in endings] == [3.0, 0.0]
    assert _adaptive(parent, "winner") == ([3.0, 3.0], 0.8)
    assert _adaptive(parent, "other") == ([0.0, 0.0], 0.4)
    _episode(parent, 2, 3)
    restored = build_compiled_parent(parent.env.universe, WORLDS, level_name=LEVEL)
    restored.restore_completed(parent.completed_transport())
    assert restored.population.curriculum.get_stage_info(0)["measure_total"] == 9.0
    assert _adaptive(restored, "other") == ([0.0, 0.0], 0.2)


@pytest.mark.parametrize("scope", ["per_world", "shared"])
def test_restore_refuses_adaptive_history_disagreeing_with_completed_samples(tmp_path, scope):
    pack = _pack(tmp_path, scope=scope, fail_at_limit=True)
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    _episode(source, 0, 3)
    saved = source.completed_transport()
    bank = saved["population_state"]["exploration_state"]["bank"]
    if scope == "shared":
        bank["shared_backend"]["native"]["measure_history"][0] = 0.0
    else:
        for row in bank["worlds"]:
            if row["world_id"] == "winner":
                row["backend"]["backend"]["measure_history"][-1] = 0.0
    destination = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    with pytest.raises(ValueError, match="history"):
        destination.restore_completed(saved)
    assert _adaptive(destination, "winner") == ([], 0.8)


def _provider(transport, world):
    bank = transport["population_state"]["exploration_state"]["bank"]
    if bank["shared_backend"] is not None:
        return bank["shared_backend"]["native"]
    return next(row["backend"]["backend"] for row in bank["worlds"] if row["world_id"] == world)


@pytest.mark.parametrize(
    "scope, ticks, defect",
    [
        ("per_world", [3], "initial_weight"),
        ("per_world", [3], "extra_sample"),
        ("per_world", [1], "sample_on_cut"),
        ("shared", [1], "sample_on_cut"),
        ("per_world", [3, 3], "ignored_decay"),
        ("per_world", [3, 3, 3], "stale_weight"),
        ("per_world", [3, 3, 1], "decay_on_cut"),
        ("shared", [3], "closed_gate"),
        ("per_world", [3, 3], "wrong_prefix"),
    ],
)
def test_restore_rejects_impossible_history_or_weight(tmp_path, scope, ticks, defect):
    pack = _pack(tmp_path, scope=scope, fail_at_limit=True)
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    for batch, steps in enumerate(ticks):
        _episode(source, batch, steps)
    saved = source.completed_transport()
    native = _provider(saved, "winner")
    if defect == "initial_weight":
        native["current_intrinsic_weight"] = 0.425
    elif defect == "extra_sample":
        native["measure_history"].insert(0, 0.0)
    elif defect == "sample_on_cut":
        native["measure_history"].append(0.0)
    elif defect == "ignored_decay":
        native["current_intrinsic_weight"] = 0.8
    elif defect == "stale_weight":
        native["current_intrinsic_weight"] = 0.4
    elif defect == "decay_on_cut":
        native["current_intrinsic_weight"] = 0.2
    elif defect == "closed_gate":
        native["current_intrinsic_weight"] = 0.4
    else:
        native["measure_history"][0] = 0.0
        native["current_intrinsic_weight"] = 0.8
    destination = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    with pytest.raises(ValueError, match="(?i)(history|weight|sample)"):
        destination.restore_completed(saved)
    assert _adaptive(destination, "winner") == ([], 0.8)
    assert destination.env.world_phase == "fresh-bound"


@pytest.mark.parametrize("defect", ["too_many", "counted_cut", "foreign_cut", "fresh", "generation"])
def test_native_curriculum_must_belong_to_the_completed_episode(tmp_path, defect):
    pack = _pack(tmp_path, scope="per_world", fail_at_limit=True)
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    _episode(source, 0, 1 if defect == "counted_cut" else 3)
    saved = source.completed_transport()
    destination = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    body = saved["curriculum_state"]["completion"]
    if defect == "too_many":
        body["lanes"][0].update(episodes_at_stage=99, measure_total=1000.0)
        body["metrics"][0].update(previous_value=99.0)
    elif defect == "counted_cut":
        body["lanes"][0].update(episodes_at_stage=1, measure_total=1.0)
        body["metrics"][0].update(measure_value=1.0)
    elif defect == "foreign_cut":
        foreign = build_authored_parent(pack, WORLDS, level_name=LEVEL)
        _episode(foreign, 0, 1)
        saved["curriculum_state"] = foreign.population.curriculum.checkpoint_state()
    elif defect == "fresh":
        saved["curriculum_state"] = destination.population.curriculum.checkpoint_state()
    else:
        body["generation"] += 1
    with pytest.raises(ValueError, match="(?i)curriculum"):
        destination.restore_completed(saved)
    assert destination.population.curriculum.get_stage_info(0)["episodes_at_stage"] == 0
    assert destination.env.world_phase == "fresh-bound"


def test_native_restore_reorders_live_clocks_but_preserves_original_receipts(tmp_path):
    pack = _pack(tmp_path, scope="per_world", fail_at_limit=True)
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    _episode(source, 0, 3)
    original = source.completed_transport()
    roster = WorldRosterDeclaration(WORLDS)

    def restore(transport, order):
        target = build_compiled_parent(source.env.universe, order, world_roster=roster, level_name=LEVEL)
        target.restore_completed(transport)
        return target

    swapped = restore(original, WORLDS[::-1])
    assert [swapped.population.curriculum.get_stage_info(i)["measure_value"] for i in range(2)] == [0.0, 1.0]
    reexport = swapped.completed_transport()
    for key in ("last_commit", "generation"):
        assert reexport["curriculum_state"]["completion"][key] == original["curriculum_state"]["completion"][key]
    restored = restore(reexport, WORLDS)
    assert [restored.population.curriculum.get_stage_info(i)["measure_value"] for i in range(2)] == [1.0, 0.0]
    swapped.enter(1)
    for _ in range(3):
        step_named_actions(swapped, ("WAIT", "ADVANCE"))
    swapped.complete()
    assert [swapped.population.curriculum.get_stage_info(i)["measure_total"] for i in range(2)] == [0.0, 2.0]
    final = restore(swapped.completed_transport(), WORLDS)
    assert [final.population.curriculum.get_stage_info(i)["measure_total"] for i in range(2)] == [2.0, 0.0]
    _episode(final, 2, 3)
    assert _adaptive(final, "winner") == ([1.0, 1.0], 0.2)


@pytest.mark.parametrize("scope", ["shared", "per_world"])
def test_fractional_decay_can_resume_after_multiple_gates_and_cuts(tmp_path, scope):
    pack = _pack(tmp_path, scope=scope, fail_at_limit=True)
    level = pack / "levels" / LEVEL
    docs = read_level_documents(level)
    docs["learner"]["intrinsic"]["adaptive_config"].update(decay_rate=0.93, measure_window=3)
    write_level_documents(level, docs)
    parent = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    accepted = 0
    weight = 0.8
    for batch, ticks in enumerate((3, 3, 3, 3, 1, 3)):
        parent.enter(batch)
        for _ in range(ticks):
            step_named_actions(parent, ("ADVANCE", "ADVANCE"))
        parent.complete()
        if ticks == 3:
            for _ in range(2 if scope == "shared" else 1):
                accepted += 1
                if accepted >= 3:
                    weight *= 0.93
        before = _adaptive(parent, "winner")
        assert before == ([1.0] * min(accepted, 3), weight)
        saved = parent.completed_transport()
        parent = build_compiled_parent(parent.env.universe, WORLDS, level_name=LEVEL)
        parent.restore_completed(saved)
        assert _adaptive(parent, "winner") == before


@pytest.mark.parametrize(
    "ticks, window, defect",
    [
        ((1, 3), 2, "weight"),
        ((3, 1), 2, "history"),
        ((3, 3), 4, "history"),
    ],
)
def test_shared_window_respects_the_measured_counts_across_cuts(tmp_path, ticks, window, defect):
    pack = _pack(tmp_path, scope="shared", fail_at_limit=True)
    level = pack / "levels" / LEVEL
    docs = read_level_documents(level)
    docs["learner"]["intrinsic"]["adaptive_config"]["measure_window"] = window
    write_level_documents(level, docs)
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    for batch, steps in enumerate(ticks):
        _episode(source, batch, steps)
    saved = source.completed_transport()
    native = _provider(saved, "winner")
    assert native["measure_history"] == [1.0, 0.0] * (window // 2)
    assert native["current_intrinsic_weight"] == 0.8
    if defect == "weight":
        native["current_intrinsic_weight"] = 0.4
    else:
        native["measure_history"][0] = 0.0
    destination = build_compiled_parent(source.env.universe, WORLDS, level_name=LEVEL)
    with pytest.raises(ValueError, match=f"(?i)adaptive {defect}"):
        destination.restore_completed(saved)
    assert _adaptive(destination, "winner") == ([], 0.8)
    assert destination.env.world_phase == "fresh-bound"


def test_shared_window_accepts_a_decay_spanning_two_different_lane_orders(tmp_path):
    pack = _pack(tmp_path, scope="shared", fail_at_limit=True)
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    source.enter(0)
    for _ in range(3):
        step_named_actions(source, ("WAIT", "ADVANCE"))
    source.complete()
    assert _adaptive(source, "winner") == ([0.0, 1.0], 0.8)

    swapped = build_compiled_parent(
        source.env.universe,
        WORLDS[::-1],
        world_roster=WorldRosterDeclaration(WORLDS),
        level_name=LEVEL,
    )
    swapped.restore_completed(source.completed_transport())
    _episode(swapped, 1, 3)
    # The last success of batch 0 and first success of batch 1 opened the gate.
    # That first batch's physical order no longer appears in the checkpoint.
    assert _adaptive(swapped, "winner") == ([1.0, 0.0], 0.4)
    restored = build_compiled_parent(source.env.universe, WORLDS, level_name=LEVEL)
    restored.restore_completed(swapped.completed_transport())
    assert _adaptive(restored, "winner") == ([1.0, 0.0], 0.4)


@pytest.mark.parametrize(
    "defect", ["weight", "one_ulp", "history", "missing", "owner", "oversize", "nonfinite", "overflow", "scale", "legacy"]
)
def test_shared_restore_replays_the_last_completion_from_its_previous_window(tmp_path, defect):
    pack = _pack(tmp_path, scope="shared", fail_at_limit=True)
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    for batch in (0, 1):
        source.enter(batch)
        for _ in range(3):
            step_named_actions(source, ("WAIT", "WAIT"))
        source.complete()
    saved = source.completed_transport()
    bank = saved["population_state"]["exploration_state"]["bank"]
    assert _adaptive(source, "winner") == ([0.0, 0.0], 0.8)
    if defect == "weight":
        # Both current samples displaced the previous window, and no gate opened.
        bank["shared_backend"]["native"]["current_intrinsic_weight"] = 0.4
    elif defect == "one_ulp":
        bank["shared_backend"]["native"]["current_intrinsic_weight"] = nextafter(0.8, 0.0)
    elif defect == "legacy":
        bank["schema"] = "curiosity-bank-state-v7"
    elif defect == "missing":
        del bank["completion"]["adaptive_before"]
    else:
        owners = bank["completion"]["adaptive_before"]
        assert owners == {None: {"measure_history": [0.0, 0.0], "current_intrinsic_weight": 0.8}}
        if defect == "owner":
            owners["winner"] = owners.pop(None)
        elif defect == "history":
            owners[None]["measure_history"][0] = 1.0
        elif defect == "oversize":
            owners[None]["measure_history"].append(0.0)
        elif defect == "nonfinite":
            owners[None]["measure_history"][0] = float("nan")
        elif defect == "overflow":
            owners[None]["current_intrinsic_weight"] = 10**400
        else:
            owners[None]["current_intrinsic_weight"] = 0.4
            bank["shared_backend"]["native"]["current_intrinsic_weight"] = 0.4
    destination = build_compiled_parent(source.env.universe, WORLDS, level_name=LEVEL)
    with pytest.raises(ValueError, match="(?i)(adaptive|completion|BANK version|nonfinite)"):
        destination.restore_completed(saved)
    assert destination.env.world_phase == "fresh-bound"
    assert _adaptive(destination, "winner") == ([], 0.8)


@pytest.mark.parametrize("scope", ["per_world", "shared"])
def test_no_progress_cuts_resume_with_empty_adaptive_windows(tmp_path, scope):
    pack = _pack(tmp_path, scope=scope, fail_at_limit=True)
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    for batch in (0, 1):
        _episode(source, batch, 1)
        saved = source.completed_transport()
        owners = saved["population_state"]["exploration_state"]["bank"]["completion"]["adaptive_before"]
        assert owners == {
            key: {"measure_history": [], "current_intrinsic_weight": 0.8} for key in ((None,) if scope == "shared" else WORLDS)
        }
        source = build_compiled_parent(source.env.universe, WORLDS, level_name=LEVEL)
        source.restore_completed(saved)
        assert _adaptive(source, "winner") == ([], 0.8)
    _episode(source, 2, 3)
    assert _adaptive(source, "winner") == ([1.0, 0.0] if scope == "shared" else [1.0], 0.8)


@pytest.mark.parametrize(
    "source_spec,total",
    [
        ("{terminal: goal, stat: rate}", -1.0),
        ("{terminal: goal, stat: rate}", 2.5),
        ("{terminal: goal, stat: rate}", 1000.0),
        ("{terminal: goal, stat: rate}", 1.0),
        ("{episode: live_transitions, stat: final}", 6.0),
        ("{episode: live_transitions, stat: final}", 8.5),
    ],
)
def test_native_clock_total_respects_the_declared_measure_source(tmp_path, source_spec, total):
    pack = _pack(tmp_path, scope="per_world", fail_at_limit=True)
    path = pack / "levels" / LEVEL / "measures.yaml"
    path.write_text(path.read_text().replace("{terminal: goal, stat: rate}", source_spec))
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    for batch in range(3):
        _episode(source, batch, 3)
    saved = source.completed_transport()
    restored = build_compiled_parent(source.env.universe, WORLDS, level_name=LEVEL)
    restored.restore_completed(saved)
    assert restored.population.curriculum.get_stage_info(0)["measure_total"] == (9.0 if "episode:" in source_spec else 3.0)
    saved["curriculum_state"]["completion"]["lanes"][0]["measure_total"] = total
    destination = build_compiled_parent(source.env.universe, WORLDS, level_name=LEVEL)
    with pytest.raises(ValueError, match="(?i)curriculum"):
        destination.restore_completed(saved)
    assert destination.env.world_phase == "fresh-bound"


def test_excluded_samples_never_move_the_progress_or_curiosity_clock(tmp_path):
    pack = _pack(tmp_path, scope="per_world", fail_at_limit=False)
    path = pack / "levels" / LEVEL / "measures.yaml"
    path.write_text(path.read_text().replace('select: "true"', 'select: "selected.goal"'))
    source = build_authored_parent(pack, WORLDS, level_name=LEVEL)
    for batch in range(2):
        outcomes = _episode(source, batch, 3)
        assert [event.progress_value for event in outcomes] == [1.0, None]
    assert _adaptive(source, "winner") == ([1.0, 1.0], 0.4)
    assert _adaptive(source, "other") == ([], 0.8)
    destination = build_compiled_parent(source.env.universe, WORLDS, level_name=LEVEL)
    destination.restore_completed(source.completed_transport())
    assert destination.population.curriculum.get_stage_info(1)["episodes_at_stage"] == 0
    assert _adaptive(destination, "other") == ([], 0.8)
