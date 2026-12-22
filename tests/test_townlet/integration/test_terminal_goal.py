"""The authored terminal contract, from config to a batch of independent worlds."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import add_item, agent_members, append_members, group
from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import meter_roster
from townlet.demo.viewer_sessions import RecordingSource
from townlet.environment.reward_ledger import NonFiniteRewardError
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

PACK = Path("configs/test/terminal_goal")
LEVEL = "L0_goal"


def compile_goal(pack=PACK):
    return UniverseCompiler().compile(pack, use_cache=False)


def terminal_term(drive, terminal):
    """The drive's `kind: terminal` term that pays ``terminal``."""
    return next(term for term in drive["extrinsic"] if term.get("terminal") == terminal)


def drop_terminal_term(drive, terminal):
    drive["extrinsic"] = [term for term in drive["extrinsic"] if term.get("terminal") != terminal]


def author_lethal_bounds(pack, *conditions):
    """Author terminals ahead of the level's own, each paid ``0.0``: a world ends at its meter's bound."""
    lethal = [{"id": terminal_id, "when": when} for terminal_id, when in conditions]
    mutate(
        pack,
        "terminals",
        lambda terminals: terminals.update(
            conditions=[*lethal, *terminals["conditions"]], stops=[*(entry["id"] for entry in lethal), *terminals["stops"]]
        ),
    )
    pay = [
        {"id": f"{entry['id']}_pay", "kind": "terminal", "terminal": entry["id"], "when": "true", "value": "0.0", "weight": "1.0"}
        for entry in lethal
    ]
    mutate(pack, "drive", lambda drive: drive.update(extrinsic=[*drive["extrinsic"], *pay]))


def mutate(pack, family, change):
    path = pack / "levels" / LEVEL / f"{family}.yaml"
    body = yaml.safe_load(path.read_text())
    change(body[family])
    path.write_text(yaml.safe_dump(body, sort_keys=False))


@pytest.mark.parametrize(
    ("action", "steps", "winner", "reward"),
    [("ADVANCE", 3, 0, 1.25), ("WAIT", 4, 1, -1.0)],
)
def test_terminal_goal_step(action, steps, winner, reward):
    universe = CompiledUniverse.from_dict(compile_goal().to_dict())
    _, step = start_named_action_episode(universe, level=LEVEL, worlds=("one",))
    for _ in range(steps - 1):
        live = step(action)
        assert not live.dones.item()
        assert live.rewards.item() == pytest.approx(-0.01)
    result = step(action)
    assert result.dones.item()
    assert result.info["terminal"].item() == winner
    assert result.info["terminals_fired"].tolist() == [[winner == 0, winner == 1]]
    assert result.rewards.item() == reward
    assert result.info["reward_components"]["extrinsic"].item() == reward
    assert result.info["reward_components"]["composition"].item() == 0.0


def test_terminal_world_zero_differential():
    universe = compile_goal()
    treatment, advance = start_vector_action_episode(universe, level=LEVEL, worlds=("zero", "one", "two"))
    control, wait = start_vector_action_episode(universe, level=LEVEL, worlds=treatment.world_ids)
    for tick in range(4):
        a = advance(torch.tensor([treatment.action_ids["ADVANCE"], treatment.action_ids["WAIT"], treatment.action_ids["WAIT"]]))
        b = wait(torch.full((3,), control.action_ids["WAIT"]))
        for left, right in (
            (a.observations, b.observations),
            (a.rewards, b.rewards),
            (a.dones, b.dones),
            (a.info["terminal"], b.info["terminal"]),
            (a.info["terminals_fired"], b.info["terminals_fired"]),
        ):
            assert torch.equal(left[1:].contiguous().view(torch.uint8), right[1:].contiguous().view(torch.uint8))
        for key, value in a.info["reward_components"].items():
            if value.ndim and value.shape[0] == 3:
                assert torch.equal(
                    value[1:].contiguous().view(torch.uint8), b.info["reward_components"][key][1:].contiguous().view(torch.uint8)
                )
        if tick == 2:
            assert a.info["terminal"].tolist() == [0, -1, -1]
            assert a.dones.tolist() == [True, False, False]
            assert not b.dones.any()
    assert a.info["terminal"][0] == -1  # already done on entry
    assert a.rewards[0].view(torch.int32) == 0


@pytest.mark.parametrize("lifetime", ["episode", "tick"])
def test_finished_world_keeps_its_last_expression_values_and_observation(tmp_path, lifetime):
    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    mutate(pack, "run", lambda run: run["identity"].update(worlds=2))
    document = yaml.safe_load((pack / "groups.yaml").read_text())
    variables = []
    template = next(v for v in agent_members(document) if v["id"] == "progress")
    for name, scope, expression, upper in (
        ("clock_probe", "global", "tick * 2", 10.0),
        ("sample_probe", "agent", "uniform(0.0, 1.0)", 1.0),
    ):
        variables.append(
            dict(
                template,
                id=name,
                scope=scope,
                lifetime=lifetime,
                expression=expression,
                normalization={"kind": "minmax", "min": 0.0, "max": upper, "clip": True},
            )
        )
    append_members(pack, variables)
    universe = compile_goal(pack)
    env, advance = start_vector_action_episode(universe, level=LEVEL, worlds=("zero", "one"))
    control, wait = start_vector_action_episode(universe, level=LEVEL, worlds=env.world_ids)
    for tick in range(1, 5):
        result = advance(torch.tensor([env.action_ids["ADVANCE"], env.action_ids["WAIT"]]))
        reference = wait(torch.full((2,), control.action_ids["WAIT"]))
        assert torch.equal(result.observations[1].view(torch.uint8), reference.observations[1].view(torch.uint8))
        clock = env.vfs_registry.get("clock_probe", reader="engine")
        sample = env.vfs_registry.get("sample_probe", reader="engine")
        assert clock.tolist() == [2 * min(tick, 3), 2 * tick]
        assert sample[1] == control.vfs_registry.get("sample_probe", reader="engine")[1]
        if tick == 3:
            assert result.dones.tolist() == [True, False]
            final_sample = sample.clone()
            final_observation = result.observations[0].clone()
    assert sample[0] == final_sample[0]
    assert sample[1] != final_sample[1]
    assert torch.equal(result.observations[0].view(torch.uint8), final_observation.view(torch.uint8))


@pytest.mark.parametrize("lethal_first", [False, True])
def test_terminal_precedence(tmp_path, lethal_first):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    variables = pack / "groups.yaml"
    doc = yaml.safe_load(variables.read_text())
    next(v for v in agent_members(doc) if v["id"] == "fuel").update(initial_value=3.0)
    variables.write_text(yaml.safe_dump(doc, sort_keys=False))
    if lethal_first:
        author_lethal_bounds(pack, ("fuel_lethal_min", "fuel <= 0.0"), ("fuel_lethal_max", "fuel >= 10.0"))
    universe = compile_goal(pack)
    entries = universe.get_level(LEVEL).terminal_program.entries
    assert [entry.id for entry in entries] == (["fuel_lethal_min", "fuel_lethal_max"] if lethal_first else []) + ["goal", "out_of_fuel"]
    if lethal_first:
        assert universe.get_level(LEVEL).terminal_program.stops[:2] == (0, 1)
    _, step = start_named_action_episode(universe, level=LEVEL, worlds=("one",))
    for _ in range(2):
        assert not step("ADVANCE").dones.item()
    result = step("ADVANCE")
    assert result.info["terminal"].item() == 0
    assert result.info["terminals_fired"].tolist() == ([[True, False, True, True]] if lethal_first else [[True, True]])
    assert result.rewards.item() == (0.0 if lethal_first else 1.0)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("progress", "not bool"),
        ("true", "read"),
        ("item.x > 0.0", "bound to no item"),
        ("delta(progress) > 0.0", "expression variable"),
        ("unknown > 0.0", "unknown"),
        ("uniform(0.0, 1.0) > progress", "expression variable"),
        ("score > 0.0", "cannot read"),
    ],
)
def test_terminal_predicate_refusals_are_located(tmp_path, expression, message):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    if expression.startswith("item."):
        add_item(pack, "default_item", ground=1, bag=0)
        _add_variable(pack, {"id": "x", "scope": "item", "item_profile": "default_item", "exposed_to": [], "initial_value": 0.0})
    elif expression.startswith("score"):
        groups = pack / "groups.yaml"
        doc = yaml.safe_load(groups.read_text())
        doc["groups"]["groups"].append(group("station", "affordance", []))
        groups.write_text(yaml.safe_dump(doc))
        mutate(
            pack,
            "affordances",
            lambda doc: doc["affordances"].append(
                dict(
                    name="station", interactions={}, interaction_type="instant", duration_ticks=None, available_when="true", requires="true"
                )
            ),
        )
        _add_variable(pack, {"id": "score", "scope": "affordance", "exposed_to": [], "initial_value": 0.0})
    mutate(pack, "terminals", lambda terminals: terminals["conditions"][0].update(when=expression))
    with pytest.raises(CompilationError) as caught:
        compile_goal(pack)
    assert "[TERMINAL-PREDICATE]" in str(caught.value)
    assert "terminals.yaml:" in str(caught.value)
    assert message.lower() in str(caught.value).lower()


@pytest.mark.parametrize("family", ["terminals", "drive"])
@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("progress[0]", "gather(x, i)"),
        ("perlin_noise(progress, 0.0, argmax(progress, 1.5))", "integer literal"),
        ("simplex_noise(progress, 0.0, 3)", "unknown function 'simplex_noise'"),
    ],
)
def test_terminal_expression_site_refusals_are_located(tmp_path, family, expression, reason):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    if expression == "progress[0]":
        groups = pack / "groups.yaml"
        doc = yaml.safe_load(groups.read_text())
        agent = agent_members(doc)
        progress = next(d for d in agent if d["id"] == "progress")
        agent.remove(progress)
        groups.write_text(yaml.safe_dump(doc))
        append_members(pack, [dict(progress, scope="global")])
        actions = pack / "actions.yaml"
        document = yaml.safe_load(actions.read_text())
        document["actions"]["custom_actions"][1]["writes"] = []
        actions.write_text(yaml.safe_dump(document))
    if family == "terminals":
        predicate = expression if expression == "matrix" else f"{expression} {'>= 1.0' if expression == 'progress[0]' else '> 0.0'}"
        mutate(pack, family, lambda doc: doc["conditions"][0].update(when=predicate))
        code, field = "TERMINAL-PREDICATE", "conditions[0].when"
    else:
        mutate(pack, family, lambda doc: terminal_term(doc, "goal").update(value=expression))
        code, field = "DRIVE-TERM", "extrinsic[1].value"
    with pytest.raises(CompilationError, match=rf"\[{code}\].*{family}\.yaml:\d+") as caught:
        compile_goal(pack)
    diagnostic = str(caught.value).lower()
    assert field in diagnostic
    assert reason in diagnostic


def test_stopping_need_not_make_a_payment(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    mutate(pack, "drive", lambda drive: drop_terminal_term(drive, "goal"))
    env, step = start_named_action_episode(compile_goal(pack), level=LEVEL, worlds=("one",))
    for _ in range(3):
        result = step("ADVANCE")
    assert result.dones.item() and env.terminal_for_lane(0) == "goal"
    assert result.rewards.item() == 0.0


@pytest.mark.parametrize("lethal", [False, True])
@pytest.mark.asyncio
async def test_terminal_runner_and_live_replay_frame_share_ending(tmp_path, monkeypatch, lethal):
    import sqlite3
    from contextlib import closing

    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.live_inference import LiveInferenceServer
    from townlet.demo.runner import DemoRunner
    from townlet.population.vectorized import VectorizedPopulation
    from townlet.recording.replay import ReplayManager
    from townlet.training.q_targets import legal_td_target

    pack = shutil.copytree(PACK, tmp_path / "pack")
    action, steps, expected_id, reward = ("WAIT", 4, "fuel_lethal_min", 0.0) if lethal else ("ADVANCE", 3, "goal", 1.25)
    if lethal:
        mutate(pack, "terminals", lambda terminals: (terminals["conditions"].pop(), terminals["stops"].pop()))
        mutate(pack, "drive", lambda drive: drop_terminal_term(drive, "out_of_fuel"))
        author_lethal_bounds(pack, ("fuel_lethal_min", "fuel <= 0.0"))
    mutate(pack, "level", lambda settings: settings["episode"].update(time_limit=steps))
    mutate(
        pack,
        "run",
        lambda run: run["envelope"].update(
            recording={
                "output_dir": "recordings",
                "max_queue_size": 100,
                "lane": 0,
                "compression": "none",
                "criteria": {"periodic": {"interval": 1}},
            }
        ),
    )
    roster = WorldRosterDeclaration(("one",))
    reset = VectorizedPopulation.reset

    def scripted_reset(population, **kwargs):
        result = reset(population, **kwargs)

        def select(q_values, agent_states, action_masks, *, draws):
            return torch.full((q_values.shape[0],), population.env.action_ids[action], device=q_values.device)

        population.exploration.select_actions = select
        return result

    monkeypatch.setattr(VectorizedPopulation, "reset", scripted_reset)
    with DemoRunner(
        config_dir=pack,
        db_path=tmp_path / "metrics.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=1,
        level_name=LEVEL,
    ) as runner:
        runner.run()
        info = runner.curriculum.get_stage_info(0)
        assert info["live_transitions"] == steps
        assert info["terminal_id"] == expected_id
        assert "terminal_outcome" not in info and "success" not in info
        replay_state = runner.population.replay_buffer.serialize()
    with closing(sqlite3.connect(runner.db_path)) as connection:
        assert connection.execute("SELECT completion_reason,terminal_id FROM episodes").fetchall() == [("authored_terminal", expected_id)]
    index = runner.db_path.with_name(runner.db_path.name + ".recordings.sqlite3")
    with closing(sqlite3.connect(index)) as connection:
        assert connection.execute("SELECT terminal_id FROM recordings").fetchall() == [(expected_id,)]
    done = replay_state["dones"][-1:]
    delivered = replay_state["rewards"][-1:]
    legal = replay_state["next_action_masks"][-1:]
    assert done.item() and delivered.item() == reward
    q = torch.full_like(legal, 11.0, dtype=torch.float32)
    assert legal_td_target(delivered, done, q, q, legal, gamma=0.99, double_dqn=True).item() == reward

    replay = ReplayManager(runner.db_path, runner.recordings_root, run_id=runner.training_run.run_id, lane=0)
    assert replay.load_episode(0)
    assert replay.metadata["terminal_id"] == expected_id
    assert "terminal_outcome" not in replay.metadata
    assert replay.steps[-1]["events"]["terminal_id"] == expected_id
    assert replay.steps[-1]["done"]
    assert replay.steps[-1]["reward"] == replay.steps[-1]["extrinsic_reward"] == reward
    assert replay.steps[-1]["composition_reward"] == 0.0

    fresh = tmp_path / "viewer"
    fresh.mkdir()
    server = LiveInferenceServer(
        source_run_id="terminal-viewer",
        checkpoint_dir=fresh,
        level_name=LEVEL,
        config_dir=pack,
        world_roster=roster,
        viewer_overrides={"episode_cap": steps},
    )
    server.device = torch.device("cpu")
    try:
        await server.startup()

        def viewer_select(population, env):
            population.last_selected_q_values = torch.zeros((1, env.action_dim))
            return torch.tensor([env.action_ids[action]])

        monkeypatch.setattr(server, "_select_viewer_actions", viewer_select)
        server._begin_served_episode([0])
        for _ in range(steps - 1):
            (earlier,) = server._advance_served_episode()
            assert earlier["terminal_id"] is None and "terminal_outcome" not in earlier
        live, end = server._advance_served_episode()
        assert end["reason"] == "authored_terminal"
        recorded = RecordingSource(
            {"metadata": replay.metadata, "steps": replay.steps, "affordances": replay.affordances},
            server.viewed,
            space=server.env.substrate,
            run_id="terminal-viewer",
            world_id=roster.world_ids[0],
            lane=0,
            attempt=None,
            status="accepted",
        ).read(steps - 1)
        for frame in (live, recorded.message):
            assert frame["terminal_id"] == expected_id and "terminal_outcome" not in frame
            assert frame["events"]["terminal_id"] == expected_id
    finally:
        await server.shutdown()


def _add_variable(pack, fields):
    append_members(
        pack,
        [
            {
                "readable_by": ["engine"],
                "writable_by": ["engine"],
                "type": "scalar",
                "lifetime": "episode",
                "expression": None,
                "bounds": None,
                **fields,
            }
        ],
    )


@pytest.mark.parametrize("malformed", ["duplicate_id", "invalid_id", "outcome", "extra_field", "empty", "duplicate_family"])
def test_terminals_dto_and_singleton_refusals(tmp_path, malformed):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    path = pack / "levels" / LEVEL / "terminals.yaml"
    code = "LEVEL_LOAD_ERROR"
    if malformed == "duplicate_family":
        shutil.copyfile(path, path.with_name("duplicate.yaml"))
        code = "DECLARATION_COLLISION"
    else:
        changes = {
            "duplicate_id": lambda doc: doc["conditions"][1].update(id="goal"),
            "invalid_id": lambda doc: doc["conditions"][0].update(id="no-dashes"),
            "outcome": lambda doc: doc["conditions"][0].update(outcome="draw"),
            "extra_field": lambda doc: doc["conditions"][0].update(pay=1),
            "empty": lambda doc: doc.update(conditions=[]),
        }
        mutate(pack, "terminals", changes[malformed])
    with pytest.raises(CompilationError, match=code) as caught:
        compile_goal(pack)
    assert "terminals.yaml:" in str(caught.value)


def test_pack_scope_terminals_apply_until_replaced_by_level(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    level_path = pack / "levels" / LEVEL / "terminals.yaml"
    level_path.rename(pack / "terminals.yaml")

    inherited = compile_goal(pack)
    assert [entry.id for entry in inherited.get_level(LEVEL).terminal_program.entries] == ["goal", "out_of_fuel"]
    _, step = start_named_action_episode(inherited, level=LEVEL, worlds=("one",))
    for _ in range(2):
        assert not step("ADVANCE").dones.item()
    assert step("ADVANCE").info["terminals_fired"].tolist() == [[True, False]]

    level_path.write_text("terminals:\n  conditions:\n  - id: goal\n    when: progress >= 1.0\n  stops: [goal]\n")
    mutate(pack, "drive", lambda drive: drop_terminal_term(drive, "out_of_fuel"))

    replaced = compile_goal(pack)
    assert [entry.id for entry in replaced.get_level(LEVEL).terminal_program.entries] == ["goal"]
    _, step = start_named_action_episode(replaced, level=LEVEL, worlds=("one",))
    result = step("ADVANCE")
    assert result.dones.item()
    assert result.info["terminals_fired"].tolist() == [[True]]


@pytest.mark.parametrize(
    ("malformed", "code", "field", "message"),
    [
        ("no_conditions", "TERMINAL-REWARD", "extrinsic[1].terminal", "this level authors no terminals"),
        ("unknown", "TERMINAL-REWARD", "extrinsic[1].terminal", "names unknown terminal 'not_declared'"),
        ("duplicate_id", "DRIVE-TERM", "extrinsic[3].id", "duplicate term id 'goal_reward'"),
        ("bool", "DRIVE-TERM", "extrinsic[1].value", "is bool, not numeric"),
        ("false_gate", "DRIVE-TERM", "extrinsic[1].when", "always false, so it can never pay"),
    ],
)
def test_terminal_term_refusals(tmp_path, malformed, code, field, message):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    location = pack / "levels" / LEVEL / "terminals.yaml"
    if malformed == "no_conditions":
        location.unlink()

    def change(drive):
        goal = terminal_term(drive, "goal")
        match malformed:
            case "unknown":
                goal["terminal"] = "not_declared"
            case "duplicate_id":
                drive["extrinsic"].append(goal.copy())
            case "bool":
                goal["value"] = "progress > 0"
            case "false_gate":
                goal["when"] = "1 > 2"

    mutate(pack, "drive", change)
    with pytest.raises(CompilationError, match=code) as caught:
        compile_goal(pack)
    issue = next(issue for issue in caught.value.issues if message in issue.message)
    assert issue.code == code
    assert issue.location.startswith(str(pack / "levels" / LEVEL / "drive.yaml") + ":")
    assert field in issue.message


def test_several_terms_may_pay_one_terminal(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    mutate(pack, "drive", lambda drive: drive["extrinsic"].append({**terminal_term(drive, "goal"), "id": "bonus", "value": "0.5"}))
    _, step = start_named_action_episode(compile_goal(pack), level=LEVEL, worlds=("one",))
    step("ADVANCE")
    step("ADVANCE")
    assert step("ADVANCE").rewards.item() == 1.75


def test_terminal_reads_expression_committed_on_this_tick(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    _add_variable(
        pack,
        {
            "id": "increased",
            "scope": "agent",
            "exposed_to": [],
            "expression": "delta(progress) > 0.0",
            "initial_value": False,
            "type": "bool",
            "writable_by": ["engine"],
        },
    )
    mutate(pack, "terminals", lambda doc: doc["conditions"][0].update(when="increased"))
    universe = compile_goal(pack)
    _, step = start_named_action_episode(universe, level=LEVEL, worlds=("one",))
    assert not step("WAIT").dones.item()
    result = step("ADVANCE")
    assert result.dones.item() and result.info["terminal"].item() == 0


def test_nonfinite_terminal_reward_fails_the_reward_ledger(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    mutate(pack, "drive", lambda drive: terminal_term(drive, "goal").update(value="1.0 / (progress - 3.0)"))
    _, step = start_named_action_episode(compile_goal(pack), level=LEVEL, worlds=("one",))
    assert not step("ADVANCE").dones.item()
    assert not step("ADVANCE").dones.item()
    with pytest.raises(NonFiniteRewardError):
        step("ADVANCE")


def test_nonfinite_reward_on_nonfiring_lane_never_reaches_the_ledger(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    mutate(pack, "terminals", lambda doc: doc["conditions"][0].update(when="progress > 0.0"))
    mutate(pack, "drive", lambda doc: terminal_term(doc, "goal").update(value="1.0 / progress"))
    universe = compile_goal(pack)
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("zero", "one"))
    _, wait = start_named_action_episode(universe, level=LEVEL, worlds=("one",))
    result = step(torch.tensor([env.action_ids["ADVANCE"], env.action_ids["WAIT"]]))
    alone = wait("WAIT")
    assert result.info["terminal"].tolist() == [0, -1]
    assert result.rewards.tolist() == pytest.approx([1.0, -0.01])
    assert torch.equal(result.rewards[1:], alone.rewards)
    for name, value in result.info["reward_components"].items():
        assert torch.isfinite(value).all()
        assert torch.equal(value[1:], alone.info["reward_components"][name])


def test_zero_meter_terminal_level_compiles(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    # The pack's one meter is fuel, a bounded agent variable: drop its declaration and its tick rule.
    variables = pack / "groups.yaml"
    body = yaml.safe_load(variables.read_text())
    agent_members(body)[:] = [d for d in agent_members(body) if d["id"] != "fuel"]
    variables.write_text(yaml.safe_dump(body, sort_keys=False))
    mutate(pack, "rules", lambda rules: rules.update(rules=[rule for rule in rules["rules"] if rule["id"] != "tick_fuel"]))
    mutate(pack, "terminals", lambda terminals: (terminals["conditions"].pop(), terminals["stops"].pop()))
    mutate(pack, "drive", lambda drive: drop_terminal_term(drive, "out_of_fuel"))
    mutate(pack, "drive", lambda drive: terminal_term(drive, "goal").update(value="1.0"))
    level = compile_goal(pack).get_level(LEVEL)
    assert meter_roster(level) == ()
    assert len(level.terminal_program.entries) == 1


def test_artifact_rebinds_terminal_program():
    payload = compile_goal().to_dict()
    payload["all_levels"][LEVEL]["terminal_program"]["conditions"][0]["id"] = "forged"
    with pytest.raises(ValueError, match="terminal_program"):
        CompiledUniverse.from_dict(payload)


def test_terminal_is_not_evaluated_at_reset(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    mutate(pack, "terminals", lambda terminals: terminals["conditions"][0].update(when="progress >= 0.0"))
    env, step = start_named_action_episode(compile_goal(pack), level=LEVEL, worlds=("one",))
    assert not env.dones.item()
    assert step("WAIT").info["terminal"].item() == 0


@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize("stops", [[], ["out_of_fuel", "goal"], ["goal", "out_of_fuel"]])
def test_one_successor_draw_feeds_report_both_stops_payment_and_measurement(tmp_path, monkeypatch, reload, stops):
    from townlet.measures import WorldEnding, measure_episode
    from townlet.universe.compilers.terminals import event_record
    from townlet.vfs.random_draws import DrawStream

    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    template = next(v for v in agent_members(yaml.safe_load((pack / "groups.yaml").read_text())) if v["id"] == "progress")
    append_members(pack, [dict(template, id="roll", scope="agent", expression="uniform(0.0, 1.0)", bounds=None)])
    names = ["noted", "goal", "out_of_fuel"]
    mutate(pack, "terminals", lambda t: t.update(conditions=[{"id": name, "when": "roll >= 0.0"} for name in names], stops=stops))
    mutate(
        pack,
        "drive",
        lambda d: d.update(
            extrinsic=[
                {"id": "bonus", "kind": "terminal", "terminal": name, "when": "event.noted", "weight": "1.0", "value": "roll"}
                for name in stops[:1]
            ]
        ),
    )
    selected = f"selected.{stops[0]} and event.noted" if stops else "event.noted"
    (pack / "measures.yaml").write_text(
        yaml.safe_dump(
            {
                "measures": {
                    "roll_reading": {
                        "source": {"expression": "roll", "stat": "final"},
                        "select": selected,
                        "empty": None,
                        "aggregate": {"over": "worlds", "by": "mean"},
                        "perspective": "observer",
                        "better": None,
                    }
                }
            }
        )
    )
    compiled = compile_goal(pack)
    if reload:
        compiled = CompiledUniverse.from_dict(compiled.to_dict())
    env, step = start_named_action_episode(compiled, level=LEVEL, worlds=("unit",))
    original = DrawStream.uniform
    draws = []

    def capture(self, name, like):
        result = original(self, name, like)
        draws.append(result.clone())
        return result

    monkeypatch.setattr(DrawStream, "uniform", capture)
    result = step("WAIT")
    terminal = stops[0] if stops else None
    expected = {
        "world_id": "unit",
        "world_episode_seq": env.vfs_randomness.context.world_episode_seqs[0],
        "actor": 0,
        "decision_tick": 0,
        "tick": 1,
        "matched": names,
        "terminal_id": terminal,
    }
    assert event_record(result.info["events"], 0) == expected
    assert env.events_for_lane(0, steps=1) == (expected,)
    assert result.dones.item() is bool(stops)
    end = WorldEnding("unit", "authored_terminal" if stops else "cap", terminal, 1)
    measured = measure_episode(env.level, env, [end])
    assert len(draws) == 1
    assert measured.readings[0].by_lane == (draws[0].item(),)
    assert result.rewards.item() == (draws[0].item() if stops else 0.0)
    if not stops:
        assert result.info["successor_action_masks"].any()


def test_stream_cuts_at_32_or_stops_at_500_or_503_without_repeating_the_final_payment(tmp_path):
    from townlet.measures import WorldEnding, measure_episode
    from townlet.universe.compilers.terminals import event_record

    pack = shutil.copytree(
        Path("openspec/recovery/examples/transaction-alerts"), tmp_path / "alerts", ignore=shutil.ignore_patterns(".compiled")
    )
    stream = UniverseCompiler().compile(pack, write_cache=False)
    env, step = start_named_action_episode(stream, level="L0", worlds=("reader",))
    for _ in range(32):
        result = step("SILENT")
        assert result.rewards.item() == 0.0 and not result.dones.item()
    assert env.level.settings.episode.time_limit == 32
    assert env.events_for_lane(0, steps=32) == ()
    assert measure_episode(env.level, env, [WorldEnding("reader", "cap", None, 32)]) is None
    level = pack / "levels/L0/level.yaml"
    level.write_text(level.read_text().replace("time_limit: 32", "time_limit: 600"))
    world = pack / "world.yaml"
    content = yaml.safe_load(world.read_text())
    content["variables"]["declarations"].append(
        {
            "id": "turns",
            "type": "int",
            "lifetime": "episode",
            "expression": "tick",
            "initial_value": 0,
            "bounds": None,
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
        }
    )
    payments = []
    for chosen, end_tick in (("five_hundred", 500), ("rested", 503)):
        content["terminals"] = {
            "conditions": [
                {"id": "five_hundred", "when": "turns == 500"},
                {"id": "rested", "when": "turns >= 500 and fatigue <= 0.0"},
            ],
            "stops": [chosen],
        }
        world.write_text(yaml.safe_dump(content, sort_keys=False))
        compiled = UniverseCompiler().compile(pack, write_cache=False)
        env, step = start_named_action_episode(compiled, level="L0", worlds=("reader",))
        for tick in range(1, end_tick + 1):
            result = step("ALERT" if 498 <= tick <= 500 else "SILENT")
            assert result.dones.item() == (tick == end_tick)
            if tick == 500:
                assert env.vfs_registry.get("fatigue", reader="engine").item() == 0.75
                assert event_record(result.info["events"], 0)["matched"] == ["five_hundred"]
                payments.append(result.rewards.item())
                expected = env.vfs_registry.get("handled_amount", reader="engine") / 100.0 - 0.75
                assert result.rewards.item() == expected.item()
        records = env.events_for_lane(0, steps=end_tick)
        assert records[0]["tick"] == 500
        assert (records[-1]["tick"], records[-1]["terminal_id"]) == (end_tick, chosen)
    assert payments[0] == payments[1] != 0.0


@pytest.mark.parametrize(
    ("example", "filename", "old", "new", "diagnostic"),
    [
        ("schoolyard", "world.yaml", "id: saved_up,", "id: saved_up, outcome: success,", "Retired terminal 'outcome'"),
        ("schoolyard", "world.yaml", "stops: [saved_up, collapsed]", "", "stops"),
        ("schoolyard", "world.yaml", "perspective: actor", "", "perspective"),
        ("transaction-alerts", "learning.yaml", "reward: reward", "", "reward"),
        ("transaction-alerts", "learning.yaml", 'delivery: "combined"', "", "delivery"),
        ("transaction-alerts", "learning.yaml", "eligibility: live", "", "eligibility"),
    ],
)
def test_recovery_examples_refuse_superseded_declarations_at_source(tmp_path, example, filename, old, new, diagnostic):
    pack = shutil.copytree(Path("openspec/recovery/examples") / example, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = pack / filename
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(CompilationError, match=diagnostic) as exc:
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    assert filename in str(exc.value)


def test_same_schoolyard_collapse_and_measurements_under_opposite_rewards(tmp_path):
    from townlet.measures import WorldEnding, measure_episode

    pack = shutil.copytree(Path("openspec/recovery/examples/schoolyard"), tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    learning = pack / "learning.yaml"
    declarations = yaml.safe_load(learning.read_text())
    stamps, readings, amounts = [], [], []
    for price in ("-1.0", "1.0"):
        collapse = next(term for term in declarations["drive"]["extrinsic"] if term["terminal"] == "collapsed")
        collapse["value"] = price
        learning.write_text(yaml.safe_dump(declarations, sort_keys=False))
        compiled = UniverseCompiler().compile(pack, write_cache=False)
        universe = CompiledUniverse.from_dict(compiled.to_dict())
        env, step = start_named_action_episode(universe, level="L0", worlds=("worker",))
        level = env.level
        stamps.append((level.brain_hash, level.drive_hash, level.measures_hash))
        for tick in range(1, level.settings.episode.time_limit + 1):
            legal = env.get_action_masks()[0].tolist()
            action = next(name for index, name in env.get_action_names().items() if name != "INTERACT" and legal[index])
            result = step(action)
            if result.dones.item():
                break
            assert result.rewards.item() == 0.0
        assert env.terminal_for_lane(0) == "collapsed"
        amounts.append(result.rewards.item())
        measured = measure_episode(level, env, [WorldEnding("worker", "authored_terminal", "collapsed", tick)])
        assert measured.for_lane(0)["measures"] == {"saved": 0.0, "ticks": float(tick)}
        readings.append((env.events_for_lane(0, steps=tick), measured.for_lane(0)))
    assert amounts == [-1.0, 1.0] and readings[0] == readings[1]
    assert stamps[0][1] != stamps[1][1]
    assert stamps[0][0] == stamps[1][0] and stamps[0][2] == stamps[1][2]

    declarations["brain"]["reward"] = "new_goal"
    learning.write_text(yaml.safe_dump(declarations, sort_keys=False))
    with pytest.raises(CompilationError, match="unknown reward"):
        UniverseCompiler().compile(pack, write_cache=False)
    declarations["drive"]["id"] = "new_goal"
    learning.write_text(yaml.safe_dump(declarations, sort_keys=False))
    rebound = UniverseCompiler().compile(pack, write_cache=False)
    assert rebound.get_level("L0").brain_hash != stamps[1][0]
    assert rebound.get_level("L0").reward_program.reward_id == "new_goal"
    payload = rebound.to_dict()
    payload["all_levels"]["L0"]["reward_program"]["reward_id"] = "reward"
    with pytest.raises(ValueError, match="reward_program"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("reload", [False, True])
def test_event_program_reads_only_its_checked_variables_once_per_step(tmp_path, monkeypatch, reload):
    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    terminals = pack / "levels" / LEVEL / "terminals.yaml"
    declaration = yaml.safe_load(terminals.read_text())
    declaration["terminals"]["conditions"] = [
        {"id": "first", "when": "progress >= 0.0"},
        {"id": "second", "when": "progress < 1.0"},
    ]
    declaration["terminals"]["stops"] = ["second"]
    terminals.write_text(yaml.safe_dump(declaration))
    (terminals.parent / "drive.yaml").write_text(
        'drive: {id: reward, extrinsic: [], shaping: [], novelty: continuing, delivery: "combined"}\n'
    )
    compiled = compile_goal(pack)
    if reload:
        compiled = CompiledUniverse.from_dict(compiled.to_dict())
    env, _ = start_named_action_episode(compiled, level=LEVEL, worlds=("one", "two"))
    original = env.vfs_registry.get
    names = []

    def observed(name, **kwargs):
        names.append(name)
        return original(name, **kwargs)

    monkeypatch.setattr(env.vfs_registry, "get", observed)
    result = env.level.terminal_program.apply(registry=env.vfs_registry, active=~env.dones, literals=env._terminal_literals)
    assert result.fired_all.tolist() == [[True, True], [True, True]]
    assert result.winner.tolist() == [1, 1]
    assert names == ["progress"]


def test_a_step_observer_cannot_edit_event_history_or_the_next_rising_edge():
    from townlet.universe.compilers.terminals import EventHistory, TerminalDecision

    program = compile_goal().get_level(LEVEL).terminal_program
    history = EventHistory(program, ("one",))
    decision = TerminalDecision(torch.tensor([0]), torch.tensor([[True, False]]))
    shared = history.append(decision, (1,), 1)
    shared["winner"].fill_(1)
    shared["fired_all"].logical_not_()
    assert decision.winner.item() == 0 and decision.fired_all.tolist() == [[True, False]]
    (original,) = history.records(0, steps=1)
    assert original["matched"] == ["goal"] and original["terminal_id"] == "goal"
    original["matched"].clear()
    assert history.records(0, steps=1)[0]["matched"] == ["goal"]
