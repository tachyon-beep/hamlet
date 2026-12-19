"""The authored terminal contract, from config to a batch of independent worlds."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import add_item, agent_members, append_members, group
from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import meter_roster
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
    lethal = [{"id": terminal_id, "when": when, "outcome": "failure"} for terminal_id, when in conditions]
    mutate(pack, "terminals", lambda terminals: terminals.update(conditions=[*lethal, *terminals["conditions"]]))
    pay = [{"id": f"{entry['id']}_pay", "kind": "terminal", "terminal": entry["id"], "when": "true", "value": "0.0"} for entry in lethal]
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
        assert [entry.outcome for entry in entries[:2]] == ["failure", "failure"]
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


def test_every_authored_terminal_needs_a_terminal_term(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    mutate(pack, "drive", lambda drive: drop_terminal_term(drive, "goal"))
    with pytest.raises(CompilationError, match=r"TERMINAL-REWARD.*drive\.yaml:\d+") as caught:
        compile_goal(pack)
    assert "['goal'] have no `kind: terminal` term" in str(caught.value)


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
    action, steps, expected_id, outcome, reward = (
        ("WAIT", 4, "fuel_lethal_min", "failure", 0.0) if lethal else ("ADVANCE", 3, "goal", "success", 1.25)
    )
    if lethal:
        mutate(pack, "terminals", lambda terminals: terminals["conditions"].pop())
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
        assert info["survival_time"] == steps
        assert (info["terminal_id"], info["terminal_outcome"]) == (expected_id, outcome)
        assert info["success"] == float(outcome == "success")
        replay_state = runner.population.replay_buffer.serialize()
    with closing(sqlite3.connect(runner.db_path)) as connection:
        assert connection.execute("SELECT completion_reason,terminal_id,terminal_outcome FROM episodes").fetchall() == [
            ("authored_terminal", expected_id, outcome)
        ]
    index = runner.db_path.with_name(runner.db_path.name + ".recordings.sqlite3")
    with closing(sqlite3.connect(index)) as connection:
        assert connection.execute("SELECT terminal_id,terminal_outcome FROM recordings").fetchall() == [(expected_id, outcome)]
    done = replay_state["dones"][-1:]
    delivered = replay_state["rewards"][-1:]
    legal = replay_state["next_action_masks"][-1:]
    assert done.item() and delivered.item() == reward
    q = torch.full_like(legal, 11.0, dtype=torch.float32)
    assert legal_td_target(delivered, done, q, q, legal, gamma=0.99, double_dqn=True).item() == reward

    replay = ReplayManager(runner.db_path, runner.recordings_root, run_id=runner.training_run.run_id, lane=0)
    assert replay.load_episode(0)
    assert replay.metadata["terminal_id"] == expected_id
    assert replay.metadata["terminal_outcome"] == outcome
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
        server._begin_served_episode()
        for _ in range(steps - 1):
            (earlier,) = server._advance_served_episode()
            assert earlier["terminal_id"] is earlier["terminal_outcome"] is None
        live, end = server._advance_served_episode()
        assert end["reason"] == "done"
        server.replay_manager = replay
        server.mode = "replay"
        frames = []

        async def capture(message):
            frames.append(message)

        monkeypatch.setattr(server, "_broadcast_to_clients", capture)
        replay.seek(steps - 1)
        await server._send_replay_step()
        for frame in (live, frames[-1]):
            assert (frame["terminal_id"], frame["terminal_outcome"]) == (expected_id, outcome)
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

    level_path.write_text("terminals:\n  conditions:\n  - id: goal\n    when: progress >= 1.0\n    outcome: success\n")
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
        ("missing", "TERMINAL-REWARD", "drive:extrinsic", "['out_of_fuel'] have no `kind: terminal` term"),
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
            case "missing":
                drop_terminal_term(drive, "out_of_fuel")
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
    mutate(pack, "terminals", lambda terminals: terminals["conditions"].pop())
    mutate(pack, "drive", lambda drive: drop_terminal_term(drive, "out_of_fuel"))
    mutate(pack, "drive", lambda drive: terminal_term(drive, "goal").update(value="1.0"))
    level = compile_goal(pack).get_level(LEVEL)
    assert meter_roster(level) == ()
    assert len(level.terminal_program.entries) == 1


def test_artifact_rebinds_terminal_program():
    payload = compile_goal().to_dict()
    payload["all_levels"][LEVEL]["terminal_program"][0]["id"] = "forged"
    with pytest.raises(ValueError, match="terminal_program"):
        CompiledUniverse.from_dict(payload)


def test_terminal_is_not_evaluated_at_reset(tmp_path):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    mutate(pack, "terminals", lambda terminals: terminals["conditions"][0].update(when="progress >= 0.0"))
    env, step = start_named_action_episode(compile_goal(pack), level=LEVEL, worlds=("one",))
    assert not env.dones.item()
    assert step("WAIT").info["terminal"].item() == 0
