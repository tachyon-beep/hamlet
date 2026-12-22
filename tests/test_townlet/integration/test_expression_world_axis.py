"""Changing world zero alone must not move another world's expression results."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.universe.compiler import UniverseCompiler

PACK = Path("configs/test/items_smoke")
LEVEL = "L0_smoke"


def edit(pack, path, key, change):
    file = pack / path
    data = yaml.safe_load(file.read_text())
    change(data[key])
    file.write_text(yaml.safe_dump(data, sort_keys=False))


def assert_bits(left, right):
    assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


@pytest.mark.parametrize("worlds", [2, 3])
def test_ctrl_spawn(tmp_path, worlds):
    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    edit(pack, f"levels/{LEVEL}/run.yaml", "run", lambda run: run["identity"].update(worlds=worlds))

    def appearance(body):
        apple = body["items"][0]
        apple.update(when="energy < 0.75", spawn_count=1)
        apple["schedule"]["period"] = 3

    edit(pack, f"levels/{LEVEL}/items.yaml", "items_appearance", appearance)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    roster = tuple(f"world-{i}" for i in range(worlds))
    control, step_control = start_vector_action_episode(universe, level=LEVEL, worlds=roster)
    treatment, step_treatment = start_vector_action_episode(universe, level=LEVEL, worlds=roster)
    actions = torch.full((worlds,), control.action_ids["WAIT"])
    for _ in range(28):
        changed = actions.clone()
        legal = treatment.get_action_masks()
        changed[0] = next(action.id for action in treatment.action_space.actions if action.type == "movement" and legal[0, action.id])
        a, b = step_control(actions), step_treatment(changed)
        assert_bits(a.observations[1:], b.observations[1:])
        assert_bits(a.rewards[1:], b.rewards[1:])
        assert_bits(a.dones[1:], b.dones[1:])
        assert control.item_manager.world_state(1) == treatment.item_manager.world_state(1)
    assert control.item_manager.world_state(0) != treatment.item_manager.world_state(0)


def variable(name, scope, **fields):
    return {
        "id": name,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "scope": scope,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "exposed_to": [],
        "bounds": None,
        **fields,
    }


def declare_action(pack, expression, condition):
    edit(
        pack,
        "actions.yaml",
        "actions",
        lambda body: body["custom_actions"].append(
            {
                "name": "PROBE",
                "when": "true",
                "description": "Test expression writes",
                "writes": [
                    {
                        "variable_id": "sink",
                        "expression": expression,
                        "condition": condition,
                        "composition": "overwrite",
                        "phase": "after_interactions",
                        "priority": 0,
                        "clamp": None,
                        "telemetry_label": "probe",
                    }
                ],
                "source_affordance": None,
                "commands": [],
            }
        ),
    )

    edit(pack, f"levels/{LEVEL}/level.yaml", "level", lambda body: body["enabled_actions"]["custom"].append("PROBE"))


def declare_rule(pack, target, expression, condition):
    document = {
        "rules": {
            "version": "1.0",
            "rules": [
                {
                    "id": "probe",
                    "priority": None,
                    "phase": "after_effects",
                    "condition": condition,
                    "writes": [
                        {
                            "variable_id": target,
                            "expression": expression,
                            "composition": "overwrite",
                            "condition": None,
                            "clamp": None,
                            "phase": None,
                            "priority": None,
                            "telemetry_label": None,
                        }
                    ],
                }
            ],
        }
    }
    append_rules(pack, document["rules"]["rules"])


def declare_terminal(pack, predicate, reward):
    # After the level's own terminals (its lethal bounds), as the probe followed them before.
    edit(
        pack,
        f"levels/{LEVEL}/terminals.yaml",
        "terminals",
        lambda body: (body["conditions"].append({"id": "probe", "when": predicate}), body["stops"].append("probe")),
    )
    edit(
        pack,
        f"levels/{LEVEL}/drive.yaml",
        "drive",
        lambda body: body["extrinsic"].append(
            {"weight": "1.0", "id": "probe_reward", "kind": "terminal", "terminal": "probe", "when": "true", "value": reward}
        ),
    )


@pytest.mark.parametrize(
    ("site", "code"),
    [
        ("profile", "EXPRESSION-INDEX"),
        ("write", "EXPRESSION-INDEX"),
        ("rule", "EXPRESSION-INDEX"),
        ("spawn", "ITEM-SPAWN-CONDITION"),
        ("terminal", "TERMINAL-PREDICATE"),
        ("pipeline", "EXPRESSION-INDEX"),
    ],
)
def test_index_refused_at_parse_at_every_site(tmp_path, site, code):
    from townlet.universe.errors import CompilationError

    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, [variable("sink", "agent", initial_value=0.0)])
    expression = "energy[0]"
    if site == "profile":
        append_members(pack, [variable("test_expr", "agent", expression=expression, initial_value=0.0)])
    elif site == "write":
        declare_action(pack, expression, None)
    elif site == "rule":
        declare_rule(pack, "sink", expression, None)
    elif site == "spawn":
        edit(pack, f"levels/{LEVEL}/items.yaml", "items_appearance", lambda body: body["items"][0].update(when=f"{expression} < 0.75"))
    elif site == "terminal":
        declare_terminal(pack, f"{expression} < 0.75", "0.0")
    else:
        edit(pack, "effects.yaml", "effects", lambda body: body["effect_definitions"][0]["on_tick"][0].update(value=expression))
    with pytest.raises(CompilationError) as failure:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(issue.code == code and "read element i with gather(x, i)" in issue.message for issue in failure.value.issues)


@pytest.mark.parametrize(
    "expression",
    [
        "normalize(one_hot(1, 3))",
        "scatter(other, 2, 1.0)",
        "if true then other else one_hot(1, 3)",
        "other * 2.0",
        "sink + vector(1.0, 0.0, 0.0)",
    ],
)
def test_modify_refuses_a_vector_of_the_wrong_width_at_the_value_line(tmp_path, expression):
    from townlet.universe.errors import CompilationError

    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    vectors = [variable(name, "agent", type="vecNf", dims=n, initial_value=[0.0] * n) for name, n in (("sink", 2), ("other", 3))]
    append_members(pack, vectors)
    edit(
        pack,
        "effects.yaml",
        "effects",
        lambda body: body["effect_definitions"][0]["on_tick"][0].update(modify="sink", value=expression),
    )
    source = pack / "effects.yaml"
    line = next(index for index, text in enumerate(source.read_text().splitlines(), 1) if expression in text)
    with pytest.raises(CompilationError) as failure:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(
        issue.code == "EXPRESSION-VECTOR-WIDTH" and issue.location == f"{source}:{line}" and "sink" in issue.message
        for issue in failure.value.issues
    ), failure.value


def test_a_product_of_vectors_is_refused_at_the_expression(tmp_path):
    from townlet.universe.errors import CompilationError

    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, [variable("sink", "agent", initial_value=0.0)])
    expression = "gather(vector(1.0, 2.0) * vector(energy, energy), 0)"
    declare_rule(pack, "sink", expression, None)
    with pytest.raises(CompilationError) as failure:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = [issue for issue in failure.value.issues if issue.code == "EXPRESSION-VECTOR-OPERATOR"]
    file, _, line = issue.location.rpartition(":")
    assert expression in issue.message and expression in Path(file).read_text().splitlines()[int(line) - 1]


@pytest.mark.parametrize("expression", ["vector(1.0, 2.0)", "vector(energy, 0.0) * 2.0"])
def test_action_writes_and_rules_still_refuse_a_vector_value(tmp_path, expression):
    from townlet.universe.errors import CompilationError

    for declare in (lambda pack: declare_action(pack, expression, None), lambda pack: declare_rule(pack, "sink", expression, None)):
        pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
        append_members(pack, [variable("sink", "agent", type="vec2f", initial_value=[0.0, 0.0])])
        declare(pack)
        with pytest.raises(CompilationError, match="assigns a vec2f expression"):
            UniverseCompiler().compile(pack, use_cache=False)
        shutil.rmtree(pack)


def test_a_command_stores_a_live_vector(tmp_path, monkeypatch):
    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    edit(pack, f"levels/{LEVEL}/run.yaml", "run", lambda run: run["identity"].update(worlds=2))
    append_members(
        pack,
        [
            variable("sink", "agent", type="vec2f", initial_value=[2.0, -1.5]),
            variable("speed", "agent", initial_value=5.0),
        ],
    )
    declare_action(pack, "speed", None)

    def store(body):
        probe = next(action for action in body["custom_actions"] if action["name"] == "PROBE")
        probe.update(writes=[], commands=[{"modify": "sink", "value": "round(sink * speed) - vector(0.0, speed / 2.0)"}])

    edit(pack, "actions.yaml", "actions", store)
    env, step = start_vector_action_episode(UniverseCompiler().compile(pack, use_cache=False), level=LEVEL, worlds=("world-0", "world-1"))
    inject_world_zero(env, monkeypatch, ("speed",))
    step(torch.full((2,), env.action_ids["PROBE"]))
    assert env.vfs_registry.get("sink", reader="engine").tolist() == [[2.0, -2.5], [10.0, -10.5]]


def source(form, condition, width):
    yes, no = f"one_hot(0, {width})", f"one_hot(1, {width})"
    return {
        "scalar": f"if {condition} then 1.0 else 0.0",
        "if": f"gather(if {condition} then {yes} else {no}, 0)",
        "where": f"gather(where({condition}, {yes}, {no}), 0)",
        "masked_set": f"gather(masked_set({no}, {yes}, {condition}), 0)",
        # As many elements as worlds, so a number on the wrong axis would still have a valid shape.
        "arithmetic": f"gather({yes} * (if {condition} then 1.0 else 0.0) + {no} * 0.0, 0)",
    }[form]


def compare_other_worlds(control, treatment, a, b):
    for lhs, rhs in (
        (a.observations, b.observations),
        (a.rewards, b.rewards),
        (a.dones, b.dones),
        (control.vfs_registry.agent_state(), treatment.vfs_registry.agent_state()),
    ):
        assert_bits(lhs[1:], rhs[1:])
    for name in control.vfs_registry.variables:
        assert_bits(
            control.vfs_registry.get(name, reader="engine")[1:],
            treatment.vfs_registry.get(name, reader="engine")[1:],
        )
    for world in range(1, control.num_agents):
        if control.item_manager is not None:
            assert control.item_manager.world_state(world) == treatment.item_manager.world_state(world)
        if control.effect_manager is not None:
            assert [repr(e) for e in control.effect_manager.get_all_active_effects() if e.world == world] == [
                repr(e) for e in treatment.effect_manager.get_all_active_effects() if e.world == world
            ]


def inject_world_zero(env, monkeypatch, names):
    """Inject at action ingress, after manual-session authentication of the prior step."""
    execute = env._action_executor.move

    def inject(actions, selections):
        for name in names:
            value = env.vfs_registry.get(name, reader="engine").clone()
            value[0] = 1.0
            env.vfs_registry.set(name, value, writer="engine")
        return execute(actions, selections)

    monkeypatch.setattr(env._action_executor, "move", inject)


@pytest.mark.parametrize("form", ["scalar", "if", "where", "masked_set", "arithmetic"])
@pytest.mark.parametrize("worlds", [2, 3])
@pytest.mark.parametrize(
    "site",
    [
        "profile_agent",
        "profile_global",
        "action_value",
        "action_condition",
        "rule_agent",
        "rule_global",
        "spawn",
        "terminal_predicate",
        "terminal_reward",
        "item_use",
        "effect_tick",
    ],
)
def test_world_zero_differential(tmp_path, monkeypatch, site, worlds, form):
    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    edit(pack, f"levels/{LEVEL}/run.yaml", "run", lambda run: run["identity"].update(worlds=worlds))
    expression = source(form, "input_agent > 0.5" if site == "profile_agent" else "g2 > 0.5", worlds)
    variables = [
        variable("sink", "agent", initial_value=0.0),
        variable("gsink", "global", initial_value=0.0),
        variable("g2", "global", initial_value=0.0),
        variable("input_agent", "agent", initial_value=0.0),
    ]
    if site in {"profile_agent", "profile_global"}:
        variables.append(variable("derived", site.removeprefix("profile_"), expression=expression, initial_value=0.0))
    append_members(pack, variables)
    action = "WAIT"
    if site == "action_value":
        declare_action(pack, expression, None)
        action = "PROBE"
    if site == "action_condition":
        declare_action(pack, "1.0", f"({expression}) > 0.5")
        action = "PROBE"
    if site == "rule_agent":
        declare_rule(pack, "sink", expression, None)
    if site == "rule_global":
        declare_rule(pack, "gsink", expression, None)
    if site == "spawn":

        def appearance(body):
            apple = body["items"][0]
            apple.update(when=f"({expression}) > 0.5", spawn_count=1)
            apple["schedule"]["period"] = 1

        edit(pack, f"levels/{LEVEL}/items.yaml", "items_appearance", appearance)
    if site == "terminal_predicate":
        declare_terminal(pack, f"({expression}) > 0.5", "1.0")
    if site == "terminal_reward":
        declare_terminal(pack, "tick >= 1.0", expression)
    if site == "item_use":
        edit(
            pack,
            "items.yaml",
            "items",
            lambda body: body["item_types"][0]["programs"]["use"].append(
                {
                    "modify": "sink",
                    "value": expression,
                }
            ),
        )
    if site == "effect_tick":
        edit(
            pack,
            "items.yaml",
            "items",
            lambda body: body["item_types"][0]["programs"]["use"].append(
                {
                    "spawn_effect": "probe",
                    "target": "target",
                    "intensity": 1.0,
                }
            ),
        )

        def effects(body):
            body["effect_definitions"].append(
                {
                    "id": "probe",
                    "scope": "agent",
                    "duration": 3,
                    "reapply_policy": "renew",
                    "observable": True,
                    "subject_disclosure": None,
                    "on_tick": [{"modify": "sink", "value": expression}],
                    "on_spawn": [],
                    "on_despawn": [],
                    "on_interrupt": [],
                }
            )
            body["max_active_effects"]["agent"] = max(body["max_active_effects"]["agent"], 1)

        edit(pack, "effects.yaml", "effects", effects)

    universe = UniverseCompiler().compile(pack, use_cache=False)
    roster = tuple(f"world-{i}" for i in range(worlds))
    control, step_a = start_vector_action_episode(universe, level=LEVEL, worlds=roster)
    treatment, step_b = start_vector_action_episode(universe, level=LEVEL, worlds=roster)

    def step(actions):
        a, b = step_a(actions), step_b(actions)
        compare_other_worlds(control, treatment, a, b)
        return a, b

    if site in {"item_use", "effect_tick"}:
        from tests.test_townlet.helpers.manual_episode import walk_to_positions

        item_cells = torch.tensor(
            [next(item.position for item in world.active.values() if item.item_type == "apple") for world in control.item_manager.worlds]
        )
        walk_to_positions(control, lambda actions: step(actions)[0], item_cells)
        step(torch.full((worlds,), control.action_ids["GET"]))
        assert control.item_manager.collections.counts("bag", "apple", owner_group=None).tolist() == [1] * worlds
        action = "USE_SLOT_0"

    inject_world_zero(treatment, monkeypatch, ("g2", "input_agent"))
    a, b = step(torch.full((worlds,), control.action_ids[action]))
    if site in {"effect_tick", "spawn"}:
        a, b = step(torch.full((worlds,), control.action_ids["WAIT"]))
    assert treatment.vfs_registry.get("g2", reader="engine").tolist() == [1.0] + [0.0] * (worlds - 1)
    if site == "spawn":
        assert control.item_manager.world_state(0) != treatment.item_manager.world_state(0)
    elif site == "terminal_predicate":
        assert not a.dones[0] and b.dones[0]
    elif site == "terminal_reward":
        assert a.dones[0] and b.dones[0] and a.rewards[0] == 0.0 and b.rewards[0] == 1.0
    else:
        target = "derived" if site.startswith("profile_") else "gsink" if site == "rule_global" else "sink"
        assert control.vfs_registry.get(target, reader="engine")[0] == 0.0
        assert treatment.vfs_registry.get(target, reader="engine")[0] == 1.0


@pytest.mark.parametrize("worlds", [2, 4])
@pytest.mark.parametrize("form", ["scalar", "if", "where", "masked_set", "arithmetic"])
def test_affordance_rule_world_zero_differential(tmp_path, monkeypatch, worlds, form):
    pack = shutil.copytree(Path("configs/static_epistemic_access"), tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    level = "L0_simple"
    edit(pack, f"levels/{level}/run.yaml", "run", lambda run: run["identity"].update(worlds=worlds))
    append_members(
        pack,
        [
            variable("g2", "global", initial_value=0.0),
            variable("wear", "affordance", initial_value=0.0),
        ],
    )
    declare_rule(pack, "wear", source(form, "g2 + wear > 1.5", 4), None)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    roster = tuple(f"world-{i}" for i in range(worlds))
    control, step_a = start_vector_action_episode(universe, level=level, worlds=roster)
    treatment, step_b = start_vector_action_episode(universe, level=level, worlds=roster)
    inject_world_zero(treatment, monkeypatch, ("g2", "wear"))
    actions = torch.full((worlds,), control.action_ids["WAIT"])
    for _ in range(3):
        compare_other_worlds(control, treatment, step_a(actions), step_b(actions))
    assert treatment.vfs_registry.get("wear", reader="engine")[0].tolist() == [1.0] * 4


@pytest.mark.parametrize("site", ["profile", "write", "rule", "spawn", "terminal", "terminal_reward", "pipeline"])
def test_python_scalar_argument_is_literal_at_every_site(tmp_path, monkeypatch, site):
    from townlet.universe.errors import CompilationError

    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    from dataclasses import replace

    from townlet.world.expression.functions import FUNCTION_SPECS

    seed_contract = FUNCTION_SPECS["perlin_noise"]
    monkeypatch.setitem(FUNCTION_SPECS, "probe_seeded", replace(seed_contract, name="probe_seeded"))
    expression = "probe_seeded(energy, 0.0, argmax(energy, 0.5))"
    append_members(pack, [variable("sink", "agent", initial_value=0.0)])
    if site == "profile":
        append_members(
            pack,
            [
                variable(
                    "sample",
                    "agent",
                    expression=expression,
                    initial_value=0.0,
                )
            ],
        )
    elif site == "write":
        declare_action(pack, expression, None)
    elif site == "rule":
        declare_rule(pack, "sink", expression, None)
    elif site == "spawn":
        edit(pack, f"levels/{LEVEL}/items.yaml", "items_appearance", lambda body: body["items"][0].update(when=f"{expression} > 0.5"))
    elif site == "terminal":
        declare_terminal(pack, f"{expression} > 0.5", "0.0")
    elif site == "terminal_reward":
        declare_terminal(pack, "tick > 0.0", expression)
    else:
        edit(pack, "effects.yaml", "effects", lambda body: body["effect_definitions"][0]["on_tick"][0].update(value=expression))
    with pytest.raises(CompilationError, match="integer literal"):
        UniverseCompiler().compile(pack, use_cache=False)


@pytest.mark.parametrize("site", ["rule", "terminal_reward"])
@pytest.mark.parametrize("mode", ["guarded", "masked", "live"])
def test_domain_errors_follow_the_live_lanes(tmp_path, monkeypatch, site, mode):
    from townlet.environment.reward_ledger import NonFiniteRewardError
    from townlet.world.expression.domain import ExpressionDomainError

    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    append_members(
        pack,
        [
            variable("g2", "global", initial_value=0.0),
            variable("sink", "agent", initial_value=0.0),
        ],
    )
    expression = "gather(one_hot(0, 2), 4 * argmax(g2, 0.5))"
    condition = "g2 > 0.5"
    if mode == "guarded":
        expression = f"if {condition} then {expression} else 0.0"
    if site == "rule":
        declare_rule(pack, "sink", expression, condition if mode == "masked" else None)
    else:
        declare_terminal(pack, condition if mode == "masked" else "tick > 0.0", expression)

    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("a", "b", "c"))
    inject_world_zero(env, monkeypatch, ("g2",))
    actions = torch.full((3,), env.action_ids["WAIT"])
    if mode == "live":
        # A reward term's domain error on a live world fails the run as a named non-finite reward.
        expected = ExpressionDomainError if site == "rule" else NonFiniteRewardError
        with pytest.raises(expected) as exc:
            step(actions)
        domain = exc.value if site == "rule" else exc.value.__cause__
        assert isinstance(domain, ExpressionDomainError)
        assert domain.worlds == (1, 2)
    else:
        result = step(actions)
        value = env.vfs_registry.get("sink", reader="engine") if site == "rule" else result.rewards
        assert value[0] == 1.0
        if site == "rule" or mode == "guarded":
            assert value[1:].tolist() == [0.0, 0.0]


def test_item_hook_moves_only_world_zero_global(tmp_path):
    from tests.test_townlet.helpers.manual_episode import walk_to_positions

    pack = shutil.copytree(PACK, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, [variable("g2", "global", initial_value=0.0)])
    edit(
        pack,
        "items.yaml",
        "items",
        lambda body: body["item_types"][0]["programs"]["use"].append(
            {
                "modify": "g2",
                "value": "g2 + 1.0",
            }
        ),
    )
    universe = UniverseCompiler().compile(pack, use_cache=False)
    control, step_a = start_vector_action_episode(universe, level=LEVEL, worlds=("zero", "one", "two"))
    treatment, step_b = start_vector_action_episode(universe, level=LEVEL, worlds=control.world_ids)

    def follow(actions):
        a, b = step_a(actions), step_b(actions)
        compare_other_worlds(control, treatment, a, b)
        return a

    targets = torch.tensor(
        [next(item.position for item in world.active.values() if item.item_type == "apple") for world in control.item_manager.worlds]
    )
    walk_to_positions(control, follow, targets)
    follow(torch.full((3,), control.action_ids["GET"]))
    wait = torch.full((3,), control.action_ids["WAIT"])
    use = wait.clone()
    use[0] = control.action_ids["USE_SLOT_0"]
    compare_other_worlds(control, treatment, step_a(wait), step_b(use))
    assert treatment.vfs_registry.get("g2", reader="engine").tolist() == [1.0, 0.0, 0.0]
    assert control.vfs_registry.get("g2", reader="engine").tolist() == [0.0, 0.0, 0.0]
