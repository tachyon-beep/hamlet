"""A pack that calls its own functions, compared with one that writes every calculation out by hand."""

from __future__ import annotations

from pathlib import Path
from shutil import copytree, ignore_patterns

import msgpack
import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, compile_pack, copy_counters, edit, line_of, refusals, refused_at
from townlet.identity import identity
from townlet.training.candidate import candidate_rule_hash
from townlet.training.reward_identity import learner_reward_parameters
from townlet.universe.authoring import expression_symbols
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.inspection import execution_lines, execution_summary, possible_writers
from townlet.world.expression.ast_nodes import BinaryOp, walk_nodes

CONFIGS = Path(__file__).resolve().parents[4] / "configs"

FUNCTIONS = """\
functions:
  version: "1.0"
  functions:
    - {name: standard_move, parameters: {move: vector}, returns: vector, writes: [], body: [{return: move}]}
    - name: is_open
      parameters: {which: int}
      returns: bool
      writes: []
      body:
        - {return: open_counter == which}
    - name: double
      parameters: {x: scalar}
      returns: scalar
      writes: []
      body:
        - {return: x + x}
    - name: always
      parameters: {}
      returns: bool
      writes: []
      body:
        - {return: "true"}
    - name: serve
      parameters: {amount: scalar}
      returns: null
      writes: [served]
      body:
        - {modify: served, value: served + double(amount)}
"""

#: Each place an author writes an expression: its file, the text it replaces, the call and the same thing by hand.
SITES = {
    "variable": (
        "variables.yaml", '"where(open_counter == 1, 1.0, 0.0)"', "where(is_open(1), 1.0, 0.0)", "where(open_counter == 1, 1.0, 0.0)"),
    "availability": (f"{LEVEL_FILES}/affordances.yaml", '"open_counter == 0"', "is_open(0)", "open_counter == 0"),
    "requirement": (f"{LEVEL_FILES}/affordances.yaml", '"open_counter == 1"\n    requires: "true"', "is_open(1)", "open_counter == 1"),
    "command": (f"{LEVEL_FILES}/affordances.yaml", '"0.75"', "double(served + 0.5)", "served + 0.5 + (served + 0.5)"),
    "action": ("actions.yaml", '"true"', "not is_open(7)", "not (open_counter == 7)"),
    "rule": (f"{LEVEL_FILES}/rules.yaml", '"0.0"', "double(served) * 0.0", "(served + served) * 0.0"),
    "rule condition": (f"{LEVEL_FILES}/rules.yaml", '"served > 0.0"', "double(served) > 0.0", "served + served > 0.0"),
    "terminal": (f"{LEVEL_FILES}/terminals.yaml", "served >= 1.0", "double(served) >= 2.0", "served + served >= 2.0"),
    "drive term": (f"{LEVEL_FILES}/drive.yaml", "'(-0.05)'", "double(-0.05)", "-0.05 + -0.05"),
    "drive gate that folds": (f"{LEVEL_FILES}/drive.yaml", "'true'\n    value: '1.0'", "always()", "true"),
    "delivery": (f"{LEVEL_FILES}/drive.yaml", '"combined"', "double(combined)", "combined + combined"),
    "curiosity weight": (f"{LEVEL_FILES}/learner.yaml", '"served"', "double(served)", "served + served"),
    "measure": (f"{LEVEL_FILES}/measures.yaml", '"served * 1.0"', "double(served)", "served + served"),
    "selection": (f"{LEVEL_FILES}/measures.yaml", '"true"', "is_open(0) or always()", "open_counter == 0 or true"),
    "practice step": (
        f"{LEVEL_FILES}/practice.yaml", '"window_count == 10 and window_sum >= 8.0"', "double(window_sum) >= 16.0",
        "window_sum + window_sum >= 16.0"),
    "replay rule": (f"{LEVEL_FILES}/practice.yaml", '"true"', "always()", "true"),
    "candidate rule": (
        f"{LEVEL_FILES}/candidate.yaml", '"score > best_score"', "double(score) > best_score", "score + score > best_score"),
    "effect": ("effects.yaml", '"served"', "double(served)", "served + served"),
    "duration": ("effects.yaml", '"3"', "if is_open(0) then 3 else 4", "if open_counter == 0 then 3 else 4"),
}  # fmt: skip

ITEM_FUNCTIONS = """\
functions:
  version: "1.0"
  functions:
    - {name: standard_move, parameters: {move: vector}, returns: vector, writes: [], body: [{return: move}]}
    - {name: below, parameters: {n: int, limit: int}, returns: bool, writes: [], body: [{return: n < limit}]}
    - {name: eat, parameters: {food: scalar}, returns: scalar, writes: [], body: [{return: food + 0.3}]}
"""

GUST = """\
  - {id: gust, type: scalar, lifetime: episode, expression: "normal_dist(0.0, 0.1)", initial_value: 0.0, bounds: null,
     readable_by: [engine], writable_by: [engine], exposed_to: []}
"""

RULES = """\
rules:
  version: "1.0"
  rules:
  - id: hold
    priority: null
    phase: tick
    condition: "served > 0.0"
    writes:
    - {phase: null, priority: null, telemetry_label: null, variable_id: served,
       expression: "0.0", composition: additive_delta, condition: null, clamp: null}
"""
EFFECT = """\
  max_active_effects: {global: 0, agent: 1, item: 0, affordance: 0}
  effect_definitions:
  - id: thanks
    scope: agent
    duration: "3"
    reapply_policy: renew
    observable: false
    subject_disclosure: null
    on_spawn: []
    on_tick:
    - {modify: served, value: "served"}
    on_despawn: []
    on_interrupt: []
"""
CURIOSITY = """\
    strategy: adaptive_rnd
    base_weight: 0.1
    weight: "served"
    scope: per_world
    initial_weight: 1.0
    rnd_config: {feature_dim: 8, learning_rate: 0.0001, predictor_batch_size: 8}
    adaptive_config: {threshold: 100.0, decay_rate: 0.995, min_weight: 0.01, target: 400, measure_window: 100}
"""


def furnished(directory: Path) -> Path:
    """The two-counter pack with one plain expression at every kind of site."""
    pack = copy_counters(directory)
    (pack / LEVEL_FILES / "rules.yaml").write_text(RULES)
    edit(pack, "effects.yaml", "  effect_definitions: []\n", EFFECT)
    edit(pack, f"{LEVEL_FILES}/learner.yaml", "    strategy: none\n", CURIOSITY)
    edit(pack, f"{LEVEL_FILES}/measures.yaml", "{terminal: goal, stat: rate}", '{expression: "served * 1.0", stat: final}')
    path = pack / LEVEL_FILES / "affordances.yaml"
    path.write_text(path.read_text().replace('value: "1.0"', 'value: "0.75"', 1))
    return pack


def written(directory: Path, *, calls: bool, only: str | None = None, functions: str | None = FUNCTIONS) -> Path:
    pack = furnished(directory)
    for site, (file, old, call, by_hand) in SITES.items():
        if only not in (None, site):
            continue
        path = pack / file
        text = path.read_text()
        assert old in text, (site, old)
        tail = old[old.index("\n") :] if "\n" in old else ""
        path.write_text(text.replace(old, f'"{call if calls else by_hand}"{tail}', 1))
    if functions is not None:
        (pack / "functions.yaml").write_text(functions)
    return pack


def reload(universe: CompiledUniverse) -> CompiledUniverse:
    return CompiledUniverse.from_dict(msgpack.unpackb(msgpack.packb(universe.to_dict(), use_bin_type=True), raw=False))


def identities(universe: CompiledUniverse) -> dict[str, object]:
    level = universe.get_level(LEVEL)
    found: dict[str, object] = {**universe.family_hashes, **level.family_hashes}
    names = ("transition_graph_hash", "vfs_hash", "variable_schema_hash", "action_schema_hash", "token_type_schema_hash", "layout_hash")
    found.update({name: getattr(level, name) for name in names})
    found["resume"] = universe.resume_hash_for_level(LEVEL)
    found["candidate rule"] = candidate_rule_hash(level)
    found["reward"] = learner_reward_parameters(universe, LEVEL)
    found["interactions"] = identity(level.interactions)
    found["rewards"] = level.reward_program.to_plain()
    return found


def test_every_kind_of_expression_can_call_a_function_and_means_the_same(tmp_path: Path) -> None:
    called = compile_pack(written(tmp_path / "a", calls=True))
    by_hand = compile_pack(written(tmp_path / "b", calls=False, functions=None))
    assert identities(called) == identities(by_hand)
    assert identities(reload(called)) == identities(by_hand)


@pytest.mark.parametrize("site", SITES)
def test_each_site_holds_the_expansion_in_its_identity(tmp_path: Path, site: str) -> None:
    # The site's own calculation enters the identity, so changing only the function's arithmetic there moves it.
    before = identities(compile_pack(written(tmp_path / "a", calls=True, only=site)))
    changed = (
        FUNCTIONS.replace("x + x", "x + x + x")
        .replace("open_counter == which", "open_counter + 0 == which")
        .replace('"true"', '"not false"')
    )
    after = identities(compile_pack(written(tmp_path / "b", calls=True, only=site, functions=changed)))
    assert before != after


@pytest.mark.parametrize("reloaded", [False, True])
def test_item_rules_spawns_and_programs_can_call_a_function(tmp_path: Path, reloaded: bool) -> None:
    places = [
        ("items.yaml", "where: count(bag) < capacity(bag)", "below(count(bag), capacity(bag))", "count(bag) < capacity(bag)"),
        ("items.yaml", "value: energy + 0.3", "eat(energy)", "energy + 0.3"),
        ("levels/L0_smoke/items.yaml", "when: null", "below(tick, 5)", "tick < 5"),
    ]
    found = []
    for calls in (True, False):
        pack = copytree(CONFIGS / "test/items_smoke", tmp_path / str(calls), ignore=ignore_patterns(".compiled"))
        for file, old, call, by_hand in places:
            path = pack / file
            assert old in path.read_text()
            path.write_text(path.read_text().replace(old, f"{old.partition(':')[0]}: {call if calls else by_hand}", 1))
        if calls:
            (pack / "functions.yaml").write_text(ITEM_FUNCTIONS)
        universe = compile_pack(pack)
        if reloaded:
            universe = reload(universe)
        level = universe.get_level("L0_smoke")
        found.append((universe.family_hashes, level.family_hashes, level.transition_graph_hash, level.vfs_hash))
    assert found[0] == found[1]


def test_a_functions_name_and_file_move_no_identity(tmp_path: Path) -> None:
    before = compile_pack(written(tmp_path / "a", calls=True))
    pack = written(tmp_path / "b", calls=True, functions=None)
    (pack / "functions.yaml").unlink()
    for path in pack.rglob("*.yaml"):
        path.write_text(path.read_text().replace("double(", "twice("))
    rows = yaml.safe_load(FUNCTIONS.replace("double", "twice").replace("{x: scalar}", "{value: scalar}").replace("x + x", "value + value"))
    (pack / "physics").mkdir()
    for index, row in enumerate(reversed(rows["functions"]["functions"])):
        document = {"functions": {"version": "1.0", "fragment_order": {"functions": index}, "functions": [row]}}
        (pack / "physics" / f"part{index}.yaml").write_text(yaml.safe_dump(document))
    assert identities(compile_pack(pack)) == identities(before)


def test_a_library_nobody_calls_changes_no_identity(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    plain = furnished(tmp_path / "a" / "x")
    assert "functions_hash" not in compile_pack(plain).family_hashes
    before = identities(compile_pack(plain))
    (plain / "functions.yaml").write_text(FUNCTIONS)
    assert identities(compile_pack(plain)) == before


# --- Reuse and reloading ---------------------------------------------------------------------


def _operations(universe: CompiledUniverse) -> int:
    write = universe.get_level(LEVEL).transition_schedule.transition_rule_program.rules[0]
    return sum(isinstance(node, BinaryOp) for node in walk_nodes((write.expression_ast,)))


def test_nested_doublings_cost_one_operation_each_before_and_after_a_reload(tmp_path: Path) -> None:
    pack = written(tmp_path, calls=False, only="none")
    lets = "".join(f"        - {{let: d{n + 1}, value: d{n} + d{n}}}\n" for n in range(1, 40))
    many = "    - name: forty\n      parameters: {x: scalar}\n      returns: scalar\n      writes: []\n      body:\n"
    many += "        - {let: d1, value: x + x}\n" + lets + "        - {return: d40}\n"
    (pack / "functions.yaml").write_text(FUNCTIONS + many)
    edit(pack, f"{LEVEL_FILES}/rules.yaml", '"0.0"', '"double(double(double(double(double(double(double(double(served))))))))"')
    universe = compile_pack(pack)
    assert _operations(universe) == _operations(reload(universe)) == 8
    # Forty would be a trillion additions written out. Every consumer has to walk the calculations.
    edit(pack, f"{LEVEL_FILES}/rules.yaml", "double(double(double(double(double(double(double(double(served))))))))", "forty(served)")
    for file, old, new in (
        ("variables.yaml", '"where(open_counter == 1, 1.0, 0.0)"', '"forty(where(open_counter == 1, 1.0, 0.0))"'),
        (f"{LEVEL_FILES}/affordances.yaml", '"open_counter == 0"', '"forty(far_is_open) == 0.0"'),
        (f"{LEVEL_FILES}/affordances.yaml", '"0.75"', '"forty(served)"'),
        (f"{LEVEL_FILES}/terminals.yaml", "served >= 1.0", "forty(served) >= 1.0"),
        (f"{LEVEL_FILES}/drive.yaml", "'(-0.05)'", '"forty(served)"'),
        (f"{LEVEL_FILES}/drive.yaml", '"combined"', '"forty(combined)"'),
        (f"{LEVEL_FILES}/learner.yaml", '"served"', '"forty(served)"'),
        (f"{LEVEL_FILES}/measures.yaml", '"served * 1.0"', '"forty(served)"'),
        (f"{LEVEL_FILES}/practice.yaml", '"window_count == 10 and window_sum >= 8.0"', '"forty(window_sum) >= 8.0"'),
        (f"{LEVEL_FILES}/candidate.yaml", '"score > best_score"', '"forty(score) > best_score"'),
        ("effects.yaml", '"served"', '"forty(served)"'),
        ("effects.yaml", 'duration: "3"', 'duration: "where(forty(served) > 0.0, 3, 4)"'),
        ("actions.yaml", '"true"', '"forty(served) < 1.0"'),
    ):
        edit(pack, file, old, new)
    universe = compile_pack(pack)
    again = reload(universe)
    assert _operations(universe) == _operations(again) == 40
    assert identities(universe) == identities(again)
    assert list(execution_lines(execution_summary(again, LEVEL)))
    assert possible_writers(again, LEVEL)


def test_the_cache_serves_the_same_programs(tmp_path: Path) -> None:
    pack = written(tmp_path, calls=True)
    fresh = UniverseCompiler().compile(pack, use_cache=True)
    cached = UniverseCompiler().compile(pack, use_cache=True)
    assert identities(cached) == identities(fresh)
    one, two = (execution_summary(universe, LEVEL)["functions"] for universe in (fresh, cached))
    assert one == two


def _play(universe: CompiledUniverse, steps: int) -> list[bytes]:
    env = create_world_environment(universe, level=LEVEL, worlds=("w0", "w1", "w2"), device="cpu")
    _, step = start_manual_episode(env)
    right, act = env.action_ids["RIGHT"], env.action_ids["INTERACT"]
    seen = []
    wait = env.action_ids["WAIT"]
    for index in range(steps):
        legal = env.get_action_masks()
        played = step(torch.where(legal[:, act], act, torch.where(legal[:, right] & (index % 3 > 0), right, wait)))
        seen += [
            value.numpy().tobytes()
            for value in (played.observations, played.rewards, played.dones, env.vfs_registry.get("served", reader="engine"))
        ]
        if played.dones.all():
            break
    assert len(seen) >= 8  # At least two decisions, so that one follows from another.
    return seen


@pytest.mark.parametrize("draw", [False, True])
def test_a_calling_pack_plays_exactly_like_the_written_out_one(tmp_path: Path, draw: bool) -> None:
    played = []
    for calls in (True, False):
        pack = written(tmp_path / str(calls), calls=calls)
        if draw:
            # Doubling one draw is two of it. Drawing twice would add two different numbers.
            old = "double(served) * 0.0" if calls else "(served + served) * 0.0"
            edit(pack, f"{LEVEL_FILES}/rules.yaml", old, "double(gust)" if calls else "2.0 * gust")
            edit(pack, f"{LEVEL_FILES}/rules.yaml", "double(served) > 0.0" if calls else "served + served > 0.0", "true")
            edit(pack, "variables.yaml", "  declarations:\n", "  declarations:\n" + GUST)
        universe = compile_pack(pack)
        played.append(_play(universe, 6))
        played.append(_play(reload(universe), 6))
    assert played[0] == played[1] == played[2] == played[3]


# --- Refusals at the author's line -----------------------------------------------------------


@pytest.mark.parametrize("site", [site for site in SITES if site != "drive gate that folds"])
def test_a_writing_function_is_refused_in_every_expression_and_the_write_is_named(tmp_path: Path, site: str) -> None:
    pack = written(tmp_path, calls=True, only=site)
    file, _, call, _ = SITES[site]
    path = pack / file
    path.write_text(path.read_text().replace(call, "serve(1.0) # here", 1))
    text = path.read_text().replace("serve(1.0) # here", "serve(1.0)")
    line = text[: text.index("serve(1.0)")].count("\n") + 1
    path.write_text(text)
    issues = refusals(pack)
    assert issues and all(issue.code == "FUNCTION-CALL" for issue in issues), issues
    assert all(issue.location == f"{path}:{line}" and "calls 'serve', which writes served" in issue.message for issue in issues), issues


def test_a_failure_in_a_body_reports_the_call_and_the_line_inside(tmp_path: Path) -> None:
    pack = written(tmp_path, calls=False, only="none")
    edit(pack, "functions.yaml", "{return: open_counter == which}", "{return: 'moving_average(served, 3) > which'}")
    edit(pack, f"{LEVEL_FILES}/terminals.yaml", "served >= 1.0", "is_open(1)")
    (issue,) = refusals(pack)
    assert issue.location == line_of(pack, f"{LEVEL_FILES}/terminals.yaml", "is_open(1)")
    assert "calls 'moving_average'" in issue.message
    assert f"in function 'is_open' at {line_of(pack, 'functions.yaml', 'moving_average')}" in issue.message


def test_a_functions_own_faults_are_reported_once_whoever_calls_it(tmp_path: Path) -> None:
    pack = written(tmp_path, calls=True, functions=FUNCTIONS.replace("x + x", "x + nowhere"))
    (issue,) = refusals(pack)
    assert issue.code == "FUNCTION-BODY" and "Function 'double'" in issue.message
    assert issue.location == line_of(pack, "functions.yaml", "nowhere")


@pytest.mark.parametrize("mistake", ["fraction(0.5)", "fraction(served * 2.0)"])
def test_a_fraction_of_something_unbounded_reads_the_same_in_a_body_as_inline(tmp_path: Path, mistake: str) -> None:
    inline = written(tmp_path / "inline", calls=False, only="none")
    edit(inline, f"{LEVEL_FILES}/terminals.yaml", "served >= 1.0", f"{mistake} >= 1.0")
    (expected,) = refusals(inline)
    pack = written(tmp_path / "body", calls=True, functions=FUNCTIONS.replace("return: x + x", f"return: {mistake}"))
    (issue,) = refusals(pack)
    assert issue.code == expected.code == "EXPRESSION-FRACTION-UNBOUNDED"
    assert issue.location == line_of(pack, "functions.yaml", mistake)
    advice = expected.message[expected.message.index("calls fraction()") :]
    assert "Function 'double'" in issue.message and advice in issue.message


def test_a_parameter_named_like_a_variable_names_both_declarations(tmp_path: Path) -> None:
    pack = written(tmp_path, calls=False, only="none")
    edit(pack, "functions.yaml", "{which: int}", "{served: int}")
    edit(pack, "functions.yaml", "open_counter == which", "open_counter == served")
    (issue,) = refused_at(pack, "functions.yaml", "{served: int}")
    assert issue.code == "FUNCTION-DECLARATION" and line_of(pack, "groups.yaml", "- id: served") in issue.message


@pytest.mark.parametrize(
    ("old", "new", "code"),
    [
        ("name: double", "name: is_open", None),
        ("returns: null", "returns: nothing", None),
        ("{modify: served, value: served + double(amount)}", "{modify: served}", None),
        ("{modify: served, value: served + double(amount)}", "{repeat: served}", None),
        ("      writes: [served]\n", "", None),
        ('version: "1.0"', 'version: "2.0"', None),
        ("writes: [served]", "writes: []", "FUNCTION-WRITES"),
    ],
)
def test_a_malformed_declaration_is_refused_in_its_own_file(tmp_path: Path, old: str, new: str, code: str | None) -> None:
    pack = written(tmp_path, calls=False, only="none")
    edit(pack, "functions.yaml", old, new)
    issues = refusals(pack)
    assert issues and all(str(pack / "functions.yaml") in str(issue.location) for issue in issues), issues
    if code is not None:
        assert [issue.code for issue in issues] == [code]


@pytest.mark.parametrize(("name", "other"), [("bag", "the collection 'bag'"), ("apple", "the item group 'apple'"), ("GET", None)])
def test_a_parameter_cannot_take_a_name_that_collection_calls_use(tmp_path: Path, name: str, other: str | None) -> None:
    pack = copytree(CONFIGS / "test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    (pack / "functions.yaml").write_text(ITEM_FUNCTIONS.replace("food", name))
    issues = refusals(pack)
    if other is None:
        assert issues == []
        return
    (issue,) = issues
    assert issue.code == "FUNCTION-DECLARATION" and other in issue.message


def test_functions_belong_to_the_whole_pack(tmp_path: Path) -> None:
    pack = written(tmp_path, calls=False, only="none")
    (pack / "functions.yaml").rename(pack / LEVEL_FILES / "functions.yaml")
    (issue,) = refusals(pack)
    assert "functions" in issue.message and str(pack / LEVEL_FILES) in str(issue.location)


def test_an_editor_can_ask_what_a_calling_site_reads(tmp_path: Path) -> None:
    pack = written(tmp_path, calls=True)
    symbols = expression_symbols(pack, level=LEVEL, context="rule", owner=None)
    assert symbols["far_is_open"] == "float" and symbols["served"] == "float"
    assert "which" not in symbols and "is_open" not in symbols


# --- Declarations that are read before any expression is checked -----------------------------


def test_a_clock_can_be_spelled_through_a_function(tmp_path: Path) -> None:
    pack = copytree(CONFIGS / "default_curriculum", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    before = compile_pack(pack)
    edit(pack, "variables.yaml", "expression: tick", "expression: now()")
    body = "[{return: tick}]"
    functions = "functions:\n  version: '1.0'\n  functions:\n    - {name: now, parameters: {}, returns: int, writes: [], body: BODY}\n"
    functions += "    - {name: standard_move, parameters: {move: vector}, returns: vector, writes: [], body: [{return: move}]}\n"
    (pack / "functions.yaml").write_text(functions.replace("BODY", body))
    after = compile_pack(pack)
    assert after.get_level("L3_temporal_mechanics").settings.day_length == 24
    assert after.family_hashes["variables_hash"] == before.family_hashes["variables_hash"]
    assert after.resume_hash_for_level("L3_temporal_mechanics") == before.resume_hash_for_level("L3_temporal_mechanics")
    assert reload(after).get_level("L3_temporal_mechanics").settings.day_length == 24
    (pack / "functions.yaml").write_text(functions.replace("BODY", "[{return: tik}]"))
    issues = refusals(pack)
    assert [issue.code for issue in issues] == ["FUNCTION-BODY"] and "'tik'" in issues[0].message


def test_a_practice_setting_is_followed_through_a_function(tmp_path: Path) -> None:
    pack = written(tmp_path, calls=True, only="variable")
    summary = execution_summary(compile_pack(pack), LEVEL)["practice"]
    assert ("open_counter", "variable far_is_open") in {(row["setting"], row["reader"]) for row in summary["readers"]}
    gated = written(tmp_path / "gated", calls=True, only="availability")
    stages = execution_summary(compile_pack(gated), LEVEL)["practice"]["stages"]
    assert [stage["opens"] for stage in stages] == [["NEAR_COUNTER"], ["FAR_COUNTER"]]
    # A field fixed at compile time shows the way back to the setting, through the function's body.
    edit(gated, f"{LEVEL_FILES}/level.yaml", "time_limit: 12", 'time_limit: "where(is_open(1), 5, 9)"')
    assert any("practice setting 'open_counter'" in issue.message for issue in refusals(gated))


def test_inspection_shows_each_function_its_expansion_and_its_line(tmp_path: Path) -> None:
    pack = written(tmp_path, calls=True)
    universe = reload(compile_pack(pack))
    functions = execution_summary(universe, LEVEL)["functions"]
    rows = {row["name"]: row for row in functions["declared"]}
    assert rows["double"]["expansion"] == "x + x"
    assert rows["serve"]["writes"] == {"served": ["serve", "served"]} and rows["serve"]["calls"] == ["double"]
    (step,) = rows["serve"]["steps"]
    assert (step["set"], step["value"]) == ("served", "served + ($0 + $0)")
    assert step["location"].endswith("functions.yaml:" + line_of(pack, "functions.yaml", "modify: served").rpartition(":")[2])
    calls = {row["site"]: row["expansion"] for row in functions["calls"]}
    assert calls[f"levels/{LEVEL}/terminals:conditions[0].when"] == "served + served >= 2.0"
    assert calls[f"levels/{LEVEL}/drive:delivery"] == "combined + combined"
    text = "\n".join(execution_lines(execution_summary(universe, LEVEL)))
    assert "double(x: scalar) → scalar" in text and "writes served by serve → served" in text
