"""Compiler re-review (lens `compiler`, 2026-10-31): every refusal the compile used to leave to the runtime.

Each case is one literal edit to a scratch copy of a shipped pack, compiled with the public
compiler. A refusal must carry its registry code and a `file:line` location inside the pack;
the positive controls compile AND step an environment, which is what the original finding
could not do.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import reset_manual_episode, start_vector_action_episode
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe import __main__ as compiler_cli
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.declarations import DeclarationStore
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

CONFIGS = Path(__file__).parents[4] / "configs"
SEA = ("static_epistemic_access", "L0_simple")
EFFECTS_SMOKE = ("test/effects_smoke", "L0_effects")
GRIDND = ("test/gridnd_4d_pack", "L0_test")
CONTINUOUS = ("test/action_space/continuous1d", "L0")
ASPATIAL = ("test/action_space/aspatial", "L0")
ITEMS_SMOKE = ("test/items_smoke", "L0_smoke")
ACTION_MASKING = ("test/action_masking", "L0_masking")


def _pack(tmp_path: Path, source: str) -> Path:
    dest = tmp_path / Path(source).name
    shutil.copytree(CONFIGS / source, dest, ignore=shutil.ignore_patterns(".compiled"))
    return dest


def _edit(pack: Path, file: str, old: str, new: str) -> None:
    path = pack / file
    text = path.read_text()
    assert old in text, f"{file} no longer contains {old!r}; re-derive the edit"
    path.write_text(text.replace(old, new, 1))


def _compile(pack: Path):
    return UniverseCompiler().compile(pack, use_cache=False)


def _step(universe, level: str, steps: int = 4) -> None:
    env, step = start_vector_action_episode(universe, level=level, worlds=("control-a", "control-b"))
    generator = torch.Generator().manual_seed(0)
    for _ in range(steps):
        actions = torch.multinomial(env.get_action_masks().float(), 1, generator=generator).squeeze(1)
        step(actions)


def _refused(pack: Path, level: str, code: ErrorCode, located_in: str) -> CompilationError:
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    issues = [issue for issue in caught.value.issues if issue.code == code]
    assert issues, f"expected {code}; got {caught.value}"
    location = issues[0].location
    assert location is not None and located_in in location, f"{code} located at {location!r}, not in {located_in!r}"
    path, _, line = location.rpartition(":")
    assert Path(path).is_relative_to(pack) and int(line) > 0, location
    return caught.value


# --- N1: shapes the compile accepted and env construction refused ---------------------


def test_n1a_empty_custom_action_name_refuses_at_parse(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    _edit(pack, "actions.yaml", "  - name: ADVANCE", "  - name: ''")
    error = _refused(pack, SEA[1], ErrorCode.LOAD_ERROR, "actions.yaml")
    assert "custom_actions[" in str(error)


def test_n1b_item_arena_without_item_group_refuses_at_the_arena_size(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    _edit(pack, "items.yaml", "arena_capacity: 0", "arena_capacity: 1")
    error = _refused(pack, SEA[1], ErrorCode.ITEM_ARENA_PROFILE_MISSING, "items.yaml")
    assert "no item group" in str(error)
    assert "max_items_per_agent" not in str(error) and "both arena sizes" not in str(error)


def test_n1_positive_control_fixed_positions_inside_the_grid_compile_and_step(tmp_path: Path) -> None:
    pack = _pack(tmp_path, EFFECTS_SMOKE[0])
    _step(_compile(pack), EFFECTS_SMOKE[1])


# --- N2: substrate rank rules refuse at parse, located; nothing escapes stage 7 bare -----


@pytest.mark.parametrize("rank", [1, 3])
def test_n2_gridnd_rank_below_four_refuses_at_the_declaration(tmp_path: Path, rank: int) -> None:
    pack = _pack(tmp_path, GRIDND[0])
    _edit(pack, "stratum.yaml", "rank: 4", f"rank: {rank}")
    error = _refused(pack, GRIDND[1], ErrorCode.LOAD_ERROR, "stratum.yaml")
    assert "greater than or equal to 4" in str(error)


def test_n2_continuousnd_rank_below_four_refuses_at_the_declaration(tmp_path: Path) -> None:
    pack = _pack(tmp_path, CONTINUOUS[0])
    _edit(pack, "stratum.yaml", "type: continuous\n", "type: continuousnd\n")
    error = _refused(pack, CONTINUOUS[1], ErrorCode.LOAD_ERROR, "stratum.yaml")
    assert "type='continuousnd' serves 4 or more dimensions" in str(error)


def test_n2_continuous_rank_above_three_refuses_at_the_declaration(tmp_path: Path) -> None:
    pack = _pack(tmp_path, CONTINUOUS[0])
    _edit(pack, "stratum.yaml", "dimensions: 1", "dimensions: 4")
    error = _refused(pack, CONTINUOUS[1], ErrorCode.LOAD_ERROR, "stratum.yaml")
    assert "type='continuous' serves 1 to 3 dimensions" in str(error)


def test_n2_stage_seven_wraps_a_bare_value_error_with_the_level_location(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ValueError raised below the compiler inside the level stage is reported, coded, at the level."""
    from townlet.universe.compilers.actions import ActionCompiler

    def refuse(*args, **kwargs):
        raise ValueError("action compiler refused")

    monkeypatch.setattr(ActionCompiler, "build_action_space_metadata", refuse)
    pack = _pack(tmp_path, SEA[0])
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    (issue,) = [issue for issue in caught.value.issues if issue.code == ErrorCode.LEVEL_COMPILE_REFUSED]
    assert "ValueError: action compiler refused" in issue.message
    assert issue.location == f"{pack / 'levels' / SEA[1]}:1"


# --- N3: a custom action may not shadow a substrate or engine action -------------------


def test_n3_custom_action_named_after_a_substrate_action_refuses_at_its_line(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    _edit(pack, "actions.yaml", "  - name: ADVANCE", "  - name: UP")
    _edit(pack, f"levels/{SEA[1]}/level.yaml", "[WAIT, ADVANCE]", "[WAIT]")
    error = _refused(pack, SEA[1], ErrorCode.ACTION_NAME_RESERVED, "actions.yaml")
    assert "Custom action 'UP'" in str(error) and "substrate" in str(error)
    line = int(next(issue.location for issue in error.issues if issue.code == ErrorCode.ACTION_NAME_RESERVED).rpartition(":")[2])
    assert (pack / "actions.yaml").read_text().splitlines()[line - 1].strip() == "- name: UP"


@pytest.mark.parametrize("name", ["INTERACT", "GET", "USE_SLOT_0", "DROP_SLOT_0"])
def test_n3_engine_action_names_refuse_with_a_code_and_a_location(tmp_path: Path, name: str) -> None:
    pack = _pack(tmp_path, ITEMS_SMOKE[0])
    _edit(
        pack,
        "actions.yaml",
        "  custom_actions:\n",
        f'  custom_actions:\n    - name: {name}\n      when: "true"\n'
        "      description: shadow\n      source_affordance: null\n      writes: []\n      commands: []\n",
    )
    error = _refused(pack, ITEMS_SMOKE[1], ErrorCode.ACTION_NAME_RESERVED, "actions.yaml")
    assert f"Custom action '{name}'" in str(error)


def test_n3_positive_control_a_custom_action_with_writes_keeps_them(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    universe = _compile(pack)
    advance = next(action for action in universe.get_level(SEA[1]).runtime_action_space.actions if action.name == "ADVANCE")
    assert len(advance.writes) == 2
    _step(universe, SEA[1])


# --- N4: continuous bounds must be finite --------------------------------------------


@pytest.mark.parametrize("bounds", ["[-.inf, .inf]", "[0.0, .inf]", "[.nan, 1.0]"])
def test_n4_nonfinite_continuous_bounds_refuse_at_the_declaration(tmp_path: Path, bounds: str) -> None:
    pack = _pack(tmp_path, CONTINUOUS[0])
    _edit(pack, f"levels/{CONTINUOUS[1]}/arena.yaml", "[0.0, 10.0]", bounds)
    _refused(pack, CONTINUOUS[1], ErrorCode.ARENA_INVALID, "arena.yaml")


def test_n4_positive_control_finite_bounds_produce_finite_observations(tmp_path: Path) -> None:
    pack = _pack(tmp_path, CONTINUOUS[0])
    universe = _compile(pack)
    seed = universe.get_level(CONTINUOUS[1]).run.identity.seed
    worlds = ("control-a", "control-b")
    env = VectorizedHamletEnv.from_universe(
        universe,
        num_agents=len(worlds),
        level_name=CONTINUOUS[1],
        device="cpu",
        world_roster=WorldRosterDeclaration(worlds),
        training_seed=seed,
        lane_world_ids=worlds,
    )
    reset, _, _, _ = reset_manual_episode(env, training_seed=seed)
    observation = reset.observation
    assert torch.isfinite(env.positions).all()
    assert torch.isfinite(observation).all()


@pytest.mark.parametrize("bounds", ["[0.0, 1.0e+39]", "[-1.0e+308, 1.0e+308]", "[-3.0e+38, 3.0e+38]"])
def test_green_call_r2_bounds_beyond_float32_refuse_at_the_declaration(tmp_path: Path, bounds: str) -> None:
    """Positions are float32: a bound or span beyond its range compiled and overflowed on step 1."""
    pack = _pack(tmp_path, CONTINUOUS[0])
    _edit(pack, f"levels/{CONTINUOUS[1]}/arena.yaml", "[0.0, 10.0]", bounds)
    error = _refused(pack, CONTINUOUS[1], ErrorCode.ARENA_INVALID, "arena.yaml")
    assert "float32" in str(error)


def test_green_call_r2_large_float32_bounds_still_step(tmp_path: Path) -> None:
    pack = _pack(tmp_path, CONTINUOUS[0])
    _edit(pack, f"levels/{CONTINUOUS[1]}/arena.yaml", "[0.0, 10.0]", "[0.0, 1.0e+30]")
    universe = _compile(pack)
    env, step = start_vector_action_episode(universe, level=CONTINUOUS[1], worlds=("control-a", "control-b"))
    step(torch.zeros(2, dtype=torch.long))
    assert torch.isfinite(env.positions).all()


def test_green_call_r1_empty_experiment_name_refuses_at_the_declaration(tmp_path: Path) -> None:
    """An empty experiment_name compiled and then failed at env construction."""
    pack = _pack(tmp_path, SEA[0])
    _edit(pack, "experiment.yaml", "experiment_name: Static Epistemic Access", "experiment_name: ''")
    _refused(pack, SEA[1], ErrorCode.LOAD_ERROR, "experiment.yaml")


def test_green_call_custom_action_type_comes_from_its_declaration_not_its_name(tmp_path: Path) -> None:
    """Custom actions are classified by what they declare, regardless of their name."""
    pack = _pack(tmp_path, SEA[0])
    _edit(pack, "actions.yaml", "  - name: WAIT", "  - name: IDLE")
    _edit(pack, "actions.yaml", "  - name: ADVANCE", "  - name: WAIT")
    _edit(pack, f"levels/{SEA[1]}/level.yaml", "[WAIT, ADVANCE]", "[IDLE, WAIT]")
    types = {action.name: action.type for action in _compile(pack).get_level(SEA[1]).action_metadata.actions}
    assert types["IDLE"] == "passive"  # writes nothing, binds no affordance
    assert types["WAIT"] == "interaction"  # the name WAIT, but it declares writes


# --- N6: a variable id is an expression identifier ----------------------------------


@pytest.mark.parametrize("identifier", ["true", "false", "and", "if", "a b", "1x", "x-y", "énergie", "bar.energy", "x[0]"])
def test_n6_unreferenceable_variable_ids_refuse_at_the_declaration_line(tmp_path: Path, identifier: str) -> None:
    pack = _pack(tmp_path, SEA[0])
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    row = next(entry for entry in agent_members(doc) if entry["id"] == "hidden_score")
    row["id"] = identifier
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    error = _refused(pack, SEA[1], ErrorCode.LOAD_ERROR, "groups.yaml")
    assert "is not an expression identifier" in str(error)
    assert "[A-Za-z_][A-Za-z0-9_]*" in str(error)


def test_n6_the_grammar_is_the_parsers_own() -> None:
    from townlet.world.expression import ExpressionParser
    from townlet.world.expression.ast_nodes import Constant, Variable
    from townlet.world.expression.references import EXPRESSION_KEYWORDS, is_identifier

    parser = ExpressionParser()
    assert is_identifier("hidden_score") and isinstance(parser.parse("hidden_score"), Variable)
    for keyword in EXPRESSION_KEYWORDS:
        assert not is_identifier(keyword)
    assert isinstance(parser.parse("true"), Constant)
    assert not is_identifier("énergie")
    with pytest.raises(Exception):
        parser.parse("énergie")


def test_n6_shipped_packs_declare_only_identifiers() -> None:

    from townlet.world.expression.references import is_identifier

    offenders = []
    for path in sorted([*CONFIGS.rglob("variables.yaml"), *CONFIGS.rglob("groups.yaml")]):
        if ".compiled" in path.parts:
            continue
        document = yaml.safe_load(path.read_text())
        if path.name == "groups.yaml":
            declarations = [m for group in document["groups"]["groups"] for m in group["members"]]
        else:
            declarations = document["variables"]["declarations"]
        for declaration in declarations:
            if not is_identifier(str(declaration["id"])):
                offenders.append(f"{path}:{declaration['id']}")
    assert not offenders


# --- Opening hours are an availability expression on the clock's period ------------------


@pytest.mark.parametrize("day_length", [24, 48])
def test_opening_hours_on_the_clocks_period_compile_and_step(tmp_path: Path, day_length: int) -> None:
    """Hours read the level clock, so the same expression compiles on both days."""
    pack = _pack(tmp_path, ACTION_MASKING[0])
    _edit(pack, "levels/L0_masking/level.yaml", "day_length: 24", f"day_length: {day_length}")
    _edit(
        pack,
        "levels/L0_masking/affordances.yaml",
        '  - name: Bed\n    interaction_type: instant\n    available_when: "true"',
        '  - name: Bed\n    interaction_type: instant\n    available_when: "time_in_window(tick, 6, 20)"',
    )
    universe = _compile(pack)
    shipped = _compile(CONFIGS / ACTION_MASKING[0]).get_level(ACTION_MASKING[1])
    assert universe.get_level(ACTION_MASKING[1]).token_type_schema_hash == shipped.token_type_schema_hash
    _step(universe, ACTION_MASKING[1])


def test_empty_item_catalog_refuses_at_nonzero_ground_capacity(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "test/terminal_goal")
    (pack / "items.yaml").write_text(
        "items:\n  version: '1.0'\n  arena_capacity: 1\n  projection: null\n  actions: []\n  item_types: []\n  max_items_in_world: 1\n"
    )
    error = _refused(pack, "L0_goal", ErrorCode.ITEM_ARENA_CATALOG_EMPTY, "items.yaml")
    issue = next(issue for issue in error.issues if issue.code == ErrorCode.ITEM_ARENA_CATALOG_EMPTY)
    path, _, line = issue.location.rpartition(":")
    assert Path(path).read_text().splitlines()[int(line) - 1].strip() == "arena_capacity: 1"


def test_bag_without_item_groups_refuses_at_the_held_group(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "test/terminal_goal")
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    agent_members(doc).append({"id": "bag", "type": "collection", "capacity": 1, "holds": ["missing"]})
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    error = _refused(pack, "L0_goal", ErrorCode.LOAD_ERROR, "groups.yaml")
    (issue,) = error.issues
    assert "bag.holds" in issue.message
    assert path.read_text().splitlines()[int(issue.location.rpartition(":")[2]) - 1].strip() == "- missing"


def test_n8_evaluation_marks_serialize_sorted(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "test/vfs_dependency_chain")
    universe = _compile(pack)
    assert universe.vfs_evaluation_marks
    payload = universe.to_dict()["vfs_evaluation_marks"]
    for key, marks in payload.items():
        assert marks == sorted(marks), key
        assert set(marks) == universe.vfs_evaluation_marks[key]


# --- N10: codes, discovery hygiene, inspect exit status --------------------------------


def test_n10_duplicate_symbol_refusals_carry_a_code() -> None:
    from townlet.config.actions_config import CustomActionConfig
    from townlet.universe.symbol_table import UniverseSymbolTable

    table = UniverseSymbolTable()
    action = CustomActionConfig(name="REST", description="rest", when="true", source_affordance=None, writes=[], commands=[])
    table.register_action(action)
    with pytest.raises(CompilationError) as caught:
        table.register_action(action)
    assert [issue.code for issue in caught.value.issues] == [ErrorCode.SYMBOL_DUPLICATE]


def test_n10_duplicate_custom_action_names_both_origins_at_discovery(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    (pack / "more_actions.yaml").write_text(
        "actions:\n  version: '1.0'\n  custom_actions:\n"
        '  - name: ADVANCE\n    description: again\n    when: "true"\n'
        "    source_affordance: null\n    writes: []\n    commands: []\n  labels:\n    preset: gaming\n"
    )
    error = _refused(pack, SEA[1], ErrorCode.DECLARATION_COLLISION, "more_actions.yaml")
    assert f"{pack / 'actions.yaml'}:" in str(error)


def test_n10_cache_write_failure_is_a_coded_located_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from townlet.universe.compiled import CompiledUniverse

    def refuse(self, path):
        raise OSError("disk full")

    monkeypatch.setattr(CompiledUniverse, "save_to_cache", refuse)
    pack = _pack(tmp_path, SEA[0])
    compiler = UniverseCompiler()
    _, provenance_id = compiler._build_cache_fingerprint(DeclarationStore.discover(pack))
    with pytest.raises(CompilationError) as caught:
        compiler.compile(pack, use_cache=True)
    (issue,) = caught.value.issues
    assert issue.code == ErrorCode.CACHE_WRITE_FAILED
    assert issue.location == f"{compiler.cache_artifact_path(pack, provenance_id)}:1"
    assert "disk full" in issue.message


@pytest.mark.parametrize("name", ["extra.YAML", "extra.YML", "levels/L0_simple/Extra.Yaml"])
def test_n10_uppercase_yaml_suffix_is_refused_not_ignored(tmp_path: Path, name: str) -> None:
    pack = _pack(tmp_path, SEA[0])
    (pack / name).write_text("bogus: true\n")
    error = _refused(pack, SEA[1], ErrorCode.DECLARATION_SCOPE, name)
    assert "lowercase .yaml or .yml suffix" in str(error)


def test_n10_dotfiles_and_dot_directories_are_not_transport(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    before = _compile(pack)
    # An editor lock file is a broken symlink; a dot directory is not a level; neither is read.
    (pack / "levels" / SEA[1] / ".#bars.yaml").symlink_to("john@host.1234")
    (pack / ".git").mkdir()
    (pack / ".git" / "config.yaml").write_text("bogus: true\n")
    (pack / "levels" / ".backup").mkdir()
    (pack / ".hidden.yaml").write_text("bogus: true\n")
    after = _compile(pack)
    assert after.metadata.config_hash == before.metadata.config_hash
    assert after.available_levels == before.available_levels


def test_n10_a_file_directly_under_levels_is_refused(tmp_path: Path) -> None:
    pack = _pack(tmp_path, SEA[0])
    shutil.copyfile(pack / "experiment.yaml", pack / "levels" / "stray.yaml")
    error = _refused(pack, SEA[1], ErrorCode.DECLARATION_SCOPE, "levels/stray.yaml")
    assert "belongs to no level" in str(error)


def test_n10_inspect_of_an_unknown_level_exits_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pack = _pack(tmp_path, SEA[0])
    assert compiler_cli.main(["compile", str(pack)]) == 0
    (artifact,) = (pack / ".compiled").glob("universe-*.msgpack")
    capsys.readouterr()
    assert compiler_cli.main(["inspect", str(artifact), "--level", "OTHER"]) == 1
    captured = capsys.readouterr()
    assert "LEVEL_UNKNOWN" in captured.err and "'OTHER'" in captured.err
    assert compiler_cli.main(["inspect", str(artifact), "--level", SEA[1]]) == 0


def test_n3_custom_wait_on_a_grid_is_not_a_shadow() -> None:
    """Grid2D binds no WAIT of its own (`substrate/grid2d.py`), so the shipped custom WAIT stands."""
    universe = _compile(CONFIGS / "default_curriculum")
    actions = universe.get_level("L1_full_observability").runtime_action_space.actions
    waits = [action for action in actions if action.name == "WAIT"]
    assert len(waits) == 1 and waits[0].source == "custom" and waits[0].type == "passive"
    assert actions[-1].name != "WAIT" or waits[0].source == "custom"
