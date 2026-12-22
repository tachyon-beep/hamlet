"""Every action of a pack with space names the function that decides its move, and each fault is refused with its fix."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import yaml

from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.practice import compile_pack, refusals, refused_at
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.vfs.movement import NO_PROGRAM

ROOT = Path(__file__).resolve().parents[4]
LEVEL = "L0_smoke"
OBJECT_ACTIONS = ["GET", *(f"{verb}_SLOT_{slot}" for slot in range(3) for verb in ("USE", "DROP"))]
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "INTERACT", "WAIT", *OBJECT_ACTIONS]

FUNCTIONS = """functions:
  version: "1.0"
  functions:
    - {name: standard_move, parameters: {move: vector}, returns: vector, writes: [], body: [{return: "move"}]}
    - {name: hurry, parameters: {move: vector}, returns: vector, writes: [], body: [{return: "move * 2.0"}]}
    - {name: number, parameters: {x: scalar}, returns: scalar, writes: [], body: [{return: "x"}]}
    - name: landed
      parameters: {asked: vector, decided: vector, travelled: vector}
      returns: null
      writes: [energy]
      body: [{modify: energy, value: "energy * 0.5"}]
"""


@pytest.fixture
def pack(tmp_path):
    copy = copytree(ROOT / "configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    (copy / "functions.yaml").write_text(FUNCTIONS)
    return copy


def attach(pack: Path, *rows: str, at: str = "movement.yaml") -> None:
    text = 'movement:\n  version: "1.0"\n  attachments:\n' + "".join(f"    - {row}\n" for row in rows)
    (pack / at).write_text(text)


def codes(pack: Path) -> list[str | None]:
    return [issue.code for issue in refusals(pack)]


def test_all_covers_every_action_in_the_vocabulary(pack):
    level = compile_pack(pack).get_level(LEVEL)
    program = level.transition_schedule.movement_program
    assert [action.name for action in level.runtime_action_space.actions] == ACTIONS
    assert program.move.names == ("standard_move",) * len(ACTIONS)
    assert program.after_move.program_of == (NO_PROGRAM,) * len(ACTIONS)


def test_lists_cover_actions_by_name(pack):
    rest = [name for name in ACTIONS if name not in ("UP", "DOWN")]
    attach(
        pack,
        "{commands: [UP, DOWN], move: hurry, after_move: landed}",
        f"{{commands: [{', '.join(rest)}], move: standard_move, after_move: null}}",
    )
    program = compile_pack(pack).get_level(LEVEL).transition_schedule.movement_program
    assert program.move.names == ("hurry", "hurry", *("standard_move",) * (len(ACTIONS) - 2))
    assert program.after_move.names == ("landed", "landed", *(None,) * (len(ACTIONS) - 2))
    assert program.altered_by == ("hurry",)


def test_a_missing_action_is_named_with_the_entry_to_add(pack):
    # WAIT is custom, DROP_SLOT_2 acts on an object, and neither moves.
    covered = [name for name in ACTIONS if name not in ("WAIT", "DROP_SLOT_2")]
    attach(pack, f"{{commands: [{', '.join(covered)}], move: hurry, after_move: null}}")
    (issue,) = refusals(pack)
    assert issue.code == ErrorCode.MOVEMENT_COVERAGE
    assert "No attachment covers WAIT, DROP_SLOT_2" in issue.message
    assert "- commands: [WAIT, DROP_SLOT_2]\n      move: hurry\n      after_move: null" in issue.message
    assert issue.location.startswith(str(pack / "movement.yaml"))


def test_a_disabled_action_still_needs_an_attachment(pack):
    edit_yaml(pack / f"levels/{LEVEL}/level.yaml", lambda d: d["level"].update(enabled_actions={"custom": []}))
    attach(pack, f"{{commands: [{', '.join(name for name in ACTIONS if name != 'WAIT')}], move: hurry, after_move: null}}")
    (issue,) = refusals(pack)
    assert issue.code == ErrorCode.MOVEMENT_COVERAGE and "No attachment covers WAIT" in issue.message


@pytest.mark.parametrize(
    ("rows", "says"),
    [
        (
            ["{commands: all, move: standard_move, after_move: null}", "{commands: [UP], move: hurry, after_move: null}"],
            "Attaches UP again. The attachment at ",
        ),
        (
            ["{commands: [UP], move: hurry, after_move: null}", "{commands: all, move: standard_move, after_move: null}"],
            "Attaches UP again. The attachment at ",
        ),
        ([f"{{commands: [{', '.join(ACTIONS)}, UP], move: hurry, after_move: null}}"], "Attaches UP again. This attachment lists it twice"),
    ],
)
def test_an_action_attaches_one_function(pack, rows, says):
    attach(pack, *rows)
    (issue,) = refused_at(pack, "movement.yaml", rows[-1])
    assert issue.code == ErrorCode.MOVEMENT_COVERAGE and says in issue.message


def test_an_unknown_action_is_refused_with_the_known_ones(pack):
    attach(pack, f"{{commands: [{', '.join(ACTIONS)}, JUMP], move: hurry, after_move: null}}")
    (issue,) = refusals(pack)
    assert issue.code == ErrorCode.MOVEMENT_COVERAGE
    assert "Unknown action 'JUMP'" in issue.message and ", ".join(ACTIONS) in issue.message


@pytest.mark.parametrize(
    ("move", "after", "says"),
    [
        (
            "glide",
            "null",
            "move names 'glide', which is not a declared function. Declared functions: hurry, landed, number, standard_move.",
        ),
        ("number", "null", "move names number(x: scalar) → scalar. A function attached as move takes one vector"),
        ("landed", "null", "→ nothing. A function attached as move takes one vector"),
        ("hurry", "thud", "after_move names 'thud', which is not a declared function."),
        ("hurry", "hurry", "after_move names hurry(move: vector) → vector. A function attached as after_move takes three vectors"),
    ],
)
def test_a_function_that_cannot_serve_is_refused(pack, move, after, says):
    attach(pack, f"{{commands: all, move: {move}, after_move: {after}}}")
    (issue,) = refused_at(pack, "movement.yaml", "commands: all")
    assert issue.code == ErrorCode.MOVEMENT_FUNCTION and says in issue.message


def test_an_omitted_after_move_says_that_null_means_none(pack):
    attach(pack, "{commands: all, move: standard_move}")
    (issue,) = refused_at(pack, "movement.yaml", "commands: all")
    assert "after_move" in issue.message and "after_move: null for none" in issue.message


@pytest.mark.parametrize("commands", ["everything", "[]", "3"])
def test_commands_say_which_forms_they_take(pack, commands):
    attach(pack, f"{{commands: {commands}, move: standard_move, after_move: null}}")
    (issue,) = refusals(pack)
    assert "Write all, or a list of at least one action name" in issue.message


def test_a_pack_with_space_and_no_movement_gets_one_error_to_copy(pack):
    (pack / "movement.yaml").unlink()
    (pack / "functions.yaml").unlink()
    (issue,) = refusals(pack)
    assert issue.code == ErrorCode.MOVEMENT_MISSING
    assert issue.location.startswith(str(pack / "stratum.yaml"))
    # The example works as printed.
    example = issue.message[issue.message.index("functions:\n") :]
    (pack / "copied.yaml").write_text(example)
    compile_pack(pack)


def test_the_error_does_not_repeat_what_the_pack_already_has(pack):
    (pack / "movement.yaml").unlink()
    (issue,) = refusals(pack)
    assert "movement:\n" in issue.message and "functions:\n" not in issue.message
    edit_yaml(pack / "functions.yaml", lambda d: d["functions"].update(functions=d["functions"]["functions"][1:]))
    (issue,) = refusals(pack)
    assert "this entry under functions.functions" in issue.message and "name: standard_move" in issue.message


def test_an_aspatial_pack_has_nothing_to_move(tmp_path):
    pack = copytree(ROOT / "configs/aspatial_test", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    assert compile_pack(pack).get_level("L0").transition_schedule.movement_program is None
    (pack / "functions.yaml").write_text(
        'functions: {version: "1.0", functions: [{name: f, parameters: {x: scalar}, returns: scalar, writes: [], body: [{return: "x"}]}]}\n'
    )
    attach(pack, "{commands: all, move: f, after_move: null}")
    assert codes(pack) == [ErrorCode.MOVEMENT_ASPATIAL]


def test_an_attached_function_cannot_ask_about_an_action_the_pack_lacks(pack):
    text = FUNCTIONS.replace('"move * 2.0"', '"where(acted(\\"JUMP\\"), move * 2.0, move)"')
    (pack / "functions.yaml").write_text(text)
    compile_pack(pack)  # Nothing attaches it.
    attach(pack, "{commands: all, move: hurry, after_move: null}")
    (issue,) = refused_at(pack, "functions.yaml", "JUMP")
    assert "this level has no action 'JUMP'" in issue.message and str(pack / "movement.yaml") in issue.message


def test_a_level_replaces_the_pack_default_whole(tmp_path):
    pack = copytree(ROOT / "configs/default_curriculum", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    (pack / "functions.yaml").write_text(
        FUNCTIONS.replace(
            "    - {name: number",
            '    - {name: drop, parameters: {move: vector}, returns: vector, writes: [], body: [{return: "move + vector(0.0, 1.0)"}]}\n'
            "    - {name: number",
        )
    )
    own = "levels/L1_full_observability/movement.yaml"
    attach(pack, "{commands: all, move: drop, after_move: null}", at=own)
    compiled = compile_pack(pack)
    first, second = compiled.get_level("L1_full_observability"), compiled.get_level("L2_partial_observability")
    assert first.transition_schedule.movement_program.altered_by == ("drop",)
    assert second.transition_schedule.movement_program.altered_by == ()
    assert first.movement_hash != second.movement_hash
    # Nothing fills in for an action the level's own declaration leaves out.
    attach(pack, "{commands: [UP], move: drop, after_move: null}", at=own)
    assert codes(pack) == [ErrorCode.MOVEMENT_COVERAGE]
    # One fault in the pack default is one error, however many levels inherit it.
    (pack / own).unlink()
    attach(pack, "{commands: all, move: glide, after_move: null}")
    assert codes(pack) == [ErrorCode.MOVEMENT_FUNCTION]
    (pack / "movement.yaml").unlink()
    attach(pack, "{commands: all, move: drop, after_move: null}", at=own)
    (issue,) = refusals(pack)
    assert issue.code == ErrorCode.MOVEMENT_MISSING and "L1_full_observability" not in issue.message
    assert "`movement` for L0_0_minimal, L0_5_dual_resource, L2_partial_observability, L3_temporal_mechanics" in issue.message


def _hashes(pack: Path) -> dict[str, str | None]:
    compiled = compile_pack(pack)
    level = compiled.get_level(LEVEL)
    return {
        "movement": level.movement_hash,
        "schedule": level.transition_graph_hash,
        "vfs": level.vfs_hash,
        "resume": compiled.resume_hash_for_level(LEVEL),
        "tokens": level.token_type_schema_hash,
        "layout": level.layout_hash,
        "actions": level.action_schema_hash,
    }


HELPED = FUNCTIONS.replace(
    "    - {name: hurry",
    '    - {name: twice, parameters: {v: vector}, returns: vector, writes: [], body: [{return: "v * 2.0"}]}\n    - {name: hurry',
).replace('"move * 2.0"', '"twice(move)"')


def test_only_what_the_functions_do_moves_a_hash(pack):
    (pack / "functions.yaml").write_text(HELPED)
    attach(pack, "{commands: all, move: hurry, after_move: landed}")
    before = _hashes(pack)
    # Another name, another file and another grouping run the same programs.
    renamed = HELPED.replace("hurry", "rush").replace("twice", "double").replace("standard_move", "plain")
    (pack / "functions.yaml").unlink()
    (pack / "physics").mkdir()
    (pack / "physics/moves.yaml").write_text("# A new home.\n\n" + renamed)
    attach(
        pack,
        f"{{commands: [{', '.join(ACTIONS[3:])}], move: rush, after_move: landed}}",
        f"{{commands: [{', '.join(ACTIONS[:3])}], move: rush, after_move: landed}}",
    )
    assert _hashes(pack) == before
    # Writing the helper out is the same arithmetic.
    (pack / "physics/moves.yaml").write_text(renamed.replace('"double(move)"', '"move * 2.0"'))
    assert _hashes(pack) == before
    (pack / "physics/moves.yaml").write_text(renamed.replace("v * 2.0", "v * 3.0"))
    after = _hashes(pack)
    assert {name for name in before if after[name] != before[name]} == {"movement", "schedule", "vfs", "resume"}


def test_an_attached_after_move_changes_the_level(pack):
    attach(pack, "{commands: all, move: standard_move, after_move: null}")
    before = _hashes(pack)
    attach(pack, "{commands: all, move: standard_move, after_move: landed}")
    after = _hashes(pack)
    assert {name for name in before if after[name] != before[name]} == {"movement", "schedule", "vfs", "resume"}


def test_actions_that_do_the_same_work_share_a_program(pack):
    text = FUNCTIONS.replace("    - {name: number", FUNCTIONS.splitlines()[4].replace("hurry", "rush") + "\n    - {name: number")
    (pack / "functions.yaml").write_text(text)
    attach(
        pack,
        "{commands: [UP, DOWN], move: hurry, after_move: null}",
        "{commands: [LEFT], move: rush, after_move: null}",
        f"{{commands: [{', '.join(ACTIONS[3:])}], move: standard_move, after_move: null}}",
    )
    program = compile_pack(pack).get_level(LEVEL).transition_schedule.movement_program
    assert len(program.move.programs) == 2
    assert program.move.program_of == (0, 0, 0, *(1,) * (len(ACTIONS) - 3))
    assert program.move.names[:3] == ("hurry", "hurry", "rush")


def test_fresh_cached_and_loaded_programs_are_equal(pack):
    (pack / "functions.yaml").write_text(HELPED)
    attach(pack, "{commands: all, move: hurry, after_move: landed}")
    fresh = UniverseCompiler().compile(pack, use_cache=True)
    cached = UniverseCompiler().compile(pack, use_cache=True)
    loaded = CompiledUniverse.from_dict(fresh.to_dict())
    want = fresh.get_level(LEVEL)
    for other in (cached, loaded):
        level = other.get_level(LEVEL)
        assert level.transition_schedule.movement_program == want.transition_schedule.movement_program
        assert level.transition_schedule.movement_program.move.names == want.transition_schedule.movement_program.move.names
        assert (level.movement_hash, level.vfs_hash) == (want.movement_hash, want.vfs_hash)
        assert other.resume_hash_for_level(LEVEL) == fresh.resume_hash_for_level(LEVEL)


def test_loading_checks_the_attachments_again(pack):
    attach(pack, "{commands: all, move: hurry, after_move: null}")
    payload = compile_pack(pack).to_dict()
    text = json.dumps(payload, default=str)
    assert '"hurry"' in text

    def corrupt(value):
        if isinstance(value, dict):
            return {key: ("glide" if key == "move" and item == "hurry" else corrupt(item)) for key, item in value.items()}
        return [corrupt(item) for item in value] if isinstance(value, list) else value

    with pytest.raises(ValueError, match="glide"):
        CompiledUniverse.from_dict(corrupt(payload))


def test_every_shipped_pack_with_space_declares_movement():
    for top in ("configs", "openspec/recovery/examples"):
        for path in (ROOT / top).rglob("*.y*ml"):
            if ".compiled" in path.parts:
                continue
            document = yaml.safe_load(path.read_text())
            if not isinstance(document, dict) or "stratum" not in document:
                continue
            spatial = document["stratum"]["substrate"]["type"] != "aspatial"
            families = {key for file in path.parent.glob("*.y*ml") for key in yaml.safe_load(file.read_text())}
            assert ("movement" in families) == spatial, path
