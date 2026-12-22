"""The observer's presentation surface: the bar roster from declarations, presentation opt-in.

`build_bar_roster` derives the bars the frontend draws from the compiled artifact: the
`presentation` declaration's meters in authored order, or, with none, every exposed, bounded,
stored agent-scope scalar. Each row is the variable's name, agent-state column and declared
bounds, with no variable singled out by name.

The compiler discovers the
`presentation` declaration by content, resolves its meter and affordance references in stage 5,
and carries the parsed config on the artifact as `CompiledUniverse.presentation`. The observer
reads the artifact; nothing re-opens a fixed filename. Absent → None (the honest default).
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import msgpack  # type: ignore[import-untyped]
import pytest

from townlet.demo.presentation import build_bar_roster, presentation_payload
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.vfs.schema import agent_state_roster
from townlet.world.expression.ast_nodes import BinaryOp, Constant, OperatorType, Variable

LEVEL = "L0_test"

# The declaration lives in `display.yaml`, not `presentation.yaml`: filenames are transport.
DECLARED = """
presentation:
  version: "1.0"
  meters:
    money:
      label: Money
      format: {kind: currency, symbol: "$", decimals: 0}
      color: "#fbbf24"
      critical_below: null
      critical_above: null
  affordances:
    EAT: {label: Eat, icon: "E", color: "#336699"}
"""


@pytest.fixture(scope="module")
def universe(test_config_pack_path: Path):
    return UniverseCompiler().compile(test_config_pack_path)


def _pack_with_presentation(src: Path, dst: Path, text: str) -> Path:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".compiled"))
    (dst / "display.yaml").write_text(text)
    return dst


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def test_bar_roster_without_presentation_is_every_exposed_bounded_agent_scalar(universe) -> None:
    level = universe.get_level(LEVEL)
    rows = build_bar_roster(universe, LEVEL)
    drawn = [v.id for v in level.vfs_variables if v.scope == "agent" and v.type == "scalar" and v.bounds is not None and v.exposed_to]
    assert [r["name"] for r in rows] == drawn
    assert drawn == ["energy", "health", "satiation", "hygiene", "money", "fitness", "mood", "social"]
    columns = {name: index for index, name in enumerate(agent_state_roster(level.vfs_variables))}
    assert [r["index"] for r in rows] == [columns[name] for name in drawn]
    money = next(r for r in rows if r["name"] == "money")
    assert money["bounds"] == {"min": 0.0, "max": 999999.0}
    energy = next(r for r in rows if r["name"] == "energy")
    assert energy["bounds"] == {"min": 0.0, "max": 1.0}


def test_bar_roster_rows_have_exactly_the_contract_keys(universe) -> None:
    """Lethality and cascade edges are not on the wire: a bar is a name, a column and bounds."""
    for row in build_bar_roster(universe, LEVEL):
        assert set(row) == {"name", "index", "bounds"}


def test_bar_roster_with_presentation_is_its_meters_in_authored_order(test_config_pack_path: Path, tmp_path: Path) -> None:
    text = """
presentation:
  version: "1.0"
  meters:
    money: {label: Money, format: {kind: currency, symbol: "$", decimals: 0}, color: "#fbbf24", critical_below: null, critical_above: null}
    energy: {label: Energy, format: {kind: plain, decimals: 2}, color: "#f59e0b", critical_below: null, critical_above: null}
  affordances: {}
"""
    compiled = _compile(_pack_with_presentation(test_config_pack_path, tmp_path / "pack", text))
    rows = build_bar_roster(compiled, LEVEL)
    assert [r["name"] for r in rows] == ["money", "energy"]
    columns = {name: index for index, name in enumerate(agent_state_roster(compiled.get_level(LEVEL).vfs_variables))}
    assert [r["index"] for r in rows] == [columns["money"], columns["energy"]]


def test_absent_presentation_is_the_honest_default(universe) -> None:
    assert universe.presentation is None
    assert presentation_payload(universe.presentation) is None


def test_declared_presentation_reaches_the_artifact_and_the_payload(test_config_pack_path: Path, tmp_path: Path) -> None:
    """The `pres` scratch pack — presentation declared in `display.yaml` — is read at runtime
    through the artifact, not through a filename."""
    compiled = _compile(_pack_with_presentation(test_config_pack_path, tmp_path / "pack", DECLARED))

    assert compiled.presentation is not None
    assert presentation_payload(compiled.presentation) == {
        "meters": {
            "money": {
                "label": "Money",
                "format": {"kind": "currency", "symbol": "$", "decimals": 0},
                "color": "#fbbf24",
                "critical_below": None,
                "critical_above": None,
            }
        },
        "affordances": {"EAT": {"label": "Eat", "icon": "E", "color": "#336699"}},
    }


def test_presentation_survives_the_artifact_round_trip(test_config_pack_path: Path, tmp_path: Path) -> None:
    compiled = _compile(_pack_with_presentation(test_config_pack_path, tmp_path / "pack", DECLARED))

    payload = msgpack.packb(compiled.to_dict(), use_bin_type=True)
    restored = CompiledUniverse.from_dict(msgpack.unpackb(payload, raw=False, strict_map_key=False))

    assert restored.presentation == compiled.presentation


def _single_refusal(pack: Path) -> CompilationError:
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    assert len(caught.value.issues) == 1, str(caught.value)
    return caught.value


def test_presentation_for_an_undeclared_meter_refuses_at_compile(test_config_pack_path: Path, tmp_path: Path) -> None:
    pack = _pack_with_presentation(
        test_config_pack_path,
        tmp_path / "pack",
        """
presentation:
  version: "1.0"
  meters:
    NO_SUCH_METER:
      label: Gold
      format: {kind: plain, decimals: 1}
      color: "#fbbf24"
      critical_below: null
      critical_above: null
  affordances: {}
""",
    )
    error = _single_refusal(pack)
    issue = error.issues[0]
    assert error.stage == "Stage 5: Resolve references"
    assert issue.code == ErrorCode.UAC_RES_PRESENTATION
    assert "NO_SUCH_METER" in issue.message
    # Located inside the offending entry (the source map marks a block-mapping value at its
    # first line), in the file the declaration was actually written in.
    assert issue.location is not None
    assert issue.location.startswith(f"{pack / 'display.yaml'}:")
    assert int(issue.location.rsplit(":", 1)[1]) in range(4, 8)


def test_presentation_for_an_undeclared_affordance_refuses_at_compile(test_config_pack_path: Path, tmp_path: Path) -> None:
    pack = _pack_with_presentation(
        test_config_pack_path,
        tmp_path / "pack",
        """
presentation:
  version: "1.0"
  meters: {}
  affordances:
    DANCE: {label: Dance, icon: "D", color: null}
""",
    )
    issue = _single_refusal(pack).issues[0]
    assert issue.code == ErrorCode.UAC_RES_PRESENTATION
    assert "DANCE" in issue.message
    assert issue.location == f"{pack / 'display.yaml'}:6"


def test_malformed_presentation_refuses_at_discovery(test_config_pack_path: Path, tmp_path: Path) -> None:
    """Bare document content cannot be admitted as a presentation declaration."""
    pack = _pack_with_presentation(test_config_pack_path, tmp_path / "pack", "version: '1.0'\nmeters: {}\n")
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    issue = caught.value.issues[0]
    assert issue.code == ErrorCode.DECLARATION_UNKNOWN
    assert issue.location == f"{pack / 'display.yaml'}:1"


def test_presentation_enters_no_semantic_hash(universe, test_config_pack_path: Path, tmp_path: Path) -> None:
    """The compiler carries presentation, but it is observer-only: compiling with and without the
    declaration yields identical behavioural provenance."""
    with_declaration = _compile(_pack_with_presentation(test_config_pack_path, tmp_path / "pack", DECLARED))
    assert with_declaration.presentation is not None
    for field in ("experiment_hash", "stratum_hash", "groups_hash", "actions_hash", "items_hash", "variables_hash", "pack_brain_hash"):
        assert getattr(with_declaration, field) == getattr(universe, field), field

    declared_level = with_declaration.get_level(LEVEL)
    universe_level = universe.get_level(LEVEL)
    for field in (
        "affordances_hash",
        "vfs_hash",
        "observation_schema_hash",
        "action_schema_hash",
        "transition_graph_hash",
        "drive_hash",
        "brain_hash",
    ):
        assert getattr(declared_level, field) == getattr(universe_level, field), field


@pytest.mark.parametrize(
    ("thresholds", "fragment"),
    [
        ("critical_below: -0.5, critical_above: null", "outside its declared bounds"),
        ("critical_below: null, critical_above: 1.5", "outside its declared bounds"),
        ("critical_below: 0.6, critical_above: 0.4", "every value would be critical"),
        ("critical_below: 0.5, critical_above: 0.5", "every value would be critical"),
    ],
)
def test_a_critical_threshold_the_value_cannot_cross_refuses_at_compile(
    test_config_pack_path: Path, tmp_path: Path, thresholds: str, fragment: str
) -> None:
    pack = _pack_with_presentation(
        test_config_pack_path,
        tmp_path / "pack",
        f"""
presentation:
  version: "1.0"
  meters:
    energy: {{label: Energy, format: {{kind: plain, decimals: 2}}, color: null, {thresholds}}}
  affordances: {{}}
""",
    )
    issue = _single_refusal(pack).issues[0]
    assert issue.code == ErrorCode.UAC_RES_PRESENTATION
    assert "energy" in issue.message and fragment in issue.message
    assert issue.location is not None and issue.location.startswith(f"{pack / 'display.yaml'}:")


def test_critical_thresholds_at_the_bounds_compile(test_config_pack_path: Path, tmp_path: Path) -> None:
    text = """
presentation:
  version: "1.0"
  meters:
    energy: {label: Energy, format: {kind: plain, decimals: 2}, color: null, critical_below: 0.0, critical_above: 1.0}
  affordances: {}
"""
    compiled = _compile(_pack_with_presentation(test_config_pack_path, tmp_path / "pack", text))
    assert compiled.presentation is not None
    assert compiled.presentation.meters["energy"].critical_above == 1.0


FLAGSHIP = Path(__file__).resolve().parents[4] / "configs" / "default_curriculum"
FLAGSHIP_LEVELS = (
    "L0_0_minimal",
    "L0_5_dual_resource",
    "L1_full_observability",
    "L2_partial_observability",
    "L3_temporal_mechanics",
)


def _floor_and_ceiling_terminals(level) -> tuple[set[str], set[str]]:
    """Variables some authored terminal ends at their declared floor / ceiling (``x <= low`` /
    ``x >= high``): the lethal bounds the viewer used to read from the deleted bars."""
    bounds = {variable.id: variable.bounds for variable in level.vfs_variables if variable.bounds is not None}
    floors: set[str] = set()
    ceilings: set[str] = set()
    for entry in level.terminal_program.entries:
        predicate = entry.predicate
        if not (isinstance(predicate, BinaryOp) and isinstance(predicate.left, Variable) and isinstance(predicate.right, Constant)):
            continue
        name = predicate.left.name
        if name not in bounds:
            continue
        low, high = bounds[name]
        if predicate.op == OperatorType.LTE and predicate.right.value == low:
            floors.add(name)
        if predicate.op == OperatorType.GTE and predicate.right.value == high:
            ceilings.add(name)
    return floors, ceilings


@pytest.mark.parametrize("level_name", FLAGSHIP_LEVELS)
def test_flagship_presentation_reproduces_the_former_viewer(level_name: str) -> None:
    """The flagship declares exactly what the viewer showed before presentation carried it.

    The former viewer drew every exposed, bounded agent scalar in declaration order, labelled it
    with the capitalised id, chose decimals from the range width (<= 1: 2, <= 100: 1, else 0),
    coloured it by value, and marked it critical within 20% of the range of a lethal bound.
    """
    universe = UniverseCompiler().compile(FLAGSHIP)
    level = universe.get_level(level_name)
    floors, ceilings = _floor_and_ceiling_terminals(level)
    assert floors == {"energy", "health"} and not ceilings

    former = [v for v in level.vfs_variables if v.scope == "agent" and v.type == "scalar" and v.bounds is not None and v.exposed_to]
    expected = {}
    for variable in former:
        low, high = variable.bounds
        span = high - low
        expected[variable.id] = {
            "label": variable.id[0].upper() + variable.id[1:],
            "format": {"kind": "plain", "decimals": 2 if span <= 1 else 1 if span <= 100 else 0},
            "color": None,
            "critical_below": low + 0.2 * span if variable.id in floors else None,
            "critical_above": high - 0.2 * span if variable.id in ceilings else None,
        }
    payload = presentation_payload(universe.presentation)
    assert payload is not None
    assert list(payload["meters"]) == [variable.id for variable in former]
    assert payload["meters"] == expected
    assert payload["affordances"] == {}
    assert [row["name"] for row in build_bar_roster(universe, level_name)] == [variable.id for variable in former]


def test_an_edited_presentation_is_not_served_stale_from_the_compile_cache(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Presentation enters no hash, but the compile cache keys on every discovered document."""
    pack = tmp_path / "pack"
    shutil.copytree(FLAGSHIP, pack, ignore=shutil.ignore_patterns(".compiled"))
    first = UniverseCompiler().compile(pack)
    assert first.presentation is not None and first.presentation.meters["energy"].critical_below == 0.2

    with caplog.at_level(logging.INFO, logger="townlet.universe.compiler"):
        caplog.clear()
        again = UniverseCompiler().compile(pack)
        assert "Loading compiled universe from cache" in caplog.text  # the cache path is exercised
        assert again.presentation == first.presentation

        path = pack / "presentation.yaml"
        path.write_text(path.read_text().replace("critical_below: 0.2", "critical_below: 0.35", 1))
        caplog.clear()
        edited = UniverseCompiler().compile(pack)
        # The artifact is content-addressed: the edit moves its name, so the old one is not read.
        assert "Loading compiled universe from cache" not in caplog.text
        assert "Parse" in caplog.text
    (artifact,) = (pack / ".compiled").glob("universe-*.msgpack")
    assert artifact == UniverseCompiler().cache_artifact_path(pack, edited.metadata.provenance_id)
    assert edited.metadata.provenance_id != first.metadata.provenance_id
    assert edited.presentation is not None
    assert edited.presentation.meters["energy"].critical_below == 0.35
    assert edited.presentation.meters["health"].critical_below == 0.2
