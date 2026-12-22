"""Exercise the expression changes through the public pack migrator."""

import shutil
from pathlib import Path

import pytest
import yaml

from scripts.migration_0_2_1 import migrate, migrate_4_to_5

CONFIGS = Path(__file__).resolve().parents[4] / "configs" / "test"


def _copy(pack: str, tmp_path: Path) -> Path:
    return shutil.copytree(CONFIGS / pack, tmp_path / "source", ignore=shutil.ignore_patterns(".compiled"))


def test_window_migration_resolves_linked_clock_and_nested_calls(tmp_path: Path) -> None:
    src = _copy("meters_fixtures/hours_exposed", tmp_path)
    variables = src / "variables.yaml"
    data = yaml.safe_load(variables.read_bytes())
    for var in data["variables"]["declarations"]:
        if var["id"] == "day_phase":
            var["normalization"]["period"] = 30
        if var["id"] == "work_open":
            var["expression"] = "where(time_in_window(day_phase, min(8, 9), 17, 30.0), 1.0, 0.0)"
            var["description"] = "time_in_window(day_phase, 9, 17, 24)"
    variables.write_text(yaml.safe_dump(data, sort_keys=False))
    path = Path("levels/L0/affordances.yaml")
    text = (src / path).read_text()
    (src / path).write_text(text.replace("day_phase, 9, 17)", "day_phase, 9, 17, 30)"))
    dst = tmp_path / "converted"
    migrate(src, dst)
    final = yaml.safe_load((dst / "variables.yaml").read_bytes())["variables"]["declarations"]
    opened = next(d for d in final if d["id"] == "work_open")
    assert opened["expression"] == "where(time_in_window(day_phase, min(8, 9), 17), 1.0, 0.0)"
    assert opened["description"] == "time_in_window(day_phase, 9, 17, 24)"
    assert (dst / path).read_text().count("time_in_window(day_phase, 9, 17)") == 2
    assert "17, 30.0)" in variables.read_text()


@pytest.mark.parametrize("period", ["12", "tick", "true", "tick +"])
def test_migration_wont_silently_change_a_window_period(tmp_path: Path, period: str) -> None:
    src = _copy("action_masking", tmp_path)
    path = src / "levels/L0_masking/affordances.yaml"
    anchor = "time_in_window(tick, 8, 18"
    path.write_text(path.read_text().replace(anchor + ")", anchor + f", {period})"))
    dest = tmp_path / "converted"
    with pytest.raises(ValueError, match=r"(?s)affordances\.yaml.*day_length"):
        migrate(src, dest)
    assert not dest.exists()


def test_old_reduction_and_noise_calls_retain_types_and_strings(tmp_path: Path) -> None:
    src = _copy("check_wait", tmp_path)
    file = src / "levels/L0_check/rules.yaml"
    # These snippets exercise migration, not semantic validation of the targets.
    expressions = [
        "sum_agents(fuel)",
        "min_agents(where(fuel > 0, 1, 0))",
        "mean_agents(fuel)",
        "any_agents(fuel > 0) or all_agents(fuel < 4)",
        'completed("sum_agents(fuel)")',
        "simplex_noise(1.0, 2.0, 3)",
    ]
    prefix = file.read_text().split("    writes:", 1)[0]
    file.write_text(
        prefix
        + "    writes:\n"
        + "".join(
            f"    - variable_id: fuel\n      expression: {v}  # keep\n      composition: additive_delta\n"
            "      condition: null\n      clamp: null\n      effect: null\n"
            for v in expressions
        )
    )
    dest = tmp_path / "output"
    migrate(src, dest)
    modified = (dest / file.relative_to(src)).read_text()
    assert modified.count("# keep") == len(expressions)
    assert [r["expression"] for r in yaml.safe_load(modified)["rules"]["rules"][0]["writes"]] == [
        "sum_over(fuel, where: true, empty: 0.0)",
        "min_over(where(fuel > 0, 1, 0), where: true, empty: 0)",
        "mean_over(fuel, where: true, empty: 0.0)",
        "any_over(fuel > 0, where: true, empty: false) or all_over(fuel < 4, where: true, empty: true)",
        expressions[4],
        "perlin_noise(1.0, 2.0, 3)",
    ]
    migrate(dest, tmp_path / "again")
    assert (tmp_path / "again" / file.relative_to(src)).read_bytes() == modified.encode()


def test_matching_period_requires_an_active_clock_before_publication(tmp_path: Path) -> None:
    src = _copy("action_masking", tmp_path)
    stratum = src / "stratum.yaml"
    stratum.write_text(stratum.read_text().replace("temporal_support: enabled", "temporal_support: disabled"))
    path = src / "levels/L0_masking/affordances.yaml"
    path.write_text(path.read_text().replace("tick, 8, 18)", "tick, 8, 18, 24)"))
    with pytest.raises(ValueError, match=r"affordances.yaml:\d+: .*active clock.*L0_masking"):
        migrate(src, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_window_in_a_pack_default_checks_only_inheriting_levels(tmp_path: Path) -> None:
    src = _copy("check_wait", tmp_path)
    stratum = src / "stratum.yaml"
    stratum.write_text(stratum.read_text().replace("temporal_support: disabled", "temporal_support: enabled"))
    level = src / "levels/L0_check"
    local = level / "terminals.yaml"
    shared = src / "terminals.yaml"
    local.rename(shared)
    shared.write_text(shared.read_text().replace("fuel < 0.0", "'time_in_window(tick, 5, 17, 24)'"))
    settings = level / "level.yaml"
    settings.write_text(
        settings.read_text().replace("active_temporal: false", "active_temporal: true").replace("day_length: null", "day_length: 24")
    )
    other = shutil.copytree(level, src / "levels/L1_short")
    (other / "level.yaml").write_text(settings.read_text().replace("day_length: 24", "day_length: 18"))
    with pytest.raises(ValueError, match="day_length 18.*L1_short"):
        migrate(src, tmp_path / "output")
    (other / "terminals.yaml").write_text(shared.read_text().replace("17, 24", "17, 18"))
    migrate(src, tmp_path / "output")
    for file in (shared, other / "terminals.yaml"):
        assert "time_in_window(tick, 5, 17)" in (tmp_path / "output" / file.relative_to(src)).read_text()


def test_noise_nested_in_command_operands_and_block_scalars(tmp_path: Path) -> None:
    src = _copy("check_wait", tmp_path)
    file = src / "actions.yaml"
    file.write_text(
        "actions:\n  custom_actions:\n  - commands:\n"
        "    - sample: categorical\n      params:\n        probs: ['simplex_noise(1.0)', 0.5]\n"
        "    - if: >-\n        simplex_noise(1.0) > 0.0\n"
        "      then: [{let: a, value: 'simplex_noise(0.75)'}]\n"
        '    - {sample: normal, params: {mean: "si\\u006dplex_noise(0.5)", std: 1.0}}\n'
    )
    migrate(src, tmp_path / "output")
    data = yaml.safe_load((tmp_path / "output/actions.yaml").read_text())["actions"]["custom_actions"][0]["commands"]
    assert data[0]["params"]["probs"] == ["perlin_noise(1.0)", 0.5]
    assert data[1]["if"] == "perlin_noise(1.0) > 0.0"
    assert data[1]["then"][0]["value"] == "perlin_noise(0.75)"
    assert data[2]["params"]["mean"] == "perlin_noise(0.5)"


def test_a_trait_named_value_keeps_the_original_affordance_member(tmp_path: Path) -> None:
    from townlet.universe.compiler import UniverseCompiler
    from townlet.universe.errors import CompilationError

    src = _copy("action_masking", tmp_path)
    for path in src.rglob("*.yaml"):
        path.write_text(path.read_text().replace("Bed", "simplex_noise(1.0)").replace("Hospital", "perlin_noise(1.0)"))
    path = Path("levels/L0_masking/affordances.yaml")
    file = src / path
    file.write_text(file.read_text().replace("traits: {}", "traits: {value: ['simplex_noise(1.0)']}"))
    dest = tmp_path / "converted"
    migrate(src, dest)
    assert yaml.safe_load((dest / path).read_bytes())["affordances"]["traits"]["value"] == ["simplex_noise(1.0)"]
    # These deliberately expression-shaped names are now invalid group identifiers.
    # Confirm the compiler sees the original literal.
    with pytest.raises(CompilationError, match=r"Group name 'simplex_noise\(1\.0\)' must be an expression identifier"):
        UniverseCompiler().compile(dest, use_cache=False, write_cache=False)


def test_shared_alias_cannot_rewrite_a_description(tmp_path: Path) -> None:
    src = _copy("check_wait", tmp_path)
    path = src / "actions.yaml"
    path.write_text(
        path.read_text().replace('when: "true"\n    description: Wait', 'description: &note "simplex_noise(1.0) > 0.0"\n    when: *note')
    )
    with pytest.raises(ValueError, match="actions.yaml.*alias"):
        migrate(src, tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("legacy", ["sum_agents(energy)", "where(time_in_window(tick, 9, 17, 24), 1.0, 0.0)"])
def test_clock_resolution_sees_the_migrated_temporal_expressions(tmp_path: Path, legacy: str) -> None:
    from townlet.universe.compiler import UniverseCompiler

    src = _copy("meters_fixtures/hours_exposed", tmp_path)
    path = src / "variables.yaml"
    data = yaml.safe_load(path.read_bytes())
    declarations = data["variables"]["declarations"]
    phase = next(var for var in declarations if var["id"] == "day_phase")
    # The ambient tick is an integer. Both migrated expressions produce floating-point signals.
    declarations.append(
        dict(
            phase, id="signal", type="scalar", initial_value=0.0, expression=legacy, normalization={"kind": "cyclical_sin_cos", "period": 8}
        )
    )
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    gates = src / "levels/L0/affordances.yaml"
    gates.write_text(gates.read_text().replace("day_phase, 9, 17)", "day_phase, 9, 17, 24)"))
    dest = tmp_path / "converted"
    migrate(src, dest)
    UniverseCompiler().compile(dest, use_cache=False, write_cache=False)


@pytest.mark.parametrize("item_name", ["energy", "agent_id"])
def test_item_profile_names_cannot_shadow_agent_reduction_types(tmp_path: Path, item_name: str) -> None:
    from tests.test_townlet.helpers import agent_reductions as agents
    from townlet.universe.compiler import UniverseCompiler

    src = _copy("items_smoke", tmp_path)
    path = src / "variables.yaml"
    data = yaml.safe_load(path.read_bytes())
    groups = src / "groups.yaml"
    roster = yaml.safe_load(groups.read_bytes())
    apple = next(group for group in roster["groups"]["groups"] if group["name"] == "apple")
    member = agents.var(item_name, "item", "bool", False)
    member.pop("scope", None)
    apple["members"].append(member)
    agents.dump(groups, roster)
    total = agents.var("total", "global", "scalar", 0.0, expression="sum_agents(energy)")
    total.pop("scope", None)
    data["variables"]["declarations"].append(total)
    agents.dump(path, data)
    dest = tmp_path / "converted"
    migrate(src, dest)
    assert "sum_over(energy, where: true, empty: 0.0)" in (dest / path.name).read_text()
    UniverseCompiler().compile(dest, use_cache=False, write_cache=False)


def test_migrated_nested_reductions_execute_per_world(tmp_path: Path) -> None:
    from tests.test_townlet.helpers import agent_reductions as agents
    from townlet.universe.compiler import UniverseCompiler

    # The expression pass must also work after a separate schema conversion.
    skeleton = agents.build(tmp_path / "source", reductions=False)
    src = tmp_path / "with-groups"
    migrate_4_to_5(skeleton, src)
    path = src / "variables.yaml"
    data = yaml.safe_load(path.read_bytes())
    for name, expr in {
        "deviation": "max_agents(energy - mean_agents(energy))",
        "count_flags": "sum_agents(where(flag, 1, 0))",
        "terrain": "min_agents(simplex_noise(energy, 0.75, 13))",
    }.items():
        row = agents.var(name, "global", "scalar", 0.0, expression=expr)
        row.pop("scope", None)
        data["variables"]["declarations"].append(row)
    agents.dump(path, data)
    dest = tmp_path / "converted"
    migrate(src, dest)
    universe = UniverseCompiler().compile(dest, use_cache=False, write_cache=False)
    frames = agents.run(universe, "A", steps=5)
    assert frames[-1]["var:count_flags"].flatten().tolist() == [1.0, 0.0, 0.0, 0.0]
    for frame in frames:
        assert frame["var:deviation"].count_nonzero().item() == 0
        assert frame["var:terrain"].isfinite().all()


def test_rewriting_a_quoted_expression_preserves_escaped_unicode(tmp_path: Path) -> None:
    src = _copy("action_masking", tmp_path)
    path = src / "combined.yaml"
    path.write_text(r"""actions: {custom_actions: [{when: "simplex_noise(1.0) > 0 and completed('x\Ny🍎')"}]}""" + "\n")
    expected = yaml.safe_load(path.read_text())["actions"]["custom_actions"][0]["when"].replace("simplex_noise", "perlin_noise")
    dest = tmp_path / "converted"
    migrate(src, dest)
    converted = yaml.safe_load((dest / path.name).read_text())["actions"]["custom_actions"][0]
    assert converted["when"] == expected
