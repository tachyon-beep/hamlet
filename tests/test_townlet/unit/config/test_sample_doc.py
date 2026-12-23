"""The ``sample`` section of ``docs/config-schemas/effects.md`` lists the engine's own table, and its examples compile."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from tests.test_townlet.helpers.command_pack import compile_pack, member, write_command_pack
from townlet.world.distributions import DISTRIBUTIONS

DOC = Path(__file__).resolve().parents[4] / "docs" / "config-schemas" / "effects.md"
SECTION = DOC.read_text().split("\n### `sample` Command\n", 1)[1].split("\n### ", 1)[0]
#: The declared type of each documented target that is not a scalar.
TYPES = {"caught": "bool", "weather": "int"}


def test_the_table_lists_every_distribution_with_its_parameters_ranges_and_targets() -> None:
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in SECTION.splitlines() if line.startswith("| `")]
    assert [row[0].strip("`") for row in rows] == list(DISTRIBUTIONS)
    for (_, parameters, _, targets), distribution in zip(rows, DISTRIBUTIONS.values(), strict=True):
        assert set(re.findall(r"`(\w+)`", parameters)) == set(distribution.parameters)
        for domain in (*distribution.parameters.values(), distribution.joint):
            assert domain is None or domain.text.removeprefix("be ").removeprefix("have ").replace("than max", "than `max`") in parameters
        declared = ["scalar" if target == "float" else target for target in distribution.targets]
        assert re.findall(r"`(\w+)`", targets) == declared


def test_every_documented_example_compiles(tmp_path: Path) -> None:
    commands = [command for block in re.findall(r"```yaml\n(.*?)```", SECTION, flags=re.DOTALL) for command in yaml.safe_load(block)]
    assert {command["sample"] for command in commands if "sample" in command} == set(DISTRIBUTIONS)
    targets = dict.fromkeys(command["store_in"] for command in commands if "sample" in command)
    members = [member("skill", 0.5)]
    for name in targets:
        kind = TYPES.get(name, "scalar")
        members.append(member(name, {"bool": False, "int": 0, "scalar": 0.0}[kind], type=kind))
    compile_pack(write_command_pack(tmp_path, {"DRAW": commands}, members=members))
