"""Sampled behavioral checks of authored packs."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.execution_limits import declare_no_effects
from tests.test_townlet.helpers.group_declarations import agent_members, group
from tests.test_townlet.helpers.meter_variables import keep_pack_meters_text
from townlet.universe.__main__ import main
from townlet.universe.behavior_check import _bitwise, _matching_groups

FIXTURE = Path("configs/test/check_wait")


def _check(pack: Path, level: str, ticks: int, seed: int) -> int:
    return main(["check", str(pack), "--level", level, "--ticks", str(ticks), "--seed", str(seed)])


def test_check_finds_duplicate_wait_and_unreachable_terminal(capsys):
    assert _check(FIXTURE, "L0_check", 12, 7) == 1
    out = capsys.readouterr().out
    assert "Sampled level L0_check in 12 ticks from seed 7" in out
    assert "apply only to this sample" in out
    assert "Indistinguishable actions: WAIT, PAUSE in 12 ticks from seed 7" in out
    assert "Terminal never fired: impossible (not observed in 12 ticks from seed 7)" in out


def test_check_replays_across_terminated_and_truncated_episodes(capsys):
    """Random draws are keyed by episode: branching after a terminal or a time-limit restart must replay exactly."""
    from townlet.universe.behavior_check import check
    from townlet.universe.compiler import UniverseCompiler

    universe = UniverseCompiler().compile(Path("configs/test/terminal_goal"), use_cache=False)
    findings = check(universe, level_name="L0_goal", ticks=40, seed=1)  # time_limit is 10: several episodes
    assert findings.never_fired == ()  # both terminals fired, so replays crossed terminated episodes
    assert findings.indistinguishable == ()


def test_check_unreachable_terminal_is_advisory(tmp_path, capsys):
    pack = tmp_path / "single_wait"
    shutil.copytree(FIXTURE, pack)
    settings_path = pack / "levels/L0_check/level.yaml"
    settings_path.write_text(settings_path.read_text().replace("[WAIT, PAUSE]", "[WAIT]"))

    assert _check(pack, "L0_check", 12, 7) == 0
    out = capsys.readouterr().out
    assert "Indistinguishable actions:" not in out
    assert "Terminal never fired: impossible (not observed in 12 ticks from seed 7)" in out


def test_check_distinguishes_a_random_write_to_hidden_state(tmp_path, capsys):
    pack = tmp_path / "hidden_write"
    shutil.copytree(FIXTURE, pack)
    (pack / "variables.yaml").write_text(
        keep_pack_meters_text(
            pack,
            """
variables:
  version: '1.0'
  traits: {}
  declarations:
  - id: hidden
    readable_by: [engine]
    writable_by: [engine]
    scope: agent
    type: scalar
    lifetime: episode
    expression: null
    exposed_to: []
    initial_value: 0.0
    bounds: null
""",
        )
    )
    actions = pack / "actions.yaml"
    document = yaml.safe_load(actions.read_text())
    pause = next(action for action in document["actions"]["custom_actions"] if action["name"] == "PAUSE")
    pause["writes"] = [
        {
            "variable_id": "hidden",
            "expression": "hidden + uniform(1.0, 2.0)",
            "condition": None,
            "composition": "overwrite",
            "phase": "after_interactions",
            "priority": 0,
            "clamp": None,
            "telemetry_label": "hidden_write",
        }
    ]
    actions.write_text(yaml.safe_dump(document, sort_keys=False))

    assert _check(pack, "L0_check", 12, 7) == 0
    assert "No indistinguishable actions" in capsys.readouterr().out


def test_check_fixed_flagship_has_no_indistinguishable_actions(capsys):
    assert _check(Path("configs/default_curriculum"), "L1_full_observability", 12, 7) == 0
    out = capsys.readouterr().out
    assert "No indistinguishable actions in 12 ticks from seed 7" in out
    assert "Never legal: INTERACT (not observed in 12 ticks from seed 7)" in out


def test_partial_legality_does_not_merge_matching_pairs_into_a_chain():
    assert set(_matching_groups({(0, 1), (1, 2)})) == {(0, 1), (1, 2)}


def test_bitwise_comparison_distinguishes_signed_zero_in_strided_tensor():
    positive_zero = torch.tensor([[1.0, 0.0]])[:, 1]
    negative_zero = torch.tensor([[1.0, -0.0]])[:, 1]
    assert torch.equal(positive_zero, negative_zero)
    assert _bitwise(positive_zero) != _bitwise(negative_zero)


@pytest.mark.parametrize("flag, value", [("--seed", str(2**64)), ("--ticks", str(2**63))])
def test_check_rejects_unrepresentable_arguments_before_sampling(flag, value, capsys, monkeypatch):
    def refuse_sampling(*args, **kwargs):
        pytest.fail("invalid sampling arguments reached the engine")

    monkeypatch.setattr("townlet.universe.behavior_check.check", refuse_sampling)
    assert main(["check", str(FIXTURE), "--level", "L0_check", "--ticks", "1", "--seed", "7", flag, value]) == 1
    assert "[CLI_CHECK_ARGUMENT]" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["--level", "--ticks", "--seed"])
def test_check_requires_all_sampling_options(missing, capsys):
    argv = ["check", str(FIXTURE)]
    for option, value in (("--level", "L0_check"), ("--ticks", "12"), ("--seed", "7")):
        if option != missing:
            argv.extend((option, value))
    assert main(argv) == 2
    assert "[CLI_CHECK_ARGUMENT]" in capsys.readouterr().err


def _reporting_pack(tmp_path: Path) -> Path:
    """The check fixture plus one subject per report: a rule whose condition cannot hold, an unwritten
    variable, one held at its upper bound and observed over half its range, two `requires`
    (one that cannot hold, one that cannot fail) and an action writing one variable both ways."""
    pack = tmp_path / "reporting"
    shutil.copytree(FIXTURE, pack)
    variables = yaml.safe_load((pack / "groups.yaml").read_text())
    common = {
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
    }
    agent_members(variables).extend(
        [
            {"id": "hidden", **common, "exposed_to": [], "initial_value": 0.0, "bounds": None},
            {"id": "tally", **common, "exposed_to": [], "initial_value": 0.0, "bounds": None},
            {
                "id": "gauge",
                **common,
                "semantic_type": "custom",
                "exposed_to": ["agent"],
                "initial_value": 10.0,
                "bounds": [0.0, 10.0],
                "normalization": {"kind": "minmax", "clip": True, "min": 0.0, "max": 5.0},
            },
        ]
    )
    variables["groups"]["groups"].extend(group(name, "affordance", []) for name in ("Locked", "Open"))
    (pack / "groups.yaml").write_text(yaml.safe_dump(variables, sort_keys=False))
    rules = yaml.safe_load((pack / "levels/L0_check/rules.yaml").read_text())

    def conditioned_rule(rule_id: str, condition: str) -> dict:
        write = {
            "variable_id": "fuel",
            "expression": "0.0",
            "composition": "additive_delta",
            "condition": None,
            "clamp": None,
            "phase": None,
            "priority": None,
            "telemetry_label": None,
        }
        return {"id": rule_id, "priority": None, "phase": "tick", "condition": condition, "writes": [write]}

    rules["rules"]["rules"] += [conditioned_rule("never_rule", "fuel > 100.0"), conditioned_rule("held_rule", "fuel <= 10.0")]
    (pack / "levels/L0_check/rules.yaml").write_text(yaml.safe_dump(rules, sort_keys=False))
    actions = yaml.safe_load((pack / "actions.yaml").read_text())
    (pause,) = [action for action in actions["actions"]["custom_actions"] if action["name"] == "PAUSE"]
    pause["commands"] = [{"modify": "tally", "value": "tally + 1.0"}]
    pause["writes"] = [
        {
            "variable_id": "tally",
            "expression": "tally + 1.0",
            "condition": None,
            "composition": "overwrite",
            "phase": "after_interactions",
            "priority": 0,
            "clamp": None,
            "telemetry_label": "tally_write",
        }
    ]
    (pack / "actions.yaml").write_text(yaml.safe_dump(actions, sort_keys=False))

    def affordance(name: str, requires: str) -> dict:
        return {
            "name": name,
            "interaction_type": "instant",
            "available_when": "true",
            "requires": requires,
            "interactions": {"on_start": [{"modify": "hidden", "value": "hidden"}], "per_tick": [], "on_completion": []},
        }

    declare_no_effects(pack)
    affordances = {
        "affordances": {
            "version": "1.0",
            "traits": {},
            "affordances": [affordance("Locked", "fuel > 100.0"), affordance("Open", "fuel >= 0.0")],
        }
    }
    (pack / "levels/L0_check/affordances.yaml").write_text(yaml.safe_dump(affordances, sort_keys=False))
    settings_path = pack / "levels/L0_check/level.yaml"
    settings_path.write_text(settings_path.read_text().replace("enabled_affordances: []", "enabled_affordances: [Locked, Open]"))
    return pack


def test_check_reports_rules_variables_requires_and_observation_ranges(tmp_path, capsys):
    pack = _reporting_pack(tmp_path)
    _check(pack, "L0_check", 12, 7)
    out = capsys.readouterr().out
    sample = "in 12 ticks from seed 7"
    assert f"Rule condition never held: never_rule (not observed {sample})" in out
    assert "Rule condition never held: held_rule" not in out
    assert "Rule condition never held: tick_fuel" not in out  # unconditional
    assert f"Variable never changed: hidden (not observed {sample})" in out
    assert f"Variable never changed: gauge (not observed {sample})" in out
    assert "Variable never changed: fuel" not in out
    assert "Variable never changed: tally" not in out
    assert f"Variable sat on its upper bound 10 throughout: gauge ({sample})" in out
    assert "bound 0 throughout: fuel" not in out
    assert f"Requires never held: Locked (not observed {sample})" in out
    assert f"Requires never failed: Open (not observed {sample})" in out
    assert "Requires never evaluated:" not in out
    assert "Observation saturates inside declared bounds: gauge normalizes over [0, 5] with bounds [0, 10]" in out
    assert "Observation saturates inside declared bounds: fuel" not in out
    assert "Action targets one variable through both commands and writes: PAUSE -> tally" in out
    assert "Structure tokens: 0" in out


def test_check_reports_structure_tokens(capsys):
    assert _check(Path("configs/test/two_rooms"), "L1_two_rooms", 2, 0) in (0, 1)
    assert "Structure tokens: 2" in capsys.readouterr().out


def test_check_names_the_lethal_terminals_that_never_fired_on_l0_5():
    from townlet.universe.behavior_check import check
    from townlet.universe.compiler import UniverseCompiler

    universe = UniverseCompiler().compile(Path("configs/default_curriculum"), use_cache=False)
    program = universe.get_level("L0_5_dual_resource").terminal_program
    lethal = {program.entries[index].id for index in program.stops}
    assert lethal == {"energy_lethal_min", "health_lethal_min"}
    findings = check(universe, level_name="L0_5_dual_resource", ticks=3, seed=7)
    assert lethal <= set(findings.never_fired)


def test_check_reports_what_a_linear_mean_brain_cannot_bind(capsys, tmp_path):
    """A linear row encoder under mean reads sums; the report is read from the compiled level."""
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/token_transfer_a"), pack, ignore=shutil.ignore_patterns(".compiled"))
    brain = yaml.safe_load((pack / "brain.yaml").read_text())
    brain["brain"]["encoder"].update(row_encoder={"mode": "linear"}, slot_identity="none")
    (pack / "brain.yaml").write_text(yaml.safe_dump(brain, sort_keys=False))
    assert _check(pack, "L0_transfer", 2, 0) in (0, 1)
    out = capsys.readouterr().out
    assert (
        "Brain reads sums only: a linear row encoder under aggregator mean adds every present token's projected lanes together "
        "and divides by the number of present tokens of all types." in out
    )
    assert "On this level that merges up to 1 self, 2 affordance, 3 variable_element and 1 structure tokens." in out
    assert "Near-twins" not in out
    assert "Anonymous affordances" not in out


def test_check_reports_nothing_for_a_flat_brain(capsys):
    assert _check(Path("configs/test/two_rooms"), "L1_two_rooms", 2, 0) in (0, 1)
    out = capsys.readouterr().out
    assert "Brain reads sums only" not in out
    assert "Near-twins" not in out


def test_static_token_census_is_also_visible_before_sampling(tmp_path, capsys, caplog):
    pack = tmp_path / "large_census"
    shutil.copytree("configs/test/item_profile_rows", pack, ignore=shutil.ignore_patterns(".compiled"))
    items_path = pack / "items.yaml"
    items = yaml.safe_load(items_path.read_text())
    items["items"]["arena_capacity"] = 65
    items_path.write_text(yaml.safe_dump(items, sort_keys=False))

    assert main(["compile", str(pack)]) == 0
    compiled = capsys.readouterr()
    assert compiled.out.count("Token census advisory") == 1
    assert main(["inspect", str(pack), "--level", "L0_items"]) == 0
    assert capsys.readouterr().out.count("Token census advisory") == 1
    assert _check(pack, "L0_items", 1, 7) == 0
    checked = capsys.readouterr()
    assert checked.out.count("Token census advisory") == 1
    assert "item=65" in checked.out
    assert "Token census advisory" not in checked.err + caplog.text
