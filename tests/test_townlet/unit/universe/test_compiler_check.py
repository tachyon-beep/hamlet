"""Sampled behavioral checks of authored packs."""

import shutil
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.meter_variables import keep_pack_meters_text
from townlet.universe.__main__ import main
from townlet.universe.behavior_check import _bitwise, _matching_groups

FIXTURE = Path("configs/test/check_wait")


def _check(pack: Path, level: str, ticks: int, seed: int) -> int:
    return main(["check", str(pack), "--level", level, "--ticks", str(ticks), "--seed", str(seed)])


def test_check_finds_duplicate_wait_and_unreachable_terminal(capsys):
    assert _check(FIXTURE, "L0_check", 12, 7) == 1
    out = capsys.readouterr().out
    assert "Indistinguishable actions: WAIT, PAUSE in 12 ticks from seed 7" in out
    assert "Terminal never fired: impossible (not observed in 12 ticks from seed 7)" in out


def test_check_replays_across_terminated_and_truncated_episodes(capsys):
    """Random draws are keyed by episode: branching after a terminal or a time-limit restart must replay exactly."""
    from townlet.universe.behavior_check import check
    from townlet.universe.compiler import UniverseCompiler

    universe = UniverseCompiler().compile(Path("configs/test/terminal_goal"), primary_level="L0_goal", use_cache=False)
    findings = check(universe, level_name="L0_goal", ticks=40, seed=1)  # time_limit is 10: several episodes
    assert findings.never_fired == ()  # both terminals fired, so replays crossed terminated episodes
    assert findings.indistinguishable == ()


def test_check_unreachable_terminal_is_advisory(tmp_path, capsys):
    pack = tmp_path / "single_wait"
    shutil.copytree(FIXTURE, pack)
    curriculum = pack / "levels/L0_check/curriculum.yaml"
    curriculum.write_text(curriculum.read_text().replace("[WAIT, PAUSE]", "[WAIT]"))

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
  item_profiles: []
  declarations:
  - id: hidden
    readable_by: [engine]
    writable_by: [engine]
    scope: agent
    type: scalar
    lifetime: episode
    semantic_type: custom
    exposed_to: []
    initial_value: 0.0
    bounds: null
""",
        )
    )
    actions = pack / "actions.yaml"
    actions.write_text(
        actions.read_text().replace(
            "    description: Another way to wait",
            """    description: Write only to hidden state
    writes:
    - variable_id: hidden
      expression: hidden + uniform(1.0, 2.0)
      condition: null
      composition: overwrite
      phase: after_interactions
      priority: 0
      clamp: null
      telemetry_label: hidden_write""",
        )
    )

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


@pytest.mark.parametrize("missing", ["--level", "--ticks", "--seed"])
def test_check_requires_all_sampling_options(missing, capsys):
    argv = ["check", str(FIXTURE)]
    for option, value in (("--level", "L0_check"), ("--ticks", "12"), ("--seed", "7")):
        if option != missing:
            argv.extend((option, value))
    assert main(argv) == 2
    assert "[CLI_CHECK_ARGUMENT]" in capsys.readouterr().err
