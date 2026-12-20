"""The compiled reward program on live worlds: isolation, refusals, the Delirium weights and the artifact.

``configs/test/terminal_goal`` authors a step term (``alive``) and two terminal terms (``goal``
pays ``1.0 + 0.25 * fuel``, ``out_of_fuel`` pays ``-1.0``). No shipped drive authors a
potential, so the tests that need one author it in a copy of the pack, where the compiler binds
the level learner's gamma.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.environment.reward_ledger import NonFiniteRewardError
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.expressions import level_namespace
from townlet.universe.compilers.rewards import CompiledRewards, RewardTerm
from townlet.universe.declarations import DeclarationStore
from townlet.universe.parsed_pack import ParsedPack
from townlet.vfs.namespace import REWARD_TERM
from townlet.world.expression.checked import Origin, check_expr

PACK = Path("configs/test/terminal_goal")
LEVEL = "L0_goal"
WORLDS = ("zero", "one", "two")


@pytest.fixture(scope="module")
def universe() -> CompiledUniverse:
    return UniverseCompiler().compile(PACK, use_cache=False)


def _term(term_id: str, text: str) -> RewardTerm:
    """An unconditional step shaping term, checked in the level namespace and injected into its compiled program."""
    namespace = level_namespace(ParsedPack.from_declarations(DeclarationStore.discover(PACK)), LEVEL)
    expr = check_expr(text, Origin(PACK, 1, 1, f"test:{term_id}"), REWARD_TERM, namespace)
    return RewardTerm(term_id, "shaping", "step", "continuing", None, None, expr, None, False)


def _potential_pack(root: Path, phi: str, *, gamma: float | None = None, lethal: bool = False) -> CompiledUniverse:
    """A copy of the pack whose drive authors the potential ``phi``, optionally under a learner discounting by ``gamma``.

    With ``lethal`` the out_of_fuel terminal and its term are replaced by the lethal terminal
    ``fuel_lethal_min``, authored first with a 0.0 term as a pack writes a lethal bound, which ends
    a world that runs out of fuel instead."""
    pack = shutil.copytree(PACK, root / "terminal_goal", ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels" / LEVEL
    _edit(level / "drive.yaml", lambda drive: drive["drive"]["shaping"].append({"id": "phi", "kind": "potential", "value": phi}))
    if gamma is not None:
        _edit(level / "learner.yaml", lambda learner: learner["learner"]["algorithm"].update(gamma=gamma))
    if lethal:
        lethal = {"id": "fuel_lethal_min", "when": "fuel <= 0.0"}
        _edit(
            level / "terminals.yaml",
            lambda terminals: terminals["terminals"].update(
                conditions=[lethal, *terminals["terminals"]["conditions"][:-1]], stops=["fuel_lethal_min", "goal"]
            ),
        )
        pay = {
            "weight": "1.0",
            "id": "fuel_lethal_min_pay",
            "kind": "terminal",
            "terminal": "fuel_lethal_min",
            "when": "true",
            "value": "0.0",
        }
        _edit(
            level / "drive.yaml",
            lambda drive: drive["drive"].update(
                extrinsic=[t for t in drive["drive"]["extrinsic"] if t.get("terminal") != "out_of_fuel"] + [pay]
            ),
        )
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


def _start(universe: CompiledUniverse, program: CompiledRewards):
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=WORLDS)
    env._reward_calculator.install(program)
    return env, step


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.uint8)


def test_every_term_kind_is_world_local(tmp_path):
    """World-0 differential (S1) over a drive with step, terminal and potential terms."""
    universe = _potential_pack(tmp_path, "0.5 * progress", gamma=0.9)
    program = universe.get_level(LEVEL).reward_program
    assert {term.kind for term in program.terms} == {"step", "terminal", "potential"}
    assert program.gamma == universe.get_level(LEVEL).learner.algorithm.gamma == 0.9
    treatment, advance = start_vector_action_episode(universe, level=LEVEL, worlds=WORLDS)
    control, wait = start_vector_action_episode(universe, level=LEVEL, worlds=WORLDS)
    ids = treatment.action_ids
    shaping = []
    for tick in range(4):
        a = advance(torch.tensor([ids["ADVANCE"], ids["WAIT"], ids["WAIT"]]))
        b = wait(torch.full((3,), ids["WAIT"]))
        assert torch.equal(_bits(a.rewards[1:]), _bits(b.rewards[1:])), tick
        for key, value in a.info["reward_components"].items():
            assert torch.equal(_bits(value[1:]), _bits(b.info["reward_components"][key][1:])), (tick, key)
        assert torch.equal(_bits(a.info["intrinsic_weight"][1:]), _bits(b.info["intrinsic_weight"][1:])), tick
        shaping.append(a.info["reward_components"]["shaping"][0].item())
        if tick == 2:
            # World 0 reaches the goal: its terminal term pays, its step term does not.
            assert a.info["terminal"].tolist() == [0, -1, -1]
            fuel = treatment.vfs_registry.agent_state()[0, treatment.vfs_registry.agent_state_columns["fuel"]].item()
            assert a.info["reward_components"]["extrinsic"][0].item() == pytest.approx(1.0 + 0.25 * fuel)
    # The potential pays gamma * Phi(s') - Phi(s) to the acting world: progress 0 -> 1, 1 -> 2, then the
    # goal step zeroes Phi(s'); once ended on entry the world is paid nothing.
    assert shaping[:2] == pytest.approx([0.9 * 0.5 - 0.0, 0.9 * 1.0 - 0.5])
    assert shaping[2] == pytest.approx(0.0 - 1.0)
    assert shaping[3] == 0.0


def test_nonfinite_term_is_named(universe):
    authored = universe.get_level(LEVEL).reward_program
    program = replace(authored, terms=(*authored.terms, _term("overflowing", "3.0e38 * (10.0 + progress)")))
    env, step = _start(universe, program)
    with pytest.raises(
        NonFiniteRewardError, match=r"Level 'L0_goal' drive term 'overflowing' lane 0: drive:overflowing:value is outside its domain"
    ):
        step(torch.full((3,), env.action_ids["WAIT"]))


def test_domain_error_on_a_live_world_is_a_named_nonfinite_reward(universe):
    authored = universe.get_level(LEVEL).reward_program
    program = replace(authored, terms=(*authored.terms, _term("undefined", "phase_sin(1.0, progress)")))
    env, step = _start(universe, program)
    with pytest.raises(NonFiniteRewardError, match=r"drive term 'undefined' lane 0: .*outside its domain") as excinfo:
        step(torch.full((3,), env.action_ids["WAIT"]))
    assert type(excinfo.value.__cause__).__name__ == "ExpressionDomainError"


@pytest.mark.parametrize(("level", "weight"), [("L0_5_dual_resource", 0.0), ("L0_0_minimal", 1.0)])
def test_delirium_intrinsic_weight_at_low_energy(level, weight):
    """L0_5 suppresses curiosity below 0.2 energy; L0_0 never does."""
    curriculum = UniverseCompiler().compile(Path("configs/default_curriculum"))
    env, step = start_vector_action_episode(curriculum, level=level, worlds=("delirium",))
    env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]] = 0.1
    calculator = env._reward_calculator
    runtime = calculator._runtime
    assert runtime.program.intrinsic == "curiosity"
    zero = torch.zeros(1)
    result = runtime.apply(
        calculator._context(runtime.reads, positions=runtime.uses_positions, interactions=True),
        draws=env._vfs_draws,
        winner=torch.full((1,), -1, dtype=torch.long),
        active=torch.ones(1, dtype=torch.bool),
        phi_entry=None,
        intrinsic_raw=zero,
        runtime_intrinsic_scale=zero.clone(),
    )
    assert result.intrinsic_weight.tolist() == [weight]


def test_delirium_pair_stays_authored_and_contrasting():
    """The lesson is a one-file swap: each level authors its own drive, and they differ in the three knobs."""
    curriculum = UniverseCompiler().compile(Path("configs/default_curriculum"))
    bug, fix = (curriculum.get_level(name) for name in ("L0_0_minimal", "L0_5_dual_resource"))
    for name in ("L0_0_minimal", "L0_5_dual_resource"):
        assert Path(f"configs/default_curriculum/levels/{name}/drive.yaml").is_file()
    assert bug.learner.intrinsic.strategy == fix.learner.intrinsic.strategy == "adaptive_rnd"
    assert (bug.learner.intrinsic.base_weight, fix.learner.intrinsic.base_weight) == (0.5, 0.1)
    assert bug.learner.intrinsic.weight == "1.0"
    assert fix.learner.intrinsic.weight == "where(energy >= 0.2, 1.0, 0.0)"
    # Both pay a lethal ending nothing.
    lethal = [("terminal", "energy_lethal_min", "0.0"), ("terminal", "health_lethal_min", "0.0")]
    assert [(term.kind, getattr(term, "terminal", None), term.value) for term in bug.drive.extrinsic] == [
        ("step", None, "1.0 * energy * health"),
        *lethal,
    ]
    assert [(term.kind, getattr(term, "terminal", None), term.value) for term in fix.drive.extrinsic] == [
        ("step", None, "0.01 + 0.5 * energy + 0.5 * health"),
        *lethal,
    ]
    # The bug side's unit weight folds away; the fix side keeps its crisis expression.
    assert bug.reward_program.weight is None
    assert fix.reward_program.weight is not None and fix.reward_program.weight.origin.pointer.endswith("learner:intrinsic.weight")


def test_reward_program_is_relowered_on_load(universe):
    data = universe.to_dict()
    loaded = CompiledUniverse.from_dict(data)
    for name in universe.available_levels:
        assert loaded.get_level(name).reward_program.to_plain() == universe.get_level(name).reward_program.to_plain()
    forged = universe.to_dict()
    forged["all_levels"][LEVEL]["reward_program"]["terms"][1]["id"] = "forged"
    with pytest.raises(ValueError, match="reward_program"):
        CompiledUniverse.from_dict(forged)


def test_reward_program_gamma_is_checked_against_the_stored_learner(tmp_path):
    """The re-lowering on load binds gamma from the artifact's own learner: a forged gamma on either side refuses."""
    universe = _potential_pack(tmp_path, PHI, gamma=0.9)
    assert CompiledUniverse.from_dict(universe.to_dict()).get_level(LEVEL).reward_program.gamma == 0.9
    forged = universe.to_dict()
    assert forged["all_levels"][LEVEL]["reward_program"]["gamma"] == 0.9
    forged["all_levels"][LEVEL]["reward_program"]["gamma"] = 0.99
    with pytest.raises(ValueError, match="reward_program.gamma"):
        CompiledUniverse.from_dict(forged)
    forged = universe.to_dict()
    learner = _stored_learner(forged)
    assert learner["algorithm"]["gamma"] == 0.9
    learner["algorithm"]["gamma"] = 0.5
    with pytest.raises(ValueError, match="reward_program.gamma"):
        CompiledUniverse.from_dict(forged)


def _stored_learner(payload: dict) -> dict:
    """The level learner declaration as the artifact stores it."""
    found = []

    def visit(node, path):
        if isinstance(node, dict):
            if isinstance(node.get("algorithm"), dict) and "gamma" in node["algorithm"]:
                found.append(node)
            for key, value in node.items():
                visit(value, (*path, key))
        elif isinstance(node, list):
            for value in node:
                visit(value, path)

    visit(payload["all_levels"][LEVEL], ())
    assert len(found) == 1, found
    return found[0]


# -- potential terms -----------------------------------------------------------------------
# No shipped drive authors a potential, so the probe never exercises one. These tests author
# Phi = fuel + 0.5 * progress in a copy of the pack, under its learner's gamma (0.99). Every
# step changes Phi: fuel depletes by 1 per tick and ADVANCE adds 1 to progress.

PHI = "fuel + 0.5 * progress"


def _phi(env) -> torch.Tensor:
    """Phi over the env's current state, with the evaluator's own float32 operations."""
    fuel = env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["fuel"]].clone()
    progress = env.vfs_registry.get("progress", reader="engine").clone()
    return fuel + torch.tensor(0.5).reshape(1) * progress


def _potential_steps(universe: CompiledUniverse, schedule: list[list[str]]):
    """Per tick: (active on entry, terminal winners, Phi(s), Phi(s'), the shaping ledger paid)."""
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=WORLDS)
    ticks = []
    for names in schedule:
        active = ~env.dones.clone()
        entry = _phi(env)
        result = step(torch.tensor([env.action_ids[name] for name in names]))
        ticks.append((active, result.info["terminal"].clone(), entry, _phi(env), result.info["reward_components"]["shaping"]))
    return ticks


def test_potential_pays_gamma_phi_successor_minus_phi_entry(tmp_path):
    """Each live, non-ending world pays exactly gamma * Phi(s') - Phi(s), Phi(s) read at step entry."""
    universe = _potential_pack(tmp_path, PHI)
    gamma = universe.get_level(LEVEL).reward_program.gamma
    assert gamma == 0.99
    schedule = [["ADVANCE", "WAIT", "WAIT"]] * 2
    for active, winner, entry, successor, paid in _potential_steps(universe, schedule):
        assert active.all() and (winner < 0).all()
        expected = gamma * successor - entry
        assert torch.equal(paid, expected.double())
        # Read at the successor instead, Phi(s) would pay a different number on every world.
        assert not torch.isclose(paid, (gamma * successor - successor).double()).any()


@pytest.mark.parametrize("lethal", [False, True])
def test_potential_pays_minus_phi_entry_when_a_terminal_fires(tmp_path, lethal):
    """On the ending step a world pays exactly -Phi(s): Phi(s') of an ended world is 0.

    Without ``lethal`` the authored terminals fire (goal on world 0 at tick 2, out_of_fuel on
    worlds 1 and 2 at tick 3). With it, out_of_fuel is replaced by the lethal terminal
    ``fuel_lethal_min``, which fires instead and pays its 0.0 term, so the step's shaping is -Phi(s)."""
    universe = _potential_pack(tmp_path, PHI, lethal=lethal)
    entries = universe.get_level(LEVEL).terminal_program.to_plain()["conditions"]
    fuel = "fuel_lethal_min" if lethal else "out_of_fuel"
    assert [entry["id"] for entry in entries] == (["fuel_lethal_min", "goal"] if lethal else ["goal", "out_of_fuel"])
    goal_index, fuel_index = (next(i for i, entry in enumerate(entries) if entry["id"] == name) for name in ("goal", fuel))
    ticks = _potential_steps(universe, [["ADVANCE", "WAIT", "WAIT"]] * 4)
    active, winner, entry, _, paid = ticks[2]
    assert winner.tolist() == [goal_index, -1, -1]
    assert paid[0].item() == -entry[0].item() != 0.0
    active, winner, entry, _, paid = ticks[3]
    assert winner.tolist() == [-1, fuel_index, fuel_index]  # world 0 ended last tick; the fuel terminal ends worlds 1 and 2
    assert torch.equal(paid[1:], (-entry[1:]).double())
    assert (entry[1:] != 0.0).all()


def test_potential_pays_inactive_worlds_nothing(tmp_path):
    """A world already ended on entry pays 0, though Phi over its frozen state is not 0.

    The env masks inactive rows after the program does; the unit test
    ``test_runtime_pays_inactive_rows_nothing`` is the one that bites on the program's own mask."""
    universe = _potential_pack(tmp_path, PHI)
    gamma = universe.get_level(LEVEL).reward_program.gamma
    ticks = _potential_steps(universe, [["ADVANCE", "WAIT", "WAIT"]] * 4)
    active, _, entry, successor, paid = ticks[3]
    assert active.tolist() == [False, True, True]
    assert paid[0].item() == 0.0
    assert entry[0].item() != 0.0 and (gamma * successor[0] - entry[0]).item() != 0.0


def _edit(path: Path, change) -> None:
    body = yaml.safe_load(path.read_text())
    change(body)
    path.write_text(yaml.safe_dump(body, sort_keys=False))
