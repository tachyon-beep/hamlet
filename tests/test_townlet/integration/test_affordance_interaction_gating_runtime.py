"""A price on any meter gates the live interaction.

A price is a ``requires`` conjunct (``m >= c``) and a leading on_start command
(``modify: m, value: m - c``), so an energy price gates exactly as a money one does. The
affordance engine holds no affordability rule of its own: ``requires`` is checked by the
executor as the interaction resolves, and an agent that cannot pay does not interact.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.declaration_docs import editable_level_document_path
from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode, walk_to_affordances
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.environment.interaction import interaction_record
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.universe.inspection import execution_lines, execution_summary

PACK = Path("configs/default_curriculum")
LEVEL = "L0_0_minimal"


def _pack(tmp_path: Path, name: str, *, sleep_energy_cost: float | None = None) -> Path:
    target = tmp_path / name
    shutil.copytree(PACK, target)
    shutil.rmtree(target / ".compiled", ignore_errors=True)

    if sleep_energy_cost is not None:
        edit_meter_variable(target, "energy", initial_value=0.5)
        path = editable_level_document_path(target / "levels" / LEVEL, "affordances.yaml")
        doc = yaml.safe_load(path.read_text())
        entries = doc["affordances"]["affordances"]
        sleep = next(a for a in entries if a["name"] == "SLEEP")
        assert sleep["requires"] == "true"
        sleep["requires"] = f"energy >= {sleep_energy_cost}"
        sleep["interactions"]["on_start"].insert(0, {"modify": "energy", "value": f"energy - {sleep_energy_cost}"})
        path.write_text(yaml.safe_dump(doc, sort_keys=False))

    return target


def _env(pack: Path):
    universe = UniverseCompiler().compile(pack, use_cache=False)
    return start_vector_action_episode(universe, level=LEVEL, worlds=("buyer-a", "buyer-b"))


@pytest.mark.parametrize(
    ("sleep_energy_cost", "expect_interaction"),
    [(0.0, True), (0.9, False)],
)
def test_declared_non_money_costs_gate_the_live_interaction(tmp_path: Path, sleep_energy_cost: float, expect_interaction: bool) -> None:
    """The same two buyers can interact only when they can pay the authored energy price."""
    pack = _pack(tmp_path, f"sleep{sleep_energy_cost}", sleep_energy_cost=sleep_energy_cost)
    env, step = _env(pack)
    walk_to_affordances(env, step, ("SLEEP", "SLEEP"))
    actions = torch.full((env.num_agents,), env.action_ids["INTERACT"], dtype=torch.long)
    assert env.get_action_masks()[:, env.action_ids["INTERACT"]].all()
    recorded = step(actions).info["successful_interactions"]
    assert recorded == ({0: "SLEEP", 1: "SLEEP"} if expect_interaction else {})


def test_engine_exposes_no_optin_affordability_guard() -> None:
    """Structural pin: the opt-in guard and the money-only helpers are gone.

    ``current_tick``'s missing default is the ONLY thing standing between a dropped
    keyword and a silent regression — it seeds the effect command RNG and anchors
    the scheduler, so defaulting it to 0 changes behaviour without raising.
    """
    import inspect

    from townlet.environment.affordance_engine import AffordanceEngine

    assert not hasattr(
        AffordanceEngine, "apply_interaction"
    ), "apply_interaction was the weaker duplicate path; it must be deleted, not aliased"
    assert not hasattr(
        AffordanceEngine, "get_affordance_cost"
    ), "get_affordance_cost returned only the money component, and lied about normalizing it"
    assert not hasattr(AffordanceEngine, "_check_affordability")
    assert not hasattr(AffordanceEngine, "can_afford"), "a price is the affordance's requires; the engine holds no affordability rule"

    signature = inspect.signature(AffordanceEngine.apply_instant_interaction)
    assert "check_affordability" not in signature.parameters, "affordability is a precondition, never an option"
    assert (
        signature.parameters["current_tick"].default is inspect.Parameter.empty
    ), "current_tick must have NO default — a silent 0 breaks the effect RNG seed and the scheduler anchor"


SHIFT = "L0_effects"


def _shift(tmp_path: Path, *, calendar: str, refund: bool) -> Path:
    pack = shutil.copytree("configs/test/effects_smoke", tmp_path / "shift", ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels" / SHIFT
    if calendar != "disabled":
        with edit(pack / "stratum.yaml") as doc:
            doc["stratum"]["temporal_support"] = "enabled"
    if calendar == "active":
        with edit(level / "level.yaml") as doc:
            doc["level"].update(active_temporal=True, day_length=7)
    with edit(level / "arena.yaml") as doc:
        doc["arena"]["spawn"] = {"type": "fixed", "at": [2, 2]}
    append_members(
        pack,
        [
            dict(
                id="balance",
                scope="agent",
                type="int",
                lifetime="episode",
                readable_by=["engine"],
                writable_by=["engine"],
                exposed_to=[],
                initial_value=20,
                bounds=None,
                expression=None,
            ),
        ],
    )
    with edit(level / "affordances.yaml") as doc:
        offer = doc["affordances"]["affordances"][0]
        assert offer["name"] == "BED"
        offer.update(
            interaction_type="multi_tick",
            duration_ticks=3,
            interactions={
                "on_start": [{"modify": "balance", "value": "balance - 2"}],
                "per_tick": [{"modify": "balance", "value": "balance - 1"}],
                "on_completion": [{"modify": "balance", "value": "balance + 10"}],
            },
        )
    if refund:
        append_rules(
            pack,
            [
                dict(
                    id="refund",
                    phase="after_interactions",
                    condition='interrupted("BED")',
                    priority=None,
                    writes=[
                        dict(
                            variable_id="balance",
                            expression="balance + 2",
                            composition="overwrite",
                            condition=None,
                            priority=None,
                            phase=None,
                            clamp=None,
                            telemetry_label=None,
                        )
                    ],
                )
            ],
        )
    return pack


@pytest.mark.parametrize("calendar", ["disabled", "inactive", "active"])
@pytest.mark.parametrize("refund", [False, True])
def test_three_tick_shift_restarts_and_only_authored_rules_refund(tmp_path: Path, calendar: str, refund: bool) -> None:
    compiled = UniverseCompiler().compile(_shift(tmp_path, calendar=calendar, refund=refund), use_cache=False)
    loaded = CompiledUniverse.from_dict(compiled.to_dict())
    summary = execution_summary(loaded, SHIFT)
    assert summary == execution_summary(compiled, SHIFT)
    assert summary["clock"] == {"tick_dtype": "int64", "day_length": 7 if calendar == "active" else None}
    selected = summary["affordance_order"][0]
    assert selected["interaction_type"] == "multi_tick" and selected["duration_ticks"] == 3
    assert any("BED" in line and "3 ticks" in line for line in execution_lines(summary))
    env, step = start_named_action_episode(loaded, level=SHIFT, worlds=("worker",))
    actions = ("INTERACT", "INTERACT", "RIGHT", "LEFT", "INTERACT", "INTERACT", "INTERACT", "RIGHT")
    balances = []
    progress = []
    records = []
    for tick, action in enumerate(actions):
        result = step(action)
        batch = result.info["interaction"]
        assert batch["entry_tick"] == tick and batch["attempted_action"].item() == env.action_ids[action]
        records.append(interaction_record(batch, 0))
        balances.append(env.vfs_registry.get("balance", reader="engine").item())
        progress.append(env.interaction_progress_fraction(lane=0))
    assert balances == ([17, 16, 18, 18, 15, 14, 23, 23] if refund else [17, 16, 16, 16, 13, 12, 21, 21])
    assert progress == pytest.approx([1 / 3, 2 / 3, 0, 0, 1 / 3, 2 / 3, 0, 0])
    assert [record["elapsed_ticks"] for record in records] == [1, 2, 0, 0, 1, 2, 3, 0]
    assert [record["resolved"] for record in records] == [selected["name"] if action == "INTERACT" else None for action in actions]
    assert [i for i, record in enumerate(records) if record["completed"]] == [6]
    assert [record["interrupted"] for record in records] == [None, None, "BED", None, None, None, None, None]


@pytest.mark.parametrize("calendar", ["disabled", "inactive"])
def test_a_window_still_requires_a_calendar(tmp_path: Path, calendar: str) -> None:
    pack = _shift(tmp_path, calendar=calendar, refund=False)
    path = pack / "levels" / SHIFT / "affordances.yaml"
    with edit(path) as doc:
        doc["affordances"]["affordances"][0]["available_when"] = "time_in_window(tick, 0, 3)"
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert str(path) in str(caught.value) and "day_length" in str(caught.value)
