"""An exposed affordance-scope variable publishes one `variable_element` row per affordance.

The fixture pack ``configs/test/affordance_yield`` declares ``yield_amount``, an exposed
affordance-scope scalar with a per-affordance initial value, which each affordance's own
command reads. Each row:

- reuses the affordance token's slot binding (``yield_amount[k]`` is affordance slot k) and
  carries no slot index in its static context (the owner lanes stay unset);
- reads that affordance's row of the ``[worlds, affordances]`` registry storage;
- is present exactly when its affordance token is: under partial vision a row is hidden,
  presence and payload, whenever its affordance is.
"""

from __future__ import annotations

import dataclasses
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import tick_drain
from townlet.environment.token_publishers import AffordanceVariableElementPublisher, TokenPublishContext
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.schema import VariableScope

PACK = Path(__file__).resolve().parents[4] / "configs" / "test" / "affordance_yield"
GLOBAL = "L0_global"
PARTIAL = "L1_partial"
DECLARED = {"SLEEP": 0.2, "WORK": 0.4, "DOCTOR": 0.6}  # COOK is declared, deployed nowhere, unnamed
# One tour per world on the partial-vision level (fixed placements: SLEEP (1, 1),
# DOCTOR (1, 6), WORK (6, 6)); a vision radius of one cell hides what is not adjacent.
TOURS = (
    ((1, 1), (1, 6), (6, 6)),
    ((6, 1), (6, 6), (1, 6)),
    ((2, 5), (2, 5), (2, 5)),
)


@pytest.fixture(scope="module")
def universe() -> CompiledUniverse:
    return UniverseCompiler().compile(PACK, use_cache=False)


def _rows(universe: CompiledUniverse, level: str, type_name: str) -> dict[int, tuple[int, int]]:
    return {slot: (start, end) for name, slot, start, end in universe.get_level(level).token_spec.row_layout() if name == type_name}


def _yield_rows(universe: CompiledUniverse, level: str) -> dict[int, int]:
    """variable_element slot -> affordance slot, for every yield_amount row."""
    element = universe.get_level(level).token_spec.get_type("variable_element")
    rows = {}
    for binding in element.slot_bindings:
        if binding.filler_ref.startswith("yield_amount["):
            rows[binding.slot_index] = int(binding.filler_ref[len("yield_amount[") : -1])
    return rows


def _toward(env: VectorizedHamletEnv, targets: list[tuple[int, int]]) -> torch.Tensor:
    moves = {tuple(action.delta): action.id for action in env.action_space.actions if action.type == "movement"}
    actions = []
    for (x, y), (tx, ty) in zip(env.positions.tolist(), targets, strict=True):
        dx, dy = (tx > x) - (tx < x), (ty > y) - (ty < y)
        if dx:
            actions.append(moves[(dx, 0)])
        elif dy:
            actions.append(moves[(0, dy)])
        else:
            actions.append(env.action_ids["WAIT"])
    return torch.tensor(actions, device=env.device)


def _tour(universe: CompiledUniverse, tours: tuple[tuple[tuple[int, int], ...], ...]) -> tuple[VectorizedHamletEnv, list[torch.Tensor]]:
    """Walk each world through its waypoints; the observation after every step."""
    env, step = start_vector_action_episode(universe, level=PARTIAL, worlds=tuple(f"w{i}" for i in range(len(tours))))
    observations: list[torch.Tensor] = []
    for leg in range(len(tours[0])):
        targets = [tour[leg] for tour in tours]
        for _ in range(12):
            observations.append(step(_toward(env, targets)).observations.clone())
    return env, observations


def _mismatches(universe: CompiledUniverse, observations: list[torch.Tensor]) -> tuple[int, int, int]:
    """(rows whose presence or payload disagrees with their owner, owner-visible rows, owner-hidden rows)."""
    affordance_rows = _rows(universe, PARTIAL, "affordance")
    element_rows = _rows(universe, PARTIAL, "variable_element")
    mismatches = visible = hidden = 0
    for obs in observations:
        for element_slot, owner in _yield_rows(universe, PARTIAL).items():
            a_start, _ = affordance_rows[owner]
            v_start, v_end = element_rows[element_slot]
            owner_present = obs[:, a_start]
            row = obs[:, v_start:v_end]
            mismatches += int((row[:, 0] != owner_present).sum())
            hidden_rows = owner_present == 0.0
            mismatches += int((row[hidden_rows] != 0.0).any(dim=1).sum())
            visible += int((~hidden_rows).sum())
            hidden += int(hidden_rows.sum())
    return mismatches, visible, hidden


def test_each_row_binds_its_affordance_slot_with_no_slot_index_in_the_payload(universe: CompiledUniverse) -> None:
    for level in (GLOBAL, PARTIAL):
        spec = universe.get_level(level).token_spec
        affordance = spec.get_type("affordance")
        element = spec.get_type("variable_element")
        features = element.payload_features
        rows = _yield_rows(universe, level)
        assert sorted(rows.values()) == [binding.slot_index for binding in affordance.slot_bindings]
        declared_initial = {}
        for element_slot, owner in rows.items():
            binding = element.slot_bindings[element_slot]
            context = element.slot_context_payloads[element_slot]
            assert binding.scope == VariableScope.AFFORDANCE
            assert context[features.index("scope_affordance")] == 1.0
            assert context[features.index("owner_slot")] == 0.0
            assert context[features.index("owner_slot_applicable")] == 0.0
            declared_initial[affordance.slot_bindings[owner].filler_ref] = round(context[features.index("declared_initial")], 6)
        # Each row's declared_initial is its own declared value (minmax over [0, 1]); the
        # undeployed, unnamed row is padding.
        assert declared_initial == {**DECLARED, "COOK": 0.0}


def test_an_unexposed_affordance_scope_variable_adds_no_row(universe: CompiledUniverse, tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "groups.yaml"
    document = yaml.safe_load(path.read_text())
    for group in document["groups"]["groups"]:
        if group["kind"] == "affordance":
            declaration = next(d for d in group["members"] if d["id"] == "yield_amount")
            declaration["exposed_to"] = []
            del declaration["normalization"]
            del declaration["semantic_type"]
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    hidden = UniverseCompiler().compile(pack, use_cache=False).get_level(PARTIAL).token_spec
    exposed = universe.get_level(PARTIAL).token_spec
    # The meters publish as agent-scope variable_element rows in both; only the affordance rows go.
    hidden_scopes = [binding.scope for binding in hidden.get_type("variable_element").slot_bindings]
    exposed_scopes = [binding.scope for binding in exposed.get_type("variable_element").slot_bindings]
    assert VariableScope.AFFORDANCE not in hidden_scopes
    assert exposed_scopes.count(VariableScope.AFFORDANCE) == len(universe.level_summary(PARTIAL).affordance_ids)
    assert [scope for scope in exposed_scopes if scope != VariableScope.AFFORDANCE] == hidden_scopes
    assert exposed.census["variable_element"] - hidden.census["variable_element"] == len(universe.level_summary(PARTIAL).affordance_ids)
    ((start, end),) = {(start, end) for name, slot, start, end in exposed.row_layout() if name == "variable_element" and slot == 0}
    width = end - start  # presence + value lanes
    assert exposed.total_dims - hidden.total_dims == len(universe.level_summary(PARTIAL).affordance_ids) * width


def test_a_command_reads_its_own_row_and_the_value_is_in_that_affordances_row(universe: CompiledUniverse) -> None:
    env, step = start_vector_action_episode(universe, level=GLOBAL, worlds=("a",))
    element_rows = _rows(universe, GLOBAL, "variable_element")
    by_owner = {owner: element_rows[slot] for slot, owner in _yield_rows(universe, GLOBAL).items()}
    slot_of = universe.level_summary(GLOBAL).affordance_id_to_index
    energy = env.vfs_registry.agent_state_columns["energy"]

    # The first observation, before any write, shows each deployed row's declared value.
    obs = step(torch.tensor([env.action_ids["WAIT"]])).observations
    for name, value in DECLARED.items():
        start, end = by_owner[slot_of[name]]
        assert obs[0, start : end - 1].tolist() == pytest.approx([1.0, value]), name
    start, end = by_owner[slot_of["COOK"]]
    assert obs[0, start:end].tolist() == [0.0] * (end - start)  # undeployed: padding

    # SLEEP's command is `energy + yield_amount`: it adds SLEEP's row and no other.
    sleep = env.affordance_layout["SLEEP"][0]
    while not torch.equal(env.positions[0], sleep):
        step(_toward(env, [tuple(sleep.tolist())]))
    before = float(env.vfs_registry.agent_state()[0, energy])
    step(torch.tensor([env.action_ids["INTERACT"]]))
    passive = tick_drain(env.level, "energy")
    assert float(env.vfs_registry.agent_state()[0, energy]) == pytest.approx(before - passive + DECLARED["SLEEP"], abs=1e-6)


def test_under_partial_vision_a_row_is_hidden_exactly_when_its_affordance_is(universe: CompiledUniverse) -> None:
    _env, observations = _tour(universe, TOURS)
    mismatches, visible, hidden = _mismatches(universe, observations)
    assert mismatches == 0
    # Both cases occur on this tour, so the comparison is not vacuous.
    assert visible > 0 and hidden > 0


def test_the_visibility_check_bites_when_presence_ignores_its_owner(universe: CompiledUniverse, monkeypatch) -> None:
    original: Callable[..., Any] = AffordanceVariableElementPublisher.publish

    def ignores_owner_visibility(self: AffordanceVariableElementPublisher, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        original(self, rows, dataclasses.replace(ctx, vision_range=None))

    monkeypatch.setattr(AffordanceVariableElementPublisher, "publish", ignores_owner_visibility)
    _env, observations = _tour(universe, TOURS)
    mismatches, _visible, hidden = _mismatches(universe, observations)
    assert hidden > 0
    assert mismatches > 0


def _trace(universe: CompiledUniverse, world0_acts: bool) -> list[dict[str, torch.Tensor]]:
    env, step = start_vector_action_episode(universe, level=PARTIAL, worlds=("w0", "w1", "w2"))
    sleep = tuple(env.affordance_layout["SLEEP"][0].tolist())
    trace = []
    for tick in range(14):
        actions = _toward(env, [sleep, TOURS[1][0], TOURS[2][0]])
        if world0_acts and tick == 2:
            actions[0] = env.action_ids["INTERACT"]
        if not world0_acts:
            actions[0] = env.action_ids["WAIT"]
        result = step(actions)
        trace.append(
            {
                "observations": result.observations.clone(),
                "rewards": result.rewards.clone(),
                "dones": result.dones.clone(),
                "meters": env.vfs_registry.agent_state().clone(),
                "positions": env.positions.clone(),
                "yield_amount": env.vfs_registry.get("yield_amount", reader="engine").clone(),
            }
        )
    return trace


def test_world0_differential_leaves_every_other_world_bitwise_identical(universe: CompiledUniverse) -> None:
    quiet = _trace(universe, world0_acts=False)
    active = _trace(universe, world0_acts=True)
    assert not torch.equal(quiet[-1]["observations"][0], active[-1]["observations"][0]), "world 0 must actually differ"
    for tick, (a, b) in enumerate(zip(quiet, active, strict=True)):
        for key in a:
            assert torch.equal(a[key][1:], b[key][1:]), f"tick {tick}: {key} moved in worlds 1..2"


def _live_rows(universe: CompiledUniverse) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write storage distinct in every (world, affordance) cell, then encode one observation.

    Returns (observation, storage, owner presence per affordance slot). The worlds stand at
    different places, so each sees a different subset of the affordances.
    """
    env, step = start_vector_action_episode(universe, level=PARTIAL, worlds=("w0", "w1", "w2"))
    targets = [TOURS[0][0], TOURS[1][1], TOURS[2][0]]
    for _ in range(8):
        step(_toward(env, targets))
    worlds, affordances = env.num_agents, len(universe.level_summary(PARTIAL).affordance_ids)
    storage = 0.05 + 0.03 * torch.arange(worlds).unsqueeze(1) + 0.2 * torch.arange(affordances).unsqueeze(0)
    env.vfs_registry.set_engine_value("yield_amount", storage.to(dtype=torch.float32, device=env.device))
    obs = env._observation_encoder.encode(env.num_agents, env._build_token_publish_context())
    affordance_rows = _rows(universe, PARTIAL, "affordance")
    owner_present = torch.stack([obs[:, affordance_rows[k][0]] for k in range(affordances)], dim=1)
    return obs, storage, owner_present


def _value_errors(universe: CompiledUniverse, obs: torch.Tensor, storage: torch.Tensor, owner_present: torch.Tensor) -> int:
    """Rows whose value lane is not this world's own storage cell (visible) or not zero (hidden)."""
    element_rows = _rows(universe, PARTIAL, "variable_element")
    errors = 0
    for element_slot, owner in _yield_rows(universe, PARTIAL).items():
        start, _ = element_rows[element_slot]
        value = obs[:, start + 1].cpu()
        expected = torch.where(owner_present[:, owner].cpu() > 0, storage[:, owner].to(torch.float32), 0.0)
        errors += int((~torch.isclose(value, expected, atol=1e-6)).sum())
    return errors


def test_each_world_reads_its_own_live_row(universe: CompiledUniverse) -> None:
    obs, storage, owner_present = _live_rows(universe)
    present = owner_present.cpu()
    assert (present > 0).any() and (present == 0).any()
    # The worlds see different affordances, and a world other than world 0 sees one, so a
    # row read from the wrong world would show (each cell of storage is distinct).
    assert len({tuple(row.tolist()) for row in present}) > 1
    assert bool((present[1:] > 0).any())
    assert _value_errors(universe, obs, storage, owner_present) == 0


def test_the_live_row_check_bites_when_every_world_reads_world_zero(universe: CompiledUniverse, monkeypatch) -> None:
    original: Callable[..., Any] = AffordanceVariableElementPublisher.publish

    def reads_world_zero(self: AffordanceVariableElementPublisher, rows: torch.Tensor, ctx: TokenPublishContext) -> None:
        get = self._registry.get
        monkeypatch.setattr(self._registry, "get", lambda name, reader: get(name, reader=reader)[:1].expand_as(get(name, reader=reader)))
        try:
            original(self, rows, ctx)
        finally:
            monkeypatch.setattr(self._registry, "get", get)

    monkeypatch.setattr(AffordanceVariableElementPublisher, "publish", reads_world_zero)
    obs, storage, owner_present = _live_rows(universe)
    assert _value_errors(universe, obs, storage, owner_present) > 0


def test_compiled_rows_survive_the_artifact_round_trip(universe: CompiledUniverse) -> None:
    restored = CompiledUniverse.from_dict(universe.to_dict())
    for level in (GLOBAL, PARTIAL):
        before = universe.get_level(level).token_spec.get_type("variable_element")
        after = restored.get_level(level).token_spec.get_type("variable_element")
        assert after.slot_bindings == before.slot_bindings
        assert after.slot_context_payloads == before.slot_context_payloads
