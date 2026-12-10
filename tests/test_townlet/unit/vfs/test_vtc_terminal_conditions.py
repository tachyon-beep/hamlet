"""Lethal flags lower in meter order, with the existing comparison at each bound."""

from dataclasses import replace
from pathlib import Path

import torch

from townlet.config.bars_v2_config import resolve_meters
from townlet.universe.compilers.terminals import lower_lethal_bounds
from townlet.universe.raw_configs_v21 import RawConfigsV21


def test_lowered_terminal_ids_order_outcomes_and_kernel() -> None:
    fixture = RawConfigsV21.from_experiment_dir(Path("configs/test/terminal_goal"))
    meter = resolve_meters(fixture.levels["L0_goal"].bars, fixture.variables.declarations)[0]
    fuel = replace(meter, lethal_min=True, lethal_max=True)
    stress = replace(fuel, name="stress")
    entries = tuple(lower_lethal_bounds([fuel, stress, replace(meter, name="safe")]))
    assert [entry.id for entry in entries] == ["fuel_lethal_min", "fuel_lethal_max", "stress_lethal_min", "stress_lethal_max"]
    assert all(entry.outcome == "failure" and entry.origin == "lowered" for entry in entries)

    bars = {"fuel": torch.tensor([0.0, 1.49e-8, 10.0, -0.0])}
    active = torch.tensor([True, True, True, False])
    empty = torch.zeros_like(active)
    assert entries[0].bound.fired(bars, active, empty).tolist() == [True, False, False, False]
    assert entries[1].bound.fired(bars, active, empty).tolist() == [False, False, True, False]
