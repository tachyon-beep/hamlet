"""Affordance mechanics tests (v2.1-native).

These tests avoid legacy config layouts by building minimal packs via the
shared config builder and mutating only the v2.1 YAMLs we care about.
Coverage focuses on:
- Opening hours (an ``available_when`` on ``time_in_window``)
- Instant effects application on meters
- Multi-tick semantics vs instant mode equivalence
"""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.helpers.config_builder import drop_meter_tick_drain, mutate_curriculum_yaml, set_meter_action_costs
from tests.test_townlet.helpers.manual_episode import start_manual_episode, walk_to_affordances
from tests.test_townlet.helpers.meter_variables import declared_meters, edit_meter_variable


def _set_global_vision(config_dir):
    mutate_curriculum_yaml(config_dir, lambda c: c["curriculum"].update({"active_vision": "global", "vision_range": None}))


def _enable_temporal(config_dir):
    mutate_curriculum_yaml(config_dir, lambda c: c["curriculum"].update({"active_temporal": True, "day_length": 24}))


def _mutate_affordances(config_dir, mutator):
    import yaml

    level_dir = config_dir / "levels" / "L0_test"
    aff_path = level_dir / "affordances.yaml"
    data = yaml.safe_load(aff_path.read_text())
    aff_list = data["affordances"]["affordances"] if isinstance(data["affordances"], dict) else data["affordances"]
    for aff in aff_list:
        mutator(aff)
    if isinstance(data["affordances"], dict):
        data["affordances"]["affordances"] = aff_list
    else:
        data["affordances"] = aff_list
    aff_path.write_text(yaml.safe_dump(data, sort_keys=False))


def _zero_bar_depletions(config_dir):
    level_dir = config_dir / "levels" / "L0_test"
    for meter in declared_meters(config_dir):
        if meter in {"energy", "money"}:
            edit_meter_variable(config_dir, meter, initial_value={"energy": 0.3, "money": 1.0}[meter])
        # The drain itself is the meter's authored tick rule; its recovery stays. Its costs of
        # acting are the move_cost / interact_cost rules.
        drop_meter_tick_drain(level_dir, meter)
        set_meter_action_costs(level_dir, meter, move=0.0, interact=0.0)


class TestOpeningHours:
    def test_work_and_entertainment_hours(self, config_pack_factory, cpu_env_factory):
        config_dir = config_pack_factory(name="hours")

        _set_global_vision(config_dir)
        _enable_temporal(config_dir)

        # Wraparound hours on ENTERTAINMENT (18 -> 28 is 6pm to 4am) and WORK 9-17.
        hours = {"ENTERTAINMENT": (18, 28), "WORK": (9, 17)}

        def set_hours(aff):
            if aff["name"] in hours:
                start, end = hours[aff["name"]]
                aff["available_when"] = f"time_in_window(tick, {start}, {end}, 24)"

        _mutate_affordances(config_dir, set_hours)

        env = cpu_env_factory(config_dir=config_dir, level_name="L0_test", num_agents=1)
        _, step = start_manual_episode(env)
        wait = torch.tensor([env.action_ids["WAIT"]], device=env.device)

        def open_at(name, tick):
            while env.global_tick < tick:
                assert not step(wait).dones.any()
            assert env.global_tick == tick
            return bool(env._affordance_open_mask(name)[0])

        # Ticks 26 and 29 are 2am and 5am on the second day.
        expected = [("WORK", 6, False), ("WORK", 9, True), ("WORK", 12, True), ("ENTERTAINMENT", 16, False)]
        expected += [("WORK", 18, False), ("ENTERTAINMENT", 23, True), ("ENTERTAINMENT", 26, True), ("ENTERTAINMENT", 29, False)]
        assert [open_at(name, tick) for name, tick, _ in expected] == [is_open for _, _, is_open in expected]


class TestMultiTickVsInstant:
    def test_bed_multi_tick_matches_instant_total(self, config_pack_factory, cpu_env_factory):
        config_dir = config_pack_factory(name="bed_multi_tick_vs_instant")
        _set_global_vision(config_dir)
        _zero_bar_depletions(config_dir)

        # Make SLEEP a multi-tick interaction with per_tick + completion effects, and create an instant clone
        import yaml

        level_dir = config_dir / "levels" / "L0_test"
        aff_path = level_dir / "affordances.yaml"
        data = yaml.safe_load(aff_path.read_text())
        aff_list = data["affordances"]["affordances"] if isinstance(data["affordances"], dict) else data["affordances"]
        for aff in aff_list:
            if aff["name"] == "SLEEP":
                aff["interaction_type"] = "multi_tick"
                aff["duration_ticks"] = 5
                # A per-tick price of 0.01 money: a requires conjunct and a leading per_tick command.
                aff["requires"] = "money >= 0.01"
                aff["interactions"] = {
                    "on_start": [],
                    "per_tick": [{"modify": "money", "value": "money - 0.01"}, {"modify": "energy", "value": "energy + 0.05"}],
                    "on_completion": [{"modify": "energy", "value": "energy + 0.25"}],
                }
        if isinstance(data["affordances"], dict):
            data["affordances"]["affordances"] = aff_list
        else:
            data["affordances"] = aff_list
        aff_path.write_text(yaml.safe_dump(data, sort_keys=False))
        curriculum_path = level_dir / "curriculum.yaml"
        curriculum = yaml.safe_load(curriculum_path.read_text())
        curriculum.setdefault("curriculum", {})["active_temporal"] = True
        curriculum["curriculum"]["day_length"] = 24
        curriculum_path.write_text(yaml.safe_dump(curriculum, sort_keys=False))

        # Instant variant: copy pack and convert Bed to instant with same total effect
        config_dir_instant = config_pack_factory(name="bed_instant_variant")
        _set_global_vision(config_dir_instant)
        _zero_bar_depletions(config_dir_instant)
        level_dir_inst = config_dir_instant / "levels" / "L0_test"
        aff_path_inst = level_dir_inst / "affordances.yaml"
        data_inst = yaml.safe_load(aff_path_inst.read_text())
        aff_list_inst = data_inst["affordances"]["affordances"] if isinstance(data_inst["affordances"], dict) else data_inst["affordances"]
        for aff in aff_list_inst:
            if aff["name"] == "SLEEP":
                aff["interaction_type"] = "instant"
                aff.pop("duration_ticks", None)
                aff["interactions"] = {
                    "on_start": [
                        {
                            "modify": "energy",
                            "value": "energy + (0.05 * 5 + 0.25)",
                        }
                    ],
                    "per_tick": [],
                    "on_completion": [],
                }
        if isinstance(data_inst["affordances"], dict):
            data_inst["affordances"]["affordances"] = aff_list_inst
        else:
            data_inst["affordances"] = aff_list_inst
        aff_path_inst.write_text(yaml.safe_dump(data_inst, sort_keys=False))
        curriculum_path_inst = level_dir_inst / "curriculum.yaml"
        curriculum_inst = yaml.safe_load(curriculum_path_inst.read_text())
        curriculum_inst.setdefault("curriculum", {})["active_temporal"] = True
        curriculum_inst["curriculum"]["day_length"] = 24
        curriculum_path_inst.write_text(yaml.safe_dump(curriculum_inst, sort_keys=False))

        env_multi_tick = cpu_env_factory(config_dir=config_dir, level_name="L0_test", num_agents=1)
        env_inst = cpu_env_factory(config_dir=config_dir_instant, level_name="L0_test", num_agents=1)

        def energy_gain(env, ticks):
            _, step = start_manual_episode(env)
            walk_to_affordances(env, step, ("SLEEP",))
            energy = env.vfs_registry.agent_state_columns["energy"]
            before = env.vfs_registry.agent_state()[0, energy].item()
            for _ in range(ticks):
                step(torch.tensor([env.action_ids["INTERACT"]], device=env.device))
            return env.vfs_registry.agent_state()[0, energy].item() - before

        instant = energy_gain(env_inst, 1)
        assert instant == pytest.approx(0.5)
        assert energy_gain(env_multi_tick, 5) == pytest.approx(instant)
