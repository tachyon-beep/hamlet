"""Affordance mechanics tests (v2.1-native).

These tests avoid legacy config layouts by building minimal packs via the
shared config builder and mutating only the v2.1 YAMLs we care about.
Coverage focuses on:
- Opening hours (nested opening_hours schedule)
- Affordability processing (costs vs meters)
- Instant effects application on meters
- Multi-tick semantics vs instant mode equivalence
"""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.helpers.config_builder import mutate_curriculum_yaml
from tests.test_townlet.helpers.manual_episode import start_manual_episode, walk_to_affordances


def _set_global_vision(config_dir):
    mutate_curriculum_yaml(config_dir, lambda c: c["curriculum"].update({"active_vision": "global", "vision_range": 0.0}))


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
    import yaml

    level_dir = config_dir / "levels" / "L0_test"
    bars_path = level_dir / "bars.yaml"
    data = yaml.safe_load(bars_path.read_text())
    bars_section = data.get("bars", {})
    meters = bars_section.get("meters") if isinstance(bars_section, dict) else data.get("meters") or bars_section
    meters = meters or []
    for bar in meters:
        if bar["name"] in {"energy", "money"}:
            bar["initial"] = {"energy": 0.3, "money": 1.0}[bar["name"]]
        dep = bar.get("depletion", {})
        for key in ("passive", "move", "interact"):
            if key in dep:
                dep[key] = 0.0
        bar["depletion"] = dep
    if isinstance(bars_section, dict) and "meters" in bars_section:
        bars_section["meters"] = meters
        data["bars"] = bars_section
    else:
        data["meters"] = meters
    bars_path.write_text(yaml.safe_dump(data, sort_keys=False))


class TestOpeningHours:
    def test_opening_hours_share_one_gate_snapshot_per_hour(self, config_pack_factory, cpu_env_factory, monkeypatch):
        config_dir = config_pack_factory(name="gate_snapshot")
        _enable_temporal(config_dir)
        env = cpu_env_factory(config_dir=config_dir, level_name="L0_test", num_agents=2)
        program_type = type(env.vtc_affordance_gate_program)
        compute = program_type.compute
        calls = []

        def counted(program, *, time_of_day, device):
            calls.append(time_of_day)
            return compute(program, time_of_day=time_of_day, device=device)

        monkeypatch.setattr(program_type, "compute", counted)
        for hour in (9, 18):
            env.time_of_day = hour
            expected = compute(env.vtc_affordance_gate_program, time_of_day=hour, device=env.device)
            for _ in range(2):
                for name in env.affordance_slots:
                    assert torch.equal(env._affordance_open_mask(name), expected[name].expand(2))
        assert calls == [9, 18]

    def test_work_and_entertainment_hours(self, config_pack_factory, cpu_env_factory):
        config_dir = config_pack_factory(name="hours")

        _set_global_vision(config_dir)
        _enable_temporal(config_dir)

        # Enable wraparound hours on ENTERTAINMENT and ensure WORK stays 9-17
        def set_hours(aff):
            opening = aff.get("opening_hours", {})
            if aff["name"] == "ENTERTAINMENT":
                opening = {"enabled": True, "schedule": [{"start": 18, "end": 28}]}
            elif aff["name"] == "WORK":
                opening = {"enabled": True, "schedule": [{"start": 9, "end": 17}]}
            aff["opening_hours"] = opening

        _mutate_affordances(config_dir, set_hours)

        env = cpu_env_factory(config_dir=config_dir, level_name="L0_test", num_agents=1)
        assert not env._is_affordance_open("WORK", 6)
        assert env._is_affordance_open("WORK", 9)
        assert env._is_affordance_open("WORK", 12)
        assert not env._is_affordance_open("WORK", 18)

        assert not env._is_affordance_open("ENTERTAINMENT", 16)
        assert env._is_affordance_open("ENTERTAINMENT", 23)
        assert env._is_affordance_open("ENTERTAINMENT", 2)
        assert not env._is_affordance_open("ENTERTAINMENT", 5)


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
                aff.pop("costs", None)
                aff["costs_per_tick"] = {"money": 0.01}
                aff["interactions"] = {
                    "on_start": [],
                    "per_tick": [{"modify": "bar.energy", "value": "bar.energy + 0.05"}],
                    "on_completion": [{"modify": "bar.energy", "value": "bar.energy + 0.25"}],
                    "on_early_exit": [],
                    "on_failure": [],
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
                aff.pop("costs_per_tick", None)
                aff["interactions"] = {
                    "on_start": [
                        {
                            "modify": "bar.energy",
                            "value": "bar.energy + (0.05 * 5 + 0.25)",
                        }
                    ],
                    "per_tick": [],
                    "on_completion": [],
                    "on_early_exit": [],
                    "on_failure": [],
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
            energy = env.meter_name_to_index["energy"]
            before = env.meters[0, energy].item()
            for _ in range(ticks):
                step(torch.tensor([env.action_ids["INTERACT"]], device=env.device))
            return env.meters[0, energy].item() - before

        instant = energy_gain(env_inst, 1)
        assert instant == pytest.approx(0.5)
        assert energy_gain(env_multi_tick, 5) == pytest.approx(instant)
