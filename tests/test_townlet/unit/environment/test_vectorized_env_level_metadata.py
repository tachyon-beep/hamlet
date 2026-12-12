"""Regression tests for level-specific action/affordance metadata wiring.

These tests ensure the vectorized environment respects per-level action
metadata (enabled_actions) and aligns temporal affordance masks with the
level's affordance ordering rather than the primary level's vocabulary.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from tests.test_townlet._fixtures.brain_configs import token_brain
from tests.test_townlet.helpers.config_builder import set_meter_tick_rates
from tests.test_townlet.helpers.manual_episode import create_world_environment
from tests.test_townlet.helpers.meter_variables import meter_columns, tick_drain
from tests.test_townlet.unit.population.test_vectorized_population import _make_authored_population
from townlet.agent.networks import TokenSetEncoder
from townlet.demo.presentation import build_bar_roster
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.token_hashes import compute_token_layout_hash


def _build_two_level_pack(tmp_path: Path, config_pack_factory) -> Path:
    """Create a two-level config pack with diverging action/affordance metadata.

    L0_test: template as-is (only REST enabled, canonical affordance order)
    L1_alt:  REST + MEDITATE enabled; affordance list reversed to change mask order
    """

    pack_dir = config_pack_factory(name="two_level_pack")

    # Ensure REST/MEDITATE are present in the action vocabulary so enabling works.
    actions_path = pack_dir / "actions.yaml"
    actions_data = yaml.safe_load(actions_path.read_text())
    custom_actions = actions_data["actions"].setdefault("custom_actions", [])
    existing = {action["name"] for action in custom_actions}

    def _add_action(name: str, description: str):
        if name in existing:
            return
        custom_actions.append(
            {
                "name": name,
                "description": description,
                "when": "true",
                "commands": [],
            }
        )
        existing.add(name)

    _add_action("REST", "Passive energy recovery (test)")
    _add_action("MEDITATE", "Passive mood/health recovery (test)")
    actions_path.write_text(yaml.safe_dump(actions_data, sort_keys=False))

    # Clone L0_test → L1_alt.
    src_level = pack_dir / "levels" / "L0_test"
    dest_level = pack_dir / "levels" / "L1_alt"
    shutil.copytree(src_level, dest_level)

    # Change the level's meter dynamics without changing its shape: energy's authored tick rule.
    set_meter_tick_rates(dest_level, "energy", passive=0.0125, natural=0.0)

    # Enable an extra custom action (MEDITATE) in L1_alt.
    training_path = dest_level / "curriculum.yaml"
    training_data = yaml.safe_load(training_path.read_text())
    enabled_actions = training_data["curriculum"].get("enabled_actions", {}) or {}
    custom_actions = enabled_actions.get("custom", [])
    if "MEDITATE" not in custom_actions:
        custom_actions.append("MEDITATE")
    enabled_actions["custom"] = custom_actions
    training_data["curriculum"]["enabled_actions"] = enabled_actions
    training_path.write_text(yaml.safe_dump(training_data, sort_keys=False))

    # Reverse affordance order in L1_alt to force a different mask column layout.
    affordances_path = dest_level / "affordances.yaml"
    affordances_data = yaml.safe_load(affordances_path.read_text())
    affordance_list = affordances_data["affordances"].get("affordances", [])
    affordances_data["affordances"]["affordances"] = list(reversed(affordance_list))
    affordances_path.write_text(yaml.safe_dump(affordances_data, sort_keys=False))

    # Turn on temporal mechanics for L1_alt so temporal masks are exercised. The level keeps
    # its opening hours, which require a 24-tick day (compiler re-review A4).
    curriculum_path = dest_level / "curriculum.yaml"
    curriculum_data = yaml.safe_load(curriculum_path.read_text())
    curriculum_data.setdefault("curriculum", {})["active_temporal"] = True
    curriculum_data["curriculum"]["day_length"] = 24
    curriculum_path.write_text(yaml.safe_dump(curriculum_data, sort_keys=False))

    return pack_dir


def _compile_two_level_pack(tmp_path: Path, config_pack_factory, compile_universe) -> CompiledUniverse:
    pack_dir = _build_two_level_pack(tmp_path, config_pack_factory)
    return compile_universe(pack_dir, primary_level="L0_test")


def test_level_action_metadata_respected(tmp_path, config_pack_factory, compile_universe, cpu_device):
    """MEDITATE should be disabled in L0_test but enabled in L1_alt via level metadata."""

    compiled = _compile_two_level_pack(tmp_path, config_pack_factory, compile_universe)

    env_l0 = create_world_environment(compiled, level="L0_test", worlds=("metadata-world",), device=cpu_device)
    env_l1 = create_world_environment(compiled, level="L1_alt", worlds=("metadata-world",), device=cpu_device)

    meditate_id = env_l1.action_space.get_action_by_name("MEDITATE").id

    base_mask_l0 = env_l0.action_space.get_base_action_mask(num_agents=1, device=env_l0.device)
    base_mask_l1 = env_l1.action_space.get_base_action_mask(num_agents=1, device=env_l1.device)

    assert base_mask_l0.shape == base_mask_l1.shape
    assert not base_mask_l0[0, meditate_id], "L0_test should keep MEDITATE disabled"
    assert base_mask_l1[0, meditate_id], "L1_alt should enable MEDITATE via level action metadata"


def test_affordance_availability_uses_selected_level_order(tmp_path, config_pack_factory, compile_universe, cpu_device):
    """Availability predicates bind from the selected level, not the primary level."""

    compiled = _compile_two_level_pack(tmp_path, config_pack_factory, compile_universe)
    level0 = compiled.get_level("L0_test")
    level1 = compiled.get_level("L1_alt")

    level0_affordances = [aff.name for aff in level0.affordances.affordances]
    level1_affordances = [aff.name for aff in level1.affordances.affordances]
    assert level0_affordances != level1_affordances  # Sanity: order actually differs

    env = create_world_environment(compiled, level="L1_alt", worlds=("metadata-world",), device=cpu_device)
    assert not hasattr(env, "action_mask_table")
    assert list(env.affordance_names) == level1_affordances
    assert set(env._availability_predicates) <= set(level1_affordances)


def test_selected_non_primary_level_carries_its_own_meter_runtime_declarations(
    tmp_path,
    config_pack_factory,
    compile_universe,
    cpu_device,
):
    compiled = _compile_two_level_pack(tmp_path, config_pack_factory, compile_universe)
    primary = compiled.get_level("L0_test")
    selected = compiled.get_level("L1_alt")
    env = create_world_environment(compiled, level="L1_alt", worlds=("metadata-world",), device=cpu_device)

    assert primary.token_spec.total_dims == selected.token_spec.total_dims
    assert tick_drain(primary, "energy") == 0.01
    assert tick_drain(selected, "energy") == 0.0125
    assert primary.transition_schedule != selected.transition_schedule
    assert env.level.transition_schedule is selected.transition_schedule
    assert tick_drain(env.level, "energy") == 0.0125


def test_reward_program_and_bar_indices_come_from_selected_non_primary_level(
    tmp_path,
    config_pack_factory,
    compile_universe,
    cpu_device,
):
    compiled = _compile_two_level_pack(tmp_path, config_pack_factory, compile_universe)
    selected = compiled.get_level("L1_alt")
    env = create_world_environment(compiled, level="L1_alt", worlds=("metadata-world",), device=cpu_device)

    expected = {row["name"]: row["index"] for row in build_bar_roster(compiled, "L1_alt")}
    assert expected
    assert meter_columns(env) == expected
    assert env._reward_calculator._runtime.program is selected.reward_program
    assert selected.reward_program.level == "L1_alt"


def test_environment_metadata_matches_selected_non_primary_level(tmp_path, cpu_device):
    pack_dir = tmp_path / "default_curriculum"
    shutil.copytree(Path("configs/default_curriculum"), pack_dir)
    stratum_path = pack_dir / "stratum.yaml"
    stratum_data = yaml.safe_load(stratum_path.read_text())
    stratum_path.write_text(yaml.safe_dump(stratum_data, sort_keys=False))

    compiled = UniverseCompiler().compile(
        pack_dir,
        primary_level="L1_full_observability",
        use_cache=False,
    )

    env = create_world_environment(compiled, level="L2_partial_observability", worlds=("metadata-world",), device=cpu_device)

    # The env's metadata is the SELECTED level's, not the compiled primary's. Observation
    # width is deliberately NOT the discriminator any more: level specs share one layout,
    # and POMDP changes the visibility radius rather than the layout (token-obs spec §3).
    # Static declaration identity can still differ, so the encoder must use the selected
    # level's TokenSpec rather than the universe's primary-level alias.
    assert env.metadata.primary_level == "L2_partial_observability"
    assert compiled.metadata.primary_level == "L1_full_observability"
    assert env.token_spec.total_dims == compiled.metadata.observation_dim
    assert env.metadata.observation_dim == env.token_spec.total_dims
    assert env._observation_encoder._spec is env.level.token_spec
    assert env._observation_encoder._spec is not compiled.get_level(compiled.metadata.primary_level).token_spec
    assert env.partial_observability
    assert env.metadata.action_count == env.level.action_metadata.total_actions


def test_token_set_population_builds_from_selected_non_primary_level(
    tmp_path,
    config_pack_factory,
    compile_universe,
    static_curriculum,
    cpu_device,
):
    """The token network must bind the selected level's positional layout."""

    compiled = _compile_two_level_pack(tmp_path, config_pack_factory, compile_universe)
    env = create_world_environment(compiled, level="L1_alt", worlds=("metadata-world",), device=cpu_device)
    brain = token_brain(embed_dim=16, head_width=32, aggregator={"type": "mean"})

    assert env.token_spec is env.level.token_spec
    primary_spec = compiled.get_level(compiled.metadata.primary_level).token_spec
    assert env.token_spec is not primary_spec
    assert compute_token_layout_hash(env.token_spec) != compute_token_layout_hash(primary_spec)

    population = _make_authored_population(
        env=env,
        curriculum=static_curriculum,
        device=cpu_device,
        brain_config=brain,
        obs_dim=env.observation_dim,
        learner_config=env.level.learner.model_copy(
            update={"update": env.level.learner.update.model_copy(update={"train_frequency": 1, "max_grad_norm": 10.0})}
        ),
        action_dim=env.action_dim,
    )

    assert population.token_spec is env.token_spec
    assert isinstance(population.q_network.encoder, TokenSetEncoder)
    assert population.q_network.obs_dim == env.token_spec.total_dims
