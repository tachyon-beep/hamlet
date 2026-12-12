"""Integration tests for complete World Compiler pipeline.

Tests the full compilation flow:
  Config YAML → Parse → Validate → Compile → Execute
"""

from pathlib import Path

import pytest

from townlet.universe.compiler import UniverseCompiler

LEVEL_NAME = "L1_full_observability"


@pytest.fixture
def compiler():
    """UniverseCompiler instance."""
    return UniverseCompiler()


@pytest.fixture
def integration_config_dir():
    """Use the full-observability level as a representative default config."""
    return Path("configs/default_curriculum")


class TestWorldCompilerPipeline:
    """Test complete compilation pipeline."""

    def test_compile_default_config(self, compiler, integration_config_dir):
        """Compiler can parse and validate the default config pack."""
        # Compile the config
        universe = compiler.compile(integration_config_dir)

        # Verify compilation succeeded
        assert universe is not None
        assert universe.metadata is not None

        # Verify levels loaded (default_curriculum has 5 levels)
        assert universe.all_levels is not None
        assert len(universe.all_levels) == 5
        assert "L0_0_minimal" in universe.available_levels

    def test_compiled_universe_structure(self, compiler, integration_config_dir):
        """CompiledUniverse has correct structure."""
        universe = compiler.compile(integration_config_dir)

        # A level's shape is its summary; pack metadata carries none of it
        assert not hasattr(universe.metadata, "meter_names")  # a meter is a variable: see level.vfs_variables
        summary = universe.level_summary(LEVEL_NAME)
        assert summary.affordance_ids
        assert summary.action_count > 0
        assert not hasattr(universe.metadata, "affordance_ids") and not hasattr(universe.metadata, "action_count")

        # Check level structure
        level = universe.get_level(LEVEL_NAME)
        assert hasattr(level, "affordances")
        assert hasattr(level, "rules") and hasattr(level, "terminal_program") and hasattr(level, "vfs_variables")
        assert not hasattr(level, "bars")
        assert level.learner.algorithm.type == "dqn"
        assert level.run.identity.worlds > 0
        assert level.evaluation.seed != level.run.identity.seed
        assert not hasattr(level, "training")

    def test_affordance_effects_compilation(self, compiler, integration_config_dir):
        """Affordance interactions compile to Effects commands."""
        universe = compiler.compile(integration_config_dir)

        level = universe.get_level(LEVEL_NAME)
        eat_affordance = next(a for a in level.affordances.affordances if a.name == "EAT")

        # Verify interactions field exists
        assert hasattr(eat_affordance, "interactions")
        assert "on_start" in eat_affordance.interactions

        # The whole list, in order: EAT's price commands lead, then its benefits.
        on_start_commands = eat_affordance.interactions["on_start"]
        assert [(cmd.modify, cmd.value) for cmd in on_start_commands] == [
            ("energy", "energy - 0.05"),
            ("money", "money - 5.0"),
            ("satiation", "satiation + 0.4"),
            ("mood", "mood + 0.05"),
        ]
