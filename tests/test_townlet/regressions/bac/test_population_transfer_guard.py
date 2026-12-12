"""The population's transfer guard: the receiving brain is its level's, and the level is the environment's.

A population has no level of its own; it receives a transfer into the level its environment runs.
The receiving identity ``prepare_transfer`` checks the artifact against is that level's, and the
population's brain must be that level's compiled brain.
"""

from __future__ import annotations

import pytest

import townlet.population.vectorized as vectorized
from tests.test_townlet.regressions.bac.test_artifact_transfer import _artifact, _occupied_target, donor  # noqa: F401
from townlet.training.transfer import transfer_artifact


def test_a_receiving_brain_other_than_its_levels_is_refused(donor, tmp_path):  # noqa: F811
    target = _occupied_target(tmp_path / "occupied")
    population = target.population
    level_brain = target.compiled.get_level(target.level_name).brain
    assert population.brain_config == level_brain
    population.brain_config = level_brain.model_copy(update={"description": "a different brain"})
    with pytest.raises(ValueError, match="Receiving brain differs from the compiled transfer identity"):
        transfer_artifact(population, _artifact(donor), parameter_policy="partial", state_policy="fresh_target")


def test_the_receiving_identity_is_the_environment_level(donor, tmp_path, monkeypatch):  # noqa: F811
    seen = []
    original = vectorized.prepare_transfer

    def spy(source, universe, level_name, *args, **kwargs):
        seen.append(level_name)
        return original(source, universe, level_name, *args, **kwargs)

    monkeypatch.setattr(vectorized, "prepare_transfer", spy)
    target = _occupied_target(tmp_path / "occupied")
    transfer_artifact(target.population, _artifact(donor), parameter_policy="partial", state_policy="fresh_target")
    assert seen == [target.population.env.level_name] == [target.level_name]
