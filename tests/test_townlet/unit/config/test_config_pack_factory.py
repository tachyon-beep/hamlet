"""Regression tests for the config_pack_factory fixture."""

from __future__ import annotations

import yaml

from tests.test_townlet.helpers.config_builder import _get_primary_level_dir


def test_config_pack_factory_returns_unique_directories(config_pack_factory):
    """Each invocation should return a distinct, existing directory."""

    pack_a = config_pack_factory()
    pack_b = config_pack_factory()

    assert pack_a != pack_b, "Fixture must create unique directories"
    assert pack_a.exists()
    assert pack_b.exists()


def test_config_pack_factory_applies_modifier(config_pack_factory):
    """Apply a modifier to the declared run identity."""

    def _modifier(config: dict):
        config["run"]["identity"]["worlds"] = 5

    pack = config_pack_factory(modifier=_modifier)

    level_dir = _get_primary_level_dir(pack)
    with open(level_dir / "run.yaml") as handle:
        run = yaml.safe_load(handle)["run"]

    assert run["identity"]["worlds"] == 5
