"""Tests for EnvironmentConfig DTO (v2.1 environment.yaml)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from townlet.config.environment_config import EnvironmentConfig


class TestEnvironmentConfigLoading:
    """Test loading EnvironmentConfig from real v2.1 YAML."""

    def test_load_from_model_config_environment_yaml(self):
        """Load environment.yaml from the canonical model_config pack."""
        env_path = Path("configs/test/model_config/environment.yaml")
        assert env_path.exists(), f"environment.yaml not found at {env_path}"

        config = EnvironmentConfig.model_validate(yaml_document(env_path))
        root = config.environment

        # Basic shape checks
        assert root.version == "1.0"
        assert "meters" not in type(root).model_fields
        assert len(root.affordances) >= 1
        assert "variables" not in type(root).model_fields
        assert "cues" not in type(root).model_fields

        affordance_names = {a.name for a in root.affordances}
        assert {"EAT", "SLEEP", "WORK"}.issubset(affordance_names)

    def test_default_curriculum_declares_no_writerless_variables(self):
        """The shipped pack must not declare observation variables nothing writes.

        deficit_energy / deficit_satiation / time_since_last_eat /
        time_since_last_sleep were declared with no runtime writer, so agents
        observed frozen zeros in slots the ABI claimed were live
        (hamlet-dc8f887cd5). Deleted per zero-backwards-compat; a declaration
        may return only together with the authoring surface that drives it.
        """
        import yaml

        from townlet.config.variables_config import VariablesConfig

        catalog = VariablesConfig.model_validate(yaml.safe_load(Path("configs/default_curriculum/variables.yaml").read_text())["variables"])
        forbidden = {"deficit_energy", "deficit_satiation", "time_since_last_eat", "time_since_last_sleep"}
        assert not forbidden.intersection(variable.id for variable in catalog.declarations)


@pytest.mark.parametrize("key", ["variables", "cascade_graph", "modulation_graph"])
def test_environment_rejects_removed_authoring_fields(tmp_path: Path, key: str):
    import yaml

    payload = yaml.safe_load(Path("configs/simple/environment.yaml").read_text())
    payload["environment"][key] = []
    path = tmp_path / "environment.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValidationError, match="Extra inputs"):
        EnvironmentConfig.model_validate(yaml_document(path))


def _normalizer(spec):
    """One-element `CompiledValueNormalizer` — the live normalization ABI since the cut."""
    import torch

    from townlet.environment.token_publishers import CompiledValueNormalizer

    return CompiledValueNormalizer([("v", spec, 0, 1)], torch.device("cpu"))


def test_variable_normalization_uses_one_closed_spec() -> None:
    from townlet.vfs.schema import NormalizationSpec

    for dead in ("clip", "normalize", "standardize"):
        with pytest.raises(ValidationError):
            NormalizationSpec(kind=dead)
    with pytest.raises(ValidationError):
        NormalizationSpec(kind="minmax", min=0.0)


def test_declared_minmax_clamps_through_the_live_normalizer() -> None:
    import torch

    from townlet.vfs.schema import NormalizationSpec

    clamped = NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=True)
    normalizer = _normalizer(clamped)
    values = torch.tensor([[-5.0], [0.0], [0.5], [1.0], [7.0]])
    assert normalizer.apply(values)[:, 0, 0].tolist() == [0.0, 0.0, 0.5, 1.0, 1.0]


def test_the_deleted_clamping_member_stays_deleted() -> None:
    """Clamping is a parameter. Use `log_scaled` with `clip=True`, not a separate kind."""
    import torch

    from townlet.vfs.schema import NormalizationSpec

    with pytest.raises(ValidationError):
        NormalizationSpec(kind="clipped_log_scaled", min=0.0, max=99.0, clip=True)

    normalizer = _normalizer(NormalizationSpec(kind="log_scaled", min=0.0, max=99.0, clip=True))
    out = normalizer.apply(torch.tensor([[-10.0], [999.0]]))[:, 0, 0]
    assert out.tolist() == [0.0, 1.0]
