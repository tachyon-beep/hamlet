from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from townlet.config.brain_config import BrainConfig

CONFIGS = Path(__file__).resolve().parents[4] / "configs"


@pytest.mark.parametrize(
    "pack",
    ["test/token_set_smoke", "test/bac_remediation/recurrent"],
)
def test_token_brains_require_one_encoder_variant(pack):
    declaration = yaml.safe_load((CONFIGS / pack / "brain.yaml").read_text())["brain"]
    network = declaration["encoder"]
    # Both variants are valid only where slot identity does not need a nonlinearity to bind.
    network["slot_identity"] = "none"
    network.pop("row_encoder", None)
    with pytest.raises(ValidationError, match="row_encoder"):
        BrainConfig.model_validate(declaration)
    for invalid in (
        {"mode": "linear", "hidden_width": None},
        {"mode": "linear", "hidden_width": 4},
        {"mode": "interaction_mlp"},
    ):
        network["row_encoder"] = invalid
        with pytest.raises(ValidationError, match="row_encoder"):
            BrainConfig.model_validate(declaration)
    for explicit in ({"mode": "linear"}, {"mode": "interaction_mlp", "hidden_width": 4}):
        network["row_encoder"] = explicit
        assert BrainConfig.model_validate(declaration).model_dump()["encoder"]["row_encoder"] == explicit


def test_flat_brain_rejects_a_row_encoder():
    declaration = yaml.safe_load((CONFIGS / "default_curriculum/brain.yaml").read_text())["brain"]
    declaration["encoder"]["row_encoder"] = {"mode": "linear"}
    with pytest.raises(ValidationError, match="row_encoder"):
        BrainConfig.model_validate(declaration)
