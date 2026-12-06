"""Author finite learner stress signals without using oversized drive constants."""

from pathlib import Path

import yaml


def author_test_extrinsic(pack: Path, reward: float) -> dict[str, object]:
    """Keep the ordinary constant strategy, and feed large witnesses through VFS."""
    if abs(reward) <= 2**24:
        return {
            "type": "constant_base_with_shaped_bonus",
            "base_reward": reward,
            "bar_bonuses": [],
            "variable_bonuses": [],
            "apply_modifiers": [],
        }
    variable = "learner_reward_signal"
    path = pack / "variables.yaml"
    document = yaml.safe_load(path.read_text())
    document["variables"]["declarations"].append(
        {
            "id": variable,
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "scope": "agent",
            "type": "scalar",
            "lifetime": "episode",
            "semantic_type": "custom",
            "exposed_to": [],
            "initial_value": reward,
            "description": "Finite reward signal for the real learner numerical stress test.",
        }
    )
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return {"type": "vfs_variable", "variable": variable, "apply_modifiers": []}
