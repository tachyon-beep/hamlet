"""Author finite learner stress signals without using oversized drive constants."""

from pathlib import Path

import yaml


def author_test_extrinsic(pack: Path, reward: float) -> list[dict[str, object]]:
    """A constant step term, with large witnesses fed through VFS."""
    if abs(reward) <= 2**24:
        return [{"id": "alive", "kind": "step", "when": "true", "value": repr(float(reward))}]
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
            "expression": None,
            "semantic_type": "custom",
            "exposed_to": [],
            "bounds": None,
            "initial_value": reward,
            "description": "Finite reward signal for the real learner numerical stress test.",
        }
    )
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return [{"id": variable, "kind": "step", "when": "true", "value": variable}]
