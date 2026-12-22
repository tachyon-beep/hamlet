"""Author finite learner stress signals without using oversized drive constants."""

from pathlib import Path

import yaml

from tests.test_townlet.helpers.group_declarations import agent_members


def author_test_extrinsic(pack: Path, reward: float) -> list[dict[str, object]]:
    """A constant step term, with large witnesses fed through VFS."""
    if abs(reward) <= 2**24:
        return [{"weight": "1.0", "eligibility": "continuing", "id": "alive", "kind": "step", "when": "true", "value": repr(float(reward))}]
    variable = "learner_reward_signal"
    path = pack / "groups.yaml"
    document = yaml.safe_load(path.read_text())
    agent_members(document).append(
        {
            "id": variable,
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "type": "scalar",
            "lifetime": "episode",
            "expression": None,
            "exposed_to": [],
            "bounds": None,
            "initial_value": reward,
            "description": "Finite reward signal for the real learner numerical stress test.",
        }
    )
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return [{"weight": "1.0", "eligibility": "continuing", "id": variable, "kind": "step", "when": "true", "value": variable}]
