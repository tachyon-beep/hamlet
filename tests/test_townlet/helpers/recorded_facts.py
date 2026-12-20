"""Independent, deterministic evidence for synthetic recording fixtures."""


def step_facts(step, done, reward, *, width=6, intrinsic=None, shaping=0.0, extrinsic=None):
    """An identity delivery with explicit ledgers and, when done, a named stop."""
    novelty = 0.0 if intrinsic is None else intrinsic
    if extrinsic is None:
        extrinsic = reward - novelty - shaping
    return {
        "events": {
            "world_id": "w0",
            "world_episode_seq": 1,
            "actor": 0,
            "decision_tick": step,
            "tick": step + 1,
            "matched": ["test_terminal"] if done else [],
            "terminal_id": "test_terminal" if done else None,
        },
        "interaction": {"resolved": None, "completed": False, "interrupted": None, "elapsed_ticks": 0},
        "active_effects": (),
        "reward_inputs": {
            "terms": [
                {"id": "pay", "ledger": "extrinsic", "fired": True, "value": extrinsic, "weight": 1.0, "contribution": extrinsic},
                {"id": "shape", "ledger": "shaping", "fired": True, "value": shaping, "weight": 1.0, "contribution": shaping},
            ],
            "subtotal": reward,
            "novelty": {
                "fired": intrinsic is not None,
                "raw": novelty,
                "base_weight": None if intrinsic is None else 1.0,
                "base_weighted": novelty,
                "scale": 1.0,
                "weight": 1.0,
            },
        },
        "successor_action_masks": (True,) * width,
        "adjustment_reward": 0.0,
    }
