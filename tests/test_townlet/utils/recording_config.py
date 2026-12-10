"""Build a typed recording configuration for recorder tests."""

from typing import Any

from townlet.config.run_config import RecordingConfig


def recording_config(interval: int = 1, **fields: Any) -> RecordingConfig:
    """An enabled recording configuration of world 0 selecting every ``interval``-th episode."""
    return RecordingConfig.model_validate(
        {
            "enabled": True,
            "output_dir": "recordings",
            "max_queue_size": 1000,
            "compression": "lz4",
            "criteria": {"periodic": {"interval": interval}},
            "lane": 0,
            **fields,
        }
    )
