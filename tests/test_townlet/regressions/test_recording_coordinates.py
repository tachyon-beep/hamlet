"""Record and replay the runtime coordinates without coercion."""

import pytest
import torch

from tests.test_townlet.utils.builders import make_test_recording_payload
from tests.test_townlet.utils.recording_config import recording_config
from townlet.demo.database import DemoDatabase
from townlet.recording.data_structures import deserialize_metadata
from townlet.recording.recorder import EpisodeRecorder
from townlet.recording.replay import ReplayManager
from townlet.substrate.continuous import Continuous2DSubstrate


@pytest.mark.parametrize("with_affordances", [False, True])
def test_continuous_recording_round_trips_float64_coordinates(tmp_path, with_affordances):
    substrate = Continuous2DSubstrate(
        min_x=-2.0,
        max_x=3.0,
        min_y=-2.0,
        max_y=3.0,
        boundary="clamp",
        movement_delta=0.25,
        interaction_radius=0.5,
        action_discretization={"num_directions": 8, "num_magnitudes": 3},
        distance_metric="euclidean",
    )
    positions = torch.tensor([1.75, -0.1], dtype=substrate.position_dtype)
    start = torch.tensor([1.5, 0.1], dtype=substrate.position_dtype)
    layout = {"Bed": torch.tensor([0.5, 1.0], dtype=substrate.position_dtype).tolist()} if with_affordances else {}
    payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
    metadata = deserialize_metadata({**payload["metadata"], "substrate": substrate.describe(), "affordance_layout": layout})
    db_path = tmp_path / "demo.db"
    with DemoDatabase(db_path) as db:
        recorder = EpisodeRecorder(recording_config(), tmp_path, db, None, run_id="continuous", lane=0, locator_root=tmp_path)
        try:
            recorder.begin_episode(7, start=start, position_dtype=substrate.position_dtype)
            for row in payload["steps"]:
                recorder.record_bound_step(
                    **{key: value for key, value in row.items() if key not in {"position", "state"}},
                    positions=positions,
                    position_dtype=substrate.position_dtype,
                    state=torch.tensor(row["state"]),
                )
            recorder.finish_episode(metadata)
        finally:
            recorder.shutdown()

    replay = ReplayManager(db_path, tmp_path, run_id="continuous", lane=0)
    assert replay.load_episode(7)
    assert [row["position"] for row in replay.steps] == [positions.tolist()] * len(payload["steps"])
    assert replay.read_episode(7)["start_position"] == start.tolist()
    assert all(type(coord) is float for row in replay.steps for coord in row["position"])
    assert replay.get_affordances() == replay.get_metadata()["affordance_layout"] == layout
