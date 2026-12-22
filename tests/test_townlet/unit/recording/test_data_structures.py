"""
Tests for recording data structures.

Test serialization/deserialization roundtrips for episode recording data.
"""

from dataclasses import asdict

import msgpack
import pytest

from tests.test_townlet.helpers.recorded_facts import step_facts
from tests.test_townlet.utils.builders import TEST_METER_BOUNDS, TEST_METER_NAMES, make_recording_grid, make_test_episode_metadata
from townlet.environment.reward_ledger import derive_composition
from townlet.recording.data_structures import deserialize_metadata


class TestRecordedStep:
    """Test RecordedStep serialization and deserialization."""

    @pytest.mark.parametrize(("extrinsic", "composition"), [(0.0, 1e-7), (2**53, -(2**53 + 1))])
    def test_refuses_inexact_composition_even_within_rounding_tolerance(self, extrinsic, composition):
        from townlet.recording.data_structures import RecordedStep

        with pytest.raises(ValueError, match="differs from derived residual"):
            RecordedStep(
                **step_facts(0, False, 0.0, width=6),
                action_masks=(True,) * 6,
                step=0,
                position=(0,),
                state=(1.0,),
                action=0,
                reward=0.0,
                extrinsic_reward=extrinsic,
                intrinsic_reward=0.0,
                shaping_reward=0.0,
                composition_reward=composition,
                done=False,
                q_values=None,
            )

    def test_basic_step_serialization_roundtrip(self):
        """RecordedStep should serialize to msgpack and deserialize losslessly."""
        from townlet.recording.data_structures import RecordedStep, deserialize_step

        # Create a basic step
        step = RecordedStep(
            **step_facts(42, False, 1.0, width=6, intrinsic=0.125),
            action_masks=(True,) * 6,
            step=42,
            position=(3, 5),
            state=(1.0, 0.9, 0.8, 0.5, 0.7, 0.6, 0.95, 0.85),
            action=4,  # INTERACT
            reward=1.0,
            intrinsic_reward=0.125,
            done=False,
            q_values=None,
            time_of_day=None,
            interaction_progress=None,
            extrinsic_reward=0.875,
            shaping_reward=0.0,
            composition_reward=derive_composition(1.0, 0.875, 0.125, 0.0, 0.0),
        )

        # Serialize to msgpack
        serialized = msgpack.packb(asdict(step), use_bin_type=True)

        # Deserialize
        deserialized_dict = msgpack.unpackb(serialized, raw=False)
        deserialized_step = deserialize_step(deserialized_dict)

        # Verify roundtrip
        assert deserialized_step == step
        assert deserialized_step.step == 42
        assert deserialized_step.position == (3, 5)
        assert deserialized_step.state == (1.0, 0.9, 0.8, 0.5, 0.7, 0.6, 0.95, 0.85)
        assert deserialized_step.action == 4
        assert deserialized_step.reward == 1.0
        assert deserialized_step.intrinsic_reward == 0.125
        assert deserialized_step.done is False
        assert deserialized_step.q_values is None

    def test_effect_association_is_a_required_world_local_generation(self):
        from townlet.recording.data_structures import RecordedStep, deserialize_step

        facts = step_facts(5, False, 0.0)
        effect = dict(
            effect="polish",
            instance=3,
            scope="item",
            subject_slot=0,
            item_instance=17,
            duration_remaining=4,
            elapsed_ticks=1,
            intensity=2.0,
        )
        facts["active_effects"] = [effect]
        step = RecordedStep(
            **facts,
            step=5,
            state=(1.0,),
            position=(1, 2),
            action=0,
            action_masks=(True,) * 6,
            reward=0.0,
            intrinsic_reward=0.0,
            extrinsic_reward=0.0,
            shaping_reward=0.0,
            composition_reward=0.0,
            done=False,
            q_values=None,
        )
        effect["item_instance"] = 18
        payload = msgpack.unpackb(msgpack.packb(asdict(step)), raw=False)
        assert deserialize_step(payload).active_effects[0]["item_instance"] == 17
        for change in ({"item_instance": None}, {"subject_slot": True}, {"scope": "global"}, {"duration_remaining": 0}):
            with pytest.raises(ValueError, match="effect"):
                deserialize_step({**payload, "active_effects": [effect | change]})
        with pytest.raises(ValueError, match="effect"):
            deserialize_step({**payload, "active_effects": [effect, effect]})

    def test_step_with_q_values_serialization(self):
        """RecordedStep with Q-values should serialize correctly."""
        from townlet.recording.data_structures import RecordedStep, deserialize_step

        step = RecordedStep(
            **step_facts(10, False, 0.8125, width=6, intrinsic=0.0625),
            action_masks=(True,) * 6,
            step=10,
            position=(0, 0),
            state=(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
            action=2,  # LEFT
            reward=0.8125,
            intrinsic_reward=0.0625,
            done=False,
            q_values=(0.8, 0.7, 0.9, 0.6, 1.2, 0.5),
            time_of_day=None,
            interaction_progress=None,
            extrinsic_reward=0.75,
            shaping_reward=0.0,
            composition_reward=derive_composition(0.8125, 0.75, 0.0625, 0.0, 0.0),
        )

        # Serialize and deserialize
        serialized = msgpack.packb(asdict(step), use_bin_type=True)
        deserialized_dict = msgpack.unpackb(serialized, raw=False)
        deserialized_step = deserialize_step(deserialized_dict)

        # Verify Q-values preserved
        assert deserialized_step.q_values == (0.8, 0.7, 0.9, 0.6, 1.2, 0.5)

    def test_step_with_temporal_mechanics_serialization(self):
        """RecordedStep with temporal fields should serialize correctly."""
        from townlet.recording.data_structures import RecordedStep

        step = RecordedStep(
            **step_facts(100, False, 0.5, width=6, intrinsic=0.125),
            action_masks=(True,) * 6,
            step=100,
            position=(4, 4),
            state=(0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3),
            action=4,  # INTERACT
            reward=0.5,
            intrinsic_reward=0.125,
            done=False,
            q_values=None,
            time_of_day=12,  # Noon
            interaction_progress=0.33,  # 1/3 through interaction
            extrinsic_reward=0.375,
            shaping_reward=0.0,
            composition_reward=derive_composition(0.5, 0.375, 0.125, 0.0, 0.0),
        )

        # Serialize and deserialize
        serialized = msgpack.packb(asdict(step), use_bin_type=True)
        deserialized_dict = msgpack.unpackb(serialized, raw=False)
        deserialized_step = RecordedStep(**deserialized_dict)

        # Verify temporal fields preserved
        assert deserialized_step.time_of_day == 12
        assert deserialized_step.interaction_progress == 0.33

    def test_terminal_step_serialization(self):
        """Terminal step (done=True) should serialize correctly."""
        from townlet.recording.data_structures import RecordedStep

        step = RecordedStep(
            **step_facts(487, True, 0.0, width=6),
            action_masks=(True,) * 6,
            step=487,
            position=(7, 7),
            state=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),  # Dead
            action=3,  # Last action before death
            reward=0.0,
            intrinsic_reward=0.0,
            done=True,
            q_values=None,
            time_of_day=None,
            interaction_progress=None,
            extrinsic_reward=0.0,
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        # Serialize and deserialize
        serialized = msgpack.packb(asdict(step), use_bin_type=True)
        deserialized_dict = msgpack.unpackb(serialized, raw=False)
        deserialized_step = RecordedStep(**deserialized_dict)

        # Verify done flag preserved
        assert deserialized_step.done is True
        assert deserialized_step.reward == 0.0


class TestEpisodeMetadata:
    """Test EpisodeMetadata serialization and deserialization."""

    def test_basic_metadata_serialization_roundtrip(self):
        """EpisodeMetadata should serialize to msgpack and deserialize losslessly."""
        from townlet.recording.data_structures import EpisodeMetadata, deserialize_metadata

        metadata = EpisodeMetadata(
            world_id="w0",
            world_episode_seq=1,
            measurements=None,
            adjustment_reward=0.0,
            episode_id=12345,
            live_transitions=487,
            total_reward=423.7,
            extrinsic_reward=410.2,
            intrinsic_reward=13.5,
            curriculum_stage=3,
            epsilon=0.15,
            intrinsic_weight=0.3,
            timestamp=1699123456.78,
            affordance_layout={"Bed": (2, 3), "Hospital": (5, 1)},
            substrate=make_recording_grid([8, 8]),
            state_names=TEST_METER_NAMES,
            state_bounds=TEST_METER_BOUNDS,
            affordance_visits={"Bed": 15, "Hospital": 2},
            custom_action_uses={},
            terminal_id="test_terminal",
            completion_reason="authored_terminal",
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        # Serialize to msgpack
        serialized = msgpack.packb(asdict(metadata), use_bin_type=True)

        # Deserialize
        deserialized_dict = msgpack.unpackb(serialized, raw=False)
        deserialized_metadata = deserialize_metadata(deserialized_dict)

        # Verify roundtrip
        assert deserialized_metadata == metadata
        assert deserialized_metadata.episode_id == 12345
        assert deserialized_metadata.live_transitions == 487
        assert deserialized_metadata.total_reward == 423.7
        assert deserialized_metadata.curriculum_stage == 3
        assert deserialized_metadata.affordance_layout == {"Bed": (2, 3), "Hospital": (5, 1)}
        assert deserialized_metadata.affordance_visits == {"Bed": 15, "Hospital": 2}

    def test_metadata_with_no_affordance_visits(self):
        """Metadata with empty affordance visits should serialize correctly."""
        from townlet.recording.data_structures import EpisodeMetadata

        metadata = EpisodeMetadata(
            world_id="w0",
            world_episode_seq=1,
            measurements=None,
            adjustment_reward=0.0,
            episode_id=1,
            live_transitions=10,
            total_reward=10.0,
            extrinsic_reward=10.0,
            intrinsic_reward=0.0,
            curriculum_stage=1,
            epsilon=1.0,
            intrinsic_weight=1.0,
            timestamp=1699123456.78,
            affordance_layout={"Bed": (2, 3)},
            substrate=make_recording_grid([8, 8]),
            state_names=TEST_METER_NAMES,
            state_bounds=TEST_METER_BOUNDS,
            affordance_visits={},  # No visits
            custom_action_uses={},  # No custom actions used
            terminal_id="test_terminal",
            completion_reason="authored_terminal",
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        # Serialize and deserialize
        serialized = msgpack.packb(asdict(metadata), use_bin_type=True)
        deserialized_dict = msgpack.unpackb(serialized, raw=False)
        deserialized_metadata = EpisodeMetadata(**deserialized_dict)

        # Verify empty dict preserved
        assert deserialized_metadata.affordance_visits == {}


class TestEpisodeEndMarker:
    """Test EpisodeEndMarker creation."""

    def test_episode_end_marker_creation(self):
        """EpisodeEndMarker should wrap metadata."""
        from townlet.recording.data_structures import EpisodeEndMarker, EpisodeMetadata

        metadata = EpisodeMetadata(
            world_id="w0",
            world_episode_seq=1,
            measurements=None,
            adjustment_reward=0.0,
            episode_id=100,
            live_transitions=200,
            total_reward=150.0,
            extrinsic_reward=145.0,
            intrinsic_reward=5.0,
            curriculum_stage=2,
            epsilon=0.5,
            intrinsic_weight=0.5,
            timestamp=1699123456.78,
            affordance_layout={"Bed": (2, 3)},
            substrate=make_recording_grid([8, 8]),
            state_names=TEST_METER_NAMES,
            state_bounds=TEST_METER_BOUNDS,
            affordance_visits={"Bed": 5},
            custom_action_uses={},
            terminal_id="test_terminal",
            completion_reason="authored_terminal",
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        marker = EpisodeEndMarker(metadata=metadata)

        # Verify marker wraps metadata
        assert marker.metadata == metadata
        assert marker.metadata.episode_id == 100


class TestRequiredArtifactContract:
    """New fields are constructor requirements, not compatibility defaults."""

    def test_metadata_reason_and_shaping_are_required(self):
        from dataclasses import MISSING, fields

        from townlet.recording.data_structures import EpisodeMetadata

        declared = {field.name: field for field in fields(EpisodeMetadata)}
        for name in ("completion_reason", "shaping_reward"):
            assert name in declared, f"EpisodeMetadata requires {name}"
            assert declared[name].default is MISSING
            assert declared[name].default_factory is MISSING

    def test_step_extrinsic_and_shaping_are_required(self):
        from dataclasses import MISSING, fields

        from townlet.recording.data_structures import RecordedStep

        declared = {field.name: field for field in fields(RecordedStep)}
        for name in ("extrinsic_reward", "shaping_reward"):
            assert name in declared, f"RecordedStep requires {name}"
            assert declared[name].default is MISSING
            assert declared[name].default_factory is MISSING

    def test_recorder_component_arguments_are_required(self):
        from inspect import Parameter, signature

        from townlet.recording.recorder import EpisodeRecorder

        declared = signature(EpisodeRecorder.record_bound_step).parameters
        for name in ("extrinsic_reward", "shaping_reward"):
            assert name in declared, f"record_bound_step requires {name}"
            assert declared[name].default is Parameter.empty

    def test_recording_format_has_one_current_constant(self):
        from townlet.recording import data_structures

        assert data_structures.RECORDING_FORMAT_VERSION == 11

    def test_current_dtos_roundtrip_flat_positions_and_canonical_rewards(self):
        from tests.test_townlet.utils.builders import make_test_recording_payload
        from townlet.recording.data_structures import deserialize_metadata, deserialize_step

        payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
        metadata = deserialize_metadata(payload["metadata"])
        step = deserialize_step(payload["steps"][0])
        assert metadata.completion_reason == "authored_terminal"
        assert metadata.shaping_reward == 0.125
        assert metadata.affordance_layout == {"Bed": (2, 3)}
        assert step.reward == 1.0
        assert step.extrinsic_reward == 0.5
        assert step.intrinsic_reward == 0.375
        assert step.shaping_reward == 0.125


def _elsewhere(payload):
    """Leave only the start where the default payload has its positions."""
    for row in payload["steps"]:
        row["position"] = [0, 0]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda payload: payload["steps"][0].update(position=[8, 0]), "outside its arena"),
        (lambda payload: payload.update(start_position=[8, 0]), "outside its arena"),
        (lambda payload: payload["metadata"]["substrate"].update(blocked=[[3, 4]]) or _elsewhere(payload), "blocked cell"),
        (lambda payload: payload.update(start_position=None), "where its episode began"),
        (lambda payload: payload.update(start_position=[3]), "rank disagree"),
        (lambda payload: payload.update(start_position=[3.0, 4.0]), "must be int"),
        (lambda payload: payload.pop("start_position"), "Unsupported recording payload fields"),
        (
            lambda payload: payload.update(affordances={"Bed": [0, 8]}) or payload["metadata"].update(affordance_layout={"Bed": [0, 8]}),
            "outside its arena",
        ),
        (lambda payload: payload["metadata"]["substrate"].update(rank=3), "grid rank"),
    ],
    ids=["step", "start", "start_in_a_wall", "no_start", "short_start", "real_start", "absent_start", "affordance", "rank"],
)
def test_recording_positions_must_lie_in_their_recorded_arena(mutate, message):
    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.recording.data_structures import validate_recording_episode

    payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
    validate_recording_episode(payload, expected_episode_id=7)
    mutate(payload)
    with pytest.raises(ValueError, match=message):
        validate_recording_episode(payload, expected_episode_id=7)


def _f32(value: float) -> float:
    import numpy as np

    return float(np.float32(value))


def _continuous_payload(*, step: list[float], bed: list[float]) -> dict:
    """A continuous recording whose first endpoint is distinguishable from its float32 rounding."""
    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.substrate.description import describe_continuous

    substrate = describe_continuous([(0.0, 0.1), (-1.0, 1.0)], "clamp", "euclidean", 0.05, 0.05, action_discretization=None)
    payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal", substrate=substrate)
    for row in payload["steps"]:
        row["position"] = list(step)
    payload["start_position"] = [0.0, 0.0]
    payload["affordances"] = {"Bed": list(bed)}
    payload["metadata"]["affordance_layout"] = {"Bed": list(bed)}
    return payload


def test_continuous_positions_on_their_declared_bounds_are_accepted():
    from townlet.recording.data_structures import validate_recording_episode

    validate_recording_episode(_continuous_payload(step=[0.1, -1.0], bed=[0.0, 1.0]), expected_episode_id=7)


def test_recorded_resolution_must_identify_a_deployed_subject():
    from townlet.recording.data_structures import validate_recording_episode

    payload = _continuous_payload(step=[0.0, 0.0], bed=[0.0, 1.0])
    payload["steps"][0]["interaction"] = {"resolved": "unknown", "completed": True, "interrupted": None, "elapsed_ticks": 1}
    with pytest.raises(ValueError, match="undeployed"):
        validate_recording_episode(payload, expected_episode_id=7)


@pytest.mark.parametrize(
    ("step", "bed"),
    [
        ([0.25, 0.0], [0.0, 0.0]),
        ([0.0, -1.5], [0.0, 0.0]),
        ([0.0, 0.0], [_f32(0.05), 1.5]),
        ([_f32(0.1), 0.0], [0.0, 0.0]),
    ],
    ids=["step_above", "step_below", "affordance", "rounded_up_bound"],
)
def test_continuous_positions_must_lie_in_their_recorded_bounds(step, bed):
    from townlet.recording.data_structures import validate_recording_episode

    with pytest.raises(ValueError, match="outside its arena"):
        validate_recording_episode(_continuous_payload(step=step, bed=bed), expected_episode_id=7)


@pytest.mark.parametrize(
    "bounds",
    [
        "missing",
        TEST_METER_BOUNDS[:-1],
        ((1.0, 0.0),) + TEST_METER_BOUNDS[1:],
        ((0.0, float("inf")),) + TEST_METER_BOUNDS[1:],
        ((True, 1.0),) + TEST_METER_BOUNDS[1:],
    ],
    ids=["missing", "short", "reversed", "infinite", "bool"],
)
def test_recorded_state_bounds_are_one_finite_ordered_pair_or_null_per_lane(bounds):
    """A recording carries each lane's bounds so it renders without its pack."""
    payload = asdict(make_test_episode_metadata())
    if bounds == "missing":
        del payload["state_bounds"]
    else:
        payload["state_bounds"] = bounds
    with pytest.raises((ValueError, TypeError)):
        deserialize_metadata(payload)
    payload["state_bounds"] = (None,) + TEST_METER_BOUNDS[1:]
    assert deserialize_metadata(payload).state_bounds[0] is None


def _aspatial_payload(*, rank: object = 0) -> dict:
    from tests.test_townlet.utils.builders import make_test_recording_payload

    payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
    payload["metadata"]["substrate"] = {"kind": "aspatial", "rank": rank}
    for row in payload["steps"]:
        row["position"] = []
    payload["start_position"] = None
    payload["affordances"] = {"Bed": []}
    payload["metadata"]["affordance_layout"] = {"Bed": []}
    return payload


def test_aspatial_recording_rejects_boolean_rank():
    from townlet.recording.data_structures import validate_recording_episode

    with pytest.raises(ValueError, match="Aspatial rank must be integer 0"):
        validate_recording_episode(_aspatial_payload(rank=False), expected_episode_id=7)


def test_a_world_without_places_records_its_start_as_null_only():
    from townlet.recording.data_structures import validate_recording_episode

    with pytest.raises(ValueError, match="must be null in a world without places"):
        validate_recording_episode(_aspatial_payload() | {"start_position": []}, expected_episode_id=7)


def test_aspatial_recording_round_trips_integer_zero_rank():
    from townlet.recording.data_structures import validate_recording_episode

    payload = _aspatial_payload(rank=0)
    validate_recording_episode(payload, expected_episode_id=7)
    metadata = deserialize_metadata(payload["metadata"])
    assert metadata.substrate == {"kind": "aspatial", "rank": 0}
    assert type(metadata.substrate["rank"]) is int


def test_recording_rejects_grid_float_affordance_position_matching_metadata():
    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.recording.data_structures import validate_recording_episode

    payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
    validate_recording_episode(payload, expected_episode_id=7)
    payload["affordances"] = {"Bed": [2.0, 3.0]}
    with pytest.raises(ValueError, match="grid coordinates must be int values"):
        validate_recording_episode(payload, expected_episode_id=7)


def test_recording_rejects_continuous_int_affordance_position_matching_metadata():
    from townlet.recording.data_structures import validate_recording_episode

    payload = _continuous_payload(step=[0.0, 0.0], bed=[0.0, 1.0])
    validate_recording_episode(payload, expected_episode_id=7)
    payload["affordances"] = {"Bed": [0, 1]}
    with pytest.raises(ValueError, match="continuous coordinates must be float values"):
        validate_recording_episode(payload, expected_episode_id=7)


@pytest.mark.parametrize(
    ("source", "by", "sample", "count", "aggregate", "wrong"),
    [
        ({"terminal": "test_terminal", "stat": "rate"}, "mean", 1.0, 2, 0.5, 0.0),
        ({"terminal": "other", "stat": "rate"}, "mean", 0.0, 2, 0.5, 1.0),
        ({"terminal": "test_terminal", "stat": "rate"}, "mean", 1.0, 2, 0.5, 0.9),
        ({"episode": "live_transitions", "stat": "final"}, "mean", 2.0, 1, 2.0, 3.0),
        ({"episode": "live_transitions", "stat": "final"}, "mean", 2.0, 2, 2.0, 2.25),
        ({"episode": "live_transitions", "stat": "final"}, "mean", 2.0, 2, 2.0, 1.0),
        ({"episode": "live_transitions", "stat": "final"}, "min", 2.0, 2, 1.0, 3.0),
        ({"episode": "live_transitions", "stat": "final"}, "max", 2.0, 2, 3.0, 1.0),
        ({"expression": "weight", "stat": "final"}, "mean", -4.0, 1, -4.0, 4.0),
    ],
)
def test_recorded_lane_constrains_the_aggregate(source, by, sample, count, aggregate, wrong):
    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.recording.data_structures import validate_recording_episode

    payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
    readings = {
        "measures_hash": "a7" * 32,
        "world_count": 2,
        "measure_declarations": {
            "result": {
                "source": source,
                "aggregate": {"over": "worlds", "by": by},
                "perspective": "observer",
                "select": "true",
                "empty": None,
                "better": None,
            }
        },
        "aggregates": {"result": {"samples": count, "excluded": 2 - count, "value": aggregate}},
        "measures": {"result": sample},
    }
    payload["metadata"]["measurements"] = readings
    validate_recording_episode(payload, expected_episode_id=7)
    readings["aggregates"]["result"]["value"] = wrong
    with pytest.raises(ValueError, match="result"):
        validate_recording_episode(payload, expected_episode_id=7)


def test_final_variable_is_checked_only_when_its_state_column_is_recorded():
    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.recording.data_structures import validate_recording_episode

    payload = make_test_recording_payload(episode_id=7, completion_reason="cap")
    metadata = payload["metadata"]
    column = metadata["state_names"][0]
    payload["steps"][0]["state"][0] = 0.25
    payload["steps"][-1]["state"][0] = 0.5
    source = {"variable": column, "stat": "final"}
    readings = {
        "measures_hash": "a7" * 32,
        "world_count": 1,
        "measure_declarations": {
            "last": {
                "source": source,
                "aggregate": {"over": "worlds", "by": "mean"},
                "perspective": "observer",
                "select": "true",
                "empty": None,
                "better": None,
            }
        },
        "aggregates": {"last": {"samples": 1, "excluded": 0, "value": 0.5}},
        "measures": {"last": 0.5},
    }
    metadata["measurements"] = readings
    validate_recording_episode(payload, expected_episode_id=7)
    readings["aggregates"]["last"]["value"] = readings["measures"]["last"] = 0.25
    with pytest.raises(ValueError, match="final state"):
        validate_recording_episode(payload, expected_episode_id=7)
    source["variable"] = "global_amount"
    validate_recording_episode(payload, expected_episode_id=7)
