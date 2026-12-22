"""Tests for learner, run and level DTOs."""

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from tests.test_townlet._fixtures.declaration_docs import learner_dto, run_dto, yaml_document
from townlet.config.learner_config import LearnerConfig, UniformReplayConfig
from townlet.config.level_config import LevelConfig
from townlet.config.run_config import RecordingConfig, RunConfig
from townlet.training.prioritized_replay_buffer import PrioritizedReplayBuffer
from townlet.training.replay_contract import FlatReplayRequest, PrioritizedReplayPolicy

LEVEL = Path("configs/test/model_config/levels/L0_test")


class TestSplitConfigLoading:
    def test_load_from_model_config_declarations(self):
        run, learner = run_dto(LEVEL), learner_dto(LEVEL)
        settings = LevelConfig.model_validate(yaml_document(LEVEL / "level.yaml")["level"])
        assert run.identity.worlds == 8
        assert run.identity.episodes == 10_000
        assert "REST" in settings.enabled_actions.custom
        assert settings.episode.time_limit == 1_000
        assert learner.algorithm.gamma == pytest.approx(0.99)
        assert learner.replay.capacity == 100_000

    @pytest.mark.parametrize("key", ["world_roster", "world_ids"])
    def test_run_declares_a_count_only(self, key):
        data = run_dto(LEVEL).model_dump()
        data["identity"][key] = ["custom-world"]
        with pytest.raises(ValidationError, match=f"identity.{key}"):
            RunConfig.model_validate(data)

    @pytest.mark.parametrize("worlds", [True, 1.0, "2", 0, -1])
    def test_roster_count_requires_a_positive_yaml_integer(self, worlds):
        data = run_dto(LEVEL).model_dump()
        data["identity"]["worlds"] = worlds
        with pytest.raises(ValidationError, match=r"identity.worlds"):
            RunConfig.model_validate(data)

    def test_copied_identity_rebinds_its_roster_when_the_count_changes(self):
        identity = run_dto(LEVEL).identity
        original = identity.world_roster
        assert len(original.world_ids) == 8
        changed = identity.model_copy(update={"worlds": 3})
        assert changed.world_roster.world_ids == ("w0", "w1", "w2")
        assert changed.world_roster is changed.world_roster
        assert identity.world_roster is original

    def test_seed_is_required(self):
        data = run_dto(LEVEL).model_dump()
        del data["identity"]["seed"]
        with pytest.raises(ValidationError, match=r"identity.seed"):
            RunConfig.model_validate(data)

    def test_seed_loads_from_yaml(self):
        assert isinstance(run_dto(LEVEL).identity.seed, int)

    def test_enabled_affordances_must_not_be_null(self):
        data = yaml_document(LEVEL / "level.yaml")
        data["level"]["enabled_affordances"] = None
        with pytest.raises(ValidationError, match="enabled_affordances"):
            LevelConfig.model_validate(data["level"])

    def test_learner_missing_required_fields(self, tmp_path: Path):
        (tmp_path / "learner.yaml").write_text("learner: {}\n")
        with pytest.raises(ValidationError, match="algorithm"):
            learner_dto(tmp_path)


class TestRecordingConfigValidation:
    """Recording criteria declare only what the recorder executes."""

    SETTINGS = {"output_dir": "recordings", "max_queue_size": 1000, "compression": "lz4", "lane": 0}
    PERIODIC = {"periodic": {"interval": 5}}

    @pytest.mark.parametrize("output_dir", [".checkpoint-recordings", "recordings/.hidden", "/abs/recordings", "../outside", "a/../b"])
    def test_recording_output_dir_must_be_a_plain_relative_path(self, output_dir):
        """Dot-prefixed names are the engine's staging namespace; cleanup would treat them as staging."""
        with pytest.raises(ValidationError, match="output_dir"):
            RecordingConfig.model_validate({**self.SETTINGS, "output_dir": output_dir, "criteria": self.PERIODIC})

    @pytest.mark.parametrize(
        "output_dir",
        [
            "writer.lock",
            "writer.lock/episodes",
            "checkpoint_saves.pt",
            "checkpoint_save00001_next00014.pt/subtree",
            "checkpoint_saves.pt.sha256",
            "checkpoint_save00001_next00014.pt.sha256/subtree",
            "checkpoint_ep00001.pt",
            "checkpoint_epbad.pt.sha256/subtree",
        ],
    )
    def test_recording_output_dir_cannot_occupy_a_publication_name(self, output_dir):
        with pytest.raises(ValidationError, match="output_dir.*reserved.*checkpoint"):
            RecordingConfig.model_validate({**self.SETTINGS, "output_dir": output_dir, "criteria": self.PERIODIC})

    @pytest.mark.parametrize(
        "output_dir",
        ["archive/writer.lock", "recordings/checkpoint_saves.pt", "archive/checkpoint_ep00001.pt.sha256", "checkpoint_saves.pt.bak"],
    )
    def test_publication_names_are_reserved_only_in_the_run_directory(self, output_dir):
        config = RecordingConfig.model_validate({**self.SETTINGS, "output_dir": output_dir, "criteria": self.PERIODIC})
        assert config.output_dir == output_dir

    def test_periodic_criteria_parse_typed(self):
        config = RecordingConfig.model_validate({**self.SETTINGS, "criteria": self.PERIODIC})
        assert config.criteria is not None
        assert config.criteria.periodic.interval == 5

    @pytest.mark.parametrize(
        "criteria,needle",
        [
            ({**PERIODIC, "stage_transitions": {"enabled": True}}, "stage_transitions"),
            ({**PERIODIC, "performance": {"enabled": True}}, "performance"),
            ({**PERIODIC, "stage_boundaries": {"enabled": True}}, "stage_boundaries"),
            ({"periodic": {"interval": 5, "intervall": 3}}, "intervall"),
            ({"periodic": {}}, "interval"),
            ({}, "periodic"),
            ({"periodic": {"interval": 0}}, "interval"),
            ({"periodic": {"interval": True}}, "interval"),
            ({"periodic": {"interval": 5.0}}, "interval"),
            # Enabling the recorder is the only switch: a criterion cannot be switched off (#98).
            ({"periodic": {"enabled": False, "interval": 1}}, "enabled"),
            ({"periodic": {"enabled": True, "interval": 1}}, "enabled"),
        ],
    )
    def test_unexecuted_or_malformed_criteria_refuse(self, criteria, needle):
        with pytest.raises(ValidationError, match=needle):
            RecordingConfig.model_validate({**self.SETTINGS, "criteria": criteria})

    def test_recorded_lane_is_required(self):
        """Which world is recorded is declared, never implied (#107)."""
        settings = {key: value for key, value in self.SETTINGS.items() if key != "lane"}
        with pytest.raises(ValidationError, match="lane"):
            RecordingConfig.model_validate({**settings, "criteria": self.PERIODIC})

    @pytest.mark.parametrize("lane", [-1, True, 1.0, "1"])
    def test_recorded_lane_is_a_nonnegative_integer(self, lane):
        with pytest.raises(ValidationError, match="lane"):
            RecordingConfig.model_validate({**self.SETTINGS, "lane": lane, "criteria": self.PERIODIC})

    @pytest.mark.parametrize(("lane", "valid"), [(0, True), (7, True), (8, False), (100, False)])
    def test_recorded_lane_must_be_a_world_of_the_run(self, lane, valid):
        """L0_test declares eight worlds: lanes 0..7 exist, lane 8 does not."""
        data = run_dto(LEVEL).model_dump()
        assert data["identity"]["worlds"] == 8
        data["envelope"]["recording"] = {**self.SETTINGS, "lane": lane, "criteria": self.PERIODIC}
        if valid:
            assert RunConfig.model_validate(data).envelope.recording.lane == lane
        else:
            with pytest.raises(ValidationError, match=r"recording.lane 8|recording.lane 100"):
                RunConfig.model_validate(data)

    @pytest.mark.parametrize("enabled", [True, False])
    def test_recording_block_refuses_the_old_switch(self, enabled):
        with pytest.raises(ValidationError, match="extra_forbidden"):
            RecordingConfig.model_validate({**self.SETTINGS, "enabled": enabled, "criteria": self.PERIODIC})

    def test_recording_block_requires_criteria(self):
        for fields in ({}, {"criteria": None}):
            with pytest.raises(ValidationError, match="criteria"):
                RecordingConfig.model_validate({**self.SETTINGS, **fields})

    def test_recording_requires_explicit_null_to_switch_off(self):
        data = run_dto(LEVEL).model_dump()
        assert data["envelope"].pop("recording") is None
        with pytest.raises(ValidationError, match=r"envelope.recording"):
            RunConfig.model_validate(data)


class TestUniformReplayConfigValidation:
    """Direct tests for UniformReplayConfig invariants."""

    def test_min_size_must_not_exceed_capacity(self):
        with pytest.raises(ValueError, match="must be <= replay.capacity"):
            UniformReplayConfig(type="uniform", capacity=100, batch_size=32, min_size=200)

    @pytest.mark.parametrize("capacity,batch_size,min_size", [(100, 64, 32), (2, 3, 1)])
    def test_batch_size_can_exceed_warmup_threshold(self, capacity: int, batch_size: int, min_size: int):
        """Warmup counts retained transitions; the sampling law decides availability."""
        config = UniformReplayConfig(type="uniform", capacity=capacity, batch_size=batch_size, min_size=min_size)

        assert config.model_dump() == {"type": "uniform", "capacity": capacity, "batch_size": batch_size, "min_size": min_size}

    @pytest.mark.parametrize("capacity,batch_size,min_size", [(100, 32, 64), (1, 1, 1), (100, 100, 100)])
    def test_existing_valid_replay_geometry_is_preserved(self, capacity: int, batch_size: int, min_size: int):
        config = UniformReplayConfig(type="uniform", capacity=capacity, batch_size=batch_size, min_size=min_size)

        assert (config.capacity, config.batch_size, config.min_size) == (capacity, batch_size, min_size)

    @pytest.mark.parametrize("field", ["capacity", "batch_size", "min_size"])
    @pytest.mark.parametrize("value", [0, -1])
    def test_replay_counts_must_remain_positive(self, field: str, value: int):
        payload = {"capacity": 4, "batch_size": 1, "min_size": 1}
        payload[field] = value

        with pytest.raises(ValidationError, match=field):
            UniformReplayConfig(type="uniform", **payload)

    @pytest.mark.parametrize("field", ["capacity", "batch_size", "min_size"])
    def test_replay_counts_remain_required(self, field: str):
        payload = {"capacity": 4, "batch_size": 1, "min_size": 1}
        payload.pop(field)

        with pytest.raises(ValidationError, match=field):
            UniformReplayConfig(type="uniform", **payload)

    def test_unknown_replay_setting_is_rejected(self):
        with pytest.raises(ValidationError, match="extra_forbidden"):
            UniformReplayConfig.model_validate({"type": "uniform", "capacity": 4, "batch_size": 1, "min_size": 1, "replacement": True})

    @pytest.mark.parametrize("sampling_mode", ["independent_with_replacement", "successive_without_replacement"])
    def test_backend_readiness_distinguishes_warmup_from_batch_availability(self, sampling_mode: str):
        config = UniformReplayConfig(type="uniform", capacity=3, batch_size=3, min_size=1)
        buffer = PrioritizedReplayBuffer(
            capacity=config.capacity,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )
        buffer.configure_sampling(sampling_mode=sampling_mode, rng=np.random.default_rng(412), origin="authored")
        request = FlatReplayRequest(
            batch_size=config.batch_size,
            min_transitions=config.min_size,
            policy=PrioritizedReplayPolicy(type="prioritized", sampling_mode=sampling_mode),
        )
        before = buffer.serialize()["sampling_rng"]

        assert buffer.readiness(request).reason == "warmup"
        with pytest.raises(ValueError, match="warmup"):
            buffer.sample_batch(request, lineage=None)
        assert buffer.serialize()["sampling_rng"] == before

        buffer.push_recorded(
            observations=torch.tensor([[2.0]]),
            actions=torch.tensor([0], dtype=torch.int64),
            rewards=torch.tensor([1.0]),
            next_observations=torch.tensor([[3.0]]),
            dones=torch.tensor([False]),
            next_action_masks=torch.tensor([[True]]),
            collected_stage=0,
        )
        ready = buffer.readiness(request)
        assert ready.retained_transitions == ready.sampleable_units == config.min_size
        assert buffer.serialize()["sampling_rng"] == before

        if sampling_mode == "independent_with_replacement":
            assert ready.ready and ready.reason == "ready"
            batch = buffer.sample_batch(request, lineage=None)
            assert batch.observations.shape == (config.batch_size, 1)
            assert batch.unit_ids.tolist() == [0, 0, 0]
            assert batch.sampling.population_size == 1
        else:
            assert not ready.ready and ready.reason == "batch_unavailable"
            with pytest.raises(ValueError, match="batch_unavailable"):
                buffer.sample_batch(request, lineage=None)
            assert buffer.serialize()["sampling_rng"] == before


@pytest.mark.parametrize("kind", ["uniform", "prioritized", "sequential_uniform", "sequential_prioritized"])
def test_replay_policy_requires_each_selected_field(kind):
    payload = dict(type=kind, capacity=64, batch_size=4, min_size=8)
    if kind.endswith("prioritized"):
        payload.update(priority_alpha=0.6, priority_beta=0.4, priority_beta_annealing=True, sampling_mode="successive_without_replacement")
    if kind.startswith("sequential"):
        payload.update(
            sequence_mode="fixed_full",
            retention_mode="whole_episode",
            sequence_objective={"type": "window_mean"} if kind == "sequential_prioritized" else "window_mean",
        )
    if kind == "sequential_prioritized":
        payload["sequence_objective"]["priority_reduction"] = "max_abs"
    training = learner_dto(LEVEL).model_dump()
    training["replay"] = payload
    assert LearnerConfig.model_validate(training).replay.model_dump() == payload
    for field in payload:
        changed = {key: value for key, value in payload.items() if key != field}
        with pytest.raises(ValidationError, match="Field required|discriminator"):
            LearnerConfig.model_validate({**training, "replay": changed})


@pytest.mark.parametrize(
    ("replay", "invalid"),
    [
        ({"type": "uniform"}, {"sampling_mode": "successive_without_replacement"}),
        (
            {
                "type": "prioritized",
                "priority_alpha": 0.6,
                "priority_beta": 0.4,
                "priority_beta_annealing": True,
                "sampling_mode": "successive_without_replacement",
            },
            {"sequence_length": 4},
        ),
        (
            {
                "type": "sequential_uniform",
                "sequence_mode": "fixed_full",
                "retention_mode": "whole_episode",
                "sequence_objective": "anchor_transition",
            },
            {"priority_reduction": "max_abs"},
        ),
    ],
)
def test_replay_policy_refuses_fields_from_other_variants(replay, invalid):
    training = learner_dto(LEVEL).model_dump()
    training["replay"] = dict(capacity=64, batch_size=4, min_size=8, **replay)
    LearnerConfig.model_validate(training)
    training["replay"].update(invalid)
    with pytest.raises(ValidationError, match="Extra inputs"):
        LearnerConfig.model_validate(training)


@pytest.mark.parametrize(
    ("objective", "valid"),
    [
        ({"type": "anchor_transition"}, True),
        ({"type": "anchor_transition", "priority_reduction": "max_abs"}, False),
        ({"type": "window_mean", "priority_reduction": "max_abs"}, True),
        ({"type": "window_mean"}, False),
    ],
)
def test_replay_priority_reduction_belongs_only_to_window_mean(objective, valid):
    training = learner_dto(LEVEL).model_dump()
    training["replay"] = dict(
        type="sequential_prioritized",
        capacity=64,
        batch_size=4,
        min_size=8,
        priority_alpha=0.6,
        priority_beta=0.4,
        priority_beta_annealing=True,
        sampling_mode="successive_without_replacement",
        sequence_mode="fixed_full",
        retention_mode="whole_episode",
        sequence_objective=objective,
    )
    if valid:
        assert LearnerConfig.model_validate(training).replay.model_dump()["sequence_objective"] == objective
    else:
        with pytest.raises(ValidationError, match="priority_reduction"):
            LearnerConfig.model_validate(training)
