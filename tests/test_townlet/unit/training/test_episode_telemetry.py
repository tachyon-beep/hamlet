"""Per-batch-episode BAC telemetry: accumulation, naming and TensorBoard publication."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto.types_pb2 import DT_DOUBLE, DT_INT64
from tensorboard.util.tensor_util import make_ndarray

from townlet.training.dqn_learner import DQNLearner
from townlet.training.telemetry import (
    EMPTY_EPISODE_TELEMETRY,
    LEARNER_UPDATE_FIELDS,
    CuriosityTelemetry,
    DriveTelemetry,
    EpisodeScalars,
    HiddenResetTelemetry,
    InteractionTelemetry,
    LearnerTelemetry,
    ReplayTelemetry,
    episode_scalars,
)
from townlet.training.tensorboard_logger import TensorBoardLogger

FIELDS = (*LEARNER_UPDATE_FIELDS, "grad_norm/Encoder", "weight_norm/Encoder", "stream/Value")
ALL = torch.ones(2, dtype=torch.bool)


def _stats(loss, td_mean, td_max, grad, clipped, weight, value=0.5):
    # loss, td_abs_mean, td_abs_max, q_mean, q_abs_max, target_mean, grad_norm, clipped, group grad, group weight, stream
    return torch.tensor([loss, td_mean, td_max, 1.0, 2.0, 3.0, grad, clipped, grad / 2, weight, value], dtype=torch.float64)


def _learner(*rows, synced=(False, False, False)):
    learner = LearnerTelemetry()
    for index, row in enumerate(rows):
        learner = learner.record(FIELDS, row, target_synced=synced[index], learning_rate=1e-3 * (index + 1))
    return learner


class TestLearner:
    def test_means_cover_every_update_and_maxima_the_worst(self):
        learner = _learner(
            _stats(1.0, 0.5, 4.0, 2.0, 0.0, 10.0),
            _stats(3.0, 1.5, 9.0, 12.0, 1.0, 11.0),
            _stats(5.0, 1.0, 1.0, 4.0, 1.0, 12.0),
            synced=(False, True, False),
        )
        scalars = episode_scalars(EMPTY_EPISODE_TELEMETRY.with_learner(learner), None, participating_lanes=ALL).by_update_clock
        # The mean over all three updates, never the last one (the deleted Training/Loss published the last).
        assert scalars["Learner/Loss_Mean"] == 3.0
        assert scalars["Learner/TD_Abs_Mean"] == 1.0 and scalars["Learner/TD_Abs_Max"] == 9.0
        assert scalars["Learner/Grad_Norm_Mean"] == 6.0 and scalars["Learner/Grad_Norm_Max"] == 12.0
        assert scalars["Learner/Clip_Frac"] == pytest.approx(2 / 3)
        assert scalars["Learner/Updates_Count"] == 3 and scalars["Learner/Target_Syncs_Count"] == 1
        assert scalars["Learner/Learning_Rate"] == pytest.approx(3e-3)
        assert scalars["Brain/Grad_Norm/Encoder_Mean"] == 3.0
        assert scalars["Brain/Weight_Norm/Encoder"] == 12.0  # the episode's last value
        assert scalars["Brain/Dueling/Value_Mean"] == 0.5

    def test_record_returns_a_new_value_and_never_mutates_a_snapshot(self):
        first = _learner(_stats(1.0, 0.5, 4.0, 2.0, 0.0, 10.0))
        snapshot = first.sums.clone()
        second = first.record(FIELDS, _stats(3.0, 1.5, 9.0, 12.0, 1.0, 11.0), target_synced=False, learning_rate=1e-3)
        assert torch.equal(first.sums, snapshot) and first.updates == 1 and second.updates == 2

    def test_changed_fields_inside_an_episode_refuse(self):
        with pytest.raises(ValueError, match="fields changed"):
            _learner(_stats(1.0, 0.5, 4.0, 2.0, 0.0, 10.0)).record(
                FIELDS[:-1], torch.zeros(len(FIELDS) - 1, dtype=torch.float64), target_synced=False, learning_rate=1e-3
            )

    def test_no_update_publishes_no_learner_or_brain_tag(self):
        telemetry = EMPTY_EPISODE_TELEMETRY.__class__(token={"Pooled_Norm": torch.tensor(2.0)})
        scalars = episode_scalars(telemetry, None, participating_lanes=ALL)
        assert scalars.by_update_clock == {}


def _drive(**kwargs):
    defaults = dict(
        term_ids=("alive", "death", "approach"),
        term_ledgers=("extrinsic", "extrinsic", "shaping"),
        term_kinds=("step", "terminal", "potential"),
        potential_ids=("approach",),
        curiosity=True,
        num_agents=2,
        device=torch.device("cpu"),
    )
    return DriveTelemetry.empty(**{**defaults, **kwargs})


def _tick(drive, *, eligible, contributions, fired, potentials=((0.0, 0.0),), weight=(1.0, 1.0), novelty=(0.0, 0.0)):
    return drive.record(
        eligible=torch.tensor(eligible),
        contributions=torch.tensor(contributions, dtype=torch.float32),
        fired=torch.tensor(fired),
        potentials=torch.tensor(potentials, dtype=torch.float32),
        intrinsic_weight=torch.tensor(weight, dtype=torch.float32),
        novelty=torch.tensor(novelty, dtype=torch.float32),
    )


class TestDrive:
    def test_term_sums_accumulate_in_double_precision(self):
        drive = _drive()
        drive = _tick(
            drive, eligible=[True, True], contributions=[[2.0**24] * 2, [0.0] * 2, [0.0] * 2], fired=[[True] * 2, [False] * 2, [True] * 2]
        )
        drive = _tick(
            drive, eligible=[True, True], contributions=[[1.0] * 2, [0.0] * 2, [0.0] * 2], fired=[[True] * 2, [False] * 2, [True] * 2]
        )
        assert torch.tensor(2.0**24, dtype=torch.float32) + 1.0 == 2.0**24, "prerequisite: float32 would lose the 1"
        scalars = episode_scalars(EMPTY_EPISODE_TELEMETRY, drive, participating_lanes=ALL).by_episode
        assert scalars["Drive/Extrinsic/alive"] == 2.0**24 + 1

    def test_fire_rates_count_eligible_steps_and_terminal_lanes(self):
        drive = _drive()
        # Lane 0: three eligible steps, alive fires on two, death fires on its last. Lane 1: one eligible step.
        drive = _tick(
            drive,
            eligible=[True, True],
            contributions=[[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
            fired=[[True, True], [False, False], [True, True]],
        )
        drive = _tick(
            drive,
            eligible=[True, False],
            contributions=[[0.0, 9.0], [0.0, 9.0], [0.0, 0.0]],
            fired=[[False, True], [False, True], [True, True]],
        )
        drive = _tick(
            drive,
            eligible=[True, False],
            contributions=[[1.0, 9.0], [-5.0, 9.0], [0.0, 0.0]],
            fired=[[True, True], [True, True], [True, True]],
        )
        scalars = episode_scalars(EMPTY_EPISODE_TELEMETRY, drive, participating_lanes=ALL).by_episode
        # Ineligible steps contribute neither value nor fires.
        assert scalars["Drive/Extrinsic/alive"] == (2.0 + 1.0) / 2
        assert scalars["Drive/Extrinsic/death"] == -5.0 / 2
        assert scalars["Drive/Fire_Rate/alive"] == 3 / 4  # fired eligible lane-steps over eligible lane-steps
        assert scalars["Drive/Fire_Rate/death"] == 1 / 2  # lanes on which the terminal term fired, over lanes
        assert "Drive/Fire_Rate/approach" not in scalars  # a potential has no `when`

    def test_only_participating_lanes_are_averaged(self):
        drive = _tick(
            _drive(),
            eligible=[True, True],
            contributions=[[1.0, 7.0], [0.0, 0.0], [0.0, 0.0]],
            fired=[[True, True], [False, False], [True, True]],
        )
        scalars = episode_scalars(EMPTY_EPISODE_TELEMETRY, drive, participating_lanes=torch.tensor([True, False])).by_episode
        assert scalars["Drive/Extrinsic/alive"] == 1.0

    def test_potential_weight_and_novelty_are_means_over_eligible_steps(self):
        drive = _drive()
        drive = _tick(
            drive,
            eligible=[True, True],
            contributions=[[0.0] * 2] * 3,
            fired=[[False] * 2] * 3,
            potentials=((1.0, 3.0),),
            weight=(1.0, 0.0),
            novelty=(2.0, 4.0),
        )
        drive = _tick(
            drive,
            eligible=[False, True],
            contributions=[[0.0] * 2] * 3,
            fired=[[False] * 2] * 3,
            potentials=((99.0, 5.0),),
            weight=(9.0, 1.0),
            novelty=(9.0, 6.0),
        )
        scalars = episode_scalars(EMPTY_EPISODE_TELEMETRY, drive, participating_lanes=ALL).by_episode
        assert scalars["Drive/Potential/approach_Mean"] == 3.0
        assert scalars["Drive/Intrinsic/Weight_Mean"] == pytest.approx(2 / 3)
        assert scalars["Curiosity/Novelty_Mean"] == 4.0

    def test_no_curiosity_publishes_no_intrinsic_weight_or_novelty(self):
        drive = _tick(_drive(curiosity=False), eligible=[True, True], contributions=[[0.0] * 2] * 3, fired=[[False] * 2] * 3)
        scalars = episode_scalars(EMPTY_EPISODE_TELEMETRY, drive, participating_lanes=ALL).by_episode
        assert not any(tag in scalars for tag in ("Drive/Intrinsic/Weight_Mean", "Curiosity/Novelty_Mean"))


class TestCuriosityReplayHidden:
    def test_predictor_loss_is_the_mean_over_the_updates_whose_loss_was_read(self):
        curiosity = CuriosityTelemetry(optimizer_updates=5, overflow_updates=1, loss_sum=6.0, loss_updates=3)
        telemetry = EMPTY_EPISODE_TELEMETRY.__class__(curiosity=curiosity)
        scalars = episode_scalars(telemetry, None, participating_lanes=ALL).by_predictor_clock
        assert scalars == {
            "Curiosity/Predictor_Updates_Count": 5,
            "Curiosity/Predictor_Overflow_Count": 1,
            "Curiosity/Predictor_Loss_Mean": 2.0,
        }

    def test_icm_split_and_backend_readings(self):
        curiosity = CuriosityTelemetry(
            optimizer_updates=2,
            loss_sum=3.0,
            loss_updates=2,
            inverse_loss_sum=1.0,
            forward_loss_sum=4.0,
            split_updates=2,
            readings={"a": {"RND/Novelty_RMS": 1.0}, "b": {"RND/Novelty_RMS": 3.0, "Adaptive/Gate_Open_Frac": 1.0}},
        )
        scalars = episode_scalars(EMPTY_EPISODE_TELEMETRY.__class__(curiosity=curiosity), None, participating_lanes=ALL)
        assert scalars.by_predictor_clock["Curiosity/ICM/Inverse_Loss_Mean"] == 0.5
        assert scalars.by_predictor_clock["Curiosity/ICM/Forward_Loss_Mean"] == 2.0
        assert scalars.by_episode["Curiosity/RND/Novelty_RMS"] == 2.0  # mean over the backends that report it
        assert scalars.by_episode["Curiosity/Adaptive/Gate_Open_Frac"] == 1.0

    def test_replay_and_hidden_reset(self):
        telemetry = EMPTY_EPISODE_TELEMETRY.__class__(
            replay=ReplayTelemetry(
                readings={"Size": 10, "Beta": 0.4}, weight_sum=1.5, weight_min=0.25, draw_ratio_sum=3.0, sampled_updates=3
            ),
            hidden=HiddenResetTelemetry(resets=4, norm_sum=torch.tensor(10.0, dtype=torch.float64)),
        )
        scalars = episode_scalars(telemetry, None, participating_lanes=ALL).by_episode
        assert scalars == {
            "Brain/LSTM/Hidden_Norm_At_Reset_Mean": 2.5,
            "Replay/Size": 10,
            "Replay/Beta": 0.4,
            "Replay/Weight_Mean": 0.5,
            "Replay/Weight_Min": 0.25,
            "Replay/Sampled_Draw_Ratio_Mean": 1.0,
        }


class TestInteractions:
    def test_each_fact_counts_for_its_own_offer_and_an_inactive_world_adds_nothing(self):
        def decision(active, resolved, interrupted, completed):
            facts = {"resolved_slot": resolved, "interrupted_slot": interrupted, "completed_slot": completed}
            return {"active": torch.tensor(active), **{name: torch.tensor(slots) for name, slots in facts.items()}}

        # Slot 1 belongs to an affordance this level does not deploy.
        empty = InteractionTelemetry.empty(affordance_slots={"Job": 2, "Bed": 0}, num_agents=2, device=torch.device("cpu"))
        first = empty.record(decision([True, True], [2, -1], [-1, -1], [-1, -1]))
        second = first.record(decision([True, False], [0, 2], [2, 2], [0, 2]))
        assert second.read() == ({"Job": (1, 1, 0), "Bed": (1, 0, 1)}, {})
        assert first.read() == ({"Job": (1, 0, 0)}, {})  # an earlier reference keeps its own counts


class TestPublication:
    def test_each_family_is_written_on_its_own_axis_with_its_numeric_type(self, tmp_path):
        scalars = EpisodeScalars(
            by_update_clock={"Learner/Loss_Mean": 0.25, "Learner/Updates_Count": 7},
            by_predictor_clock={"Curiosity/Predictor_Loss_Mean": 1.5},
            by_episode={"Drive/Extrinsic/alive": 2.0**24 + 1},
        )
        with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
            logger.log_episode_telemetry(scalars=scalars, episode=3, optimizer_updates=70, predictor_minibatches=9)
        events = EventAccumulator(str(tmp_path), size_guidance={"tensors": 0}).Reload()

        def read(tag):
            (event,) = events.Tensors(tag)
            return event.step, event.tensor_proto.dtype, make_ndarray(event.tensor_proto).item()

        assert read("Learner/Loss_Mean") == (70, DT_DOUBLE, 0.25)
        assert read("Learner/Updates_Count") == (70, DT_INT64, 7)
        assert read("Curiosity/Predictor_Loss_Mean") == (9, DT_DOUBLE, 1.5)
        assert read("Drive/Extrinsic/alive") == (3, DT_DOUBLE, 2.0**24 + 1)

    def test_non_finite_diagnostics_are_published_as_they_are(self, tmp_path):
        """Telemetry is not a ledger: an infinite loss is shown, and never fails the run."""
        scalars = EpisodeScalars(
            by_update_clock={"Learner/Loss_Mean": math.inf}, by_predictor_clock={}, by_episode={"Replay/Beta": math.nan}
        )
        with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
            logger.log_episode_telemetry(scalars=scalars, episode=3, optimizer_updates=70, predictor_minibatches=0)
        events = EventAccumulator(str(tmp_path), size_guidance={"tensors": 0}).Reload()
        assert make_ndarray(events.Tensors("Learner/Loss_Mean")[0].tensor_proto).item() == math.inf
        assert math.isnan(make_ndarray(events.Tensors("Replay/Beta")[0].tensor_proto).item())

    @pytest.mark.parametrize("bad", ["1.0", True, None])
    def test_a_value_that_is_not_a_number_on_any_axis_publishes_nothing(self, tmp_path, bad):
        scalars = EpisodeScalars(
            by_update_clock={"Learner/Loss_Mean": 0.25}, by_predictor_clock={}, by_episode={"Drive/Extrinsic/alive": bad}
        )
        with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
            with pytest.raises(ValueError, match="Drive/Extrinsic/alive"):
                logger.log_episode_telemetry(scalars=scalars, episode=3, optimizer_updates=70, predictor_minibatches=0)
        assert EventAccumulator(str(tmp_path)).Reload().Tags()["tensors"] == []


def test_group_norms_count_a_missing_gradient_as_zero():
    """A parameter with no gradient contributes zero: its group is exactly 0.0, never NaN or dropped."""
    learner = SimpleNamespace(device=torch.device("cpu"), _group_rows=(torch.tensor([0]), torch.tensor([1, 2]), torch.tensor([0, 2])))
    norms = DQNLearner._group_norms(learner, [None, torch.tensor([3.0]), torch.tensor([4.0])])  # type: ignore[arg-type]
    assert norms.tolist() == [0.0, 5.0, 4.0]
