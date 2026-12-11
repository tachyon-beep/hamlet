"""Curiosity telemetry follows the predictor updates the shared RND bank actually ran."""

from unittest.mock import patch

from tests.test_townlet.integration.test_intrinsic_exploration import make_intrinsic_parent, wait_steps
from townlet.exploration.rnd import RNDExploration


def _observe(parent, count):
    """Step ``count`` ticks; per tick return (batch episode, losses that tick, telemetry after it)."""
    losses: list[float] = []
    update = RNDExploration._update_predictor

    def observed(self):
        loss = update(self)
        losses.append(loss)
        return loss

    ticks = []
    with patch.object(RNDExploration, "_update_predictor", observed):
        for _ in wait_steps(parent, count):
            ticks.append((parent.record.accepted.batch_episode, list(losses), parent.population.episode_telemetry.curiosity))
            losses.clear()
    return ticks


def _episode_losses(ticks, index):
    """Predictor losses of the batch episode that tick ``index`` belongs to, up to that tick."""
    batch = ticks[index][0]
    return [loss for episode, tick_losses, _ in ticks[: index + 1] if episode == batch for loss in tick_losses]


class TestRNDLossTelemetry:
    def test_predictor_updates_and_loss_sum_match_the_updates_that_ran(self, tmp_path):
        parent = make_intrinsic_parent(tmp_path, weight=1.0, horizon=200, feature_dim=32, predictor_batch=64)
        ticks = _observe(parent, 140)
        checked = 0
        for index, (_, _, curiosity) in enumerate(ticks):
            losses = _episode_losses(ticks, index)
            assert curiosity.optimizer_updates == curiosity.loss_updates == len(losses)
            assert curiosity.loss_sum == sum(losses)
            assert curiosity.split_updates == 0 and curiosity.inverse_loss_sum == curiosity.forward_loss_sum == 0.0
            checked += bool(losses)
        assert checked, "prerequisite: some tick saw a predictor update"
        assert sum(len(tick_losses) for _, tick_losses, _ in ticks) == 2

    def test_a_new_batch_episode_starts_from_zero(self, tmp_path):
        parent = make_intrinsic_parent(tmp_path, weight=1.0, horizon=200, feature_dim=32, predictor_batch=64)
        ticks = _observe(parent, 140)
        boundaries = [index for index in range(1, len(ticks)) if ticks[index][0] != ticks[index - 1][0]]
        updated_before = [index for index in boundaries if ticks[index - 1][2].optimizer_updates]
        assert updated_before, "prerequisite: a batch episode that updated ended inside the window"
        for index in updated_before:
            # The first tick of the next batch episode carries none of the previous episode's updates.
            assert ticks[index][2].optimizer_updates == len(ticks[index][1])
