"""Population telemetry follows actual shared RND learning receipts."""

from unittest.mock import patch

import torch

from tests.test_townlet.integration.test_intrinsic_exploration import make_intrinsic_parent, wait_steps


def _observe_updates(parent, count):
    pop = parent.population
    updates = []
    before = pop.clock_ledger.predictor_consumed_minibatches
    receipts = []
    service = parent.runtime.admit_and_service

    def observe(**kwargs):
        result = service(**kwargs)
        receipts.append(result)
        return result

    with patch.object(parent.runtime, "admit_and_service", new=observe):
        for _ in wait_steps(parent, count):
            completed = pop.clock_ledger.predictor_consumed_minibatches
            (receipt,) = receipts[-1]
            assert pop.last_rnd_loss == receipt.last_loss
            if completed > before:
                assert completed == before + 1
                assert isinstance(pop.last_rnd_loss, float)
                assert torch.isfinite(torch.tensor(pop.last_rnd_loss)) and pop.last_rnd_loss > 0
                updates.append((completed, pop.last_rnd_loss))
            before = completed
    return updates


class TestRNDLossTracking:
    def test_rnd_loss_tracked_during_training(self, tmp_path):
        parent = make_intrinsic_parent(tmp_path, weight=1.0, horizon=50, feature_dim=32, predictor_batch=64)
        updates = _observe_updates(parent, 100)
        assert [identity for identity, _ in updates] == [1]

    def test_rnd_loss_tracks_latest_value(self, tmp_path):
        parent = make_intrinsic_parent(tmp_path, weight=1.0, horizon=50, feature_dim=32, predictor_batch=64)
        (first,) = _observe_updates(parent, 70)
        (second,) = _observe_updates(parent, 70)
        assert (first[0], second[0]) == (1, 2)
        assert first[1] != second[1]
