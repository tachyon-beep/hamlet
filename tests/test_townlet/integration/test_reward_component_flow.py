"""Integration tests for the live reward component ledger."""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.regressions.fixtures.episode_lanes import observe_environment_steps


class TestRewardComponentFlow:
    """Verify components reach environment telemetry."""

    @pytest.fixture
    def training_step(self, rnd_training_parent):
        rig = rnd_training_parent(num_agents=2, feature_dim=64, batch_size=32)
        before = rig.population.current_obs.clone()
        with observe_environment_steps(rig.env) as ticks:
            rig.population.step_population(rig.env)
        (tick,) = ticks
        return before, tick, rig.population.current_obs.clone()

    def test_dac_returns_components(self, training_step):
        """The compiled reward program's components reach the info dict."""
        _, tick, _ = training_step
        info = tick.info

        # Verify components in info dict
        assert "reward_components" in info, "info dict should contain reward_components"
        components = info["reward_components"]
        contributors = ("extrinsic", "intrinsic", "shaping", "adjustment", "composition")
        assert all(components[name].shape == (2,) and components[name].dtype == torch.float64 for name in contributors)
        torch.testing.assert_close(tick.rewards.double(), sum(components[name] for name in contributors))

    def test_components_in_info_dict(self, training_step):
        """step() returns components and intrinsic_weight in info dict."""
        _, tick, _ = training_step
        info = tick.info

        assert "reward_components" in info, "info should have reward_components"
        assert "intrinsic_weight" in info, "info should have intrinsic_weight"

        # Verify intrinsic_weight is a tensor
        assert isinstance(info["intrinsic_weight"], torch.Tensor), "intrinsic_weight should be tensor"
        assert info["intrinsic_weight"].shape == (2,), "intrinsic_weight should match num_agents"

    def test_intrinsic_raw_in_components(self, rnd_training_parent):
        """The compiled reward program exposes raw novelty for every live lane."""
        rig = rnd_training_parent(num_agents=2, feature_dim=64, batch_size=32)
        with observe_environment_steps(rig.env) as ticks:
            rig.population.step_population(rig.env)
        raw = ticks[0].info["reward_components"]["intrinsic_raw"]
        assert raw.shape == (2,) and torch.isfinite(raw).all() and (raw > 0).any()


def _realise(delivery, *, price="payment", fee="0.0", gate="true", amount=2.0, raw=0.0):
    from dataclasses import replace

    from tests.test_townlet._fixtures.curiosity import declare_intrinsic
    from tests.test_townlet.helpers.drive import authored_drive, step_term, synthetic_context, synthetic_program

    authored = authored_drive(
        extrinsic=[step_term("charge", price, gate)],
        shaping=[step_term("fee", fee)],
        intrinsic=declare_intrinsic("count_based", scope="shared", base_weight=1.0),
    )
    program = synthetic_program(
        replace(authored, drive=authored.drive.model_copy(update={"delivery": delivery})),
        meters=("payment",),
        gamma=0.9,
    )
    context = synthetic_context(program, worlds=3, meters={"payment": torch.tensor([amount, 0.0, 0.0])})
    return program.bind(worlds=3, device=torch.device("cpu")).apply(
        context,
        draws=lambda: None,
        winner=torch.full((3,), -1),
        active=torch.tensor([True, True, False]),
        phi_entry=None,
        intrinsic_raw=torch.tensor([raw, 0.0, 0.0]),
        runtime_intrinsic_scale=torch.ones(3),
    )


def test_constant_delivery_only_pays_live_worlds_and_reports_the_adjustment():
    payment = _realise("1.0")
    assert payment.delivered.tolist() == [1.0, 1.0, 0.0]
    assert payment.components["adjustment"].tolist() == [-1.0, 1.0, 0.0]
    assert payment.components["composition"].tolist() == [0.0, 0.0, 0.0]
    assert not payment.fired[:, 2].any()


def test_rounding_survives_cancellation_even_when_the_middle_addend_is_smaller_than_a_double_ulp():
    payment = _realise("combined", amount=1.0e20, raw=1.0, fee="-payment")
    assert payment.delivered.tolist() == [0.0, 0.0, 0.0]
    assert payment.components["adjustment"].tolist() == [0.0, 0.0, 0.0]
    assert payment.components["composition"].tolist() == [-1.0, 0.0, 0.0]


def test_delivery_cap_cannot_hide_faults_but_the_term_guard_excludes_a_bad_world():
    from townlet.environment.reward_ledger import NonFiniteRewardError

    cap = "min(combined, 1.0)"
    guarded = _realise(cap, price="4.0 / payment", gate="payment > 0.0")
    assert guarded.delivered.tolist() == [1.0, 0.0, 0.0]
    with pytest.raises(NonFiniteRewardError) as caught:
        _realise(cap, price="4.0 / payment")
    assert (caught.value.site, caught.value.lane) == ("drive:charge:value", 1)
    assert caught.value.operands["payment"] == 0.0
    with pytest.raises(NonFiniteRewardError) as caught:
        _realise(cap, price="3.0e38 * payment")
    assert caught.value.lane == 0 and "charge" in caught.value.site
