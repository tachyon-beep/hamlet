"""Reproduce the provider scaling comparison in the learner reference on the CPU."""

from pathlib import Path

import pytest
import torch
from torch.nn import functional

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet._fixtures.declaration_docs import learner_dto
from tests.test_townlet.helpers.drive import authored_drive, synthetic_context, synthetic_program
from townlet.config.exploration_policy import IntrinsicTransitionContext, resolve_exploration_policy
from townlet.exploration.provider_factory import make_backend


def _provider(strategy):
    declared = declare_intrinsic(strategy, scope="shared", feature_dim=4, hidden_dim=8, base_weight=0.25, initial_weight=0.5, weight="0.5")
    level = Path("configs/test/token_set_smoke/levels/L0_test")
    policy = resolve_exploration_policy(
        declared, behaviour=learner_dto(level).behaviour, worlds=4, progress_measure=None, progress_better=None
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(87)
        backend = make_backend(policy, world_id=None, obs_dim=3, action_dim=2, device="cpu", rng=None, descriptor=None)
    return declared, backend


@pytest.mark.parametrize("strategy", ["icm", "rnd"])
def test_matched_transitions_report_provider_scale_and_delivered_bonus(strategy):
    before = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    after = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.5, 0.0]])
    actions = torch.tensor([0, 1, 0, 1])
    live = torch.ones(4, dtype=torch.bool)
    context = IntrinsicTransitionContext(predecessor=before, successor=after, actions=actions, active_on_entry=live, vector_tick=0)
    declared, provider = _provider(strategy)

    def score(backend, *, update):
        if strategy == "icm":
            return backend.compute_transition_novelty(context, update_stats=update)
        return backend.compute_intrinsic_rewards(after, update_stats=update)

    # Reference calculation uses the provider networks but no provider reward or RMS helper.
    with torch.no_grad():
        if strategy == "icm":
            inputs = torch.cat((provider.encoder(before), functional.one_hot(actions, 2).float()), dim=1)
            difference = provider.forward_model(inputs) - provider.encoder(after)
            raw = 0.5 * difference.square().mean(dim=1)
            expected = raw
        else:
            raw = (provider.fixed_network(after) - provider.predictor_network(after)).square().mean(dim=1)
            expected = raw / (raw.double().square().mean().sqrt().item() + 1e-8)
    torch.testing.assert_close(score(provider, update=False), raw)
    novelty = score(provider, update=True)
    torch.testing.assert_close(novelty, expected)
    assert not novelty.requires_grad

    program = synthetic_program(authored_drive(intrinsic=declared), meters=(), gamma=0.9)
    step = program.bind(worlds=4, device=torch.device("cpu")).apply(
        synthetic_context(program, worlds=4),
        draws=lambda: None,
        phi_entry=None,
        winner=torch.full((4,), -1),
        active=live,
        intrinsic_raw=novelty,
        runtime_intrinsic_scale=torch.full((4,), declared.initial_weight),
    )
    torch.testing.assert_close(step.delivered, expected / 16)
    torch.testing.assert_close(step.components["intrinsic"], step.delivered.double())
    torch.testing.assert_close(step.components["provider_intrinsic_raw"], novelty)
    _, restored = _provider(strategy)
    restored.load_state(provider.checkpoint_state())
    torch.testing.assert_close(score(restored, update=False), novelty, rtol=0, atol=0)
    if strategy == "rnd":
        assert restored.reward_rms.count == provider.reward_rms.count == 4
    print(f"{strategy} mean raw {raw.mean():.9g} scaled {novelty.mean():.9g} bonus {step.delivered.mean():.9g}")
