"""Selected drive projection, transport, executable identity and input custody."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet._fixtures.declaration_docs import learner_dto, run_dto, yaml_document
from townlet.config import exploration_policy as boundary
from townlet.config.exploration_policy import ResolvedExplorationPolicy, resolve_exploration_policy
from townlet.config.intrinsic_config import INTRINSIC_CONFIG_ADAPTER

LEVEL = Path("configs/test/token_set_smoke/levels/L0_test")
_TIME_LIMIT = yaml_document(LEVEL / "level.yaml")["level"]["episode"]["time_limit"]
FAMILIES = ("none", "rnd", "adaptive_rnd", "count_based", "icm")


def _policy(drive, *, worlds):
    return resolve_exploration_policy(
        drive,
        behaviour=learner_dto(LEVEL).behaviour,
        worlds=worlds,
        progress_measure="episode_length",
        progress_better="higher",
    )


@pytest.mark.parametrize("strategy", FAMILIES)
def test_drive_selects_exactly_one_provider(strategy):
    drive = declare_intrinsic(strategy, scope="shared", predictor_batch_size=3)
    policy = _policy(drive, worlds=run_dto(LEVEL).identity.worlds)
    assert policy.strategy == strategy
    restored = ResolvedExplorationPolicy.from_dict(policy.to_dict())
    assert restored.policy_identity == policy.policy_identity
    assert restored.to_dict() == policy.to_dict()
    if strategy in ("rnd", "adaptive_rnd", "icm"):
        assert policy.predictor_batch_size == 3
    if strategy == "none":
        assert policy.provider_parameters == {}
        assert policy.initial_intrinsic_weight == 0


@pytest.mark.parametrize("scope,cardinality,capacity", [("shared", 4, 8), ("per_world", 1, 3)])
def test_capacity_follows_scope_and_declared_predictor_batch(scope, cardinality, capacity):
    policy = _policy(declare_intrinsic("icm", scope=scope, predictor_batch_size=3), worlds=4)
    assert policy.predictor_cardinality == cardinality
    assert policy.max_pending_rows == capacity


@pytest.mark.parametrize(
    "strategy,block,values",
    [
        ("rnd", "rnd_config", {"feature_dim": 17, "learning_rate": 0.002, "predictor_batch_size": 4}),
        (
            "adaptive_rnd",
            "adaptive_config",
            {"min_weight": 0.02, "threshold": 17.0, "decay_rate": 0.8, "target": 0.4, "measure_window": 5},
        ),
        ("count_based", "count_config", {"quantization_width": 0.25, "max_entries": 20}),
        ("icm", "icm_config", {"hidden_dim": 11, "inverse_weight": 0.6, "forward_weight": 0.4}),
    ],
)
def test_each_selected_provider_parameter_changes_identity(strategy, block, values):
    drive = declare_intrinsic(strategy, scope="per_world").model_dump()
    worlds = run_dto(LEVEL).identity.worlds
    initial = _policy(INTRINSIC_CONFIG_ADAPTER.validate_python(drive), worlds=worlds)
    for key, value in values.items():
        changed = deepcopy(drive)
        changed[block][key] = value
        policy = _policy(INTRINSIC_CONFIG_ADAPTER.validate_python(changed), worlds=worlds)
        assert policy.provider_parameters[key] == value
        assert policy.policy_identity != initial.policy_identity


def test_portable_policy_detaches_selected_authoring_and_refuses_unselected_fields():
    policy = _policy(declare_intrinsic("rnd", scope="shared"), worlds=run_dto(LEVEL).identity.worlds)
    payload = policy.to_dict()
    payload["authored_parameters"]["learner_intrinsic"]["rnd_config"]["feature_dim"] = 10
    assert policy.provider_parameters["feature_dim"] == 4
    with pytest.raises(TypeError):
        policy.provider_parameters["feature_dim"] = 10
    payload["authored_parameters"]["learner_intrinsic"]["count_config"] = {"quantization_width": 0.25, "max_entries": 4}
    with pytest.raises(ValueError, match="count_config"):
        ResolvedExplorationPolicy.from_dict(payload)


def test_transition_context_owns_tensor_copies_and_receipt_schema():
    api = boundary
    predecessor, successor = torch.zeros(2, 3), torch.ones(2, 3)
    actions, active = torch.tensor([0, 1]), torch.tensor([True, False])
    context = api.IntrinsicTransitionContext(
        predecessor=predecessor, actions=actions, successor=successor, active_on_entry=active, vector_tick=3
    )
    predecessor.add_(7)
    assert context.predecessor.equal(torch.zeros(2, 3))
    context.predecessor.add_(9)
    assert context.predecessor.equal(torch.zeros(2, 3))
    assert context.successor.equal(successor) and context.vector_tick == 3
    with pytest.raises(ValueError, match="shape"):
        api.IntrinsicTransitionContext(
            predecessor=predecessor, actions=actions[:1], successor=successor, active_on_entry=active, vector_tick=3
        )
    receipt = api.ExplorationServiceReceipt(
        provider="none",
        admitted_rows=0,
        consumed_rows=0,
        dropped_rows=0,
        pending_rows=0,
        optimizer_updates=0,
        mandatory_service_updates=0,
        last_loss=0.0,
        loss_sum=0.0,
        inverse_loss_sum=0.0,
        forward_loss_sum=0.0,
    )
    assert receipt.provider == "none" and receipt.optimizer_updates == 0
