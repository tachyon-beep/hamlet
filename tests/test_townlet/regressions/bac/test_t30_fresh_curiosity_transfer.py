"""BANK supplier contract exercised under a real population and settled ENV release."""

from pathlib import Path

import pytest

from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import make_parent
from townlet.exploration import curiosity_checkpoint as codec
from townlet.universe.compiler import UniverseCompiler


@pytest.fixture(scope="module")
def universe():
    return UniverseCompiler().compile(Path("configs/test/token_set_smoke"), primary_level="L0_test")


def providers(bank):
    if bank["shared_backend"] is not None:
        return [bank["shared_backend"]["native"]]
    return [world["backend"]["backend"] for world in bank["worlds"]]


@pytest.mark.parametrize(
    "family,scope",
    [("none", "shared")]
    + [(family, scope) for family in ("rnd", "adaptive_rnd", "count_based", "icm") for scope in ("shared", "per_world")],
)
def test_retire_destination_tail_at_settled_release(universe, family, scope, monkeypatch):
    rig = make_parent(universe, family, scope)
    pop = rig.population
    rig.enter()
    pop.step_population(rig.env)
    rig.complete(at_horizon=True)
    before = rig.bank.checkpoint_state()
    epsilon = rig.runtime.epsilon
    ledger = pop.clock_ledger
    retired = []

    def fresh_receiver(*, boundary):
        # Model just the receiving POP's selection and accounting; ENV, runtime,
        # BANK, providers, publication and the following episode are genuine.
        epoch, rows = rig.runtime.fresh_learning_for_transfer(boundary=boundary)
        assert boundary.publishing
        pop._clock_ledger = pop.clock_ledger.advance(predictor_dropped_rows=rows)
        retired.append(rows)
        return epoch

    with monkeypatch.context() as patch:
        patch.setattr(rig.runtime, "reset_learning_for_transfer", fresh_receiver)
        pop.load_token_network_cross_universe(pop.q_network.state_dict())

    after = rig.completed_transport()["population_state"]["exploration_state"]["bank"]
    assert after["curiosity_epoch"] == before["curiosity_epoch"] + 1
    assert rig.runtime.epsilon == epsilon
    expected = 0
    if family in ("rnd", "adaptive_rnd", "icm"):
        for old, new in zip(providers(before), providers(after), strict=True):
            counts, clock, pending = codec.native_ledger(old, family)
            new_counts, new_clock, new_pending = codec.native_ledger(new, family)
            assert len(new_pending) == 0
            assert new_counts["dropped_rows"] == counts["dropped_rows"] + len(pending)
            assert new_counts["admitted_rows"] == counts["admitted_rows"]
            assert new_counts["optimizer_updates"] == counts["optimizer_updates"]
            assert new_counts["consumed_rows"] == counts["consumed_rows"]
            for key in ("service_clock_unit", "service_position", "ordinary_updates_at_position"):
                assert clock[key] == new_clock[key]
            if family == "adaptive_rnd":
                assert old["survival_history"] and not new["survival_history"]
                assert new["current_intrinsic_weight"] == new["initial_intrinsic_weight"]
            old_model = old["rnd_state"] if family == "adaptive_rnd" else old
            fresh_model = new["rnd_state"] if family == "adaptive_rnd" else new
            network = "forward_model" if family == "icm" else "predictor_network"
            assert not codec.same(old_model[network], fresh_model[network])
            assert not fresh_model["optimizer"]["state"]
            expected += len(pending)
        assert expected > 0
    assert retired == [expected]
    assert pop.clock_ledger == ledger.advance(predictor_dropped_rows=expected)
    transport = rig.completed_transport()
    restored = make_parent(universe, family, scope)
    restored.restore_completed(transport)
    restored.enter(batch=1)
    restored.population.step_population(restored.env)
    restored.complete()
    following = restored.completed_transport()["population_state"]
    assert following["clock_ledger"]["vector_ticks"] == ledger.vector_ticks + 1


def test_final_private_owner_refusal_leaves_all_candidates_unpublished(universe, monkeypatch):
    rig = make_parent(universe, "adaptive_rnd", "per_world")
    rig.enter()
    rig.population.step_population(rig.env)
    rig.complete()
    before = rig.completed_transport()["population_state"]
    owners = [rig.bank._owners[world] for world in sorted(rig.bank.world_ids)]
    owner_type = type(owners[0])
    validate = owner_type.validate_prepared
    seen = []
    boundaries = []

    def refuse_last(owner, prepared, *, lineage):
        validate(owner, prepared, lineage=lineage)
        seen.append(owner)
        if owner is owners[-1]:
            raise ValueError("refuse final candidate")

    def fresh_receiver(*, boundary):
        boundaries.append(boundary)
        return rig.runtime.fresh_learning_for_transfer(boundary=boundary)[0]

    with monkeypatch.context() as patch:
        patch.setattr(owner_type, "validate_prepared", refuse_last)
        patch.setattr(rig.runtime, "reset_learning_for_transfer", fresh_receiver)
        with pytest.raises(ValueError, match="refuse final candidate"):
            rig.population.load_token_network_cross_universe(rig.population.q_network.state_dict())

    assert seen == owners
    assert len(boundaries) == 1 and not boundaries[0].publishing
    assert codec.same(rig.completed_transport()["population_state"], before)
    with pytest.raises(ValueError, match="expired"):
        rig.runtime.fresh_learning_for_transfer(boundary=boundaries[0])
