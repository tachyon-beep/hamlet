"""Token checkpoint gates + cross-universe token-net load.

Additive alongside the existing gates (nothing here replaces the live obs-dim/uuid
path):

- `attach_universe_metadata` stamps `token_type_schema_hash` + `layout_hash`;
- `Token-set encoder checkpoint validation` gates on the
  type-schema hash INSTEAD of obs-dim/uuids (the token-net path);
- `Flat encoder checkpoint validation` adds the
  layout-hash gate ALONGSIDE the obs-dim/uuid legs (the flat-net capability);
- `load_token_network_state_by_type` loads by ModuleDict type key: intersection,
  both directions reported, payload-schema mismatch refuses;
- `VectorizedPopulation.load_token_network_cross_universe` resets optimizer,
  re-copies the target net, and resets RND state through its existing surface.
"""

from __future__ import annotations

import re
from pathlib import Path
from weakref import ref

import pytest
import torch

from tests.test_townlet._fixtures.brain_configs import token_brain
from tests.test_townlet.helpers.transfer_identities import NO_IDENTITIES
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import make_parent
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent
from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import QNetwork
from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    DEMO_CHECKPOINT_KEYS,
    assert_checkpoint_dimensions,
    assert_checkpoint_identity,
    assert_checkpoint_layout_hash,
    assert_checkpoint_token_type_schema_hash,
    attach_universe_metadata,
    load_token_network_state_by_type,
    load_token_network_state_by_type_with_policy,
    validate_demo_checkpoint_payload,
)
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import (
    PAYLOAD_SCHEMAS,
    TOKEN_TRANSPORT_VERSION,
    SlotBinding,
    TokenSpec,
    TokenTypeSchema,
    build_token_type,
)


@pytest.fixture(scope="module")
def compiled_universe():
    return UniverseCompiler().compile(Path("configs/test/model_config"))


@pytest.fixture(scope="module")
def token_set_universe():
    return UniverseCompiler().compile(Path("configs/test/token_set_smoke"))


@pytest.fixture()
def token_set_checkpoint(token_set_universe) -> dict[str, object]:
    payload: dict[str, object] = {}
    attach_universe_metadata(payload, token_set_universe, "L0_test")
    return payload


@pytest.fixture()
def checkpoint(compiled_universe) -> dict[str, object]:
    payload: dict[str, object] = {}
    attach_universe_metadata(payload, compiled_universe, "L0_test")
    return payload


def _static(count: int, prefix: str) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="static", filler_ref=f"{prefix}:{i}", scope=None) for i in range(count))


def _dynamic(count: int, prefix: str) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="dynamic", filler_ref=f"{prefix}:{i}", scope=None) for i in range(count))


def _agent_variables(count: int) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="static", filler_ref=f"var:{i}", scope="agent") for i in range(count))


def _type(type_name: str, bindings: tuple[SlotBinding, ...]) -> TokenTypeSchema:
    empty_context = (0.0,) * len(PAYLOAD_SCHEMAS[type_name])
    return build_token_type(
        type_name,
        bindings,
        slot_context_payloads=tuple(empty_context for _ in bindings),
        catalog_contexts=(),
    )


def spec_with_affordances() -> TokenSpec:
    return TokenSpec(
        types=(
            _type("self", _static(1, "self")),
            _type("affordance", _static(2, "aff")),
            _type("variable_element", _agent_variables(2)),
        ),
        position_rank=2,
        transport_version=TOKEN_TRANSPORT_VERSION,
        traits={},
    )


def spec_with_items() -> TokenSpec:
    return TokenSpec(
        types=(
            _type("self", _static(1, "self")),
            _type("item", _dynamic(2, "item")),
            _type("variable_element", _agent_variables(3)),
        ),
        position_rank=2,
        transport_version=TOKEN_TRANSPORT_VERSION,
        traits={},
    )


def make_net(spec: TokenSpec, *, action_dim: int = 5) -> QNetwork:
    return NetworkFactory.build(
        token_brain(embed_dim=16, head_width=32, aggregator={"type": "mean"}, row_encoder=None),
        obs_dim=spec.total_dims,
        action_dim=action_dim,
        token_spec=spec,
    )


class TestAttachStampsTokenHashes:
    def test_both_hashes_stamped(self, checkpoint, compiled_universe) -> None:
        level = compiled_universe.get_level("L0_test")
        assert checkpoint["token_type_schema_hash"] == level.token_type_schema_hash
        assert checkpoint["layout_hash"] == level.layout_hash

    def test_the_provenance_fields_all_stay(self, checkpoint, compiled_universe) -> None:
        """Everything but the two ObservationSpec-derived fields and the cache fingerprint survives."""
        for field in (
            "level_name",
            "action_dim",
            "agent_state_names",
            "observation_schema_hash",
            "drive_hash",
            "level_hash",
            "affordances_hash",
            "learner_hash",
            "run_hash",
            "brain_hash",
            "pack_brain_hash",
            "vfs_hash",
            "experiment_hash",
            "stratum_hash",
            "groups_hash",
            "actions_hash",
            "items_hash",
            "variables_hash",
        ):
            assert field in checkpoint, f"pre-existing checkpoint field {field!r} went missing"
        # The cache fingerprint is transport, not identity; it is not stamped.
        assert "config_hash" not in checkpoint
        # Dropped with their producer, the ObservationSpec.
        assert "observation_dim" not in checkpoint
        assert "observation_field_uuids" not in checkpoint


class TestCompactReplayArtifactCut:
    def test_previous_version_names_incompatible_state_and_recovery(self) -> None:
        with pytest.raises(ValueError, match=r"command draws.*VFS expressions.*Please retrain from scratch"):
            validate_demo_checkpoint_payload({"version": CHECKPOINT_FORMAT_VERSION - 1, "population_state": object()})

    def test_current_boundary_checkpoint_format(self) -> None:
        assert {
            "run_id",
            "run_identity",
            "command_draw_domain",
            "sink_envelope",
            "checkpoint_boundary",
            "load_guarantees",
        } <= DEMO_CHECKPOINT_KEYS
        assert DEMO_CHECKPOINT_KEYS.isdisjoint({"training_config", "training_hash", "execution_identity", "effective_execution_hash"})

    @pytest.mark.parametrize("obsolete", (6, 9, 10, 22))
    def test_identity_refuses_obsolete_version_before_reading_state(self, compiled_universe, obsolete) -> None:
        with pytest.raises(ValueError, match=rf"Unsupported checkpoint version: {obsolete}\nExpected version {CHECKPOINT_FORMAT_VERSION}"):
            assert_checkpoint_identity({"version": obsolete}, compiled_universe, "L0_test")

    @pytest.mark.parametrize("obsolete", (6, 9, 10, 22))
    def test_outer_version_refuses_before_reading_keys_or_nested_state(self, obsolete) -> None:
        with pytest.raises(ValueError, match=rf"Unsupported checkpoint version: {obsolete}\nExpected version {CHECKPOINT_FORMAT_VERSION}"):
            validate_demo_checkpoint_payload({"version": obsolete, "population_state": object()})

    @pytest.mark.parametrize("invalid_version", (5.0, True))
    def test_outer_version_requires_an_exact_integer(self, invalid_version: object) -> None:
        with pytest.raises(ValueError, match="Unsupported checkpoint version"):
            validate_demo_checkpoint_payload({"version": invalid_version})


class TestTokenNetGate:
    def test_matching_type_schema_hash_passes(self, token_set_checkpoint, token_set_universe) -> None:
        """The token path gates on the TYPE-SCHEMA hash alone; a moved LAYOUT (capacities,
        slot bindings) is entity variation a token net absorbs by design."""
        token_set_checkpoint["layout_hash"] = "deadbeef" * 8
        assert_checkpoint_dimensions(token_set_checkpoint, token_set_universe, "L0_test")

    def test_mismatch_produces_the_banner(self, token_set_checkpoint, token_set_universe) -> None:
        token_set_checkpoint["token_type_schema_hash"] = "deadbeef" * 8
        with pytest.raises(ValueError, match="token_type_schema_hash mismatch"):
            assert_checkpoint_dimensions(token_set_checkpoint, token_set_universe, "L0_test")

    def test_missing_hash_refuses(self, token_set_checkpoint, token_set_universe) -> None:
        del token_set_checkpoint["token_type_schema_hash"]
        with pytest.raises(ValueError, match="missing token_type_schema_hash"):
            assert_checkpoint_token_type_schema_hash(token_set_checkpoint, token_set_universe, "L0_test")

    def test_action_dim_still_gated_on_the_token_path(self, token_set_checkpoint, token_set_universe) -> None:
        token_set_checkpoint["action_dim"] = 999
        with pytest.raises(ValueError, match="action_dim mismatch"):
            assert_checkpoint_dimensions(token_set_checkpoint, token_set_universe, "L0_test")

    def test_live_identity_gate_threads_the_compiled_token_set_type(self, token_set_universe) -> None:
        checkpoint: dict[str, object] = {"version": CHECKPOINT_FORMAT_VERSION}
        attach_universe_metadata(checkpoint, token_set_universe, "L0_test")
        checkpoint["layout_hash"] = "deadbeef" * 8
        assert assert_checkpoint_identity(checkpoint, token_set_universe, "L0_test") is True


class TestFlatNetLayoutGate:
    def test_matching_layout_passes(self, checkpoint, compiled_universe) -> None:
        assert_checkpoint_dimensions(checkpoint, compiled_universe, "L0_test")

    def test_layout_mismatch_refuses_for_flat_nets(self, checkpoint, compiled_universe) -> None:
        checkpoint["layout_hash"] = "deadbeef" * 8
        with pytest.raises(ValueError, match="layout_hash mismatch"):
            assert_checkpoint_dimensions(checkpoint, compiled_universe, "L0_test")

    def test_missing_layout_hash_refuses(self, checkpoint, compiled_universe) -> None:
        del checkpoint["layout_hash"]
        with pytest.raises(ValueError, match="missing layout_hash"):
            assert_checkpoint_layout_hash(checkpoint, compiled_universe, "L0_test")


class TestLoadByTypeKey:
    def test_intersection_loads_shared_types_only(self) -> None:
        torch.manual_seed(3)
        source_net = make_net(spec_with_affordances())
        target_net = make_net(spec_with_items())
        fresh_item_weight = target_net.encoder.encoders["item"].weight.detach().clone()

        report = load_token_network_state_by_type(target_net, source_net.state_dict())

        assert report.loaded_types == ("self", "variable_element")
        assert report.cold_started_types == ("item",)
        assert report.dropped_types == ("affordance",)
        # Shared types carry the SOURCE weights (variable capacity differs — 2 vs 3 —
        # and must not matter: capacities are entity variation, not weight shape).
        assert torch.equal(target_net.encoder.encoders["variable_element"].weight, source_net.encoder.encoders["variable_element"].weight)
        assert torch.equal(target_net.encoder.type_embeddings["self"], source_net.encoder.type_embeddings["self"])
        # The cold-started type keeps its fresh init.
        assert torch.equal(target_net.encoder.encoders["item"].weight, fresh_item_weight)
        # Q-head shapes match here, so it transfers mechanically.
        assert report.cold_started_modules == ()
        assert not report.is_clean

    def test_report_is_loud(self, caplog) -> None:
        source_net = make_net(spec_with_affordances())
        target_net = make_net(spec_with_items())
        with caplog.at_level("WARNING"):
            load_token_network_state_by_type(target_net, source_net.state_dict())
        assert any("roster mismatch" in record.message for record in caplog.records)

    def test_payload_schema_mismatch_refuses(self) -> None:
        """A shared type whose parameter shapes differ means the checkpoint came from
        an engine with different payload schemas (widths are engine constants) —
        refuse, never partially load."""
        source_net = make_net(spec_with_affordances())
        target_net = make_net(spec_with_items())
        doctored = dict(source_net.state_dict())
        doctored["encoder.encoders.variable_element.weight"] = doctored["encoder.encoders.variable_element.weight"][:, :-2]
        with pytest.raises(ValueError, match="payload-schema mismatch"):
            load_token_network_state_by_type(target_net, doctored)

    @pytest.mark.parametrize("missing", [True, False], ids=["missing-embedding", "unexpected-encoder-parameter"])
    def test_incomplete_shared_type_refuses_before_any_weight_changes(self, missing: bool) -> None:
        source = dict(make_net(spec_with_items()).state_dict())
        target = make_net(spec_with_items())
        before = {key: tensor.clone() for key, tensor in target.state_dict().items()}
        earlier_key = "encoder.encoders.variable_element.bias"
        source[earlier_key] = before[earlier_key] + 1
        if missing:
            key = "encoder.type_embeddings.variable_element"
            disposition = "cold-started target parameters"
            del source[key]
        else:
            key = "encoder.encoders.variable_element.extra"
            disposition = "discarded source parameters"
            source[key] = torch.ones(1)
        assert earlier_key < key
        assert not torch.equal(source[earlier_key], before[earlier_key])
        with pytest.raises(ValueError, match=rf"strict_complete.*{disposition}.*{re.escape(key)}"):
            load_token_network_state_by_type_with_policy(target, source, parameter_policy="strict_complete", **NO_IDENTITIES)
        for key, tensor in target.state_dict().items():
            assert torch.equal(tensor, before[key]), key

    def test_action_dim_mismatch_cold_starts_q_head(self) -> None:
        source_net = make_net(spec_with_affordances(), action_dim=7)
        target_net = make_net(spec_with_items(), action_dim=5)
        report = load_token_network_state_by_type(target_net, source_net.state_dict())
        assert any(key.startswith("q_head.3.") for key in report.cold_started_modules)

    def test_identical_roster_loads_clean(self) -> None:
        source_net = make_net(spec_with_items())
        target_net = make_net(spec_with_items())
        report = load_token_network_state_by_type(target_net, source_net.state_dict())
        assert report.is_clean
        for key, tensor in source_net.state_dict().items():
            assert torch.equal(target_net.state_dict()[key], tensor)

    def test_refuses_non_token_networks(self) -> None:
        with pytest.raises(ValueError, match="requires a token-native Q-network"):
            load_token_network_state_by_type(torch.nn.Linear(4, 4), make_net(spec_with_items()).state_dict())


class TestCrossUniverseLoadResets:
    def test_resets_optimizer_target_and_rnd(self, token_set_universe) -> None:
        torch.manual_seed(11)
        rig = make_parent(token_set_universe, "rnd", "shared")
        population = rig.population
        assert isinstance(population.q_network, QNetwork)
        rig.enter()
        population.step_population(rig.env)
        rig.complete()
        assert len(population.optimizer.state) > 0 and population.training_step_counter > 0
        before = rig.bank.checkpoint_state()["shared_backend"]["native"]
        stale_backend = rig.bank._shared.call(ref, lineage=None)
        assert before["reward_rms_count"] > 1

        # This compact source shares only self and variable encoders with the receiving net.
        source_spec = spec_with_affordances()
        source_spec = TokenSpec((source_spec.types[0], source_spec.types[2]), source_spec.position_rank, source_spec.transport_version, {})
        # The receiving pack's own brain, so the shared types' parameters agree in shape and name.
        brain = token_set_universe.get_level("L0_test").brain
        source_net = NetworkFactory.build(brain, obs_dim=source_spec.total_dims, action_dim=rig.env.action_dim, token_spec=source_spec)
        report = population.load_token_network_cross_universe(source_net.state_dict())

        # The receiving pack declares slot_identity: learned, and a headerless state carries no
        # slot table: both shared types load their per-type weights and keep their own tables.
        assert report.partial_types == ("self", "variable_element") and report.loaded_types == ()
        unloaded = report.cold_started_parameters + report.dropped_parameters
        for type_name in report.partial_types:
            assert f"encoder.slot_embeddings.{type_name}" in report.cold_started_parameters
            assert not [
                key for key in unloaded if key.startswith((f"encoder.encoders.{type_name}.", f"encoder.type_embeddings.{type_name}"))
            ]
        # Target re-copied from the freshly loaded online net.
        for key, tensor in population.q_network.state_dict().items():
            assert torch.equal(population.target_network.state_dict()[key], tensor)
        # Optimizer moments reset.
        assert len(population.optimizer.state) == 0
        assert population.training_step_counter == 0
        assert population.exploration is rig.runtime
        assert rig.bank._shared.call(lambda provider: provider is stale_backend(), lineage=None) is False
        after = rig.bank.checkpoint_state()["shared_backend"]["native"]
        assert after["reward_rms_count"] < before["reward_rms_count"]
        assert any(not torch.equal(after["predictor_network"][k], value) for k, value in before["predictor_network"].items())

    @pytest.mark.parametrize("family", ["none", "count_based", "rnd", "adaptive_rnd", "icm"])
    @pytest.mark.parametrize("scope", ["shared", "per_world"])
    def test_repeated_transfer_survives_native_resume_and_next_update(self, token_set_universe, family, scope):
        from townlet.exploration import curiosity_checkpoint as codec

        rig = make_parent(token_set_universe, family, scope)
        pop = rig.population
        rig.enter()
        pop.step_population(rig.env)
        rig.complete()
        initial = rig.completed_transport()["population_state"]
        assert initial["training_step_counter"] == initial["clock_ledger"]["optimizer_updates"] > 0
        incoming = make_net(spec_with_affordances(), action_dim=rig.env.action_dim).state_dict()
        for epoch in (1, 2):
            pop.load_token_network_cross_universe(incoming)
            transport = rig.completed_transport()
            saved = transport["population_state"]
            assert saved["optimizer_update_origin"] == dict(curiosity_epoch=epoch, lifetime_updates=initial["training_step_counter"])
            assert saved["training_step_counter"] == 0 and not saved["optimizer"]["state"]
            assert saved["clock_ledger"] == initial["clock_ledger"]
            assert codec.same(saved["replay_buffer"], initial["replay_buffer"])
            runtime = saved["exploration_state"]
            for key in ("selector", "cadence"):
                assert codec.same(runtime[key], initial["exploration_state"][key])
            bank = runtime["bank"]
            before = initial["exploration_state"]["bank"]
            for key in ("step", "completion"):
                assert codec.same(bank[key], before[key])
            assert bank["curiosity_epoch"] == epoch
            if family in ("rnd", "adaptive_rnd", "icm"):
                if scope == "shared":
                    pairs = [(before["shared_backend"]["native"], bank["shared_backend"]["native"])]
                else:
                    pairs = [
                        (old["backend"]["backend"], new["backend"]["backend"])
                        for old, new in zip(before["worlds"], bank["worlds"], strict=True)
                    ]
                for old, new in pairs:
                    old_counters, _, old_tail = codec.native_ledger(old, family)
                    new_counters, _, new_tail = codec.native_ledger(new, family)
                    assert old_counters["admitted_rows"] == new_counters["admitted_rows"]
                    assert codec.same(old_tail, new_tail)

        receiver = make_parent(token_set_universe, family, scope)
        receiver.restore_completed(transport)
        assert codec.same(receiver.completed_transport()["population_state"], saved)
        receiver.enter(batch=1)
        receiver.population.step_population(receiver.env)
        receiver.complete()
        after = receiver.completed_transport()["population_state"]
        assert after["training_step_counter"] > 0
        assert after["clock_ledger"]["optimizer_updates"] == initial["training_step_counter"] + after["training_step_counter"]
        assert after["optimizer_update_origin"] == saved["optimizer_update_origin"]
        for world in after["exploration_state"]["bank"]["worlds"]:
            assert world["phase_cache"]["service"]["event_id"]["curiosity_epoch"] == 2

    @pytest.mark.parametrize("scope", ["per_world", "shared"])
    def test_fresh_adaptive_transfer_after_distinct_measured_boundaries(self, token_set_universe, scope):
        rig = make_parent(token_set_universe, "adaptive_rnd", scope)
        for batch in (0, 1):
            rig.enter(batch)
            rig.population.step_population(rig.env)
            rig.complete(at_horizon=True)
            rig.population.load_token_network_cross_universe(rig.population.q_network.state_dict())
            saved = rig.completed_transport()
            completion = saved["population_state"]["exploration_state"]["bank"]["completion"]
            assert all(not row["measure_history"] for row in completion["adaptive_before"].values())
            rig = make_parent(token_set_universe, "adaptive_rnd", scope)
            rig.restore_completed(saved)
            assert rig.population.curriculum.get_stage_info(0)["episodes_at_stage"] == batch + 1

    def test_initial_transfer_and_first_episode(self, token_set_universe):
        rig = make_parent(token_set_universe, "rnd", "per_world")
        rig.bind()
        rig.release = rig.boundary.bootstrap()
        rig.env.install_boundary_release(rig.release)
        incoming = make_net(spec_with_affordances(), action_dim=rig.env.action_dim).state_dict()
        rig.population.load_token_network_cross_universe(incoming)
        state = rig.bank.checkpoint_state()
        assert state["bank_phase"] == "initial" and state["learning_reset_origin"]["boundary"] is None
        rig.enter()
        with pytest.raises(ValueError, match="world phase"):
            rig.population.load_token_network_cross_universe(incoming)
        rig.population.step_population(rig.env)
        rig.complete()
        saved = rig.completed_transport()["population_state"]
        assert saved["optimizer_update_origin"] == dict(curiosity_epoch=1, lifetime_updates=0)
        assert saved["training_step_counter"] == saved["clock_ledger"]["optimizer_updates"] > 0

    def test_refused_transfer_preserves_checkpoint_and_expires_grant(self, token_set_universe, monkeypatch):
        from townlet.exploration import curiosity_checkpoint as codec

        rig = make_parent(token_set_universe, "adaptive_rnd", "per_world")
        rig.enter()
        rig.population.step_population(rig.env)
        rig.complete()
        saved = rig.completed_transport()["population_state"]
        incoming = make_net(spec_with_affordances(), action_dim=rig.env.action_dim).state_dict()
        rng = torch.get_rng_state()
        grants = []
        report = rig.bank._report

        def refuse(estimate):
            if estimate.operation == "learning_reset":
                grants.append(rig.env._token_transfer)
                raise ValueError("reset exceeds budget")
            report(estimate)

        with monkeypatch.context() as patch:
            patch.setattr(rig.bank, "_report", refuse)
            with pytest.raises(ValueError, match="reset exceeds budget"):
                rig.population.load_token_network_cross_universe(incoming)
        with pytest.raises(ValueError, match="expired"):
            rig.bank.reset_learning_for_transfer(boundary=grants[0])
        assert torch.equal(rng, torch.get_rng_state())
        assert codec.same(rig.completed_transport()["population_state"], saved)
        rig.population.load_token_network_cross_universe(incoming)
        assert rig.bank.checkpoint_state()["curiosity_epoch"] == 1

    def test_refuses_non_token_population(self, compiled_universe) -> None:
        run = compiled_universe.get_level("L0_test").run
        worlds = tuple(f"flat-world-{lane}" for lane in range(run.identity.worlds))
        parent = build_authored_parent(Path("configs/test/model_config"), worlds, level_name="L0_test")
        assert parent.population.brain_config.encoder.type == "flat_mlp"
        with pytest.raises(ValueError, match=r"brain\.encoder\.type"):
            parent.population.load_token_network_cross_universe({})


class TestReviewRound1Pins:
    """Pins: two-way module loudness, the attach guard and the adaptive wrapper reset."""

    def test_target_only_modules_are_reported_cold(self) -> None:
        """Non-per-type parameters the TARGET has but the checkpoint lacks (attention
        projections loading from a mean checkpoint) keep fresh init and must be
        reported, not silent (task-9 review M2)."""
        source_net = make_net(spec_with_items())
        target_net = NetworkFactory.build(
            token_brain(embed_dim=16, head_width=32, aggregator={"type": "attention", "num_heads": 2}, row_encoder=None),
            obs_dim=spec_with_items().total_dims,
            action_dim=5,
            token_spec=spec_with_items(),
        )
        report = load_token_network_state_by_type(target_net, source_net.state_dict())
        assert any("q_proj" in key for key in report.cold_started_modules)
        assert not report.is_clean

    def test_adaptive_wrapper_annealing_state_resets(self, token_set_universe) -> None:
        """Transfer preserves the wrapper while resetting its inner predictor and learned annealing state."""
        torch.manual_seed(13)
        rig = make_parent(token_set_universe, "adaptive_rnd", "shared")
        # Eight worlds per episode fill the ten-sample window during the second batch.
        for batch in range(2):
            rig.enter(batch)
            rig.population.step_population(rig.env)
            rig.complete(at_horizon=True)

        def dirty_wrapper(adaptive):
            assert len(adaptive.measure_history) == adaptive.measure_window
            assert adaptive.current_intrinsic_weight < adaptive.initial_intrinsic_weight
            return ref(adaptive), ref(adaptive.rnd)

        previous, stale_inner = rig.bank._shared.call(dirty_wrapper, lineage=None)
        source_net = make_net(spec_with_affordances(), action_dim=rig.env.action_dim)
        rig.population.load_token_network_cross_universe(source_net.state_dict())

        def verify_reset(adaptive):
            assert adaptive is previous() and adaptive.rnd is not stale_inner()
            assert adaptive.current_intrinsic_weight == adaptive.initial_intrinsic_weight
            assert adaptive.measure_history == []

        rig.bank._shared.call(verify_reset, lineage=None)


def test_resume_gate_compares_exactly_the_pinned_hash_keys() -> None:
    """A family role change that drops a hash from the resume gate must fail here, loudly.

    Literal on purpose: deriving these from the family registry would only restate it.
    """
    from townlet.training.checkpoint_utils import LEVEL_HASH_KEYS, PACK_HASH_KEYS

    assert len(PACK_HASH_KEYS) == len(set(PACK_HASH_KEYS)) == 6
    assert set(PACK_HASH_KEYS) == {
        "actions_hash",
        "effects_hash",
        "groups_hash",
        "items_hash",
        "stratum_hash",
        "variables_hash",
    }
    assert len(LEVEL_HASH_KEYS) == len(set(LEVEL_HASH_KEYS)) == 12
    assert set(LEVEL_HASH_KEYS) == {
        ("affordances_hash", "affordances"),
        ("arena_hash", "arena"),
        ("brain_hash", "brain"),
        ("level_hash", "level"),
        ("drive_hash", "drive"),
        ("items_appearance_hash", "items_appearance"),
        ("learner_hash", "learner"),
        ("movement_hash", "movement"),
        ("practice_hash", "practice"),
        ("rules_hash", "rules"),
        ("run_hash", "run"),
        ("terminals_hash", "terminals"),
    }


def test_only_optional_families_may_leave_a_gate_hash_empty() -> None:
    """Only optional declarations may have null hashes, including the recorded pack brain."""
    from townlet.universe.families import Role, checkpoint_fields

    assert {field.key: field.role for field in checkpoint_fields(False) if field.nullable} == {
        "effects_hash": Role.GATES_RESUME,
        "items_hash": Role.GATES_RESUME,
        "pack_brain_hash": Role.RECORDED,
    }
    assert {field.key for field in checkpoint_fields(True) if field.nullable} == {
        "arena_hash",
        "candidate_hash",
        "items_appearance_hash",
        "movement_hash",
        "practice_hash",
        "rules_hash",
        "terminals_hash",
    }


def test_family_roles_are_pinned():
    """Which declarations gate resume is a contract: a change here must be deliberate."""
    from townlet.universe.families import FAMILIES, Role

    by_role = {role: sorted(family.key for family in FAMILIES if family.identity is role) for role in Role}
    assert by_role[Role.GATES_RESUME] == [
        "actions",
        "affordances",
        "arena",
        "brain",
        "drive",
        "effects",
        "groups",
        "items",
        "items_appearance",
        "learner",
        "level",
        "movement",
        "practice",
        "rules",
        "run",
        "stratum",
        "terminals",
        "variables",
    ]
    assert by_role[Role.RECORDED] == ["candidate", "evaluation", "evaluation_worlds", "experiment", "measures"]
    assert by_role[Role.GATES_TRANSFER] == []
    assert by_role[Role.NONE] == ["action_labels", "functions", "presentation"]
