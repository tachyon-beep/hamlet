"""Token checkpoint gates + cross-universe token-net load (token-obs unit 3 Task 9).

Additive alongside the existing gates (nothing here replaces the live obs-dim/uuid
path — that severing is Task 10):

- `attach_universe_metadata` stamps `token_type_schema_hash` + `layout_hash`;
- `assert_checkpoint_dimensions(architecture_type="token_set")` gates on the
  type-schema hash INSTEAD of obs-dim/uuids (the token-net path, dead until Task 10);
- `assert_checkpoint_dimensions(architecture_type="feedforward"|...)` adds the
  layout-hash gate ALONGSIDE the obs-dim/uuid legs (the flat-net capability);
- `load_token_network_state_by_type` loads by ModuleDict type key: intersection,
  both directions reported, payload-schema mismatch refuses;
- `VectorizedPopulation.load_token_network_cross_universe` resets optimizer,
  re-copies the target net, and resets RND state through its existing surface.
"""

from __future__ import annotations

from pathlib import Path
from weakref import ref

import pytest
import torch

from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import make_parent
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent
from townlet.agent.networks import TokenSetQNetwork
from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    assert_checkpoint_dimensions,
    assert_checkpoint_identity,
    assert_checkpoint_layout_hash,
    assert_checkpoint_token_type_schema_hash,
    attach_universe_metadata,
    load_token_network_state_by_type,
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
    return UniverseCompiler().compile(Path("configs/test/model_config"), primary_level="L0_test")


@pytest.fixture(scope="module")
def token_set_universe():
    return UniverseCompiler().compile(Path("configs/test/token_set_smoke"), primary_level="L0_test")


@pytest.fixture()
def checkpoint(compiled_universe) -> dict[str, object]:
    payload: dict[str, object] = {}
    attach_universe_metadata(payload, compiled_universe)
    return payload


def _static(count: int, prefix: str) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="static", filler_ref=f"{prefix}:{i}", scope=None) for i in range(count))


def _dynamic(count: int, prefix: str) -> tuple[SlotBinding, ...]:
    return tuple(SlotBinding(slot_index=i, filler_kind="dynamic", filler_ref=f"{prefix}:{i}", scope=None) for i in range(count))


def _type(type_name: str, bindings: tuple[SlotBinding, ...]) -> TokenTypeSchema:
    empty_context = (0.0,) * len(PAYLOAD_SCHEMAS[type_name])
    return build_token_type(
        type_name,
        bindings,
        slot_context_payloads=tuple(empty_context for _ in bindings),
        effect_catalog_contexts=(),
    )


def spec_with_affordances() -> TokenSpec:
    return TokenSpec(
        types=(
            _type("self", _static(1, "self")),
            _type("meter", _static(2, "meter")),
            _type("affordance", _static(2, "aff")),
        ),
        position_rank=2,
        transport_version=TOKEN_TRANSPORT_VERSION,
    )


def spec_with_items() -> TokenSpec:
    return TokenSpec(
        types=(
            _type("self", _static(1, "self")),
            _type("meter", _static(3, "meter")),
            _type("item", _dynamic(2, "item")),
        ),
        position_rank=2,
        transport_version=TOKEN_TRANSPORT_VERSION,
    )


def make_net(spec: TokenSpec, *, action_dim: int = 5) -> TokenSetQNetwork:
    return TokenSetQNetwork(
        token_spec=spec,
        action_dim=action_dim,
        token_embed_dim=16,
        q_head_hidden_dim=32,
        aggregator_type="mean",
        num_heads=None,
    )


class TestAttachStampsTokenHashes:
    def test_both_hashes_stamped(self, checkpoint, compiled_universe) -> None:
        level = compiled_universe.get_level(compiled_universe.metadata.primary_level)
        assert checkpoint["token_type_schema_hash"] == level.token_type_schema_hash
        assert checkpoint["layout_hash"] == level.layout_hash

    def test_the_provenance_fields_all_stay(self, checkpoint, compiled_universe) -> None:
        """Everything but the two ObservationSpec-derived fields and the cache fingerprint survives."""
        for field in (
            "primary_level",
            "action_dim",
            "meter_count",
            "observation_schema_hash",
            "drive_hash",
            "curriculum_hash",
            "bars_hash",
            "affordances_hash",
            "training_hash",
            "brain_hash",
            "pack_brain_hash",
            "vfs_hash",
            "experiment_hash",
            "stratum_hash",
            "environment_hash",
            "actions_hash",
            "items_hash",
            "variables_hash",
        ):
            assert field in checkpoint, f"pre-existing checkpoint field {field!r} went missing"
        # The cache fingerprint is transport, not identity; it is not stamped (hamlet-2dde1015fe).
        assert "config_hash" not in checkpoint
        # Dropped with their producer at the unit-3 cut.
        assert "observation_dim" not in checkpoint
        assert "observation_field_uuids" not in checkpoint


class TestCompactReplayArtifactCut:
    def test_current_boundary_checkpoint_format(self) -> None:
        assert CHECKPOINT_FORMAT_VERSION == 10

    @pytest.mark.parametrize("obsolete", (6, 9))
    def test_identity_refuses_obsolete_version_before_reading_state(self, compiled_universe, obsolete) -> None:
        with pytest.raises(ValueError, match=rf"Unsupported checkpoint version: {obsolete}\nExpected version {CHECKPOINT_FORMAT_VERSION}"):
            assert_checkpoint_identity({"version": obsolete}, compiled_universe, force_new_vfs=False)

    @pytest.mark.parametrize("obsolete", (6, 9))
    def test_outer_version_refuses_before_reading_keys_or_nested_state(self, obsolete) -> None:
        with pytest.raises(ValueError, match=rf"Unsupported checkpoint version: {obsolete}\nExpected version {CHECKPOINT_FORMAT_VERSION}"):
            validate_demo_checkpoint_payload({"version": obsolete, "population_state": object()})

    @pytest.mark.parametrize("invalid_version", (5.0, True))
    def test_outer_version_requires_an_exact_integer(self, invalid_version: object) -> None:
        with pytest.raises(ValueError, match="Unsupported checkpoint version"):
            validate_demo_checkpoint_payload({"version": invalid_version})


class TestTokenNetGate:
    def test_matching_type_schema_hash_passes(self, checkpoint, compiled_universe) -> None:
        """The token path gates on the TYPE-SCHEMA hash alone; a moved LAYOUT (capacities,
        slot bindings) is entity variation a token net absorbs by design."""
        checkpoint["layout_hash"] = "deadbeef" * 8
        assert_checkpoint_dimensions(checkpoint, compiled_universe, architecture_type="token_set")

    def test_mismatch_produces_the_banner(self, checkpoint, compiled_universe) -> None:
        checkpoint["token_type_schema_hash"] = "deadbeef" * 8
        with pytest.raises(ValueError, match="token_type_schema_hash mismatch"):
            assert_checkpoint_dimensions(checkpoint, compiled_universe, architecture_type="token_set")

    def test_missing_hash_refuses(self, checkpoint, compiled_universe) -> None:
        del checkpoint["token_type_schema_hash"]
        with pytest.raises(ValueError, match="missing token_type_schema_hash"):
            assert_checkpoint_token_type_schema_hash(checkpoint, compiled_universe)

    def test_action_dim_still_gated_on_the_token_path(self, checkpoint, compiled_universe) -> None:
        checkpoint["action_dim"] = 999
        with pytest.raises(ValueError, match="action_dim mismatch"):
            assert_checkpoint_dimensions(checkpoint, compiled_universe, architecture_type="token_set")

    @pytest.mark.parametrize("architecture_type", ["token_set", "recurrent"])
    def test_both_token_native_architectures_ignore_layout_variation(self, checkpoint, compiled_universe, architecture_type: str) -> None:
        checkpoint["layout_hash"] = "deadbeef" * 8
        assert_checkpoint_dimensions(checkpoint, compiled_universe, architecture_type=architecture_type)

    def test_live_identity_gate_threads_the_compiled_token_set_type(self, token_set_universe) -> None:
        checkpoint: dict[str, object] = {"version": CHECKPOINT_FORMAT_VERSION}
        attach_universe_metadata(checkpoint, token_set_universe)
        checkpoint["layout_hash"] = "deadbeef" * 8
        assert assert_checkpoint_identity(checkpoint, token_set_universe, force_new_vfs=False) is True


class TestFlatNetLayoutGate:
    def test_matching_layout_passes(self, checkpoint, compiled_universe) -> None:
        assert_checkpoint_dimensions(checkpoint, compiled_universe, architecture_type="feedforward")

    def test_layout_mismatch_refuses_for_flat_nets(self, checkpoint, compiled_universe) -> None:
        checkpoint["layout_hash"] = "deadbeef" * 8
        with pytest.raises(ValueError, match="layout_hash mismatch"):
            assert_checkpoint_dimensions(checkpoint, compiled_universe, architecture_type="feedforward")

    def test_missing_layout_hash_refuses(self, checkpoint, compiled_universe) -> None:
        del checkpoint["layout_hash"]
        with pytest.raises(ValueError, match="missing layout_hash"):
            assert_checkpoint_layout_hash(checkpoint, compiled_universe)

    def test_the_default_path_is_the_flat_path(self, checkpoint, compiled_universe) -> None:
        """`architecture_type=None` is a flat reader, so the layout gate runs there too —
        the promotion this task owns. The obs-dim / field-uuid legs it replaces are gone
        with their producer."""
        checkpoint["layout_hash"] = "deadbeef" * 8
        with pytest.raises(ValueError, match="layout_hash mismatch"):
            assert_checkpoint_dimensions(checkpoint, compiled_universe)


class TestLoadByTypeKey:
    def test_intersection_loads_shared_types_only(self) -> None:
        torch.manual_seed(3)
        source_net = make_net(spec_with_affordances())
        target_net = make_net(spec_with_items())
        fresh_item_weight = target_net.encoder.encoders["item"].weight.detach().clone()

        report = load_token_network_state_by_type(target_net, source_net.state_dict())

        assert report.loaded_types == ("meter", "self")
        assert report.cold_started_types == ("item",)
        assert report.dropped_types == ("affordance",)
        # Shared types carry the SOURCE weights (meter capacity differs — 2 vs 3 —
        # and must not matter: capacities are entity variation, not weight shape).
        assert torch.equal(target_net.encoder.encoders["meter"].weight, source_net.encoder.encoders["meter"].weight)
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
        doctored["encoder.encoders.meter.weight"] = doctored["encoder.encoders.meter.weight"][:, :-2]
        with pytest.raises(ValueError, match="payload-schema mismatch"):
            load_token_network_state_by_type(target_net, doctored)

    @pytest.mark.parametrize("missing", [True, False], ids=["missing-embedding", "unexpected-encoder-parameter"])
    def test_incomplete_shared_type_refuses_before_any_weight_changes(self, missing: bool) -> None:
        source = dict(make_net(spec_with_affordances()).state_dict())
        target = make_net(spec_with_items())
        before = {key: tensor.clone() for key, tensor in target.state_dict().items()}
        if missing:
            del source["encoder.type_embeddings.meter"]
        else:
            source["encoder.encoders.meter.extra"] = torch.ones(1)
        with pytest.raises(ValueError, match="payload-schema mismatch"):
            load_token_network_state_by_type(target, source)
        for key, tensor in target.state_dict().items():
            assert torch.equal(tensor, before[key])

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
            load_token_network_state_by_type(torch.nn.Linear(4, 4), {})


class TestCrossUniverseLoadResets:
    def test_resets_optimizer_target_and_rnd(self, token_set_universe) -> None:
        torch.manual_seed(11)
        rig = make_parent(token_set_universe, "rnd", "shared")
        population = rig.population
        assert isinstance(population.q_network, TokenSetQNetwork)
        rig.enter()
        population.step_population(rig.env)
        rig.complete()
        assert len(population.optimizer.state) > 0 and population.training_step_counter > 0
        before = rig.bank.checkpoint_state()["shared_backend"]["native"]
        stale_backend = rig.bank._shared.call(ref, lineage=None)
        assert before["reward_rms_count"] > 1

        # This compact source shares only self and meter encoders with the receiving net.
        source_spec = spec_with_affordances()
        source_spec = TokenSpec(source_spec.types[:2], source_spec.position_rank, source_spec.transport_version)
        source_net = make_net(source_spec, action_dim=rig.env.action_dim)
        report = population.load_token_network_cross_universe(source_net.state_dict())

        assert report.loaded_types == ("meter", "self")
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

    def test_initial_transfer_and_first_episode(self, token_set_universe):
        rig = make_parent(token_set_universe, "rnd", "per_world")
        rig.bind()
        rig.release = rig.boundary.bootstrap(first_batch_episode=0)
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
        training = compiled_universe.effective_run.training
        worlds = tuple(f"flat-world-{lane}" for lane in range(training.population.size))
        parent = build_authored_parent(Path("configs/test/model_config"), worlds, level_name="L0_test")
        assert parent.population.brain_config.architecture.type == "feedforward"
        with pytest.raises(ValueError, match="token-native architecture"):
            parent.population.load_token_network_cross_universe({})


class TestReviewRound1Pins:
    """Task-9 review fix round: M2 (two-way module loudness), M5 (attach guard),
    I1 (adaptive wrapper reset)."""

    def test_target_only_modules_are_reported_cold(self) -> None:
        """Non-per-type parameters the TARGET has but the checkpoint lacks (attention
        projections loading from a mean checkpoint) keep fresh init and must be
        reported, not silent (task-9 review M2)."""
        source_net = make_net(spec_with_items())
        target_net = TokenSetQNetwork(
            token_spec=spec_with_items(),
            action_dim=5,
            token_embed_dim=16,
            q_head_hidden_dim=32,
            aggregator_type="attention",
            num_heads=2,
        )
        report = load_token_network_state_by_type(target_net, source_net.state_dict())
        assert any("q_proj" in key for key in report.cold_started_modules)
        assert not report.is_clean

    def test_adaptive_wrapper_annealing_state_resets(self, token_set_universe) -> None:
        """Transfer preserves the wrapper while resetting its inner predictor and learned annealing state."""
        torch.manual_seed(13)
        rig = make_parent(token_set_universe, "adaptive_rnd", "shared")
        rig.enter()
        rig.population.step_population(rig.env)
        rig.complete()

        def dirty_wrapper(adaptive):
            assert adaptive.survival_history
            adaptive.anneal_weight()
            assert adaptive.current_intrinsic_weight < adaptive.initial_intrinsic_weight
            return ref(adaptive), ref(adaptive.rnd)

        previous, stale_inner = rig.bank._shared.call(dirty_wrapper, lineage=None)
        source_net = make_net(spec_with_affordances(), action_dim=rig.env.action_dim)
        rig.population.load_token_network_cross_universe(source_net.state_dict())

        def verify_reset(adaptive):
            assert adaptive is previous() and adaptive.rnd is not stale_inner()
            assert adaptive.current_intrinsic_weight == adaptive.initial_intrinsic_weight
            assert adaptive.survival_history == []

        rig.bank._shared.call(verify_reset, lineage=None)
