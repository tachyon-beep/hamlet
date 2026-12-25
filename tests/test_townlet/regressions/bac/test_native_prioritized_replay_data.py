"""PER staging, installation identity and committed runner restore."""

from __future__ import annotations

import copy
import multiprocessing
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.bac import test_population_restore
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import make_parent
from tests.test_townlet.regressions.bac.test_population_restore import runner
from tests.test_townlet.regressions.bac.test_replay_rng_custody import (
    _flat_rows,
    _incoming_repair_state,
    _per_request,
    _publication_owner,
)
from tests.test_townlet.regressions.fixtures.replay_config import prioritize_level
from townlet.training.prioritized_replay_buffer import PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION, PrioritizedReplayBuffer
from townlet.training.replay_contract import StagedReplayData
from townlet.universe.compiler import UniverseCompiler

runner_pack = test_population_restore.pack


@pytest.fixture(scope="module")
def per_compiled(tmp_path_factory: pytest.TempPathFactory) -> Any:
    root = Path(__file__).resolve().parents[4]
    config = tmp_path_factory.mktemp("native-per") / "config"
    shutil.copytree(root / "configs/test/brain_variants/feedforward", config)
    enable_per(config)
    return UniverseCompiler().compile(config, use_cache=False)


def enable_per(config: Path) -> None:
    prioritize_level(
        config / "levels" / "L0_0_minimal" / "learner.yaml",
        alpha=0.6,
        beta=0.4,
        annealing=True,
        sampling_mode="successive_without_replacement",
    )


def assert_equal(left: Any, right: Any) -> None:
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for first, second in zip(left, right, strict=True):
            assert_equal(first, second)
    else:
        assert left == right


def prepared_parent(compiled: Any) -> tuple[Any, Any, dict[str, Any]]:
    source, target = make_parent(compiled, level_name="L0_0_minimal"), make_parent(compiled, level_name="L0_0_minimal")
    assert isinstance(source.population.replay_buffer, PrioritizedReplayBuffer)
    assert isinstance(target.population.replay_buffer, PrioritizedReplayBuffer)
    saved = source.population.get_checkpoint_state()
    target.bind()
    plan = target.population.prepare_native_checkpoint_data(saved, mode="initial")
    state = target.population.native_replay_restore_state(plan=plan)
    return target, plan, state


def stage(target: Any, plan: Any, state: dict[str, Any]) -> StagedReplayData:
    return target.population.replay_buffer.stage_native_restore(
        state, expected_obs_dim=target.env.observation_dim, parent_plan=plan, lineage=None
    )


def refuse_without_finalizer(target: Any, plan: Any, data: Any) -> None:
    target.population.replay_buffer.install_native_restore(data, parent_plan=plan, attempt=object(), restored=object(), lineage=None)


def test_native_per_rejects_unissued_parent(per_compiled: Any) -> None:
    target = make_parent(per_compiled, level_name="L0_0_minimal")
    replay = target.population.replay_buffer
    before = replay.serialize()
    with pytest.raises(ValueError):
        stage(target, object(), before)
    assert_equal(replay.serialize(), before)


def test_native_per_stages_real_parent_without_publication(per_compiled: Any) -> None:
    target, plan, state = prepared_parent(per_compiled)
    replay = target.population.replay_buffer
    before = replay.serialize()
    identity = replay.installation_identity
    data = stage(target, plan, state)
    assert replay.installation_identity is identity
    assert type(data) is StagedReplayData
    assert target.population.replay_buffer is replay
    assert_equal(replay.serialize(), before)
    with pytest.raises(TypeError):
        copy.deepcopy(data)
    with pytest.raises((ValueError, RuntimeError)):
        refuse_without_finalizer(target, plan, data)
    assert replay.installation_identity is identity
    assert_equal(replay.serialize(), before)


def test_native_per_rejects_fabricated_data(per_compiled: Any) -> None:
    target, plan, _ = prepared_parent(per_compiled)
    before = target.population.replay_buffer.serialize()
    with pytest.raises(ValueError, match="foreign|fabricated|consumed"):
        refuse_without_finalizer(target, plan, object.__new__(StagedReplayData))
    assert_equal(target.population.replay_buffer.serialize(), before)


def test_native_per_rejects_ordinary_prepared_replay(per_compiled: Any) -> None:
    target, plan, state = prepared_parent(per_compiled)
    replay = target.population.replay_buffer
    prepared = replay.prepare_serialized(state, expected_obs_dim=target.env.observation_dim, lineage=None)
    with pytest.raises(ValueError, match="foreign|fabricated|consumed"):
        refuse_without_finalizer(target, plan, prepared)
    assert_equal(replay.serialize(), state)


def test_native_per_data_survives_later_prepare_currency(per_compiled: Any) -> None:
    target, plan, state = prepared_parent(per_compiled)
    replay = target.population.replay_buffer
    first = stage(target, plan, state)
    second = stage(target, plan, state)
    assert first is not second
    # Read-only oracle: authentic data validity does not borrow an old RNG token.
    assert replay._native_replay_payload(first, parent_plan=plan) is not None
    with pytest.raises((ValueError, RuntimeError)):
        refuse_without_finalizer(target, plan, first)
    assert_equal(replay.serialize(), state)


def test_native_per_data_owns_priority_ids_and_sampler(per_compiled: Any) -> None:
    target, plan, state = prepared_parent(per_compiled)
    replay = target.population.replay_buffer
    expected = copy.deepcopy(state)
    data = stage(target, plan, state)
    # The source-owned payload is inspected only as an assertion oracle.
    material = replay._native_replay_payload(data, parent_plan=plan).material
    assert not np.shares_memory(material.priorities, state["priorities"].numpy())
    assert not np.shares_memory(material.unit_ids, state["unit_ids"].numpy())
    state["priorities"].fill_(777)
    state["unit_ids"].fill_(777)
    state["sampling_rng"]["state"].clear()
    np.testing.assert_array_equal(material.priorities, expected["priorities"])
    np.testing.assert_array_equal(material.unit_ids, expected["unit_ids"])
    assert material.sampler.rng is not None
    assert_equal(material.sampler.rng.bit_generator.state, expected["sampling_rng"]["state"])
    assert_equal(replay.serialize(), expected)


def test_native_per_rejects_foreign_receiver(per_compiled: Any) -> None:
    target, plan, state = prepared_parent(per_compiled)
    other, other_plan, other_state = prepared_parent(per_compiled)
    data = stage(target, plan, state)
    with pytest.raises(ValueError, match="foreign|fabricated|consumed"):
        refuse_without_finalizer(other, other_plan, data)
    assert_equal(other.population.replay_buffer.serialize(), other_state)


def test_native_per_rejects_wrong_parent_plan(per_compiled: Any) -> None:
    target, plan, state = prepared_parent(per_compiled)
    data = stage(target, plan, state)
    _, other_plan, _ = prepared_parent(per_compiled)
    with pytest.raises(ValueError, match="another parent"):
        refuse_without_finalizer(target, other_plan, data)
    assert_equal(target.population.replay_buffer.serialize(), state)


def test_native_per_rejects_lawfully_changed_receiver(per_compiled: Any) -> None:
    target, plan, state = prepared_parent(per_compiled)
    replay = target.population.replay_buffer
    data = stage(target, plan, state)
    replay.configure_sampling(sampling_mode=state["sampling_mode"], rng=np.random.default_rng(198), origin="authored")
    before = replay.serialize()
    with pytest.raises(ValueError, match="changed after staging"):
        refuse_without_finalizer(target, plan, data)
    assert_equal(replay.serialize(), before)


def test_native_per_rejects_foreign_thread(per_compiled: Any) -> None:
    target, plan, state = prepared_parent(per_compiled)
    data = stage(target, plan, state)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(refuse_without_finalizer, target, plan, data)
        with pytest.raises(ValueError, match="process or thread"):
            future.result()
    assert_equal(target.population.replay_buffer.serialize(), state)


@pytest.mark.parametrize("field", ["priorities", "unit_ids", "sampling_rng"])
def test_native_per_rejects_malformed_transport(per_compiled: Any, field: str) -> None:
    target, plan, state = prepared_parent(per_compiled)
    before = target.population.replay_buffer.serialize()
    if field == "priorities":
        state[field][0] = np.nan
    elif field == "unit_ids":
        state[field][0] = 0
    else:
        state[field]["state"] = {}
    with pytest.raises(ValueError):
        stage(target, plan, state)
    assert_equal(target.population.replay_buffer.serialize(), before)


@pytest.mark.parametrize("version", [4, 5])
def test_native_per_rejects_valid_historical_transport(per_compiled: Any, version: int) -> None:
    target, plan, state = prepared_parent(per_compiled)
    replay = target.population.replay_buffer
    before = replay.serialize()
    for field in (
        "unit_ids",
        "next_unit_id",
        "sampling_mode",
        "sampling_origin",
        "sampling_objective_unit",
        "sampling_weight_rule",
        "sampling_rng",
    ):
        del state[field]
    if version == 4:
        for field in (
            "action_dim",
            "legality_mode",
            "next_action_masks",
            "legality_recorded",
        ):
            del state[field]
    state["format_version"] = version
    with pytest.raises(ValueError, match=f"current format_version {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}"):
        replay.validate_serialized(state, expected_obs_dim=target.env.observation_dim)
    with pytest.raises(ValueError, match=f"current format_version {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}"):
        stage(target, plan, state)
    assert_equal(replay.serialize(), before)


def test_raw_installation_identity_and_transport() -> None:
    replay = PrioritizedReplayBuffer(
        8, 0.6, 0.4, True, torch.device("cpu"), sampling_mode="successive_without_replacement", rng=np.random.default_rng(10)
    )
    before = replay.installation_identity
    assert type(before) is object
    assert _publication_owner("per").installation_identity is not before
    with pytest.raises(AttributeError):
        replay.installation_identity = before
    replay.push(*_flat_rows()[:5])
    assert replay.installation_identity is before
    replay.clear()
    replay.push_recorded(*_flat_rows(), collected_stage=0)
    replay.configure_sampling(sampling_mode="successive_without_replacement", rng=np.random.default_rng(18), origin="authored")
    assert replay.installation_identity is before
    replay.sample(1, lineage=None)
    batch = replay.sample_batch(_per_request(), lineage=None)
    replay.update_unit_priorities(batch.unit_ids.numpy(), torch.ones(1))
    replay.update_priorities(np.array([0]), torch.tensor([2.0]))
    replay.anneal_beta(10, 5)
    assert replay.installation_identity is before
    state = replay.serialize()
    assert state["format_version"] == PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
    assert set(state) == set("""
        replay_kind format_version capacity alpha beta beta_initial beta_annealing priorities max_priority position
        size_current action_dim legality_mode unit_ids next_unit_id sampling_mode sampling_origin
        sampling_objective_unit sampling_weight_rule sampling_rng observations actions rewards
        next_observations dones next_action_masks legality_recorded collected_stage reward_layout reward_evidence

    """.split())
    candidate = replay.prepare_serialized(state, expected_obs_dim=1, lineage=None)
    assert replay.installation_identity is before
    replay.load_prepared(candidate, lineage=None)
    first = replay.installation_identity
    assert first is not before
    with pytest.raises(ValueError, match="consumed"):
        replay.load_prepared(candidate, lineage=None)
    assert replay.installation_identity is first
    replay.load_from_serialized(state, lineage=None)
    second = replay.installation_identity
    assert second is not first and second is not before
    assert_equal(state, replay.serialize())
    stale = replay.prepare_serialized(state, expected_obs_dim=1, lineage=None)
    replay.clear()
    with pytest.raises(ValueError, match="destination changed"):
        replay.load_prepared(stale, lineage=None)
    assert replay.installation_identity is second


def test_partial_raw_installation_preserves_marker_and_quarantines_owner() -> None:
    replay = _publication_owner("per")
    identity = replay.installation_identity
    state = _incoming_repair_state(replay)
    candidate = replay.prepare_serialized(state, expected_obs_dim=1, lineage=None)
    replay._fail_publication = True
    with pytest.raises(RuntimeError, match="assignment fault after observations publication"):
        replay.load_prepared(candidate, lineage=None)
    assert torch.equal(replay.observations[:3], state["observations"])
    assert replay._installation_identity is identity
    with pytest.raises(RuntimeError, match="quarantined"):
        _ = replay.installation_identity


def _native_identity_probe(config: Path, root: Path, *, fail: bool) -> None:
    with runner(config, root, 1) as donor:
        donor.run()
        saved = donor.population.replay_buffer.serialize()
        assert saved["size_current"] > 0
    observed = []
    install = PrioritizedReplayBuffer.install_native_restore
    set_field = PrioritizedReplayBuffer.__setattr__

    def observe(owner, data, **kwargs):
        prior = owner.installation_identity
        if fail:

            def inject(receiver, name, value):
                if receiver is owner and name == "actions":
                    # serialize() publishes CPU copies; the live buffer is on the run's device.
                    assert torch.equal(owner.observations[: saved["size_current"]].cpu(), saved["observations"])
                    raise RuntimeError("native assignment fault after observations")
                set_field(receiver, name, value)

            with pytest.MonkeyPatch.context() as fault:
                fault.setattr(PrioritizedReplayBuffer, "__setattr__", inject)
                with pytest.raises(RuntimeError, match="native assignment fault"):
                    install(owner, data, **kwargs)
            assert owner._installation_identity is prior
            with pytest.raises(RuntimeError, match="quarantined"):
                _ = owner.installation_identity
            observed.append(owner)
            raise RuntimeError("verified failed PB publication")
        install(owner, data, **kwargs)
        assert owner.installation_identity is not prior
        observed.append(owner)

    with pytest.MonkeyPatch.context() as patch, runner(config, root, 1) as receiver:
        patch.setattr(PrioritizedReplayBuffer, "install_native_restore", observe)
        if fail:
            with pytest.raises(RuntimeError, match="verified failed PB publication"):
                receiver.run()
        else:
            receiver.run()
            assert_equal(receiver.population.replay_buffer.serialize(), saved)
        assert observed == [receiver.population.replay_buffer]


@pytest.mark.parametrize("fail", [False, True], ids=["committed", "partial-publication"])
def test_native_runner_installation_identity(runner_pack: Path, tmp_path: Path, fail: bool) -> None:
    enable_per(runner_pack)
    # Exercise PB publication while the genuine committed checkpoint is still in warmup.
    level = runner_pack / "levels/L0_0_minimal"
    documents = read_level_documents(level)
    documents["learner"]["replay"]["min_size"] = 64
    documents["run"]["identity"]["episodes"] = 8
    write_level_documents(level, documents)
    if not fail:
        _native_identity_probe(runner_pack, tmp_path / "run", fail=False)
        return
    process = multiprocessing.get_context("spawn").Process(
        target=_native_identity_probe, args=(runner_pack, tmp_path / "run"), kwargs={"fail": True}
    )
    process.start()
    process.join(120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("Native publication fault child exceeded 120 seconds")
    assert process.exitcode == 0
