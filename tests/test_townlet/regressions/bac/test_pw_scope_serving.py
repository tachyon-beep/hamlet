"""PW10: explicit, truthful curiosity scope and update policies in the live viewer."""

import asyncio
import copy
import hashlib
import random
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import drop_lethal_terminals, read_level_documents, write_level_documents
from tests.test_townlet.regressions.bac.test_pw_backend_factory import ACTION_DIM, OBS_DIM, _policy
from townlet.demo.evaluation_view import EvaluationRunView, ServingCuriosity
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.exploration import curiosity_checkpoint as codec
from townlet.training.checkpoint_utils import load_checkpoint_for_mode
from townlet.training.load_modes import select_latest_checkpoint

LEVEL = "L0_0_minimal"
PACK = Path(__file__).resolve().parents[4] / "configs/test/bac_remediation/token_set"
WORLDS = ("w0", "w1")


def _pack(root, seed):
    pack = shutil.copytree(PACK, root / "pack", ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels" / LEVEL
    config = read_level_documents(level_dir)
    config["run"]["identity"]["seed"] = seed
    config["run"]["identity"]["worlds"] = len(WORLDS)
    config["learner"]["replay"].update(batch_size=2, min_size=1)
    config["level"]["episode"]["time_limit"] = 4
    config["learner"]["update"]["train_frequency"] = 1
    drive_path = level_dir / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"]["scope"] = "per_world"
    drive["drive"]["intrinsic"]["rnd_config"]["predictor_batch_size"] = 2
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    write_level_documents(level_dir, config)
    drop_lethal_terminals(pack / "levels" / LEVEL)
    return pack


def _train(root, seed):
    pack = _pack(root, seed)
    runner = DemoRunner(pack, root / "run.db", root / "models", max_episodes=1, level_name=LEVEL)
    runner.run()
    run_id = read_training_run(root / "run.db").run_id
    path = select_latest_checkpoint(root / "models", run_id=run_id).path
    return runner, pack, runner.world_roster, run_id, path, root / "models"


@pytest.fixture(scope="module")
def donor(tmp_path_factory):
    return _train(tmp_path_factory.mktemp("pw10-donor"), 42)


def _worlds(bank):
    assert bank["descriptor"]["scope"] == "per_world" and bank["shared_backend"] is None
    return {record["world_id"]: record["backend"]["backend"] for record in bank["worlds"]}


def _rnd(native):
    return native["rnd_state"]


def _learned(native):
    """The learned model of a per-world adaptive RND provider."""
    rnd = _rnd(native)
    return rnd["fixed_network"], rnd["predictor_network"]


def _trained_worlds(bank):
    natives = _worlds(bank)
    assert set(natives) == set(WORLDS)
    for native in natives.values():
        assert _rnd(native)["predictor_service"]["optimizer_updates"] > 0, "fixture must train every private predictor"
    left, right = (natives[world] for world in WORLDS)
    assert not codec.same(_learned(left), _learned(right)), "private worlds must hold distinguishable learned state"
    return natives


def _source_bank(donor):
    _, _, _, run_id, path, _ = donor
    checkpoint = load_checkpoint_for_mode(path, source_run_id=run_id, requested_mode="inference")
    return checkpoint["population_state"]["exploration_state"]["bank"]


def _server(donor, **overrides):
    _, pack, roster, run_id, _, models = donor
    server = LiveInferenceServer(
        models, config_dir=pack, level_name=LEVEL, world_roster=roster, source_run_id=run_id, viewer_overrides=overrides
    )
    server._broadcast_to_clients = AsyncMock()
    server._initialize_components()
    return server


def _load(server):
    assert asyncio.run(server._check_and_load_checkpoint())
    return server.serving_curiosity


def _expected_clone(native, policy):
    result = copy.deepcopy(native)
    service = _rnd(result)["predictor_service"]
    assert policy.strategy == "adaptive_rnd"
    service["pending_observations"] = service["pending_observations"][:0].clone()
    service["admitted_rows"] = service["consumed_rows"] + service["dropped_rows"]
    service["service_position"] = service["admitted_rows"]
    service["ordinary_updates_at_position"] = 0
    service["step_counter"] = 0
    return result


def test_viewer_world_selection_and_private_snapshot_clone(donor):
    sources = _trained_worlds(_source_bank(donor))
    for missing in ({}, {"curiosity_source_world_ids": []}):
        with pytest.raises(ValueError, match="requires explicit curiosity_source_world_ids.*--viewer-curiosity-source-world-ids"):
            _server(donor, curiosity_initialization="source_snapshot", **missing)
    with pytest.raises(ValueError, match="source_snapshot state only"):
        _server(donor, curiosity_source_world_ids=["w0", "w1"])
    for wrong in (["w0"], ["w0", "world-z"]):
        server = _server(donor, curiosity_initialization="source_snapshot", curiosity_source_world_ids=wrong)
        with pytest.raises(ValueError, match="source world ID"):
            _load(server)
        assert server.serving_curiosity is None and server.current_checkpoint_path is None
        with pytest.raises(RuntimeError, match="loaded checkpoint"):
            asyncio.run(server._run_single_episode())

    # A reversed binding detects any row-position (lane0) selection.
    server = _server(donor, curiosity_initialization="source_snapshot", curiosity_source_world_ids=["w1", "w0"])
    serving = _load(server)
    policy = server.compiled_universe.exploration_policy_for_level(server.level_name)
    for world, source in (("w0", "w1"), ("w1", "w0")):
        clone = serving.snapshot(world)
        assert codec.same(clone, _expected_clone(sources[source], policy))
        assert not codec.same(_learned(clone), _learned(sources[world]))
        # The archived source queue is never attributed to the clone.
        assert len(_rnd(clone)["predictor_service"]["pending_observations"]) == 0

    fresh = _server(donor)
    _load(fresh)
    assert fresh.serving_curiosity.describe()["curiosity_initialization"] == "fresh"
    for world in WORLDS:
        assert all(not codec.same(_learned(fresh.serving_curiosity.snapshot(world)), _learned(s)) for s in sources.values())

    # One source selected twice yields two independent copies.
    server = _server(donor, curiosity_initialization="source_snapshot", curiosity_source_world_ids=["w0", "w0"])
    serving = _load(server)
    first, second = (serving._owners[world] for world in WORLDS)
    assert codec.same(serving.snapshot("w0"), serving.snapshot("w1"))
    first.call(lambda backend, _sources: next(backend.rnd.predictor_network.parameters()).data.add_(1.0), lineage=None)
    assert not codec.same(_learned(serving.snapshot("w0")), _learned(serving.snapshot("w1")))
    assert codec.same(serving.snapshot("w1"), _expected_clone(sources["w0"], policy))
    assert second is not first

    asyncio.run(server._run_single_episode())
    start = next(c.args[0] for c in server._broadcast_to_clients.await_args_list if c.args[0]["type"] == "episode_start")
    assert start["curiosity_scope"] == "per_world"
    assert start["curiosity_initialization"] == "source_snapshot"
    assert start["curiosity_source_world_ids"] == ["w0", "w0"]
    assert start["world_ids"] == list(WORLDS)


def _counters(native):
    rnd = _rnd(native)
    return rnd["reward_rms_count"], rnd["predictor_service"]["optimizer_updates"]


@pytest.mark.parametrize("update_policy", ["read_only", "reward_statistics_only", "local_learning"])
def test_serving_curiosity_does_not_mutate_training(donor, update_policy, monkeypatch):
    _, _, _, _, path, _ = donor
    publication = hashlib.sha256(path.read_bytes()).hexdigest()
    server = _server(
        donor, curiosity_initialization="source_snapshot", curiosity_source_world_ids=list(WORLDS), curiosity_update_policy=update_policy
    )
    serving = _load(server)
    loaded = {world: serving.snapshot(world) for world in WORLDS}
    q_before = copy.deepcopy(server.population.q_network.state_dict())
    original_step = server.env.step_viewer_episode
    intrinsic = []

    def step(actions):
        result = original_step(actions)
        # Before the declared intrinsic weight: a pack's energy weight may zero the composed term.
        intrinsic.append(result[3]["reward_components"]["intrinsic_raw"].clone())
        return result

    monkeypatch.setattr(server.env, "step_viewer_episode", step)
    asyncio.run(server._run_single_episode())
    start = next(c.args[0] for c in server._broadcast_to_clients.await_args_list if c.args[0]["type"] == "episode_start")
    assert start["curiosity_update_policy"] == update_policy
    effective = {"read_only": "read_only", "reward_statistics_only": "reward_statistics_updates", "local_learning": "local_learning"}
    assert start["curiosity_effective_update"] == effective[update_policy]
    assert len(intrinsic) == server.evaluation_view.episode_cap == 4
    # The canonical reward now carries the serving provider's novelty.
    assert all(bool((value != 0).all()) for value in intrinsic)

    for world in WORLDS:
        now = serving.snapshot(world)
        rms, updates = _counters(now)
        prior_rms, prior_updates = _counters(loaded[world])
        if update_policy == "read_only":
            assert codec.same(now, loaded[world])
        elif update_policy == "reward_statistics_only":
            assert codec.same(_learned(now), _learned(loaded[world])) and updates == prior_updates
            assert rms == pytest.approx(prior_rms + 4)
            assert codec.same(_rnd(now)["optimizer"], _rnd(loaded[world])["optimizer"])
        else:
            # True local learning: this world's own predictor and Adam state advance.
            assert updates == prior_updates + 2 and rms == pytest.approx(prior_rms + 4)
            assert not codec.same(_rnd(now)["predictor_network"], _rnd(loaded[world])["predictor_network"])
            assert codec.same(_rnd(now)["fixed_network"], _rnd(loaded[world])["fixed_network"])

    # Q evaluation and memory rules are unchanged by serving curiosity.
    pop = server.population
    assert not pop.q_network.training
    assert all(torch.equal(value, q_before[key]) for key, value in pop.q_network.state_dict().items())
    assert pop.training_step_counter == 0
    assert len(pop.replay_buffer) == 0
    # Nothing reaches back into the training run or its publication.
    assert hashlib.sha256(path.read_bytes()).hexdigest() == publication


def _view(initialization, update_policy, sources=None, seed=0):
    return EvaluationRunView(
        "p", "declaration", "resolved", seed, "w", 1, 0.0, "greedy_eval", "intrinsic", initialization, update_policy, sources, {}
    )


def _steps(serving, count, generator, active=None):
    rows = len(serving.world_ids)
    if active is None:
        active = torch.ones(rows, dtype=torch.bool)
    for _ in range(count):
        obs = torch.rand(rows, OBS_DIM, generator=generator)
        successor = torch.rand(rows, OBS_DIM, generator=generator)
        actions = torch.randint(0, ACTION_DIM, (rows,), generator=generator)
        raw, scales = serving.reward(predecessor=obs, actions=actions, successor=successor, active=active)
        assert raw.shape == scales.shape == (rows,) and bool(torch.isfinite(raw).all())


def _family_bank(serving):
    payload = {"policy": serving.policy.to_dict()}
    if serving.scope == "shared":
        return payload | {"shared_backend": {"native": serving.snapshot(None)}, "worlds": []}
    worlds = [{"world_id": world, "backend": {"backend": serving.snapshot(world)}} for world in serving.world_ids]
    return payload | {"shared_backend": None, "worlds": worlds}


def _process_streams():
    return torch.get_rng_state(), random.getstate(), np.random.get_state()


def _same_streams(left, right):
    return torch.equal(left[0], right[0]) and left[1] == right[1] and codec.same(list(left[2]), list(right[2]))


def _statistics(native, family):
    """Reward-statistics state: RND normalisation, or the count table."""
    if family == "rnd":
        return native["reward_rms_count"]
    if family == "adaptive_rnd":
        return native["rnd_state"]["reward_rms_count"]
    if family == "count_based":
        return native["counts"]
    return None


def _ledger(family, native):
    if family in ("rnd", "adaptive_rnd", "icm"):
        counters, _, _ = codec.native_ledger(native, family)
        return counters["optimizer_updates"], counters["admitted_rows"]
    return None


EFFECTIVE = {
    "none": dict.fromkeys(("read_only", "reward_statistics_only", "local_learning"), "not_applicable"),
    "count_based": {"read_only": "read_only", "reward_statistics_only": "count_table_updates", "local_learning": "count_table_updates"},
    "icm": {"read_only": "read_only", "reward_statistics_only": "read_only", "local_learning": "local_learning"},
    "rnd": {"read_only": "read_only", "reward_statistics_only": "reward_statistics_updates", "local_learning": "local_learning"},
}
EFFECTIVE["adaptive_rnd"] = EFFECTIVE["rnd"]


def test_fresh_private_predictors_are_seeded_by_evaluation_and_world():
    worlds = ("alpha", "beta")
    policy = _policy("adaptive_rnd", "per_world")

    def predictors(seed, training_seed, world_ids):
        serving = ServingCuriosity(
            view=_view("fresh", "read_only", seed=seed),
            policy=policy,
            world_ids=world_ids,
            observation_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            training_seed=training_seed,
            device=torch.device("cpu"),
            source_bank=None,
        )
        return {world: _rnd(serving.snapshot(world))["predictor_network"] for world in world_ids}

    initial = predictors(1, 7, worlds)
    repeated = predictors(1, 8, worlds[::-1])
    changed = predictors(2, 7, worlds)
    for world in worlds:
        assert not codec.same(initial[world], changed[world])
        assert codec.same(initial[world], repeated[world])
    assert not codec.same(initial["alpha"], initial["beta"])


@pytest.mark.parametrize(
    "family,scope",
    [("none", "shared")]
    + [(family, scope) for family in ("rnd", "adaptive_rnd", "count_based", "icm") for scope in ("shared", "per_world")],
)
def test_serving_policies_cover_every_family_and_scope(family, scope):
    streams = _process_streams()
    policy = _policy(family, scope)
    common = dict(policy=policy, world_ids=("alpha", "beta"), observation_dim=OBS_DIM, action_dim=ACTION_DIM, training_seed=7)
    cpu = torch.device("cpu")
    generator = torch.Generator().manual_seed(3)
    learner = ServingCuriosity(view=_view("fresh", "local_learning"), device=cpu, source_bank=None, **common)
    keys = [None] if scope == "shared" else list(learner.world_ids)
    if scope == "shared" and family != "none":
        # The shared fresh provider is a function of the evaluation seed alone.
        again = ServingCuriosity(view=_view("fresh", "read_only"), device=cpu, source_bank=None, **common)
        other = ServingCuriosity(view=_view("fresh", "read_only", seed=1), device=cpu, source_bank=None, **common)
        assert codec.same(again.snapshot(None), learner.snapshot(None))
        assert (family == "count_based") == codec.same(other.snapshot(None), learner.snapshot(None))
    _steps(learner, 3, generator)
    # An odd admission leaves pending source work for the shared queue too.
    _steps(learner, 1, generator, active=torch.tensor([True, False]))
    source = _family_bank(learner)
    if family in ("rnd", "adaptive_rnd", "icm"):
        assert any(len(codec.native_ledger(native, family)[2]) for native in map(learner.snapshot, keys))
    payload = codec.owned(source)
    sources = None if scope == "shared" else ("beta", "alpha")
    for update_policy in ("read_only", "reward_statistics_only", "local_learning"):
        serving = ServingCuriosity(view=_view("source_snapshot", update_policy, sources), device=cpu, source_bank=source, **common)
        effective = serving.describe()["curiosity_effective_update"]
        assert effective == EFFECTIVE[family][update_policy]
        loaded = {key: serving.snapshot(key) for key in keys}
        if family in ("rnd", "adaptive_rnd", "icm"):
            for native in loaded.values():
                # Source pending work is archived, never trained into the viewer copy.
                assert len(codec.native_ledger(native, family)[2]) == 0
        _steps(serving, 3, generator)
        for key in keys:
            before, after = loaded[key], serving.snapshot(key)
            if effective in ("read_only", "not_applicable"):
                assert codec.same(after, before)
            elif effective == "count_table_updates":
                assert not codec.same(_statistics(after, family), _statistics(before, family))
            elif effective == "reward_statistics_updates":
                assert _statistics(after, family) > _statistics(before, family)
                assert _ledger(family, after) == _ledger(family, before)
            else:
                updates, admitted = _ledger(family, after)
                prior_updates, prior_admitted = _ledger(family, before)
                assert admitted == prior_admitted + 3 * (2 if scope == "shared" else 1)
                assert updates > prior_updates
        assert codec.same(source, payload)
    # Neither construction nor scoring advances the process-global streams.
    assert _same_streams(_process_streams(), streams)


def test_held_out_snapshot_sources_are_explicit_and_do_not_rebind_the_live_viewer(donor, tmp_path):
    from townlet.demo.policy_evaluation import evaluate_policy

    _, source, _, _, checkpoint, _ = donor
    pack = shutil.copytree(source, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    ids = ["river", "wood", "field"]
    (pack / "evaluation.yaml").write_text(yaml.safe_dump({"evaluation_worlds": {"world_ids": ids}}))
    settings = {"curiosity_initialization": "source_snapshot", "episode_cap": 2}
    run = dict(config=pack, level=LEVEL, checkpoint=checkpoint, episodes=1)
    with pytest.raises(ValueError, match="--curiosity-source-world-ids"):
        evaluate_policy(**run, overrides=settings)
    for wrong in (["w0", "w1"], ["w0", "w1", "field"]):
        with pytest.raises(ValueError, match="source world ID"):
            evaluate_policy(**run, overrides=dict(settings, curiosity_source_world_ids=wrong))
    live = _server(donor)
    serving = _load(live)
    start = live._begin_served_episode()
    try:
        assert start["world_ids"] == list(WORLDS)
        assert start["world_episode_seqs"] == [2, 2]
        snapshots = {name: serving.snapshot(name) for name in WORLDS}
        observations = live.population.current_obs.clone()
        sources = ["w1", "w0", "w1"]
        for choice in (None, "random"):
            report = evaluate_policy(**run, overrides=dict(settings, curiosity_source_world_ids=sources), baseline=choice)
            assert report["curiosity"]["curiosity_source_world_ids"] == sources
            assert [(row["world_id"], row["world_episode_seq"]) for row in report["worlds"]] == [(name, 1) for name in ids]
        assert tuple(live.env.world_ids) == WORLDS and live.env.vfs_random_state()["world_episode_seqs"] == [2, 2]
        assert torch.equal(live.population.current_obs, observations)
        assert all(codec.same(serving.snapshot(name), snapshots[name]) for name in WORLDS)
        live._served_decision()
    finally:
        live._abandon_served_episode()
