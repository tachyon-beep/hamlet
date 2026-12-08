"""Exercise serving through the selected-run reader and the real viewer episode."""

import asyncio
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.training.checkpoint_utils import load_checkpoint_for_mode, persist_checkpoint_digest, stamp_checkpoint_boundary
from townlet.training.load_modes import checkpoint_path, select_latest_checkpoint

LEVEL = "L0_0_minimal"
PACKS = Path(__file__).resolve().parents[4] / "configs/test/bac_remediation"
FAMILIES = ("feedforward", "dueling", "recurrent", "token_set")


def _pack(tmp_path, family, mode, items):
    pack = tmp_path / "pack"
    shutil.copytree(PACKS / family, pack)
    brain = pack / "brain.yaml"
    brain_data = yaml.safe_load(brain.read_text())["brain"]
    if brain_data["encoder"]["type"] == "flat_mlp":
        brain_data["encoder"]["dropout"] = 0.6
    if brain_data["memory"]["type"] == "lstm":
        brain_data["memory"].update(num_layers=2, dropout=0.6)
    brain.write_text(yaml.safe_dump({"brain": brain_data}))
    level_dir = pack / "levels" / LEVEL
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 2
    config["curriculum"]["episode"]["time_limit"] = 2
    config["evaluation"].update(seed=137, epsilon=0.0, reward_metric="intrinsic", policy_mode=mode)
    write_level_documents(level_dir, config)
    bars = pack / "levels" / LEVEL / "bars.yaml"
    spec = yaml.safe_load(bars.read_text())
    for meter in spec["bars"]["meters"]:
        meter["bounds"].update(lethal_min=False, lethal_max=False)
    bars.write_text(yaml.safe_dump(spec))
    if items:
        item_source = PACKS.parent / "items_smoke"
        item_config = yaml.safe_load((item_source / "items.yaml").read_text())
        apple = item_config["items"]["item_types"][0]
        apple["vfs_profile"] = "default_item"
        item_config["items"]["item_types"] = [apple]
        (pack / "items.yaml").write_text(yaml.safe_dump(item_config))
        appearance = yaml.safe_load((item_source / "levels/L0_smoke/items.yaml").read_text())["items_appearance"]
        appearance["items"] = appearance["items"][:1]
        (pack / "levels" / LEVEL / "items.yaml").write_text(yaml.safe_dump({"items_appearance": appearance}))
    return pack


def _training(tmp_path, family, mode, *, items=False, initial=False):
    pack = _pack(tmp_path, family, mode, items)
    roster = WorldRosterDeclaration.from_dict({"schema": "world-roster-v1", "world_ids": ["world-a", "world-b"]})
    directory = tmp_path / "models"
    if initial:
        with DemoRunner(pack, tmp_path / "trainer.db", directory, max_episodes=0, level_name=LEVEL, world_roster=roster) as bootstrap:
            bootstrap.run()
    with DemoRunner(pack, tmp_path / "trainer.db", directory, max_episodes=1, level_name=LEVEL, world_roster=roster) as runner:
        runner.run()
        run_id = read_training_run(tmp_path / "trainer.db").run_id
    latest = select_latest_checkpoint(directory, run_id=run_id)
    assert latest.next_episode == 1
    return pack, roster, directory, run_id, latest.path


def _server(training, **kwargs):
    pack, roster, directory, run_id, _ = training
    server = LiveInferenceServer(directory, config_dir=pack, level_name=LEVEL, world_roster=roster, source_run_id=run_id, **kwargs)
    server._broadcast_to_clients = AsyncMock()
    server._initialize_components()
    return server


def _refresh(server):
    assert asyncio.run(server._check_and_load_checkpoint())


def _assert_live_envelope(message, sequence):
    from townlet.demo import live_inference
    from townlet.population.vectorized import TELEMETRY_SCHEMA_VERSION

    assert message["checkpoint_sequence"] == sequence
    assert "checkpoint_physical_id" not in message
    assert message["schema_version"] == live_inference.LIVE_INFERENCE_SCHEMA_VERSION
    if "telemetry" in message:
        assert message["telemetry"]["schema_version"] == TELEMETRY_SCHEMA_VERSION


def _draws(server, n, reference=None):
    """Fix the decision input and reset recurrent history for each measured draw."""
    pop = server.population
    env = server.env
    obs = env.begin_viewer_episode()
    masks = env.get_action_masks().clone()
    if reference is not None:
        obs, masks = reference
    seen = []
    try:
        with patch.object(env, "get_action_masks", return_value=masks):
            for _ in range(n):
                for index in range(pop.num_agents):
                    pop._reset_hidden_state(index)
                pop.current_obs = obs.clone()
                actions = server._select_viewer_actions(pop, env)
                seen.append((pop.last_selected_q_values.clone(), actions.clone()))
    finally:
        env.end_viewer_episode()
    return seen, (obs.clone(), masks)


@pytest.mark.parametrize("family", FAMILIES)
def test_greedy_dropout_is_deterministic(tmp_path, monkeypatch, family):
    monkeypatch.chdir(tmp_path)
    training = _training(tmp_path, family, "greedy_eval")
    server = _server(training)
    network = server.population.q_network
    assert not network.training
    network.train()
    _refresh(server)
    assert not network.training, "checkpoint refresh must reassert greedy evaluation"
    draws, (obs, _) = _draws(server, 8)
    assert all(torch.equal(draws[0][0], q) and torch.equal(draws[0][1], a) for q, a in draws)
    env = server.env
    env.begin_viewer_episode()
    try:
        mask = torch.ones_like(env.get_action_masks())
        high = int(draws[0][0][0].argmax())
        mask[0, high] = False
        mask[1] = False
        env.dones[1] = True
        with monkeypatch.context() as mp:
            mp.setattr(env, "get_action_masks", lambda: mask)
            server.population.current_obs = obs
            for i in range(server.population.num_agents):
                server.population._reset_hidden_state(i)
            actions = server._select_viewer_actions(server.population, env)
            assert int(actions[0]) != high
            env.dones[1] = False
            with pytest.raises(ValueError, match="legal|eligible|mask"):
                server._select_viewer_actions(server.population, env)
    finally:
        env.end_viewer_episode()
    if family == "recurrent":
        lstm = next(module for module in network.modules() if isinstance(module, torch.nn.LSTM))
        forwards = []
        handle = lstm.register_forward_hook(lambda *_: forwards.append(1))
        selector = server.population.select_epsilon_greedy_actions
        selected = []

        def record_selection(env, epsilon):
            actions = selector(env, epsilon)
            selected.append(server.population.last_selected_q_values[0].tolist())
            return actions

        monkeypatch.setattr(server.population, "select_epsilon_greedy_actions", record_selection)
        asyncio.run(server._run_single_episode())
        handle.remove()
        updates = [call.args[0] for call in server._broadcast_to_clients.await_args_list if call.args[0]["type"] == "state_update"]
        assert len(forwards) == len(updates) == server.current_step
        assert selected == [message["q_values"] for message in updates]
    if family != "token_set":
        network.train()
        varied, _ = _draws(server, 8)
        assert any(not torch.equal(varied[0][0], q) for q, _ in varied[1:])


@pytest.mark.parametrize("family", FAMILIES)
def test_mc_dropout_is_explicit(tmp_path, monkeypatch, family):
    monkeypatch.chdir(tmp_path)
    training = _training(tmp_path, family, "mc_dropout")
    sessions = [_server(training), _server(training)]
    sequences = []
    reference = None
    for i, session in enumerate(sessions):
        _refresh(session)
        network = session.population.q_network
        assert not network.training, "MC dropout must keep ordinary modules in eval"
        dropouts = [module for module in network.modules() if isinstance(module, torch.nn.Dropout)]
        # Every dropout, the recurrent family's inter-layer LSTM dropout included, is an nn.Dropout.
        assert all(module.training for module in dropouts)
        assert dropouts or family == "token_set"
        torch.rand(31 + 7 * i)
        sequence, reference = _draws(session, 8, reference)
        sequences.append(sequence)
        assert session.decision_stream.decisions == 8
        assert session.evaluation_view.seed == 137
    for (qa, aa), (qb, ab) in zip(*sequences, strict=True):
        assert torch.equal(qa, qb) and torch.equal(aa, ab)
    if family != "token_set":
        assert any(not torch.equal(sequences[0][0][0], q) for q, _ in sequences[0][1:])


def _publish(directory, capture, sequence):
    run_id = capture["run_id"]
    stamp_checkpoint_boundary(
        capture,
        run_id=run_id,
        checkpoint_sequence=sequence,
        save_reason="manual",
    )
    path = checkpoint_path(directory, run_id=run_id, sequence=sequence)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(capture, path)
    persist_checkpoint_digest(path)
    return path


@pytest.mark.parametrize("overrides", [{}, {"episode_cap": 500}])
def test_live_numeric_latest_and_single_reset(tmp_path, monkeypatch, overrides):
    monkeypatch.chdir(tmp_path)
    training = _training(tmp_path, "feedforward", "greedy_eval", items=True, initial=True)
    _, _, directory, run_id, original = training
    capture = load_checkpoint_for_mode(original, source_run_id=run_id, requested_mode="inference")
    initial = load_checkpoint_for_mode(
        checkpoint_path(directory, run_id=run_id, sequence=1), source_run_id=run_id, requested_mode="inference"
    )
    server = _server(training, viewer_overrides=overrides)
    _refresh(server)
    assert server.current_checkpoint_path == original
    assert server.current_checkpoint_episode == 1

    first = _publish(directory, initial, 99999)
    _refresh(server)
    assert server.current_checkpoint_path == first
    assert server.current_checkpoint_episode == 0
    assert server.env.vfs_random_state()["world_episode_seqs"] == [0, 0]
    _assert_live_envelope(server._broadcast_to_clients.await_args.args[0], 99999)

    def item_positions(env):
        return [[item.position for item in world.active.values()] for world in env.item_manager.worlds]

    peer = _server(training, viewer_overrides=overrides)
    _refresh(peer)
    peer.env.begin_viewer_episode()
    positions = item_positions(peer.env)
    assert [len(lane) for lane in positions] == [3, 3]
    peer.env.end_viewer_episode()

    def observe_initial(message):
        if message["type"] == "episode_start":
            assert item_positions(server.env) == positions
        if message["type"] in ("episode_start", "state_update", "episode_end"):
            _assert_live_envelope(message, 99999)

    server._broadcast_to_clients.side_effect = observe_initial
    asyncio.run(server._run_single_episode())
    server._broadcast_to_clients.side_effect = None
    assert server.env.vfs_random_state()["world_episode_seqs"] == [1, 1]
    server._broadcast_to_clients.reset_mock()
    key, weights = next(iter(capture["population_state"]["q_network"].items()))
    weights.add_(0.125)
    latest = _publish(directory, capture, 100000)
    other_directory = tmp_path / "unrelated"
    with DemoRunner(
        training[0], tmp_path / "other.db", other_directory, max_episodes=1, level_name=LEVEL, world_roster=training[1]
    ) as runner:
        runner.run()
    other_id = read_training_run(tmp_path / "other.db").run_id
    other_ref = select_latest_checkpoint(other_directory, run_id=other_id)
    other_capture = load_checkpoint_for_mode(other_ref.path, source_run_id=other_id, requested_mode="inference")
    _publish(directory, other_capture, 100001)
    _refresh(server)
    assert server.current_checkpoint_path == latest
    assert server.current_checkpoint_episode == 1
    assert torch.equal(server.population.q_network.state_dict()[key], weights)
    assert not asyncio.run(server._check_and_load_checkpoint())
    view = server.evaluation_view
    assert view.episode_cap == overrides.get("episode_cap", 2)
    assert dict(view.overrides) == overrides
    assert view.epsilon == 0 and server.current_epsilon == capture["epsilon"] > 0
    assert view.seed == 137
    saved = capture["curriculum_state"]["completion"]
    actual = server.curriculum.checkpoint_state()["completion"]
    assert saved["generation"] == 1
    assert actual["generation"] == 0
    assert actual["last_commit"] == []
    before = server.env.vfs_random_state()
    calls = []
    handle = server.population.q_network.register_forward_hook(lambda *_: calls.append(1))
    original_step = server.env.step_viewer_episode
    component_sum = []
    total = []
    selected = []
    original_selector = server.population.select_epsilon_greedy_actions

    def select(env, epsilon):
        assert epsilon == view.epsilon
        result = original_selector(env, epsilon)
        selected.append(server.population.last_selected_q_values[0].tolist())
        return result

    monkeypatch.setattr(server.population, "select_epsilon_greedy_actions", select)

    def step(actions):
        obs, rewards, dones, info = original_step(actions)
        total.append(float(rewards[0]))
        component_sum.append(float(info["reward_components"]["intrinsic"][0]))
        return obs, rewards, dones, info

    monkeypatch.setattr(server.env, "step_viewer_episode", step)
    asyncio.run(server._run_single_episode())
    handle.remove()
    messages = [call.args[0] for call in server._broadcast_to_clients.await_args_list]
    start = next(m for m in messages if m["type"] == "episode_start")
    end = next(m for m in messages if m["type"] == "episode_end")
    assert start["evaluation_view"]["overrides"] == overrides
    assert start["epsilon"] == 0 and start["checkpoint_epsilon"] == capture["epsilon"]
    assert end["total_reward"] == pytest.approx(sum(total))
    assert end["reward_metric_total"] == pytest.approx(sum(component_sum))
    assert sum(component_sum) != pytest.approx(sum(total))
    assert [m["q_values"] for m in messages if m["type"] == "state_update"] == selected
    assert start["evaluation_view"]["world_identity"] == server.env.semantic_execution_identity
    assert start["world_ids"] == ["world-a", "world-b"]
    stages = [lane["stage"] for lane in actual["lanes"]]
    assert stages == [0, 0]
    assert start["curriculum_stage"] == end["curriculum_stage"] == stages[0]
    assert [lane["curriculum_stage"] for lane in start["telemetry"]["agents"]] == stages
    assert "curriculum_multiplier" not in start
    assert "curriculum_state_policy" not in start["evaluation_view"]
    assert start["checkpoint_sequence"] == 100000 and start["checkpoint_episode"] == 1
    assert len(calls) == end["steps"]
    assert end["steps"] == view.episode_cap and end["reason"] == "max_steps"
    after = server.env.vfs_random_state()
    assert after["world_episode_seqs"] == [seq + 1 for seq in before["world_episode_seqs"]]
