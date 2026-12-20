"""Exercise serving through the selected-run reader and the real viewer episode."""

import asyncio
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import drop_lethal_terminals, read_level_documents, write_level_documents
from tests.test_townlet.helpers.group_declarations import add_item
from townlet.demo.evaluation_view import DROPOUT_DOMAIN
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.effects.streams import COMMAND_DRAW_DOMAIN
from townlet.environment.action_mask_builder import NoLegalActionError
from townlet.exploration.action_selection import SELECTION_DRAW_DOMAIN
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
        brain_data["memory"].update(num_layers=3, dropout=0.6)
    if family == "token_set":
        brain_data["head"]["dropout"] = 0.6
    brain.write_text(yaml.safe_dump({"brain": brain_data}))
    level_dir = pack / "levels" / LEVEL
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 2
    config["level"]["episode"]["time_limit"] = 2
    config["evaluation"].update(seed=137, epsilon=0.0, reward_metric="intrinsic", policy_mode=mode)
    write_level_documents(level_dir, config)
    drop_lethal_terminals(pack / "levels" / LEVEL)
    if items:
        item_source = PACKS.parent / "items_smoke"
        item_config = yaml.safe_load((item_source / "items.yaml").read_text())
        apple = item_config["items"]["item_types"][0]
        add_item(pack, apple["id"], ground=item_config["items"]["max_items_in_world"], bag=3)
        item_config["items"]["item_types"] = [apple]
        (pack / "items.yaml").write_text(yaml.safe_dump(item_config))
        appearance = yaml.safe_load((item_source / "levels/L0_smoke/items.yaml").read_text())["items_appearance"]
        appearance["items"] = appearance["items"][:1]
        (pack / "levels" / LEVEL / "items.yaml").write_text(yaml.safe_dump({"items_appearance": appearance}))
    return pack


def _training(tmp_path, family, mode, *, items=False, initial=False):
    pack = _pack(tmp_path, family, mode, items)
    directory = tmp_path / "models"
    if initial:
        with DemoRunner(pack, tmp_path / "trainer.db", directory, max_episodes=0, level_name=LEVEL) as bootstrap:
            bootstrap.run()
    with DemoRunner(pack, tmp_path / "trainer.db", directory, max_episodes=1, level_name=LEVEL) as runner:
        runner.run()
        run_id = read_training_run(tmp_path / "trainer.db").run_id
    latest = select_latest_checkpoint(directory, run_id=run_id)
    assert latest.next_episode == 1
    return pack, runner.world_roster, directory, run_id, latest.path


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
        assert dropouts and all(module.training for module in dropouts)
        torch.rand(31 + 7 * i)
        sequence, reference = _draws(session, 8, reference)
        sequences.append(sequence)
        assert session.decision_stream.decisions == 8
        assert session.evaluation_view.seed == 137
    for (qa, aa), (qb, ab) in zip(*sequences, strict=True):
        assert torch.equal(qa, qb) and torch.equal(aa, ab)
    assert any(not torch.equal(sequences[0][0][0], q) for q, _ in sequences[0][1:])


@pytest.mark.parametrize("family", ["feedforward", "recurrent"])
def test_refused_viewer_selection_preserves_memory_scores_and_next_choice(tmp_path, monkeypatch, family):
    monkeypatch.chdir(tmp_path)
    training = _training(tmp_path, family, "mc_dropout")

    def play(refuse):
        server = _server(training)
        _refresh(server)
        pop, env = server.population, server.env
        pop.current_obs = env.begin_viewer_episode()
        try:
            server._select_viewer_actions(pop, env)
            previous_hidden, previous_scores = pop.rollout_hidden, pop.last_selected_q_values
            if refuse:
                masks = env.get_action_masks().clone()
                masks[0] = False
                with patch.object(env, "get_action_masks", return_value=masks), pytest.raises(NoLegalActionError):
                    server._select_viewer_actions(pop, env)
                assert server.decision_stream.decisions == 1
                assert pop.rollout_hidden is previous_hidden
                assert pop.last_selected_q_values is previous_scores
            # Keep the observation and recurrent state from the accepted choice.
            actions = server._select_viewer_actions(pop, env)
            assert server.decision_stream.decisions == 2
            hidden = () if pop.rollout_hidden is None else pop.rollout_hidden
            return (actions, pop.last_selected_q_values, *hidden)
        finally:
            env.end_viewer_episode()

    for control, retried in zip(play(False), play(True), strict=True):
        assert torch.equal(control, retried)


def test_live_dropout_advances_only_on_accepted_requests_per_world(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    training = _training(tmp_path, "recurrent", "mc_dropout")

    def sample(inactive, seed=137):
        server = _server(training, viewer_overrides={"seed": seed, "epsilon": 1.0})
        _refresh(server)
        pop, env = server.population, server.env
        obs = env.begin_viewer_episode()
        masks = env.get_action_masks().clone()
        samples = []
        layer = pop.q_network.lstm.inter_layer_dropout
        seen = []

        def record_dropout(_, inputs, result):
            # Each output zero at a nonzero input exposes one dropped feature.
            seen.append((result == 0) & (inputs[0] != 0))

        handle = layer.register_forward_hook(record_dropout)
        before = torch.get_rng_state()
        cuda_before = torch.cuda.get_rng_state(obs.device) if obs.is_cuda else None
        try:
            for index in range(3):
                for row in range(pop.num_agents):
                    pop._reset_hidden_state(row)
                pop.current_obs = obs.clone()
                env.dones[0] = inactive and index == 1
                seen.clear()
                with patch.object(env, "get_action_masks", return_value=masks):
                    actions = server._select_viewer_actions(pop, env)
                assert len(seen) == 2
                samples.append((torch.stack(seen, dim=1), pop.last_selected_q_values.clone(), actions.clone()))
                if inactive and index == 1:
                    # Inspection and a refused selection must not consume a sample.
                    server._build_agent_telemetry()
                    with patch.object(env, "get_action_masks", return_value=torch.zeros_like(masks)):
                        with pytest.raises(ValueError, match="mask|legal|eligible"):
                            server._select_viewer_actions(pop, env)
        finally:
            handle.remove()
            env.end_viewer_episode()
        assert torch.equal(before, torch.get_rng_state())
        if cuda_before is not None:
            assert torch.equal(cuda_before, torch.cuda.get_rng_state(obs.device))
        return samples

    full, paused = sample(False), sample(True)
    # Every row of every mask, its scores and chosen action are reproducible.
    for row, previous in enumerate([1, 2]):
        for actual, reference in zip(paused[2], full[previous], strict=True):
            assert torch.equal(actual[row], reference[row])
    assert not torch.equal(full[0][0][:, 0], full[0][0][:, 1]), "the same module serves distinct recurrent boundaries"
    assert not torch.equal(full[0][0], full[1][0]), "successive dropout samples must vary"
    assert not torch.equal(sample(False, seed=138)[0][0], full[0][0])
    assert all(torch.equal(draw[2], full[0][2]) for draw in full), "epsilon draws remain keyed to the same decision tick"


@pytest.mark.parametrize("recurrent", [False, True])
def test_held_out_dropout_independent_of_an_extra_tick_and_row_order(tmp_path, monkeypatch, recurrent):
    """Only eval0 waits. The same opening in eval1 must give the same scores, memory and decisions."""
    monkeypatch.chdir(tmp_path)
    pack = shutil.copytree(PACKS.parent / "terminal_goal", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    brain_path = pack / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    brain["encoder"]["dropout"] = 0.5
    if recurrent:
        brain["memory"] = {"type": "lstm", "hidden_size": 32, "num_layers": 3, "dropout": 0.5}
        brain["head"].update(hidden=[32], dropout=0.5)
        path = pack / "levels/L0_goal/learner.yaml"
        learner = yaml.safe_load(path.read_text())["learner"]
        learner["replay"].update(
            type="sequential_uniform",
            sequence_mode="adaptive_prefix",
            retention_mode="transition_tail",
            sequence_objective="anchor_transition",
        )
        learner["update"]["sequence_length"] = 2
        path.write_text(yaml.safe_dump({"learner": learner}))
    brain_path.write_text(yaml.safe_dump({"brain": brain}))
    with DemoRunner(pack, tmp_path / "trainer.db", tmp_path / "models", max_episodes=5, level_name="L0_goal") as runner:
        runner.run()
        ref = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    original = ref.path.read_bytes()
    select = LiveInferenceServer._select_viewer_actions

    def play(wait, worlds):
        (pack / "evaluation.yaml").write_text(yaml.safe_dump({"evaluation_worlds": {"world_ids": worlds}}))
        trace = []

        def choose(server, pop, env):
            masks = []

            def observe(module, inputs, output):
                masks.append(((output == 0) & (inputs[0] != 0))[sorted(env.world_ids).index("eval1")].clone())

            handles = [layer.register_forward_hook(observe) for layer in pop.q_network.modules() if isinstance(layer, torch.nn.Dropout)]
            actions = select(server, pop, env)
            for handle in handles:
                handle.remove()
            if server.current_episode == 1:
                # Keep every selection, including the masks drawn during the extra tick.
                actions.fill_(env.action_ids["ADVANCE"])
                if wait and env.global_tick == 0:
                    actions[env.world_ids.index("eval0")] = env.action_ids["WAIT"]
            else:
                index = env.world_ids.index("eval1")
                if not env.dones[index]:
                    hidden = () if pop.rollout_hidden is None else tuple(value[:, index].clone() for value in pop.rollout_hidden)
                    trace.append(
                        (
                            pop.current_obs[index].clone(),
                            env.get_action_masks()[index].clone(),
                            pop.last_selected_q_values[index].clone(),
                            actions[index].clone(),
                            *hidden,
                            *masks,
                        )
                    )
            return actions

        before = torch.get_rng_state()
        cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        with patch.object(LiveInferenceServer, "_select_viewer_actions", choose):
            report = evaluate_policy(
                config=pack, level="L0_goal", checkpoint=ref.path, episodes=2, overrides={"policy_mode": "mc_dropout", "epsilon": 0.0}
            )
        assert torch.equal(before, torch.get_rng_state())
        if cuda_before:
            for initial, current in zip(cuda_before, torch.cuda.get_rng_state_all(), strict=True):
                assert torch.equal(initial, current)
        rows = {(row["episode"], row["world_id"]): row for row in report["worlds"]}
        assert rows[1, "eval0"]["survival_steps"] == 3 + int(wait)
        assert rows[1, "eval1"]["survival_steps"] == 3
        assert report["randomness"] == {
            "simulation_seed": report["seeds"]["evaluation"],
            "command_domain": COMMAND_DRAW_DOMAIN,
            "selection_domain": SELECTION_DRAW_DOMAIN,
            "dropout_domain": DROPOUT_DOMAIN,
            "dropout_seed": report["seeds"]["evaluation"],
        }
        assert ref.path.read_bytes() == original
        assert len(trace) == rows[2, "eval1"]["survival_steps"]
        return trace

    expected = play(False, ["eval0", "eval1"])
    for measured in (play(True, ["eval0", "eval1"]), play(False, ["eval1", "eval0"])):
        for actual, reference in zip(measured, expected, strict=True):
            for left, right in zip(actual, reference, strict=True):
                assert torch.equal(left, right), (left, right)


def _publish(directory, capture, sequence):
    run_id = capture["run_id"]
    stamp_checkpoint_boundary(
        capture,
        run_id=run_id,
        checkpoint_sequence=sequence,
        save_reason="manual",
    )
    path = checkpoint_path(directory, run_id=run_id, sequence=sequence, next_episode=capture["episode"])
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
        checkpoint_path(directory, run_id=run_id, sequence=1, next_episode=0), source_run_id=run_id, requested_mode="inference"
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
    with DemoRunner(training[0], tmp_path / "other.db", other_directory, max_episodes=1, level_name=LEVEL) as runner:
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
    assert start["randomness"] == {
        "simulation_seed": capture["run_identity"]["seed"],
        "command_domain": COMMAND_DRAW_DOMAIN,
        "selection_domain": SELECTION_DRAW_DOMAIN,
        "dropout_domain": None,
        "dropout_seed": None,
    }
    assert start["epsilon"] == 0 and start["checkpoint_epsilon"] == capture["epsilon"]
    assert end["total_reward"] == pytest.approx(sum(total))
    assert end["reward_metric_total"] == pytest.approx(sum(component_sum))
    assert sum(component_sum) != pytest.approx(sum(total))
    assert [m["q_values"] for m in messages if m["type"] == "state_update"] == selected
    assert start["evaluation_view"]["world_identity"] == server.env.semantic_execution_identity
    assert start["world_ids"] == ["w0", "w1"]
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
