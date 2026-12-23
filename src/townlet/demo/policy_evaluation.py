"""Current declared policy evaluation for every brain family.

``evaluate_policy`` measures a published checkpoint or a declared baseline in fresh held-out worlds.
A checkpoint holds the learner that a run resumes and, on a level that declares ``candidate``, the
models its training results selected. The learner plays unless the caller asks for the candidate.
The pack is resolved by canonical discovery and the view by the compiled
evaluation declaration plus named overrides, through the same serving owner
the live viewer uses. Each episode is one population reset (recurrent memory fresh once per
episode), then one decision per tick until every world's episode has ended or the declared
cap is reached. Under S1 every world is an independent sample, so elapsed transitions, reward
components and closure reasons are reported per world and summarized over all of them. Each
world's reward is also broken down by drive term id (``reward_terms``): every extrinsic and
shaping term (potential terms included) from the same per-step term contributions the
reward program delivered, plus the weighted intrinsic term.

The level is read on the checkpoint's recorded run seed, not the pack's declared one, so a run
launched with a seed override is evaluated against the pack it was launched from. Everything
else in the checkpoint's identity still gates against the pack.

The evaluator restores caller RNG state on return. Use its own process
(``scripts/evaluate_policy.py``) for concurrent training and evaluation.
"""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import torch

from townlet.config.evaluation_config import Baseline
from townlet.config.resolved_launch import resolve_launch
from townlet.config.world_roster import canonical_hash
from townlet.demo.evaluation_view import policy_randomness, preserve_evaluation_rng
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.trial_inputs import InputSite, capture_inputs, comparison_contract, input_sites
from townlet.determinism import seed_all
from townlet.device import process_device
from townlet.environment.reward_ledger import accumulate, derive_composition
from townlet.environment.viewer_world import ViewerWorld
from townlet.exploration.action_selection import epsilon_greedy_action_selection_eligible, world_selection_draws
from townlet.measures import EpisodeMeasures, WorldEnding, measure_episode
from townlet.training.candidate import Candidate, CandidateState, candidate_rule_hash
from townlet.training.checkpoint_utils import follow_checkpoint_seed, load_checkpoint_publication
from townlet.training.execution_profile import current_profile
from townlet.training.reward_identity import learner_reward_parameters
from townlet.training.transfer import parameter_digest
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.dto.token_spec import degraded_lines

# v11 adds verified training evidence, event-based measures and the checked held-out inputs.
# v12 records the declared execution limits among the comparison inputs.
# v13 records the practice stage every episode was played in, null on a level without a practice plan.
# v14 records the selected candidate that played, null when the resumable learner or a baseline did.
# v15 names what each input site reads and when. It lists the draws play can change and those that only price a step.
# v16 identifies what a policy reads, chooses from and runs through, so equal parameters can be told apart.
#     It also records the execution profile of this evaluation and those that the checkpoint was trained under.
EVALUATION_SCHEMA = "policy-evaluation-v16"
QUALIFICATION = "Held-out measurement of one policy under one declared view. Learning quality requires comparison."


def _baseline_actions(env: ViewerWorld, policy: Baseline) -> torch.Tensor:
    """Read the current physical mask. No Q inference, replay, epsilon schedule or optimizer step."""
    masks = env.get_action_masks()
    active = ~env.dones
    if policy.kind == "constant":
        action = env.action_ids[policy.action]
        unavailable = active & ~masks[:, action]
        if unavailable.any():
            worlds = [env.world_ids[index] for index in unavailable.nonzero().flatten().tolist()]
            raise ValueError(f"Constant action {policy.action!r} is masked for {worlds} at tick {env.global_tick}")
        return torch.full((env.num_agents,), action, dtype=torch.long, device=env.device)

    # Use the same world-keyed legal-rank sampler as an exploratory checkpoint decision.
    # Inactive lanes need only an in-range transport index. No action runs there.
    return epsilon_greedy_action_selection_eligible(
        q_values=torch.zeros_like(masks, dtype=torch.float32),
        epsilons=torch.ones_like(active, dtype=torch.float32),
        action_masks=masks,
        eligible=active,
        draws=world_selection_draws(context=env.vfs_randomness.context, decision_indices=env.step_counts),
    )


class StepObserver(Protocol):
    """Receive scalar copies for each live decision, without access to the world or policy."""

    variable: str

    def record(self, *, episode: int, world_id: str, before: float, legal: bool, interaction: str | None) -> None: ...


def _run_episode(
    server: LiveInferenceServer, baseline: Baseline | None, observer: StepObserver | None, inputs: list[InputSite]
) -> tuple[list[dict[str, Any]], EpisodeMeasures | None]:
    """One evaluation episode; one record per world."""
    start = server._begin_served_episode((0,))
    env = server.env
    assert env is not None and server.compiled_universe is not None
    # The reward program the server is serving: its terms name the per-step term rows.
    level = server.compiled_universe.get_level(server.level_name)
    program = level.reward_program
    worlds = env.num_agents
    alive = torch.ones(worlds, dtype=torch.bool)
    durations = torch.zeros(worlds, dtype=torch.long)
    input_digests: list[list[dict[str, Any]]] = [[] for _ in range(worlds)]
    terminals: list[str | None] = [None] * worlds
    action_counts: list[Counter[str]] = [Counter() for _ in range(worlds)]
    names = env.get_action_names()
    reward_rows: list[list[float]] = [[] for _ in range(worlds)]
    component_rows: list[dict[str, list[float]]] = [defaultdict(list) for _ in range(worlds)]
    term_rows: list[list[list[float]]] = [[[] for _ in program.terms] for _ in range(worlds)]
    try:
        while alive.any() and int(durations.max()) < server.evaluation_view.episode_cap:
            capture_inputs(env, inputs, input_digests, alive)
            if observer is not None:
                variable = env.vfs_registry.get(observer.variable, reader="engine")
                if variable.shape != (worlds,):
                    raise ValueError(f"Expected a scalar per world for {observer.variable!r}")
                before = variable.tolist()
                legal = env.get_action_masks().tolist()
            if baseline is None:
                actions, _, rewards, dones, info = server._served_decision()
            else:
                assert server.population is not None
                actions = _baseline_actions(env, baseline)
                server.population.current_obs, rewards, dones, info = env.step_viewer_episode(actions)
            chosen = actions.tolist()
            entries = alive.nonzero().flatten().tolist()
            durations += alive.long()
            delivered = rewards.tolist()
            for lane in entries:
                action_counts[lane][names[chosen[lane]]] += 1
                reward_rows[lane].append(delivered[lane])
                if observer is not None:
                    observer.record(
                        episode=start["episode"],
                        world_id=env.world_ids[lane],
                        before=before[lane],
                        legal=legal[lane][chosen[lane]],
                        interaction=info["successful_interactions"].get(lane),
                    )
            for name, values in info["reward_components"].items():
                if name == "composition":
                    continue
                readings = values.tolist()
                for lane in entries:
                    component_rows[lane][name].append(readings[lane])
            # The reward program's own per-term contributions for this step ([T, N]).
            for term, row in enumerate(info["reward_terms"]["terms"].tolist()):
                for lane in entries:
                    term_rows[lane][term].append(row[lane])
            # The winner is a step reading. A later step for another world clears it.
            done = dones.detach().cpu().bool()
            for lane in (alive & done).nonzero().flatten().tolist():
                terminals[lane] = env.terminal_for_lane(lane)
            alive &= ~done
        endings = tuple(
            WorldEnding(world_id, "cap" if alive[index] else "authored_terminal", terminals[index], int(durations[index]))
            for index, world_id in enumerate(env.world_ids)
        )
        measurements = measure_episode(level, env, endings)
    finally:
        server._abandon_served_episode()
    metric = server.evaluation_view.reward_metric
    records = []
    for index, ending in enumerate(endings):
        total = accumulate(reward_rows[index])
        components = {name: accumulate(values) for name, values in component_rows[index].items()}
        components["composition"] = derive_composition(
            total, components["extrinsic"], components["intrinsic"], components["shaping"], components["adjustment"]
        )
        terms: dict[str, Any] = {"extrinsic": {}, "shaping": {}}
        for declared, values in zip(program.terms, term_rows[index], strict=True):
            terms[declared.ledger][declared.id] = accumulate(values)
        terms["intrinsic"] = components["intrinsic"]
        records.append(
            {
                "episode": start["episode"],
                "world_id": ending.world_id,
                "world_episode_seq": start["world_episode_seqs"][index],
                "live_transitions": int(durations[index]),
                "action_counts": dict(action_counts[index]),
                "input_digests": input_digests[index],
                "completion_reason": ending.reason,
                "terminal_id": ending.terminal_id,
                "events": list(env.events_for_lane(index, steps=ending.live_transitions)),
                "total_reward": total,
                "reward_components": components,
                "reward_terms": terms,
                "metric_reward": total if metric == "total" else components[metric],
                "curriculum_stage": start["telemetry"]["agents"][index]["curriculum_stage"],
            }
        )
    if measurements is not None:
        measurements.attach_worlds(records)
    return records, measurements


def _saved_candidate(payload: Mapping[str, Any], level: CompiledUniverse.LevelMetadata, name: str, practice_stage: str | None) -> Candidate:
    """The model this checkpoint holds for the played stage, or the reason there is none."""
    program, practice = level.candidate_program, level.practice_program
    if program is None:
        raise ValueError(f"Level {name!r} declares no candidate, so its checkpoints hold no selected model to play")
    ledger = payload["population_state"]["clock_ledger"]
    state = CandidateState.from_state(
        payload["candidate_state"], completed_batches=payload["episode"], optimizer_updates=ledger["optimizer_updates"]
    )
    if state.rule_hash != candidate_rule_hash(level):
        raise ValueError(
            "This checkpoint was saved under another candidate rule or measure than the pack declares, so it holds no candidate for this "
            "rule. Evaluate it with the declarations it was trained on"
        )
    stage = 0
    if practice is not None:
        assert practice_stage is not None
        stage = practice.stage_index(practice_stage)
    chosen = state.held_for(program, stage)
    if chosen is not None:
        return chosen
    if practice is not None and state.held:
        others = [practice.stage_names[entry.stage] for entry in state.held]
        raise ValueError(f"This checkpoint holds no candidate for stage {practice_stage!r}, only for {others}")
    raise ValueError("This checkpoint holds no candidate: no accepted batch had given an eligible score when it was saved")


@preserve_evaluation_rng()
def evaluate_policy(
    *,
    config: Path,
    level: str,
    checkpoint: Path,
    episodes: int,
    overrides: Mapping[str, object],
    practice_stage: str | None = None,
    candidate: bool = False,
    baseline: str | None = None,
    observer: StepObserver | None = None,
) -> dict[str, Any]:
    """Evaluate the checkpoint or a named baseline under the same held-out protocol.

    A level that declares practice needs an explicit ``practice_stage``: the stage names the
    task, and a checkpoint's own stage is no reason to test on it.

    ``candidate`` plays the model that training results selected instead of the learner the run
    resumes from. A rule that compares within a stage holds one model per stage, and the played
    stage picks it. This only reads the checkpoint. The run still resumes its latest learner.
    """
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    launch = resolve_launch(Path(config), level_name=level)
    declared = launch.compiled.get_level(launch.level_name)
    baselines = declared.evaluation.baselines
    program = declared.practice_program
    if program is None:
        if practice_stage is not None:
            raise ValueError(f"Level {launch.level_name!r} declares no practice, so it has no stage {practice_stage!r}")
    elif practice_stage is None:
        raise ValueError(f"Level {launch.level_name!r} declares practice. Name the stage to evaluate: {list(program.stage_names)}")
    else:
        program.stage_index(practice_stage)
    policy = None
    if baseline is not None:
        if baseline not in baselines:
            raise ValueError(f"Unknown evaluation baseline {baseline!r}. Declared choices: {sorted(baselines)}")
        if {"epsilon", "policy_mode"} & overrides.keys():
            raise ValueError("A declared baseline has no epsilon or policy_mode override")
        if candidate:
            raise ValueError("A declared baseline plays no saved model. Choose the candidate or the baseline")
        policy = baselines[baseline]
    path = Path(checkpoint).resolve()
    ref, payload = load_checkpoint_publication(path, source_run_id=None, requested_mode="inference")
    # The loader verified the publication, so the checkpoint's own seed is the run's. Read the
    # level on it: the pack's declared seed does not gate a checkpoint the tool already holds.
    compiled = follow_checkpoint_seed(payload, launch.compiled, launch.level_name)
    selected = compiled.get_level(launch.level_name)
    roster = selected.run.identity.world_roster
    chosen = None
    if candidate:
        chosen = _saved_candidate(payload, selected, launch.level_name, practice_stage)
    server = LiveInferenceServer(
        path.parent.parent,
        config_dir=launch.root,
        level_name=launch.level_name,
        world_roster=roster,
        source_run_id=ref.run_id,
        viewer_overrides=overrides,
    )
    try:
        server._initialize_source(compiled)
        if server.evaluation_view.seed == selected.run.identity.seed:
            raise ValueError("Evaluation seed must differ from run.identity.seed")
        seed_all(server.evaluation_view.seed)
        server._install_checkpoint(ref, checkpoint=payload, held_out=True)
        if practice_stage is not None:
            assert server.env is not None
            server.env.select_practice_stage(practice_stage)
        if chosen is not None:
            assert server.population is not None
            server.population.q_network.load_state_dict(chosen.weights)
        view = server.evaluation_view
        curiosity = server._require_serving_curiosity().describe()
        inputs, unverified = input_sites(compiled, selected)
        contract = comparison_contract(compiled, selected, inputs, unverified)
        contract["vfs_domain"] = payload["vfs_random_state"]["domain"]
        contract["practice"] = None
        if program is not None and practice_stage is not None:
            stage = program.stage_index(practice_stage)
            contract["practice"] = {
                "stage": practice_stage,
                "settings": {setting.variable: setting.values[stage] for setting in program.settings},
            }
        results = []
        episode_measures = []
        for _ in range(episodes):
            worlds, measurements = _run_episode(server, policy, observer, inputs)
            results.extend(worlds)
            if measurements is not None:
                episode_measures.append({"episode": worlds[0]["episode"], "measures": measurements.aggregates()})
    finally:
        asyncio.run(server.shutdown())
    durations = [record["live_transitions"] for record in results]
    if policy is None:
        choice = None
        mode = view.policy_mode
        epsilon = view.epsilon
    else:
        choice = {"name": baseline, **policy.model_dump(mode="json")}
        mode = policy.kind
        epsilon = None
    # Pair the physical worlds independently of the learner. Curiosity and the
    # potential discount can change delivered rewards on the very same trajectory.
    reward_identity = canonical_hash({"drive": selected.drive_hash, "learner": learner_reward_parameters(compiled, launch.level_name)})
    randomness = policy_randomness(mode, simulation_seed=view.seed, policy_seed=view.seed)
    evaluation_identity = canonical_hash(
        {
            "schema": "held-out-evaluation-v4",
            # The settings too: two plans can give one stage name different values.
            "practice": contract["practice"],
            "candidate_rule": None if chosen is None else chosen.rule_hash,
            "randomness": randomness,
            "world_identity": view.world_identity,
            "reward_identity": reward_identity,
            "episode_cap": view.episode_cap,
            "reward_metric": view.reward_metric,
            "curiosity": curiosity,
            "mode": mode,
            "epsilon": epsilon,
            "baseline": choice,
        }
    )
    played_candidate: dict[str, Any] | None = None
    weights = payload["population_state"]["q_network"]
    if chosen is not None:
        weights = chosen.weights
        # The score is training evidence. This report's own results are the held-out ones.
        played_candidate = {**chosen.summary(), "evidence": "in_sample"}
        # A stage name, as the batch receipt gives it. A level without a plan has none.
        played_candidate["stage"] = None
        if selected.practice_program is not None:
            played_candidate["stage"] = selected.practice_program.stage_names[chosen.stage]
    report: dict[str, Any] = {
        "schema": EVALUATION_SCHEMA,
        "training": payload["training_evidence"],
        "comparison_contract": contract,
        "view_identity": view.evaluation_identity,
        "randomness": randomness,
        "qualification": QUALIFICATION,
        "execution_profile": current_profile(process_device()),
        "evaluation_hash": view.evaluation_hash,
        "evaluation_identity": evaluation_identity,
        "reward_identity": reward_identity,
        "evaluation_worlds_hash": compiled.evaluation_worlds_hash,
        "curiosity": curiosity,
        # What the evaluated level's brain cannot bind, from the compiled level; `[]` when nothing.
        "degraded": list(degraded_lines(selected.binding_degradations)) if policy is None else [],
        "policy": {
            "identity": view.policy_identity if policy is None else canonical_hash(choice),
            "parameter_digest": parameter_digest(weights) if policy is None else None,
            "baseline": choice,
            "candidate": played_candidate,
            "encoder": selected.brain.encoder.type if policy is None else None,
            "memory": selected.brain.memory.type if policy is None else None,
            "head": selected.brain.head.type if policy is None else None,
            "mode": mode,
            "checkpoint": {
                "path": str(path),
                "sha256": server.current_checkpoint_sha256,
                "sequence": server.checkpoint_sequence,
                "next_episode": server.current_checkpoint_episode,
                "training_epsilon": server.current_epsilon,
                "transfer_report_digest": payload["transfer_report_digest"],
                "execution_profiles": payload["execution_profiles"],
            },
        },
        "run": {
            "source_run_id": ref.run_id,
            "config_root": str(launch.root),
            "level": launch.level_name,
            "family_hashes": compiled.resume_family_hashes_for_level(launch.level_name),
            "world_ids": list(compiled.evaluation_worlds.world_ids),
            "training_world_ids": list(roster.world_ids),
            "world_identity": view.world_identity,
        },
        "seeds": {"evaluation": view.seed, "training": selected.run.identity.seed},
        "practice_stage": practice_stage,
        "episode_cap": view.episode_cap,
        "epsilon": epsilon,
        "reward_metric": view.reward_metric,
        "overrides": dict(view.overrides),
        "episodes": episodes,
        "worlds": results,
        "summary": {
            "samples": len(results),
            "mean_live_transitions": sum(durations) / len(durations),
            "mean_metric_reward": accumulate(record["metric_reward"] for record in results) / len(results),
            "mean_total_reward": accumulate(record["total_reward"] for record in results) / len(results),
        },
    }
    if measurements is not None:
        report.update(measurements.metadata())
        report["episode_measures"] = episode_measures
    return report
