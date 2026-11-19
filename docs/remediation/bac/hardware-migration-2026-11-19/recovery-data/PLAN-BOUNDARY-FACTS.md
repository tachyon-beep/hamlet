# Coordinator-owned BaC boundary facts for planning R1/R2

Pinned source: 4aa5363b5de54d9a112977c32c2975f37627197f. These are coordinator-extracted interface facts, not additional source files read by the planner.

## R1 authored exploration and composition
- config/drive_as_code.py:208-244 IntrinsicStrategyConfig: extra=forbid; strategy Literal[rnd,icm,count_based,adaptive_rnd,none]; base_weight float[0,1]; apply_modifiers list[str]; optional rnd_config/icm_config/count_config/adaptive_config raw dicts. No strategy-dispatch constructor in that DTO.
- config/training_v2_config.py:130-189: ExplorationConfig has epsilon_start/end in[0,1], epsilon_decay in(0,1). RNDConfig feature_dim>0 and learning_rate>0. AnnealingConfig threshold>0, decay_rate(0,1), min_weight[0,1]. IntrinsicConfig requires rnd,annealing,initial_weight>=0,min_survival_fraction(0,1),survival_window>0. NO intrinsic.enabled or intrinsic.annealing.enabled fields.
- demo/runner.py:423-441 unconditionally constructs AdaptiveIntrinsicExploration from training.intrinsic and training.exploration. rnd_training_batch_size is training.replay_buffer.batch_size (not an independently authored RND field).
- exploration constructors: EpsilonGreedyExploration(epsilon,epsilon_decay,epsilon_min); RNDExploration(obs_dim,embed_dim,learning_rate,training_batch_size,epsilon_start,epsilon_min,epsilon_decay,device); AdaptiveIntrinsicExploration(obs_dim,embed_dim,rnd_learning_rate,rnd_training_batch_size,initial_intrinsic_weight,min_intrinsic_weight,variance_threshold,min_survival_fraction,max_episode_length,survival_window,decay_rate,epsilon_start,epsilon_min,epsilon_decay,device). Parameters currently have defaults; qualified producer can pass explicitly.
- Common exploration interface base.py: select_actions(q_values,agent_states,action_masks)->Tensor; compute_intrinsic_rewards(observations,update_stats=False)->Tensor; update(batch)->None; checkpoint_state()->dict; load_state(state)->None. Adaptive adds update_on_episode_end(survival_time),should_anneal,anneal_weight,get_intrinsic_weight,decay_epsilon.
- epsilon checkpoint keys: epsilon,epsilon_decay,epsilon_min.
- RND keys: fixed_network,predictor_network,optimizer,epsilon,epsilon_min,epsilon_decay,obs_dim,embed_dim,reward_rms_mean,reward_rms_var,reward_rms_count. Pending obs_buffer omitted.
- Adaptive keys: rnd_state,current_intrinsic_weight,min_intrinsic_weight,variance_threshold,min_survival_fraction,max_episode_length,survival_window,decay_rate,survival_history.
- population/vectorized.py:784-807 calls env.step(actions,depletion_multiplier) FIRST; canonical rewards/components already returned. It only then calculates novelty on predecessor observations[active_on_entry] for logging/predictor, not recomposition. _get_current_intrinsic_weight_value handles Adaptive via its current weight, returns0 for EpsilonGreedy/RND.
- environment/vectorized_env.py:1061 step currently takes actions,depletion_multiplier scalar. At1166 it calls _reward_calculator._calculate_shaped_rewards(active_on_entry), masks components, adds one-shot retirement. No raw novelty parameter is passed by population.
- environment/dac_engine.py:905-956 calculate_rewards consumes intrinsic_raw, applies drive.intrinsic.base_weight and named modifiers, zeroes completed dones, then total=extrinsic+intrinsic+shaping. It does not select/train the intrinsic provider; keep one canonical composition owner, do not merely log novelty or double-scale it.

## R2 current versions and access policy
- training/checkpoint_utils.py:31 CHECKPOINT_FORMAT_VERSION=9. :111 rejects version !=9, :113 says unsupported version and retrain from scratch. No prior-version dispatch in current strict demo loader.
- population/vectorized.py:46 POPULATION_CHECKPOINT_FORMAT_VERSION=6.
- training/replay_buffer.py:20 REPLAY_BUFFER_FORMAT_VERSION=4.
- training/prioritized_replay_buffer.py:20 PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION=4.
- training/sequential_replay_buffer.py:27 SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION=5.
- Current supported buffers and same-universe checkpoint state include no historical successor masks; current actor can save/restore them via strict current-version APIs. Invalid/old formats are not a promised migration path. A new schema version alone does not establish exact legality for old rows.
- STATUS§3 binding owner rule: hash movement free, no trained checkpoints exist; zero backwards compatibility, old configs fail loudly. Latest user separately forbids removing/degrading/consolidating ACTUAL capability without John/Emmy approval. Do not invent broad backward-compat guarantees or silently narrow currently supported learned-state access.
- Existing entrypoints/strict new-state validation may be preserved through explicit version/access modes; choose precise policy and executable uniform/PER/recurrent import/failure tests BEFORE storage schema tasks.


## CORRECTION after tracing the bound provider (supersedes the earlier inference about composition)

Population DOES bind its exploration object into env: population/vectorized.py:191 calls env.set_exploration_module(exploration), and :1840 refreshes it during reset/transfer. Env setter vectorized_env.py:417-427 stores that provider. RewardCalculator._calculate_shaped_rewards (reward_calculator.py:19-57) obtains current post-physics observations via env._get_observations(), calls the bound provider.compute_intrinsic_rewards(rows[active_on_entry], update_stats=True), then sends its raw/scaled result into the canonical VTC/DAC composition. Thus existing RND/Adaptive canonical reward is served; it is WRONG to infer all novelty is logging-only from population's later diagnostic call. The later population novelty/predictor path uses predecessor observations and is distinct. C08 strategy/precedence selection still lacks a resolver because runner always constructs Adaptive, but do not design from a false missing-reward-route premise or double-compose. Preserve/explicitly define observation phase when adding providers; successor-based reward is current behavior. ICM requires actual predecessor/action/successor transition context.

Full pinned counts: config/drive_as_code.py605; environment/dac_engine.py956; environment/reward_calculator.py57. DACEngine.calculate_rewards(self,step_counts,dones,meters,intrinsic_raw,**kwargs), lines848-956. RewardCalculator._calculate_shaped_rewards(self,*,active_on_entry:Tensor)->Tensor, lines19-57. Env.step(actions,depletion_multiplier=1.0) currently has no raw-novelty argument because the bound provider is already called by the facade.

## Runtime-scale clarification

AdaptiveIntrinsicExploration.compute_intrinsic_rewards at adaptive_intrinsic.py:103-124 returns UNWEIGHTED RND novelty. Its comment says replay applies the weight, but current population removed that sample argument because DAC owns composition. DACEngine._compile_modifiers93-153 uses only declared bar/variable range multipliers; there is no implicit current_intrinsic_weight/epsilon/annealing modifier. Thus adaptive current weight is reported but is not a second hidden scale in canonical composition. The planned runtime_scale × drive.base_weight × each authored modifier exactly once is the needed connected behavior, not double weighting.
