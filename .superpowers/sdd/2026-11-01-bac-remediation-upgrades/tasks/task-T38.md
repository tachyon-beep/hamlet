# T38 extracted execution brief

Exact frozen plan `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md` SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`. Active reviewed X03/growth overlay `8a024fff8eb8094baee7aaeedf2ed4e6b1cab5bbbbf3afd0e1b316e5741d08c6`/`f807fb345153be2a716bc593abc09bc3e649c95bcf259bf3943f040f651d9b57`. Metadata only; no root progress/receipts/index or unowned source edits.

Status: **waiting_on_reviewed_dependencies**. Dependencies: T26, T27, T28, T29, T30, T31, T32, T36, PW11, PW13, PW14, PW15.

Complete worker AND reviewer core source context: **4 files/3750 lines**. Kind: future_projected_complete_worker_and_reviewer.

| Access | Exact source path | Charged ceiling/current actual |
|---|---|---:|
| read_only | `src/townlet/demo/runner.py` | 1500 |
| read_only | `src/townlet/demo/live_inference.py` | 1500 |
| read_only | `src/townlet/training/transfer.py` | 400 |
| create_test | `tests/test_townlet/regressions/bac/test_joint_restart_serving.py` | 350 |

No unlisted implementation/test/helper reads. Recount before dispatch; bounded reslice before5/5000 exceedance. Public contracts may be consumed through named accepted receipts without inspecting additional implementation source.

## Global Constraints

- Reviewed base: `4aa5363b5de54d9a112977c32c2975f37627197f`; immutable evidence checkout: `/tmp/hamlet-bac-4aa5363b`. The latest user authorizes autonomous design, implementation and independent verification/repair after this plan receives technical approval. Continue in `/workspace/hamlet` under one coordinator-owned candidate; do not restart in an isolated implementation checkout. Fresh verifiers still use fixed-SHA detached checkouts. This planner has made no implementation changes.
- Binding user rule: “the design isn't fixed, as a rule you can always extend or add new features, complexity or options. If you want to remove, degrade or consolidate, please surface to me for approval”. This supersedes conflicting blanket deletion guidance in root `AGENTS.md`.
- Preserve four network families, complete level-brain replacement, the five training overrides, accepted presets, working zero-width constant policies, mean and attention, sampling and pacing choices, public loaders, partial transfer and stochastic serving capability. Fixing negative dimensions, invalid Nesterov and nonfinite corruption is validation of invalid inputs, not permission to narrow working inputs.
- Do not erase authored keys before validation; every admitted field has an active, inactive/preset, derived or explicitly unqualified role with provenance. A successful parse alone is not operational support.
- Keep compact observations, target-owned nonpersistent static context, eligible-on-entry admission, terminal successors, canonical precomposed reward and once-only frozen lane outcomes.
- Every future implementation worker **and its fresh reviewer** may inspect at most five implementation/test files and 5000 source lines, counting existing files, new modules, fixtures and tests. Specs, reports, YAML and generated interface documents are reference material. Execute existing tests without opening additional test files. Never disguise a larger read inventory as a smaller modification list.
- Implementers alternate between two models; every package receives a fresh adversarial reviewer using the other model, following `docs/remediation/STATUS.md` §§4–5 and `docs/remediation/rereview-2026-10-31/BRIEF.md` methodology. The newer additive/approval instruction supersedes the older brief's deletion rulings. Repair and re-review blocking findings before a dependent package starts. Package technical review does not authorize capability reductions.
- Python formatting remains Black, 140-character lines, Ruff and type hints; preserve ≥70% coverage. No secret-bearing outputs, unrelated tracker claims, commits or production edits during planning.

## Authority, evidence and approval status

This plan adopts C01–C13 and explicitly labels additional design decisions below as **P** proposals selected for implementation planning. It does not rewrite the design or findings files. D01–D21 remain 21 defect groups, G01–G09 remain nine design gaps/qualifications, and candidate `C01` below means **B04-C01**, not contract BAC-C01. Historical focused test counts overlap; `670 passed, 5 skipped` is the reviewed-base unit baseline, not evidence that future repairs pass.

Evidence qualifications remain binding: D11 observed positive illegal sampler mass, not a native illegal-action incident; D15 executed curriculum/environment forwarding plus source proof, not a full-population witness; D17 used malformed utility input, not normal-producer corruption. G01 strengthens a faithfully implemented old recipe. G04 strengthens the weaker fresh-episode continuation inventory. G08 is an identity-semantics gap, not proof that retained presets are defective. G09 is boundary qualification, not a proved stale-cache/security regression.

**Approved narrow reduction:** John selected Option A, “preserve artifacts, start fresh qualified replay”, approval `BAC-HISTORY-A-2026-11-01` in [HISTORICAL-REPLAY-DECISION.md](../../remediation/bac/HISTORICAL-REPLAY-DECISION.md), question `call_e5fbd34979324b9f9574e38b6e61fbef`. Only supported pre-capture maskless replay stops driving optimizer updates; its artifacts/tensors stay readable/queryable/exportable. Current captured-history full resume is preserved. Option B (known wrong-target training exception) is not selected. No other reduction is selected. Rejecting zero widths/presets, removing mean, forcing a single sampler or RND mode, closing recurrent-PER authoring, deleting loaders/criteria/evaluators, or discarding live learner state without a selected transfer policy would require concrete user approval. An implementation worker must stop that alternative and present affected capability, retained alternative and tradeoff; proceed with the additive path in this plan where possible. The separate Astra MEDIUM review approves technical executability only. **The authoritative technical verdict is external: `docs/remediation/bac/plan-reviews/round-NN.md` must identify this file's exact SHA256 and verdict. The planner never self-approves. Approval or later execution does not require editing these reviewed bytes.**

### Planner inspection receipt

Only these five pinned implementation files were opened/searched; charge full file sizes even where inspection was selective: `src/townlet/population/vectorized.py` 1847, `src/townlet/config/brain_config.py` 561, `src/townlet/training/prioritized_replay_buffer.py` 758, `src/townlet/agent/networks.py` 474, `src/townlet/demo/runner.py` 998: **five files / 4638 charged lines**. No other implementation/test contents were inspected. Other source citations and interface facts are attributed to B01–B12. No code/tests were executed by this planner for this plan. Coordinator-owned later exploration probes are attributed below, not counted as planner execution or extra source inspection.

## Execution and verification convention

Track execution checkboxes and completion in the external acceptance ledger/task receipts, not by editing this byte-frozen approved plan. Any plan amendment requires a new content hash and re-review. For implementation tasks below, set `CHECKOUT=/workspace/hamlet`; for a verifier set `CHECKOUT` to its detached exact-SHA candidate, run from that directory with its existing environment and `PYTHONPATH="$CHECKOUT/src"`; assert the imported `townlet.__file__` resolves there. Do not import the mutable main checkout by accident. The exact focused command is `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_<slug>.py -q`. In each task:

1. Add the named regression/proof and run that exact command **red**. For existing defects, it must fail on the specified assertion in the reviewed base; for new interfaces/modes, it fails because that interface or guarantee is absent. A syntax/import mistake unrelated to the intended missing interface is not useful red evidence.
2. Implement only that task's deliverable; rerun the same command **green**, then the relevant existing named suites from the owning B report without opening more source. An expected diagnostic is asserted, not silently skipped.
3. Record SHA, imports, command, assertions, limits, inventory and results in the implementation receipt. Fresh other-model review uses the same bounded inventory and attacks the stated negative controls. Repair before dependency release.
4. Commit exactly the task-owned files with the specified Conventional Commit subject, after green verification and review. Do not combine several independently reviewable packages into an unreviewed commit.

The steps below are checkboxes for those concrete actions; completion requires the whole convention, not merely checking a box. New test directories/modules must be absent before creation or explicitly reconciled with their existing owner; never overwrite an unrelated file.

## Effective gate selection

**Effective execution override:** exact addendum SHA256 `2b73403fcd9d139e46009c2f49add6dbe6f99310ce37018ffcf839230845d370`, technical review `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/execution-addendum-review.md`, plus John's explicit `BAC-CADENCE-A-2026-11-01` approval (question `call_5dc18c01d6bd4780aca18c819555a704`). Both cadence keys are recorded; PF-06 remains active. The reviewed plan/addendum bytes are unchanged.

Before every package commit/release, verify collection/import/fixture/exact candidate identity, run the task's causal red/green regression and relevant existing owner suites, and keep **all** standing non-pytest guards:

- `uv run ruff check .`
- `uv run black --check src tests scripts`
- `uv run mypy src/townlet`
- `uv run python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet`
- `uv run python scripts/validate_compiler_cli.py`
- `uv run python scripts/gen_expression_functions_doc.py --check`

Obtain fresh other-model adversarial review and repair blockers before any dependent release. Full pytest may defer only after the coordinator records bounded impact and no earlier trigger applies; a worker cannot self-waive a trigger. Earlier full gates apply to changes in existing consumed shape/dtype/unit/public contracts, accepted config/identity/cache/serialization/checkpoint/historical compatibility, shared executable fixtures/dependencies/collection, uncertain distant impact, and material cross-slice repairs. Run actual affected consumers immediately and independently review fixes; full suite must pass before the affected boundary/dependent release is green. Isolated unused additions with unchanged existing contracts may wait for their named checkpoint. See approved addendum Sections2–3 for exact scope and trigger distinctions.

Full standing pytest at mandatory G1–G5 coherent checkpoints or an earlier trigger: `CUDA_VISIBLE_DEVICES= uv run pytest tests -q --no-cov -p no:cacheprovider -n 4 --dist worksteal`. An already-passing identical SHA with no intervening relevant change need not be tested twice solely for a second label. Never call focused-only evidence repository green.

Every receipt records `candidate_sha`, `scope`, `focused_commands`, `owner_suite_commands`, `static_commands`, `review_record`, `full_suite_status`, `full_suite_reason`, `unrun_checks`, `next_full_gate`, including exact commands/check selection, unrun checks, real result and next mandatory full gate. The coordinator owns execution status.

At G6 integrated acceptance and G7 final post-learning/current-source refresh, all original final unfiltered repository/coverage/slow/applicable-hardware checks, same-SHA joint evidence,22 current-source/spec/design lenses (17 original plus F18–F22) and independent synthesis, finite T40 criteria and mandatory remote CI remain unchanged. Preserve the ≥70% coverage gate, token-schema prefix invariant and frozen-input inventory checks. No capability, historical Option A, merge/publication or completion criterion is reduced. Respect four CPU quota and verify collection/import/fixture/candidate before costly execution.

**Effective reviewed overlays:** B owner BAC-S1-PER-WORLD-B-2026-11-01 plus approved B R2; X03/growth MD `8a024fff8eb8094baee7aaeedf2ed4e6b1cab5bbbbf3afd0e1b316e5741d08c6` and JSON `f807fb345153be2a716bc593abc09bc3e649c95bcf259bf3943f040f651d9b57`, exact same-Astra MEDIUM R2 `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/X03-astra-review-r2.md`. RP1000/RND800 future growth and current-release T18/T18a actual contexts are distinct. All original goals/options/defaults/history A, G1–G7, B1/B2, early-full triggers, six static guards, finite original T40+12 strict runs and final repository/coverage/slow/hardware/remote-CI criteria remain. Final fresh review uses22 lenses plus synthesis at one immutable SHA. X03 and whole-wave qualification remain OPEN/PENDING until actual required evidence. Frozen source references below may show earlier counts/status; the effective context/status table and this reviewed amendment govern current dispatch, without rewriting the cited historical bytes.

Wave02 tree `3d1d21cff5abdf60b630f97da0cdb09bf8ccd036` has12 changed/18 guarded files and all five scoped reviews GREEN (coordinator-attributed). T08a/T09/T09a/T18/T18a have **no dependent release** until root collection, joint owners, six guards and full4-worker exact-sum-tree gate pass, followed by logical-commit final-tree equality. Intermediate commits are not separately full-qualified.

## Exact relevant interfaces and source receipts

Exact reference P1: `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md`, SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`.

### P1. Authored, effective and transport identities

T02 adds `config/bac_options.py` with immutable validated `BaCOptions` and nested policies. T03 adds `config/effective_run.py`:

`resolve_effective_run(base: BrainConfig, training: TrainingV2Config, *, primary_level: str, origins: Mapping[str, str], drive_intrinsic: IntrinsicStrategyConfig) -> EffectiveRunConfig`.

`EffectiveRunConfig` contains `base_brain`, `effective_brain`, `training`, `options`, `exploration: ResolvedExplorationPolicy`, `primary_level`, `field_roles: Mapping[str, FieldRole]`, `authored_brain_hash`, `execution_hash`, `training_hash`, and `derivations: Mapping[str,str]`. `FieldRole` has `status: Literal['active','inactive_preset','derived','unqualified']`, `origin` and `reason`. Continue existing `brain_hash`/`pack_brain_hash` meanings and `compute_brain_hash` API; **add** `execution_hash`, do not silently redefine an existing hash. Effective brain still applies exactly gamma, target interval, Double DQN, learning rate and replay capacity after complete level replacement. Valid nonselected blocks remain validated authored content. Their edit changes authored identity and can retain identical execution identity/weights. Cache fingerprints remain separate transport/source/runtime freshness identities.

New options are portable typed authoring, carried through compiled serialization/checkpoints and telemetry. The old-document resolution table is fixed here: successive-without-replacement PER sampling, preserved legacy episode-length-with-replacement nonprioritized recurrent sampling, fixed-full windows, whole-episode retention, window-mean objective, max-absolute priority reduction, paced FIFO with one ordinary update per vector tick, max pending rows `max(2*N, predictor_batch_size)`, lossless service-before-admit overflow, completion commitment, stage-band difficulty, greedy-eval network mode, no initial save and final save enabled. Derived values are recorded, including the bounded-service upgrade; explicit options override only their named field. The preserved legacy-step, linear mean, stochastic serving and alternative modes remain explicitly selectable. Existing documents without the new options block retain a published, versioned semantic-resolution table; the resolver records each derived choice and origin. Constructors consume the resolved object, never invent local defaults. T02's explicit YAML fixtures exercise every new mode. Required existing fields remain required; omitted new additive options do not retroactively invalidate working packs.

`BaCOptions` exposes: `replay.sampling_mode` (`successive_without_replacement`, `independent_with_replacement`), `replay.uniform_sequence_adapter` (`legacy_episode_length_with_replacement`, `uniform_windows_with_replacement`); `replay.sequence_mode` (`fixed_full`, `adaptive_prefix`); `replay.retention_mode` (`whole_episode`, `transition_tail`); `replay.sequence_objective` (`window_mean`, `anchor_transition`); `replay.priority_reduction` (`max_abs`, `mean_abs`); `rnd.service_mode` (`occupancy_fifo`, `paced_fifo`), `rnd.max_updates_per_tick`, `rnd.max_pending_rows`, `rnd.overflow_policy` (`service_before_admit`, `drop_oldest`, `drop_newest`); `curriculum.commit_mode` (`completion`, `legacy_step`), `curriculum.difficulty_mode` (`stage_band`, `rate_limited`); `serving.policy_mode` (`greedy_eval`, `mc_dropout`); `checkpoint.save_initial`, `checkpoint.save_final`; the typed provider/source settings in P5a (all five drive choices), and the evaluation/viewer settings in P7. Old accepted stage/recording fields remain present with truthful roles; unqualified does not mean forbidden.

Exact reference P2archive: `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md`, SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`.

#### Approved historical format and access policy — established before storage changes

**Selected Option A:** John explicitly approved `BAC-HISTORY-A-2026-11-01`, recorded in `docs/remediation/bac/HISTORICAL-REPLAY-DECISION.md`, question `call_e5fbd34979324b9f9574e38b6e61fbef`: “A — preserve artifacts, start fresh qualified replay (Recommended)”. This precise approval permits ordinary resume to stop sampling supported pre-capture maskless history while preserving every original artifact/replay tensor for inspection/query/export. It does not permit deletion, arbitrary scope reduction, or loss of current captured-mask full resume. Option B's retained wrong-target optimizer exception is **not selected**.

Coordinator pinned evidence establishes currently callable demo9/population6/uniform4/PER4/sequential5. These payloads lack successor masks and sufficient hidden-world state for exact reconstruction. Other versions already refused by the pinned strict loaders acquire no invented support promise. T03a creates `training/historical_checkpoint.py` (HC) and its approved dispatch/archive tests **before** T10–T12 change storage schemas. New captured formats are demo10/population7/uniform5/PER5/sequential6. All active current learner rows have actual masks and `legality_recorded=True`; archives live in a separate container with no sampler/optimizer interface.

`HistoricalAccessPolicy` records `source_formats`, `requested_mode`, `effective_mode`, `approval_reference`, `archived_row_count`, `active_retained_transitions`, `restored_clocks`, `guarantees` and `legacy_identity_recipe`. `resolve_historical_access(payload: Mapping[str,object], *, requested_mode: Literal['auto','recorded_full_resume','archived_history_fresh_episode','inference']) -> HistoricalAccessPolicy` dispatches as follows:

| Input / request | Selected behavior before runtime mutation | Guarantee/disposition |
|---|---|---|
| Current captured10/7 with replay5/5/6; auto or recorded_full_resume | Validate/prepare all owned state, restore active replay/priorities/masks/tails/clocks unchanged | Full current learned-fresh-episode resume; no archive-induced replay clearing or warmup reset |
| Exact pre-capture9/6 with uniform4/PER4/sequential5; auto or archived_history_fresh_episode | Validate exact old identity/schema; preserve its complete replay state in a separate archive, prepare a fresh empty captured-format active buffer, restore available learned/world/other state, reset episode-local state once | Approved Option A; record mode, source versions, `BAC-HISTORY-A-2026-11-01`, exact archived eligible-row count and active retained count0 |
| Same pre-capture input; explicit recorded_full_resume | `HistoricalLegalityUnavailable` before mutation, naming missing masks and the approved archive/fresh-buffer mode | No invented masks or pretended full-history continuation; ordinary auto access remains available under approved A |
| Supported old/new input; inference | Validate policy identity/geometry and preserve existing policy inspection/inference access | No training-history or stochastic-continuation claim; source artifact unchanged |
| Current captured artifact produced after an approved archival import | Restore all active captured replay exactly and retain its separate historical archives/approval metadata | Full current resume; historical archive rows never rejoin replay or count toward readiness |
| Malformed/unsupported state, current active rows with unknown legality, archive corruption, or incompatible identity | Located atomic refusal with every active runtime component unchanged | No deletion, state laundering, partial install or legacy optimizer path |

HC defines `HistoricalReplayArchive(source_formats, original_state, source_digest, archived_row_count, reward_semantics, approval_reference)` with `query_rows(*, offset: int, limit: int) -> Mapping[str,Tensor]` and `export(destination: Path) -> ArchiveExportReceipt`. `original_state` preserves original tensor values/dtypes, successor/actions/dones, priorities/episode boundaries and recorded reward/components bitwise; `reward_semantics='historical_recorded_pre_fix'` prevents reinterpreting them using repaired X01 scaling. The original source file and digest remain unchanged. The archive is an owned immutable copy when importing a state mapping; current checkpoints embed its complete archival payload/metadata, so standalone checkpoint relocation does not introduce a missing external-history dependency. Optional separate export is durable/atomic and never replaces the original file. `ArchiveExportReceipt` records destination, source digest, row count and output digest. Archive publication/preparation failure aborts before any runtime install.

Restore available online/target weights, optimizer/scheduler state, exploration state compatible with the selected repaired provider, curriculum, persistent world/layout state, episode identity and available cumulative clocks. Preserve source vector ticks and successful optimizer-update counts; they are historical cumulative clocks, **not** warmup occupancy. Set active retained-transition count0 and resume warmup against newly retained captured transitions only. Do not reset optimizer/LR/target counters as if this were cross-universe transfer. A min_size1000 import has zero further optimizer updates after two new rows; after1000 retained new rows plus a scheduled sampleable opportunity it may update, starting from the restored update counter. Archive row count never advances replay readiness, RND admission, stage dwell, completed episodes or any learning clock. Current-format full resume restores its actual retained count/warmup state unchanged.

No `legacy_unrecorded_bootstrap` or equivalent unknown-mask training branch is implemented. Old unrecorded rows cannot appear in any active `ReplayBatch`, including recurrent interior/boundary samples or PER indices. A read/query/export operation is not a training sampler. The learner and final acceptance tests enforce target3 instead of51 for every sampled nonterminal legality witness, with no historical P1 exception. The explicit approval is attached to D01/C05/C10 and historical reward provenance/X01/C08 ledger rows; it is a finite access-policy reduction, not a waiver of those defects.

HC retains exact format9 identity canonicalization over its old brain/training schema and five overrides, including presets; absent new option fields do not silently change that old identity recipe. Explicit incompatible new encoders/options refuse before mutation rather than pretending an old hash attests to them. Available old provider state is reused only in a matching repaired selector: epsilon restores commonly; adaptive→rnd reuses its recorded RND subtree; adaptive→adaptive reuses available adaptive/RND state; old state for a different newly selected count/ICM/none provider is preserved as inactive archival provider state while that selected provider starts with its defined compatible state. The old actual always-Adaptive selector is reported as source provenance, never used to override the repaired authored selector. Unrecorded RND tails/RNG are identified as unavailable, not fabricated; original absent state carries no new exact-continuation promise. All newly captured reward uses repaired current selector/scale semantics.

T10–T12 own each archive/import adapter; T25–T27 wire population/public runner/live dispatch. Their tests prove uniform/PER/recurrent original-state readability/export equality, archive row counts, empty qualified active replay, preserved learned clocks/state, no archived sampling, successful new captured learning, malformed/deep/archive-failure atomicity, and later current-format full resume without replay clearing. Public constructors/loaders/inspection APIs remain callable; their changed pre-capture learning behavior cites this exact approval. No further go-ahead is needed for the approved policy.

Exact reference P5a: `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/interfaces/P5a-exploration.md`, SHA256 `aad80569fe0df3a3487c13a87b8654d5ba9b321fd0e8690cb7d78d20039ff654`.

#### P5a. One authored exploration resolver and actual reward owner — R1/C08

Pinned coordinator evidence in `PLAN-BOUNDARY-FACTS.md` establishes that drive `IntrinsicStrategyConfig.strategy` accepts exactly `rnd`, `icm`, `count_based`, `adaptive_rnd`, `none`, with `base_weight`, `apply_modifiers` and retained optional raw provider dictionaries. Runner currently always constructs Adaptive. Population **already binds** that provider into ENV; `environment/reward_calculator.py` calls it on eligible **post-physics/successor-phase** observations before canonical DAC composition. Population's later predecessor novelty is diagnostic/predictor input, not the reward route. Do not falsely repair a missing provider binding or compose rewards twice. Adaptive currently returns unweighted RND novelty; DAC's existing named modifiers only map authored bar/variable ranges to multipliers, and do not consume adaptive current weight. The plan explicitly adds that missing single runtime-scale consumer and proves it through actual rewards.

T18a adds `config/exploration_policy.py` (RP), defining immutable `ResolvedExplorationPolicy` with `strategy` (the five drive literals), `epsilon_start`, `epsilon_end`, `epsilon_decay`, `rnd_feature_dim`, `rnd_learning_rate`, `predictor_batch_size`, `initial_intrinsic_weight`, `min_intrinsic_weight`, `variance_threshold`, `min_survival_fraction`, `max_episode_length`, `survival_window`, `decay_rate`, `drive_base_weight`, `modifier_names`, `provider_parameters`, `reward_observation_phase='successor_postphysics'`, `predictor_observation_phase='eligible_predecessor'`, `field_roles` and service policies. `resolve_exploration_policy(drive_intrinsic: IntrinsicStrategyConfig, training: TrainingV2Config, options: BaCOptions) -> ResolvedExplorationPolicy` is the sole resolver; `EffectiveRunConfig.exploration` stores it and execution identity includes active choices.

Precedence/roles are selected now: drive selects provider kind and owns DAC base weight/modifier names; training owns epsilon start/end/decay and the initial runtime intrinsic scale. Training intrinsic annealing/survival parameters operate only for `adaptive_rnd` and are retained inactive presets for other providers. Training RND feature dimension/learning rate and replay batch size supply the existing RND/adaptive predictor parameters. Add typed `options.providers.count_based` and `options.providers.icm`; explicit typed provider values override the same recognized key in the selected raw drive dictionary, which overrides recorded derived values. Recognized RND/adaptive dictionary values are preserved presets unless the explicit new `provider_parameter_source='drive'` is selected; default `'training'` preserves the existing training-owned knobs. New typed overrides and source choice are recorded per field, with a located conflict diagnostic for contradictory values at the same precedence. Nonselected/unknown raw dictionary keys remain losslessly retained validated authoring/preset data with a located inactive-key role, never erased or silently claimed active. No new required field invalidates existing documents.

The selected additive scope **delivers all five already accepted drive choices**, rather than classifying ICM/count-based away. `none` uses the existing EpsilonGreedy exploration/action selection with zero raw novelty; `rnd` uses RND with fixed training initial scale; `adaptive_rnd` uses existing adaptive RND with its changing current scale; count/ICM are the finite provider upgrades in T18b/T18c. Zero initial scale is valid and gives zero contribution while provider computation/service may still occur. Epsilon is one training-owned scalar plus synchronized per-lane selection tensors; decay once per committed batch episode. Adaptive completion consumes the owned lane event once. No nonexistent enabled boolean is inferred.

T18d implements `build_exploration(policy: ResolvedExplorationPolicy, *, obs_dim: int, action_dim: int, device: torch.device) -> ExplorationRuntime` in RP. This facade preserves the existing exploration protocol and exposes `provider`, `policy`, `epsilon`, `current_intrinsic_scale`, `decay_epsilon`, `commit_lane_outcome(event: LaneOutcome)`, `service_predictor(context: IntrinsicTransitionContext)`, `checkpoint_state`, `validate_state`, `load_state`. RP also defines `ExplorationServiceReceipt(provider: str, admitted_rows: int, consumed_rows: int, dropped_rows: int, pending_rows: int, optimizer_updates: int, mandatory_service_updates: int, last_loss: float)`; RND receipts adapt to it, count/none report zero predictor minibatches. Explicit policy state records each field's unit/phase. It dispatches to existing explicitly parameterized EpsilonGreedy/RND/Adaptive constructors and new count/ICM constructors; no class-local behavioral default decides the selected run. `IntrinsicTransitionContext` in RP owns predecessor/action/successor tensors `[N,D]/[N]/[N,D]`, `active_on_entry[N]` and vector tick; reward uses eligible successor phase for the old observation-based providers, and the complete transition for ICM. The environment captures predecessor before mutation and supplies the real committed successor to the existing reward facade. Predictor/service admission remains eligible predecessor rows for RND and eligible whole transitions for ICM. Logging reuses the recorded raw reward novelty or a clearly labeled no-stat diagnostic; it cannot update normalization twice.

The canonical formula in DAC is `effective_intrinsic = raw_novelty * runtime_intrinsic_scale * drive.base_weight * product(authored_modifiers)` exactly once, followed by the existing completion mask and `total=extrinsic+effective_intrinsic+shaping` plus existing one-shot retirement handling. `runtime_intrinsic_scale` is an explicit argument with provenance, not a second copy of a named modifier. The current authored modifiers do not contain an adaptive-scale consumer. RewardCalculator still owns the provider invocation and calls DAC once. Canonical total/components returned by ENV go unchanged to replay/sinks; population does not recompose them.

Count-based design: `CountExploration(policy, *, quantization_width: float, max_entries: int, device)` maintains a shared-learner deterministic LRU table keyed by finite compact eligible successor rows with bins `floor(value/quantization_width)`, computed from exact finite numeric ratios into signed arbitrary-precision integers before a canonical tuple digest, so negative boundaries and finite values cannot overflow a fixed-width key. A no-stat query returns `1/sqrt(existing_count+1)`, with unseen key yielding1, and never mutates counts/LRU. Raw novelty on the nth admitted occurrence is `1/sqrt(n)`; `update_stats=False` queries without advancing counts/LRU. Duplicate rows process in stable lane order. Explicit width/max-entry settings change behavior; defaults for old previously unimplemented selection are width1/16 and max_entries=effective replay capacity, recorded as derived. Eviction is an explicit finite-memory policy and its count is reported. Save/restore exact counts/LRU/config/epsilon with atomic validation; predictor updates are zero.

ICM design: `ICMExploration(policy, *, obs_dim: int, action_dim: int, feature_dim: int, hidden_dim: int, learning_rate: float, inverse_weight: float, forward_weight: float, training_batch_size: int, max_pending_transitions: int, device)` encodes actual `(s,a,s')`; inverse logits predict action from concatenated encoded predecessor/successor, forward predicts successor feature from predecessor feature plus one-hot action. Raw novelty is `.5 * mean((forward - stop_gradient(successor_feature))**2)` per transition. Optimizer loss is `inverse_weight*cross_entropy + forward_weight*mean_squared_error`; forward target is detached, inverse has a real encoder gradient. Explicit typed settings control feature/hidden sizes, learning rate, loss weights and service. Recorded derived old-selection values are feature_dim=training RND feature_dim, hidden_dim=2*feature_dim, learning_rate=training RND learning_rate, inverse_weight=.8, forward_weight=.2, batch size=training replay batch size, max pending=max(2*N,batch size). FIFO complete-transition minibatches use the bounded service policies; all pending s/a/s' rows, encoder/inverse/forward/optimizer state and clocks restore atomically. This is a delivered curiosity option, not a claim of learned competence or an expansion into cognitive topology.

Continuation is tagged by resolved provider kind/schema and exact policy identity. Current qualified state restores all provider networks/optimizer/normalization/counts/LRU/pending context/scale/annealing/epsilon and completed-event identities before one fresh episode reset. Inference and transfer retain their distinct P7 state policies. HC restores matching available old epsilon/RND/adaptive state under the repaired selector and preserves incompatible provider state archivally under approved A; it does not re-execute a wrong historical always-Adaptive selector or reinterpret old recorded rewards. Missing old tails/RNG are reported as unavailable, while every new current reward/selection follows the repaired contract.

RND `admit_and_service(observations: Tensor[K,D], *, vector_tick: int) -> PredictorServiceReceipt` accepts only eligible predecessor rows; receipt fields are `admitted_rows`, `consumed_rows`, `dropped_rows`, `pending_rows`, `optimizer_updates`, `last_loss`. Occupancy FIFO drains every complete minibatch in order and keeps only the incomplete tail. Paced FIFO consumes at most its authored update budget per tick and has finite `max_pending_rows`. Default lossless backpressure `service_before_admit` drains enough old complete minibatches before accepting the remainder; the receipt distinguishes mandatory overflow service from paced service. Explicit drop-oldest/newest are optional authored policies with counts, never silent replacements. Tail capacity must accommodate one minibatch; larger ingestion is processed in bounded chunks. Pending rows, order, counters, service configuration, normalization, target/predictor and optimizer are checkpointed and validated before mutation.

T19 adds `training/clock_ledger.py::ClockLedger` with `vector_ticks`, `eligible_transitions`, `optimizer_updates`, `completed_batch_episodes`, `predictor_admitted_rows`, `predictor_consumed_minibatches`, `predictor_dropped_rows`; lane survival remains per-lane. Keep existing `total_steps` as its recorded vector-tick field rather than blanket renaming. Train frequency uses vector ticks; target/LR use successful optimizer updates; warmup/capacity use retained transitions; epsilon/checkpoint cadence use committed batch episodes; stage dwell uses lane eligible transitions; PER beta uses declared vector ticks.

Extend `training/episode.py` additively with `LaneOutcome(outcome: EpisodeCompletion, batch_episode: int, planned_horizon: int, reward_total: float, reward_extrinsic: float, reward_intrinsic: float, reward_shaping: float, policy_entropy: float)`. Population owns canonical episode reward accumulators and publishes these envelopes once, retaining existing `episode_completions` and its existing DTO API. Event identity is `(batch_episode, outcome.agent_idx)`; all sinks consume the same outcome/envelope. Completion never repeats after later ticks/reset. New `commit_episode_outcomes(outcomes: Sequence[LaneOutcome]) -> None` is idempotent by event identity, and does not add another death route.

Exact reference P7: `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md`, SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`.

### P7. Checkpoints, transfer and serving

T24 adds `training/load_modes.py`: `LoadMode = Literal['learned_fresh_episode','archived_history_fresh_episode','inference','cross_universe_transfer']`; `CheckpointBoundary(last_completed_episode: int|None, next_episode: int, completed_batch_episodes: int, checkpoint_sequence: int, save_reason: str, mode: LoadMode)` and `CheckpointRef(path: Path, run_id: str, sequence: int, next_episode: int)`. `select_latest_checkpoint(directory: Path, *, run_id: str) -> CheckpointRef|None` validates numeric identity within the selected run; filename padding is cosmetic. Preserve public runner/live load entry points. Validate all identities and prepared owned states before install. Payload records mode/guarantees; exact RNG or mid-episode execution is not claimed.

Runner boundary order is: close participated lanes with explicit reasons → publish/commit owned outcomes and curriculum/adaptive episode effects → decay epsilon once and synchronize selection state → increment next-episode identity/completed-batch count → create boundary → optional periodic/final save. Initial/final policy is explicit. Periodic interval counts completed batch episodes; interval5000 saves at completed count5000, never every100. Periodic/final artifacts at the same boundary agree on next episode and learned state; `load_checkpoint` internally consumes `next_episode` without another unconditional +1. The historical public returned episode value is documented/adapted rather than silently changing its meaning. A zero-episode run or failure before an initialized/committed boundary cannot masquerade as a completed checkpoint.

T28 preserves the low-level by-type helper and adds `partial` and `strict_complete` policies. `TokenRosterReport` adds exact loaded/missing/cold-started parameter names and partial types; `is_clean` is false if any shared parameter remains target-initialized. Strict refusal happens before mutation. `training/transfer.py::transfer_artifact(target: VectorizedPopulation, source: TransferArtifact, *, parameter_policy: str, state_policy: Literal['fresh_target','retain_compatible']) -> TransferReport` validates source schema semantics and geometry first. `TransferArtifact` contains source state, type-schema hash/schema version, architecture/encoder identity, action/reward semantic identities and provenance. Fresh-target starts empty replay, optimizer/scheduler, clocks, rollout memory and RND/annealing, then copies target from transferred online weights. Existing weights-only/live-state-retaining utility behavior remains available with explicit ownership/compatibility report; it does not inherit the fresh-target guarantee. Target static buffers never load from source. Same-shape semantic mismatch refuses in the high-level boundary; head shape alone claims no action/reward competence.

T27 adds `demo/evaluation_view.py::EvaluationRunView(policy_identity: str, seed: int, world_identity: str, episode_cap: int, epsilon: float, policy_mode: str, curriculum_state_policy: str, reward_metric: str, overrides: Mapping[str,object])`. `resolve_evaluation_view(effective: EffectiveRunConfig, *, overrides: Mapping[str,object]) -> EvaluationRunView` derives visible defaults from selected compiled training, and records viewer overrides including historical cap500 when explicitly selected. Greedy serving calls eval; MC-dropout explicitly enables dropout under its isolated stream, with other modules in the intended evaluation state. Successful training updates explicitly set online train/target eval. One episode calls population reset once; display reuses recorded Q/hidden output. T31 provides process-owned inference sessions behind the supported shared-training server boundary; request/load/reset/play and MC dropout cannot consume the training RNG. Existing public live APIs remain callable through adapters, and standalone/historical behavior is honestly qualified rather than removed.

Exact reference B-section-1: `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/per-world-curiosity-addendum.md`, SHA256 `3b82ecc340b936cd5672f248b85508f75136ab76cb994ac54723673989906871`.

## 1. Scope, identity and seeds

PW01 adds `CuriosityScopeOptions(scope, seed_policy)` under BaCOptions. Omission resolves to `shared` plus recorded legacy shared-seed semantics. Explicit `per_world` resolves to `world_id_derived_v1`; every choice/origin/unit/guarantee is serialized and included in effective curiosity identity. Existing shared numerics/defaults remain unchanged. Compiler/cache roundtrip must retain the whole typed policy; if an existing serializer drops it, repair that original bounded owner before releasing this producer.

`WorldId` uses the existing exact population agent_id string (one agent per S1 world), unique/nonempty in strict mode. It is not lane position, population size, global tick or a global process cache key. Preserve case/Unicode and accepted shared APIs. A bank instance owns its own mapping; equal IDs in another run/bank never alias mutable state. `world_binding_hash` records ID-to-world/row binding separately from static compiled policy identity.

`WorldCuriosityDescriptor` records scope, schema version1, provider kind/active-parameter hash, observation/action geometry, ordered runtime world IDs plus canonical ID-keyed storage, seed policy, clock units, origin and guarantee. Shared old payloads missing scope are explicitly inferred shared; no missing tag means private. Existing identity recipes for supported historical formats remain; ordinary same-scope resume checks them, and explicit scope conversion permits only its declared ownership-derived differences. New selected scope changes behavioral identity. No wall-clock/output-directory/run UUID or whole-population hash enters private seed derivation.

KDF: hash a versioned canonical record of training base seed, exact WorldId, provider kind and stream/component name into each local seed. Do not use row index, N, active count, admission order, current Q parameters or global step. Separate model-init/target/predictor/service streams are named and persisted. Adding/reordering a spectator ID cannot change another world's seed or effective local defaults. Strict derived queue capacity uses local world cardinality1 (for example max(2,predictor_batch_size)), not global N; authored capacities remain explicit per-world quantities in this scope.

Exact reference B-section-3: `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/per-world-curiosity-addendum.md`, SHA256 `3b82ecc340b936cd5672f248b85508f75136ab76cb994ac54723673989906871`.

## 3. Lifecycle and shared Q/C09 boundary

- Eligible-on-entry admission includes the terminal transition once. Completed/retired/inactive rows cannot update normalizers, queues, RNG or service clocks later. Same last event may return its cached receipt; changed or invalid duplicates refuse. Completion uses its own WorldId/episode identity and affects only that adaptive backend, not a batch mean or every lane's history.
- Accepted reset closes/refuses unfinished nonempty episodes as v3 specifies. Reset clears episode-local cursor/cache state once, while learned curiosity, RMS/counts/LRU/history, pending tails and RNG persist across that world's episodes. No reseeding/reinitialization on ordinary reset or idle ticks. Stable IDs survive reset/resume; no state is reused merely because a row index is reused.
- Core differential first runs with no Q updates but real curiosity updates. It then runs with real shared Q updates while each unchanged world's explicit actions and actual mechanics-input trace are controlled and recorded. Current active mechanics input is per-world depletion_multiplier in ENV.step; actions and any later genuinely applied controller intervention must be named at the real interface. Curiosity scale/reward/internal state are outputs, not controls one may pin to hide a leak.
- Separate C09 proof supplies lane-distinct Q/entropy/completion inputs and verifies each lane's decision/application, no lane0 broadcast and the declared shared-Q feedback. A shared Q update may alter later policy/controller inputs; strict B is not a claim that those closed-loop decisions are independent. Do not use a conditional simulator trace as proof of controller independence.

Exact reference B-section-4: `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/per-world-curiosity-addendum.md`, SHA256 `3b82ecc340b936cd5672f248b85508f75136ab76cb994ac54723673989906871`.

## 4. Restore, conversion, transfer and serving

`curiosity_checkpoint.py` defines `describe_curiosity_state`, `prepare_curiosity_restore`, `prepare_scope_conversion` and `CuriosityRestoreCandidate`. Preparation validates/allocates/loads all private candidates off-side, including every RNG/queue/optimizer/config/identity, and restores global RNG even on failure. Installation swaps only fully prepared owned state; invalid last-world payload cannot partly mutate first-world/Q/replay/world state.

Ordinary private resume requires matching scope/provider/active parameters/geometry/seed policy and exact declared world identity binding. Curiosity data itself is ID-keyed, and row permutations with corresponding context dispatch correctly; whole-run simulator row remapping is not silently invented by its loader. Missing/duplicate/extra IDs or mismatched binding refuse before mutation, with the preserved shared-resume or explicit conversion alternatives. A current private captured checkpoint restores every active replay row, local tail/clock, dedup identity and model state unchanged. There is no implicit shared/private conversion.

Two explicit shared→private operations are selected:

1. `fresh_private`: archive source curiosity unchanged; initialize each declared private backend from its seed. Preserve compatible Q/target/optimizer/scheduler, world/curriculum state and existing learning clocks. Curiosity starts a new declared isolation origin, not a fabricated private past.
2. `clone_learned_archive_pending`: deep-copy compatible learned network/optimizer/RMS/count/LRU/adaptive snapshot into each private slot, with independent mutable objects. Mark the prefix `shared_snapshot_template`; it is initial state, not that world's historical trajectory. Preserve inherited optimizer counters as inherited counters and start new local admission/service counters at0. Source mixed pending data is archived unchanged, never assigned to fictitious world trajectories or trained into every clone. Private RNG starts from declared world-derived streams, with its origin explicit; no exact old shared stochastic continuation is claimed. Unknown/incompatible mandatory shapes refuse before mutation; nonselected provider components stay archival under v3's compatible-state policy.

Both are new explicit operations; neither changes ordinary shared full resume or deletes source artifacts. There is no automatic merge of private learned curiosity into a shared instance. Existing fresh-target transfer may initialize the target's declared scope; retain-compatible transfer preserves target curiosity only under its explicit compatible policy. Target weights still recopy online, replay/optimizer resets follow the existing chosen transfer mode, and source history is never silently reinterpreted.

Approved historical A remains exact: pre-capture maskless replay is archived/readable/queryable/exportable and active replay starts empty; available other state/clocks restore. Captured shared/private replay is retained as recorded, including its original reward/provenance, and never recomposed under new scope. Private ICM/RND service consumes only new actual own-world admissions, never a global Q-replay sample. Loader dispatch inspects actual owned component formats/tags: an outer old version alone does not authorize clearing a newly captured buffer. A producer and its parent exact validators must evolve coherently in the same packet; ordinary-runner checkpoint smoke is required immediately. Supported producer-format inventory is recorded; arbitrary unsupported combinations acquire no invented migration promise.

Evaluation/serving records scope, source-world selection and state/update policy. Old omitted scope remains shared. Private fresh evaluation binds explicit evaluation IDs and creates fresh local state; `source_snapshot` requires explicit source world IDs and clones them independently without mutating training. No selecting lane0 and broadcasting it, pooling private states or pretending a shared prefix is private. Preserve existing reward-statistics-only viewer behavior as a named option; explicit read_only and local_learning policies are separately truthful. Required B proofs use actual local learning, not read_only. BaseT27 first delivers its working fresh-evaluation path; PW10 introduces source_snapshot enum/runtime together, never an accepted-but-unimplemented selector. T31's process-isolated sessions remain mandatory.

Exact reference B-section-7: `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/per-world-curiosity-addendum.md`, SHA256 `3b82ecc340b936cd5672f248b85508f75136ab76cb994ac54723673989906871`.

## 7. Finite integration/final acceptance

Retain all original per-package proofs, required owner/static checks, G1–G7 gates and early full triggers. Identity/schema/serialized ownership changes and material cross-slice repairs require earlier full suites before dependent release under the already owner-approved cadence exception; unused isolated helpers may use the documented next coherent checkpoint. Add a core B integration checkpoint after PW01–PW08/PW12/PW13 and T18f/T23, then state/serving/controller/matrix qualification after PW09–PW16. An identical unchanged candidate may satisfy two labels once; no gate is silently waived.

The acceptance ledger gains X02→PW01–PW16→exact tests/evidence→OPEN/CLOSED plus scope/origin/binding/guarantee/source SHA, with BAC-C05/C08/C09 primary and C02/C07/C10/C11/C12/C13 seams. Strict fresh and converted origins are distinguished; shared mode remains the explicitly preserved coupled alternative. X02 closes only after genuine private updates, complete required owner snapshots, lifecycle/load/conversion/serving, C09/shared-Q controls, source-verified truthful mode/default claims and independent final evidence. No unresolved P1/P2 or unapproved in-scope gap is relabeled optional.

Keep the original T40 finite protocol/cohort intact. Add a bounded12-run strict cohort (four families ×seeds[11,29,47],10k eligible transitions/run,20 evaluation episodes/seed), explicit per_world and nonzero adaptive-RND curiosity with real local predictor updates; all other choices/any deviations are recorded in its manifest. Use the same named random-legal/scripted/constant controls and separate extrinsic/raw novelty/effective intrinsic/total/survival/task success metrics. This adds at most120k training transitions, not a provider-algorithm sweep. Original and strict cohorts are distinct; do not claim a causal shared-vs-private learning comparison if provider/evaluation settings differ. All existing thresholds/negative controls/failure reporting remain. No campaign starts before integrity gates pass.

All17 original fresh final source/spec/design lenses and independent synthesis remain. Recount their contexts using the future ceilings above (all remain≤5/5000). Add these four current-source lenses, each fresh other-model and with a counted350-line scratch probe, all at the final common immutable SHA:

| Added final lens | Complete source context | Files/lines | Required current-source claim |
|---|---|---:|---|
| F18 private bank/RNG/factory | BANK650,WS350,PF250,RP600,probe350 |5/2200 | All private mutable ownership, RNG/global restoration, real updates/local budgets, preserved shared mode |
| F19 private state/transfer | POP3000,CP450,WS350,TR400,probe350 |5/4550 | Strict atomic binding/resume/conversion/archives and fresh/retained transfer; shared/current resume not reduced |
| F20 physical/reward comparator | SNAP350,ENV2000,RWC250,DAC1100,probe350 |5/4050 | Full named owner inventory, actual context/phase, vector scale and canonical total; no invented full-snapshot proof |
| F21 C09/shared-policy boundary | POP3000,CA800,CB150,EP200,probe350 |5/4500 | Own-lane controller inputs/application, shared-Q feedback and valid controlled-mechanics differential |

Original final contexts affected by ceilings remain bounded: F01 BC750/TC650/OP600/EF300/probe350=2650; F08 AS160/RND700/AI300/RP600/probe350=2110; F10 RR1500/CL180/CC150/REG250/probe350=2430; F11 CK1000/LM220/TR400/RC250/probe350=2220; F12 LIVE1500/EV350/SERVER700/IW300/probe350=3200; F14 REC550/RT150/DB850/TB700/probe350=2600; F15 GE300/EV350/T40test400/probe350=1400; F16 COUNT300/ICM500/RP600/RND700/probe350=2450; F17 ENV2000/RWC250/DAC1100/DRIVE750/probe350=4450. Others retain their approved contexts. Synthesis now reconciles all 21 lenses, X02 and mode/default/origin declarations; repeated repair→review→same-SHA gates continue until the finite ledger passes. Final repo/coverage/slow/hardware checks and required remote CI are unchanged.

## Exact own task requirements

### T38: Joint restart/transfer/serve/discovery matrix — C02/C03/C10–C12

**Interfaces:** Use real current-format artifacts, valid digests and public loaders; compare owned learned state/next-episode and declared evaluation settings, not an unpromised exact global stream.

- [ ] Add `test_joint_restart_transfer_serving`: four families train/update/save/load/serve; periodic/final next102 and epsilon.4; numeric100000 latest weights; all five provider kinds/scales and their owned RND/ICM tails/count tables restore; all active masks/priorities intact; approved pre-capture artifacts remain byte-identical and archive query/export preserves recorded rewards, while no archived row enters sampling and current full resume preserves its active buffer; target-schema/fresh-transfer state policy; renamed/multidocument launch/resume/eval/serve; deterministic/MC modes, one reset and isolation all agree with declared views.
- [ ] Run `test_joint_restart_serving.py` red; malformed deepest payload/identity/schema cases must leave runtime unchanged, and display must not advance recurrent memory.
- [ ] Add joint black-box acceptance and artifacts only; route any production defect to its owner and re-review that package before repeating this gate.
- [ ] Run green at detached candidate SHA; old uniform4/PER4/sequential5 imports auto-dispatch through approved archival/fresh-qualified-buffer access, with exact readable/exportable contents, approval/mode/row-count receipt and restored cumulative clocks; new warmup excludes archives. Later current captured checkpoints restore all active replay without clearing it, and every sampled row satisfies C05. Never accept invented masks or silently empty replay.
- [ ] Review and commit `test(bac): qualify restart transfer and serving seams`.

Focused causal red/green: `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_joint_restart_serving.py -q`.

Exact test nodes:

- `tests/test_townlet/regressions/bac/test_joint_restart_serving.py::test_joint_restart_transfer_serving`

Coordinator commit subject after gates: `test(bac): qualify restart transfer and serving seams`.

## Produced and consumed contracts

- Produces joint_restart: Current full/approved archive/transfer/serving cross-seam evidence

- Consumes effective_run from T03: P1 EffectiveRunConfig + authored/execution identities

- Consumes resolved_launch from T05: ResolvedLaunch/resolve_launch + content transport

- Consumes approved_archive from T03a: P2 approved-A envelope/archive/query/export; empty active replay

- Consumes successor_mask from T09: T09 actual producer receipt: ENV.step owns/clones `info['successor_action_masks']` bool[N,A] after the same committed successor observation/status/hour. Terminal all-false is valid; live empty diagnoses. The stored successor mask is never inferred from a later environment state.

- Consumes uniform_history from T10: Uniform captured storage/readiness/restore; old4 archive

- Consumes per_history from T11,T13: PER captured storage/priority alignment + old4 archive

- Consumes sequence_history from T12,T14: Real lengths/retained readiness/window IDs + old5 archive

- Consumes learner from T15: Actual legal targets/window objective/warmup and successful-update clocks

- Consumes representation from T17: P4 linear/interaction encoder identity and exact learned parameter keys

- Consumes rnd_service from T18: P5 bounded FIFO/tail/normalization service receipt

- Consumes count_provider from T18b: P5a signed quantization/LRU/count novelty/owned state

- Consumes icm_provider from T18c: P5a actual s,a,s-prime ICM loss/service/owned state

- Consumes provider_runtime from T18d: P5a all-five factory/facade/epsilon/runtime scale/continuation

- Consumes canonical_reward from T18e: P5a bound provider phase + runtime/base/modifiers exactly once

- Consumes owned_events from T19: P5 LaneOutcome identity/canonical components + ClockLedger

- Consumes curriculum from T20,T21: P6 completed fractions/dwell/adaptation and per-lane decisions

- Consumes curriculum_route from T23: Once-only outcome commitment + all-lane forwarding

- Consumes checkpoint_contract from T24: P7 load modes/numeric selected-run identity/prepared boundary

- Consumes population_install from T25: P2/P5/P7 atomic archive/current replay/provider/ledger install

- Consumes runner_boundary from T26: P7 committed epsilon/next episode/cadence/final transaction

- Consumes evaluation_view from T27: P7 EvaluationRunView/mode/one reset/recorded-Q reuse

- Consumes partial_transfer from T28: P7 strict/partial per-parameter TokenRosterReport

- Consumes artifact_identity from T29: P1 coherent old/current semantic import

- Consumes transfer_artifact from T30: P7 TransferArtifact/fresh-or-retained target state report

- Consumes isolated_session from T31: P7 process-owned inference load/reset/play/display contract

- Consumes effective_telemetry from T36: P1/P5/P7 actual settings/clock/intervention identities

- Consumes scope_load from PW09: Top-level mode/identity dispatch and atomic refusal

- Consumes scope_serving from PW10: Explicit target/source-world/update policy; no lane0 clone broadcast

- Consumes scope_telemetry from PW11: Truthful per-world values, units, origin and coupled shared-mode guarantee

- Consumes private_update_evidence from PW13: Real predictor/ICM updates, counts/LRU/anneal and strict reward/full-state differential

- Consumes private_lifecycle_evidence from PW14: Private tails/reset/resume/conversion and preserved historical A/shared access

- Consumes c09_private_boundary from PW15: Own-lane actual controller application versus allowed shared-Q feedback

- Consumes inactive_action_admission from T09a: Actual eligible-on-entry rows alone may execute physical action side effects; completed transport slots are inert; terminal-causing live action still executes once.

- Consumes staged_scoped_checkpoint_consumer from PW08a: prepare_scoped_curiosity_payload(payload, *, target_descriptor, load_mode, conversion_policy) -> CuriosityRestoreCandidate; accepted CP off-side preparation and compatible existing shared/current paths before scoped POP producer.
