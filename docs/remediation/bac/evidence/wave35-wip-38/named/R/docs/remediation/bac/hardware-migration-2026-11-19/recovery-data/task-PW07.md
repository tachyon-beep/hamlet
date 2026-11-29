# PW07 extracted execution brief

Exact frozen plan `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md` SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`. Active reviewed X03/growth overlay `8a024fff8eb8094baee7aaeedf2ed4e6b1cab5bbbbf3afd0e1b316e5741d08c6`/`f807fb345153be2a716bc593abc09bc3e649c95bcf259bf3943f040f651d9b57`. Metadata only; no root progress/receipts/index or unowned source edits.

Status: **waiting_on_reviewed_dependencies**. Dependencies: PW06.

Complete worker AND reviewer core source context: **5 files/2300 lines**. Kind: future_projected_complete_worker_and_reviewer.

| Access | Exact source path | Charged ceiling/current actual |
|---|---|---:|
| modify | `src/townlet/exploration/curiosity_checkpoint.py` | 450 |
| read_only | `src/townlet/exploration/scoped_curiosity.py` | 650 |
| read_only | `src/townlet/training/historical_checkpoint.py` | 450 |
| read_only | `src/townlet/exploration/world_curiosity_state.py` | 350 |
| create_test | `tests/test_townlet/regressions/bac/test_pw_scope_conversion.py` | 400 |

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

Exact reference B-section-1: `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/per-world-curiosity-addendum.md`, SHA256 `3b82ecc340b936cd5672f248b85508f75136ab76cb994ac54723673989906871`.

## 1. Scope, identity and seeds

PW01 adds `CuriosityScopeOptions(scope, seed_policy)` under BaCOptions. Omission resolves to `shared` plus recorded legacy shared-seed semantics. Explicit `per_world` resolves to `world_id_derived_v1`; every choice/origin/unit/guarantee is serialized and included in effective curiosity identity. Existing shared numerics/defaults remain unchanged. Compiler/cache roundtrip must retain the whole typed policy; if an existing serializer drops it, repair that original bounded owner before releasing this producer.

`WorldId` uses the existing exact population agent_id string (one agent per S1 world), unique/nonempty in strict mode. It is not lane position, population size, global tick or a global process cache key. Preserve case/Unicode and accepted shared APIs. A bank instance owns its own mapping; equal IDs in another run/bank never alias mutable state. `world_binding_hash` records ID-to-world/row binding separately from static compiled policy identity.

`WorldCuriosityDescriptor` records scope, schema version1, provider kind/active-parameter hash, observation/action geometry, ordered runtime world IDs plus canonical ID-keyed storage, seed policy, clock units, origin and guarantee. Shared old payloads missing scope are explicitly inferred shared; no missing tag means private. Existing identity recipes for supported historical formats remain; ordinary same-scope resume checks them, and explicit scope conversion permits only its declared ownership-derived differences. New selected scope changes behavioral identity. No wall-clock/output-directory/run UUID or whole-population hash enters private seed derivation.

KDF: hash a versioned canonical record of training base seed, exact WorldId, provider kind and stream/component name into each local seed. Do not use row index, N, active count, admission order, current Q parameters or global step. Separate model-init/target/predictor/service streams are named and persisted. Adding/reordering a spectator ID cannot change another world's seed or effective local defaults. Strict derived queue capacity uses local world cardinality1 (for example max(2,predictor_batch_size)), not global N; authored capacities remain explicit per-world quantities in this scope.

Exact reference B-section-2: `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/per-world-curiosity-addendum.md`, SHA256 `3b82ecc340b936cd5672f248b85508f75136ab76cb994ac54723673989906871`.

## 2. Private state, RNG and service contract

`world_curiosity_state.py` defines:

- `ServiceClock(unit: Literal['vector_tick','world_eligible_admission'], position: int)`.
- `CuriosityEventId(curiosity_epoch: int, world_id: str, world_episode_seq: int, eligible_seq: int)` and an immutable `CuriosityStepStamp` for all rows in one accepted transition context. The stamp has immutable IDs/world IDs of length N, episode and eligible-sequence integer tensors[N], and actual eligible bool[N]; raw/scales are finite tensors[N], with transition observations[N,D] and actions[N]. All shape/ID/order/content validation precedes mutation. Each phase accepts only its next event, replays its bounded last equal-content receipt without mutation, and refuses expired, changed-content or out-of-order IDs. Fresh construction uses epoch0; explicit conversion/evaluation cloning uses source epoch+1, clears active last-event caches and starts local eligible/service counts at0 while retaining the actual restored world episode identity. Inherited learned/history counters remain labeled template data, never active inherited dedup IDs. Ordinary reset advances only the episode identity/local episode cursor, not curiosity epoch or learned state; ordinary full resume restores all cursors/epoch unchanged. PW01/PW02 receipts publish these exact stamp/cursor initialization rules.
- `WorldCursor` with last reward/service/completion IDs, local eligible admissions, consumed minibatches, successful updates and drops; bounded last-phase receipt caches/checksums prevent an immediate duplicate event advancing state twice. Expired older IDs and an ID with changed content diagnose before mutation; no unbounded event-history cache is required.
- `WorldRNGState`: private torch CPU/CUDA states for used devices, private NumPy Generator/Python Random state, and versioned seeds. Model initialization and provider calls execute in the private RNG domain; global streams are restored on normal/error exit. Private operations use one serialized runtime owner, with a scoped RNG lock and no concurrent shared-policy operation inside the RNG domain. Serving uses the already required process boundary. This preserves actual learning, not frozen updates. Future parallelization must prove the same ownership contract.

`provider_factory.py::make_backend(policy, *, world_id: str|None, obs_dim: int, action_dim: int, device) -> CuriosityBackend` constructs the existing five classes, no algorithm copies. It also constructs the existing epsilon policy selector. Shared scope keeps current mixed batching/cadence; private scope creates disjoint mutable instances under local seeds. Global action-policy epsilon still advances once per committed batch episode as v3 requires; its policy RNG/clock is separate from curiosity state. Legacy epsilon fields inside private backend objects cannot become a reward-coupling channel.

`scoped_curiosity.py::CuriosityBank` provides `prepare_step_stamp(...)`, `reward(context, *, update_stats: bool) -> CuriosityReward`, `admit_and_service(context) -> tuple[WorldServiceReceipt,...]`, `begin_episode(world_id, episode_seq)`, `complete(outcome)`, `snapshot_world(world_id)` and prepared-state installation. `CuriosityReward` has `raw[N]`, `scales[N]`, active membership and immutable event IDs. Shared mode returns its declared shared result; per_world routes each actual row by ID and scatters back. Full-batch identity/shape/finite/clock validation happens before any backend mutation. No row-position or lane0 authority is substituted.

Add `admit_and_service_at(..., clock: ServiceClock)` adapters to RND/ICM and adaptive delegation; the old vector_tick method remains the shared-compatible adapter. Private service uses its own admitted-transition cursor. Backend FIFO, paced budget and overflow policy are applied per world; loss normalization and any clipping are per-world only. Complete minibatches actually call the backend optimizer, incomplete tails remain local, and extra idle/global ticks create no service opportunities. Aggregate metrics never feed back into these budgets. None has no predictor, count-based updates its own counts/LRU, and trainable providers must demonstrate nonzero parameter changes.

Reward phase remains eligible post-physics/successor observations for existing observation providers, actual(s,a,s') for ICM; RND predictor ingestion remains eligible predecessor rows. ENV prepares/stamps context before physics and carries that same stamp through its committed successor/reward and info to POP service, rather than regenerating IDs at logging time. `IntrinsicTransitionContext` gains world IDs, per-world episode/admission IDs and explicit global_vector_tick provenance; global tick is never the private service clock. `LaneOutcome` adds world_id/world_episode_seq without removing existing completion APIs.

The single DAC formula is unchanged: raw * runtime scale[N] * authored drive base * authored modifiers, then existing ending/retirement composition. Private scales remain vectors all the way to their own row. No population mean is used for canonical rewards. A preserved scalar summary may be clearly labeled mean-of-private-scales for telemetry only; per-world values remain present and no controller/composer consumes that summary.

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

## Exact own task requirements

### PW07: Explicit shared-to-private initialization

#### PW07: Explicit shared-to-private initialization

**Interfaces/acceptance:** fresh_private has declared fresh origin; clone_learned_archive_pending retains compatible learned tensors/moments/RMS/counts/history as independent copies, inherited counters labeled, future local counters0, mixed pending unchanged archivally. Both preserve source/shared resume and captured replay; old maskless data still follows approvedA. No initial private history is fabricated.

**Exact tests:** `test_fresh_private_and_clone_learned_origins`, `test_shared_pending_is_archived_not_falsely_attributed`, `test_current_captured_replay_is_preserved`.

- [ ] Write those failing authored/unit controls and run `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_pw_scope_conversion.py -q` red for the intended missing guarantee.
- [ ] Implement the stated producer/consumer contract only in the owned files; use accepted predecessor interfaces and no unlisted source/helper read.
- [ ] Run the exact command green plus actual owner/consumer suites and capture genuine state/optimizer evidence with the stated negative controls.
- [ ] Complete required static/full checkpoints and fresh other-model adversarial review; repair blockers before any dependent package.
- [ ] Commit `feat(curiosity): add explicit private initialization policies` and record immutable source/evidence SHA, inventory and limits externally.

Focused causal red/green: `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_pw_scope_conversion.py -q`.

Exact test nodes:

- `tests/test_townlet/regressions/bac/test_pw_scope_conversion.py::test_fresh_private_and_clone_learned_origins`
- `tests/test_townlet/regressions/bac/test_pw_scope_conversion.py::test_shared_pending_is_archived_not_falsely_attributed`
- `tests/test_townlet/regressions/bac/test_pw_scope_conversion.py::test_current_captured_replay_is_preserved`

Coordinator commit subject after gates: `feat(curiosity): add explicit private initialization policies`.

## Produced and consumed contracts

- Produces scope_restore: Strict off-side ID/binding restore and explicit fresh/clone conversion/archive policy

- Consumes scope_policy from PW01: Explicit shared default/per_world ownership identity, stable WorldId/seed derivation

- Consumes private_rng from PW02: Owned RNG domains/global restoration and stamp/cursor initialization

- Consumes curiosity_bank from PW05: World-ID registry, vector reward scales, private mutable instances and real updates
