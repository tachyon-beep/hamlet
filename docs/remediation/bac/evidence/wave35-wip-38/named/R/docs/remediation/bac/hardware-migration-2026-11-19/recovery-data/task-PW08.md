# PW08 extracted execution brief

Exact frozen plan `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md` SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`. Active reviewed X03/growth overlay `8a024fff8eb8094baee7aaeedf2ed4e6b1cab5bbbbf3afd0e1b316e5741d08c6`/`f807fb345153be2a716bc593abc09bc3e649c95bcf259bf3943f040f651d9b57`. Metadata only; no root progress/receipts/index or unowned source edits.

Status: **waiting_on_reviewed_dependencies**. Dependencies: T18e, T19, PW07, PW08a.

Complete worker AND reviewer core source context: **4 files/4850 lines**. Kind: future_projected_complete_worker_and_reviewer.

| Access | Exact source path | Charged ceiling/current actual |
|---|---|---:|
| modify | `src/townlet/population/vectorized.py` | 3000 |
| read_only | `src/townlet/config/exploration_policy.py` | 1000 |
| read_only | `src/townlet/exploration/curiosity_checkpoint.py` | 450 |
| create_test | `tests/test_townlet/regressions/bac/test_pw_population_scope.py` | 400 |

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

Exact reference X03-consumer-first-growth: `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/X03-execution-addendum.md`, SHA256 `8a024fff8eb8094baee7aaeedf2ed4e6b1cab5bbbbf3afd0e1b316e5741d08c6`.

## Verified source growth and one bounded B coherence reslice

These are execution-size/coherence repairs to already promised resolver/facade/service deliverables, not new capability scope. **Current T18a R1 actual inventory is RP653 + test447 + DRIVE605 + TC443 + OP243 =5 files/2391 lines.** The earlier RP567/test329/2187 tuple is historical pre-repair evidence only. Its two P2s concern (1) deriving service capacity before the selected drive/provider batch override and (2) trusted `from_dict` scalar/provider/field-role contradictions; repair/review/gate receipts still govern closure. The complete prospective worker AND reviewer context is **RP1000/DRIVE750/TC650/OP600/test500 =5/3500**. The already meaningful447-line regression is retained with growth room, not compressed under a stale350 ceiling. Recount the actual final repair receipt; no current approval is inferred.

Every FUTURE RP read has ceiling **1000** for the resolver plus later facade, and every FUTURE RND read has ceiling **800** for actual661 plus private-clock growth. **Current frozen T18 R1 release context is RND661 + POP1854 + OP243 + test422 =4 files/3180 actual lines**, before later POP/RND development. Its independent own probe265 is the fifth source, making5/3445 actual; a bounded probe ceiling350 permits at most **5/3530**. The earlier RND604/test334/3035 tuple is historical r0/B-R2 evidence only. Current release review does not retrospectively read the future enlarged POP/RND modules or compress its422-line test to350. Root retains the actual packet/dependency T02, pending repair/review/gate receipts and final recount; no source receipt or prerequisite is invented.

RP1000 would make original PW08 POP3000+CK1000+RP1000+test400 =5400. Root explicitly authorized the following one staging split, preserving all original dependencies, functionality and native evidence:

| Future packet | Complete worker AND reviewer context | Files/lines | Dependencies / ownership |
|---|---|---:|---|
| PW08a (one new coherence packet) | CK1000 W, POP3000 R, CP450 R, new `test_pw_checkpoint_consumer.py`400 |4/4850 |T18e,T19,PW07; publish/test consumer before new population producer |
| PW08 (existing goal retained) | POP3000 W, RP1000 R, CP450 R, own existing new test400 |4/4850 |Original T18e,T19,PW07 plus PW08a; own POP integration and actual private native save/load |

PW08a owns only `src/townlet/training/checkpoint_utils.py` and `tests/test_townlet/regressions/bac/test_pw_checkpoint_consumer.py`. It publishes `prepare_scoped_curiosity_payload(payload, *, target_descriptor, load_mode, conversion_policy) -> CuriosityRestoreCandidate` with explicit behavioral inputs and delegates to accepted CP describe/restore/conversion preparation. Preserve current shared/native/historical-A paths and atomic malformed-last-world refusal. Run a real current ordinary-runner shared save/load at PW08a's changed SHA; unit/native public-API preparation tests establish the staged scoped consumer. Do not advertise complete private ordinary resume before PW08 supplies its producer. Exact permanent nodes: `test_staged_consumer_preserves_current_shared_native_roundtrip`, `test_scoped_payload_preparation_validates_before_install`, `test_staged_consumer_refuses_malformed_last_world_atomically`. The exact focused command is `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_pw_checkpoint_consumer.py -q`. Coordinator commit subject: `refactor(checkpoint): stage scoped curiosity consumer validation`.

PW08 consumes that published accepted checkpoint contract without reading CK as an unbudgeted source. It reads the actual RP and CP producer implementations, binds the exact world identities/eligibility/vector scales/state, and proves the real private ordinary-runner save/load plus existing invalid-state atomic controls at its changed SHA. Shared/native staging smoke cannot replace that private integration smoke. There is no broken-consumer interval: CK compatibility is present first. CK/POP writer order is PW04→PW08a (CK W/POP R)→PW08 (POP W/CK contract)→T24 (CK W); all original PW08 prerequisites and later T24/PW09 dependencies remain. Fresh other-model review and compatibility-triggered owner/static/full gates apply before dependent release. A separate optional PW08a reviewer probe is at most150 lines, making5/5000; larger probes or extra source require bounded reslice, not a hidden sixth read.

This yields **66 packets =64 approved + T09a correctness + one PW08a budget/coherence reslice**. It does not add a defect/programme or drop any deliverable. T03 becomes5/4500; T18e5/4700; PW04 with RND800 remains5/4950. All other affected future contexts are individually recounted in the proposed JSON and stay≤5/5000. Add PW08a to B1's already required core checkpoint. Preserve all 21 earlier final lens claims/source coverage with realistic ceiling recounts: F08 now5/2610, F16 now5/2950 and F18 now5/2600; other changes are listed exactly in the manifest. F22 below remains5/3600. No approved B/cadence/v3 byte changes or source compression are used.

## Exact own task requirements

### PW08: Population scope wiring and existing-validator coherence

#### PW08: Population scope wiring and existing-validator coherence

**Interfaces/acceptance:** Two real ordinary populations bind exact stable IDs. Actual eligibility governs every reward/service/completion, inactive rows get no calls, different private scales reach different rows. Save/load through the actual runner/existing validators succeeds immediately, with complete provider state and no stale exact-key rejection; no fix is deferred toT25.

**Exact tests:** `test_real_population_uses_stable_world_ids`, `test_private_ordinary_runner_checkpoint_smoke`, `test_inactive_world_gets_no_curiosity_call`.

- [ ] Write those failing authored/unit controls and run `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_pw_population_scope.py -q` red for the intended missing guarantee.
- [ ] Implement the stated producer/consumer contract only in the owned files; use accepted predecessor interfaces and no unlisted source/helper read.
- [ ] Run the exact command green plus actual owner/consumer suites and capture genuine state/optimizer evidence with the stated negative controls.
- [ ] Complete required static/full checkpoints and fresh other-model adversarial review; repair blockers before any dependent package.
- [ ] Commit `feat(population): bind world-owned curiosity through runtime state` and record immutable source/evidence SHA, inventory and limits externally.

**Effective consumer-first reslice:** Original T18e/T19/PW07 prerequisites and real per-world POP eligibility/binding/state/native checkpoint smoke remain. CK mutation moves intact to preceding PW08a; PW08 reads actual RP/CP producer APIs and consumes the published checkpoint adapter without opening CK as a fifth >5000 source. All private/current/historical-A tests and actual ordinary runner save/load remain required.

Focused causal red/green: `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_pw_population_scope.py -q`.

Exact test nodes:

- `tests/test_townlet/regressions/bac/test_pw_population_scope.py::test_real_population_uses_stable_world_ids`
- `tests/test_townlet/regressions/bac/test_pw_population_scope.py::test_private_ordinary_runner_checkpoint_smoke`
- `tests/test_townlet/regressions/bac/test_pw_population_scope.py::test_inactive_world_gets_no_curiosity_call`

Coordinator commit subject after gates: `feat(population): bind world-owned curiosity through runtime state`.

## Produced and consumed contracts

- Consumes scope_policy from PW01: Explicit shared default/per_world ownership identity, stable WorldId/seed derivation

- Consumes private_rng from PW02: Owned RNG domains/global restoration and stamp/cursor initialization

- Consumes curiosity_bank from PW05: World-ID registry, vector reward scales, private mutable instances and real updates

- Consumes scope_restore from PW06,PW07: Strict off-side ID/binding restore and explicit fresh/clone conversion/archive policy

- Consumes staged_scoped_checkpoint_consumer from PW08a: prepare_scoped_curiosity_payload(payload, *, target_descriptor, load_mode, conversion_policy) -> CuriosityRestoreCandidate; accepted CP off-side preparation and compatible existing shared/current paths before scoped POP producer.
