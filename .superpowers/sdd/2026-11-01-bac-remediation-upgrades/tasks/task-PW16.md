# PW16 extracted execution brief

Exact frozen plan `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md` SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`. Active reviewed X03/growth overlay `8a024fff8eb8094baee7aaeedf2ed4e6b1cab5bbbbf3afd0e1b316e5741d08c6`/`f807fb345153be2a716bc593abc09bc3e649c95bcf259bf3943f040f651d9b57`. Metadata only; no root progress/receipts/index or unowned source edits.

Status: **waiting_on_reviewed_dependencies**. Dependencies: PW11, PW13, PW14, PW15, T37, T38, T39.

Complete worker AND reviewer core source context: **5 files/2700 lines**. Kind: future_projected_complete_worker_and_reviewer.

| Access | Exact source path | Charged ceiling/current actual |
|---|---|---:|
| read_only | `src/townlet/config/exploration_policy.py` | 1000 |
| read_only | `src/townlet/exploration/scoped_curiosity.py` | 650 |
| read_only | `src/townlet/demo/evaluation_view.py` | 350 |
| read_only | `src/townlet/exploration/world_curiosity_state.py` | 350 |
| create_test | `tests/test_townlet/regressions/bac/test_pw_private_support_matrix.py` | 350 |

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

Exact reference B-section-3: `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/per-world-curiosity-addendum.md`, SHA256 `3b82ecc340b936cd5672f248b85508f75136ab76cb994ac54723673989906871`.

## 3. Lifecycle and shared Q/C09 boundary

- Eligible-on-entry admission includes the terminal transition once. Completed/retired/inactive rows cannot update normalizers, queues, RNG or service clocks later. Same last event may return its cached receipt; changed or invalid duplicates refuse. Completion uses its own WorldId/episode identity and affects only that adaptive backend, not a batch mean or every lane's history.
- Accepted reset closes/refuses unfinished nonempty episodes as v3 specifies. Reset clears episode-local cursor/cache state once, while learned curiosity, RMS/counts/LRU/history, pending tails and RNG persist across that world's episodes. No reseeding/reinitialization on ordinary reset or idle ticks. Stable IDs survive reset/resume; no state is reused merely because a row index is reused.
- Core differential first runs with no Q updates but real curiosity updates. It then runs with real shared Q updates while each unchanged world's explicit actions and actual mechanics-input trace are controlled and recorded. Current active mechanics input is per-world depletion_multiplier in ENV.step; actions and any later genuinely applied controller intervention must be named at the real interface. Curiosity scale/reward/internal state are outputs, not controls one may pin to hide a leak.
- Separate C09 proof supplies lane-distinct Q/entropy/completion inputs and verifies each lane's decision/application, no lane0 broadcast and the declared shared-Q feedback. A shared Q update may alter later policy/controller inputs; strict B is not a claim that those closed-loop decisions are independent. Do not use a conditional simulator trace as proof of controller independence.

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

### PW16: Strict/shared matrix, source-verified claims and finite cohort

#### PW16: Strict/shared matrix, source-verified claims and finite cohort

**Interfaces/acceptance:** Require all four Q families ×all five providers ×both scopes to have truthful compile/rollout/update/save/load/serving rows and explicit strict profile. Preserve original T40 cohort and add only the finite strict cohort below. Source-verify docs/claims/units, update X02 acceptance rows and final-lens coverage, never mark X02 closed from a selector flag or frozen-predictor run.

**Exact tests:** `test_all_families_and_providers_have_truthful_scope_rows`, `test_required_strict_cohort_is_explicit_and_finite`.

- [ ] Write those failing authored/unit controls and run `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_pw_private_support_matrix.py -q` red for the intended missing guarantee.
- [ ] Implement the stated producer/consumer contract only in the owned files; use accepted predecessor interfaces and no unlisted source/helper read.
- [ ] Run the exact command green plus actual owner/consumer suites and capture genuine state/optimizer evidence with the stated negative controls.
- [ ] Complete required static/full checkpoints and fresh other-model adversarial review; repair blockers before any dependent package.
- [ ] Commit `test(bac): publish scoped curiosity qualification evidence` and record immutable source/evidence SHA, inventory and limits externally.

Focused causal red/green: `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_pw_private_support_matrix.py -q`.

Exact test nodes:

- `tests/test_townlet/regressions/bac/test_pw_private_support_matrix.py::test_all_families_and_providers_have_truthful_scope_rows`
- `tests/test_townlet/regressions/bac/test_pw_private_support_matrix.py::test_required_strict_cohort_is_explicit_and_finite`

Coordinator commit subject after gates: `test(bac): publish scoped curiosity qualification evidence`.

## Produced and consumed contracts

- Produces strict_cohort: Truthful both-scope support matrix and finite additional 12-run strict cohort

- Consumes scope_policy from PW01: Explicit shared default/per_world ownership identity, stable WorldId/seed derivation

- Consumes curiosity_bank from PW05: World-ID registry, vector reward scales, private mutable instances and real updates

- Consumes scope_restore from PW06,PW07: Strict off-side ID/binding restore and explicit fresh/clone conversion/archive policy

- Consumes scope_load from PW09: Top-level mode/identity dispatch and atomic refusal

- Consumes scope_serving from PW10: Explicit target/source-world/update policy; no lane0 clone broadcast

- Consumes scope_telemetry from PW11: Truthful per-world values, units, origin and coupled shared-mode guarantee

- Consumes world_snapshot_inventory from PW12: Named complete present world-state/RNG owner inventory; immutable row snapshots

- Consumes private_update_evidence from PW13: Real predictor/ICM updates, counts/LRU/anneal and strict reward/full-state differential

- Consumes private_lifecycle_evidence from PW14: Private tails/reset/resume/conversion and preserved historical A/shared access

- Consumes c09_private_boundary from PW15: Own-lane actual controller application versus allowed shared-Q feedback
