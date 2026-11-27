# T28 extracted execution brief

Exact frozen plan `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md` SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`. Active reviewed X03/growth overlay `8a024fff8eb8094baee7aaeedf2ed4e6b1cab5bbbbf3afd0e1b316e5741d08c6`/`f807fb345153be2a716bc593abc09bc3e649c95bcf259bf3943f040f651d9b57`. Metadata only; no root progress/receipts/index or unowned source edits.

Status: **waiting_on_reviewed_dependencies**. Dependencies: T17, T27.

Complete worker AND reviewer core source context: **3 files/2100 lines**. Kind: future_projected_complete_worker_and_reviewer.

| Access | Exact source path | Charged ceiling/current actual |
|---|---|---:|
| modify | `src/townlet/training/checkpoint_utils.py` | 1000 |
| read_only | `src/townlet/agent/networks.py` | 750 |
| create_test | `tests/test_townlet/regressions/bac/test_partial_transfer.py` | 350 |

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

Exact reference P4: `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md`, SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`.

### P4. Representation without losing mean

Add `TokenEncoderOptions(mode: Literal['linear','interaction_mlp'], hidden_width: int|None)` in OP and `TokenSetConfig.token_encoder` / `RecurrentConfig.token_encoder` in BC, independent of mean/attention selection. Linear requires no hidden width; interaction MLP requires a positive explicit hidden width. Omitted new field resolves to recorded linear semantics. Preserve `linear` and its exact old state/behavior. `interaction_mlp` applies a per-type nonlinear row encoder **before** pooling, taking the assembled descriptor and live payload jointly (Linear→ReLU→Linear, explicit hidden width in YAML; use an `nn.Sequential` whose Linear modules are indices0 and2 so transfer omission keys are unambiguous). Existence proof: for two descriptors c in {0,1}, live v in {.25,.75}, the row feature `ReLU(v+c-1)` pooled across the pair is .375 versus .125 after reassignment. The semantic-row permutation, carrying context with rows, preserves the result. T17 implements this witness before claiming expressivity, plus absence/empty exact-zero gradients. Mean remains a full selectable family with either encoder; attention is preserved; historical linear-mean studies are not invalidated.

Exact reference P7: `/workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md`, SHA256 `2dde2d80d3d14c510878c26af1f99c42217be12d3cb3a554647bc68646feedc1`.

### P7. Checkpoints, transfer and serving

T24 adds `training/load_modes.py`: `LoadMode = Literal['learned_fresh_episode','archived_history_fresh_episode','inference','cross_universe_transfer']`; `CheckpointBoundary(last_completed_episode: int|None, next_episode: int, completed_batch_episodes: int, checkpoint_sequence: int, save_reason: str, mode: LoadMode)` and `CheckpointRef(path: Path, run_id: str, sequence: int, next_episode: int)`. `select_latest_checkpoint(directory: Path, *, run_id: str) -> CheckpointRef|None` validates numeric identity within the selected run; filename padding is cosmetic. Preserve public runner/live load entry points. Validate all identities and prepared owned states before install. Payload records mode/guarantees; exact RNG or mid-episode execution is not claimed.

Runner boundary order is: close participated lanes with explicit reasons → publish/commit owned outcomes and curriculum/adaptive episode effects → decay epsilon once and synchronize selection state → increment next-episode identity/completed-batch count → create boundary → optional periodic/final save. Initial/final policy is explicit. Periodic interval counts completed batch episodes; interval5000 saves at completed count5000, never every100. Periodic/final artifacts at the same boundary agree on next episode and learned state; `load_checkpoint` internally consumes `next_episode` without another unconditional +1. The historical public returned episode value is documented/adapted rather than silently changing its meaning. A zero-episode run or failure before an initialized/committed boundary cannot masquerade as a completed checkpoint.

T28 preserves the low-level by-type helper and adds `partial` and `strict_complete` policies. `TokenRosterReport` adds exact loaded/missing/cold-started parameter names and partial types; `is_clean` is false if any shared parameter remains target-initialized. Strict refusal happens before mutation. `training/transfer.py::transfer_artifact(target: VectorizedPopulation, source: TransferArtifact, *, parameter_policy: str, state_policy: Literal['fresh_target','retain_compatible']) -> TransferReport` validates source schema semantics and geometry first. `TransferArtifact` contains source state, type-schema hash/schema version, architecture/encoder identity, action/reward semantic identities and provenance. Fresh-target starts empty replay, optimizer/scheduler, clocks, rollout memory and RND/annealing, then copies target from transferred online weights. Existing weights-only/live-state-retaining utility behavior remains available with explicit ownership/compatibility report; it does not inherit the fresh-target guarantee. Target static buffers never load from source. Same-shape semantic mismatch refuses in the high-level boundary; head shape alone claims no action/reward competence.

T27 adds `demo/evaluation_view.py::EvaluationRunView(policy_identity: str, seed: int, world_identity: str, episode_cap: int, epsilon: float, policy_mode: str, curriculum_state_policy: str, reward_metric: str, overrides: Mapping[str,object])`. `resolve_evaluation_view(effective: EffectiveRunConfig, *, overrides: Mapping[str,object]) -> EvaluationRunView` derives visible defaults from selected compiled training, and records viewer overrides including historical cap500 when explicitly selected. Greedy serving calls eval; MC-dropout explicitly enables dropout under its isolated stream, with other modules in the intended evaluation state. Successful training updates explicitly set online train/target eval. One episode calls population reset once; display reuses recorded Q/hidden output. T31 provides process-owned inference sessions behind the supported shared-training server boundary; request/load/reset/play and MC dropout cannot consume the training RNG. Existing public live APIs remain callable through adapters, and standalone/historical behavior is honestly qualified rather than removed.

## Exact own task requirements

### T28: Truthful partial transfer and atomic strict mode — D17

**Interfaces:** Extend CK helper/report per P7 with explicit parameter policy; keep existing helper callable and preserve partial loading with a non-clean detailed report.

- [ ] Add `test_missing_meter_bias_is_partial_not_clean`, `test_strict_partial_refuses_atomically`: remove only `encoder.encoders.meter.bias` for the linear token/recurrent encoder; the interaction MLP declares its Sequential keys exactly as `encoder.encoders.meter.0.weight`, `.0.bias`, `.2.weight`, `.2.bias`, and its omission test first asserts `.0.bias` exists then removes that actual shared parameter; partial loads weight, retains target bias with exact missing/cold-start report and `assert not report.is_clean`; strict refuses before any earlier matching key mutates.
- [ ] Run `test_partial_transfer.py` red; complete current dictionaries remain clean, new/source-only types and non-type modules report every disposition.
- [ ] Implement per-parameter completeness/reporting and preflight shape checks; target context buffers stay bitwise unchanged.
- [ ] Run green plus B08 transfer controls; do not allege normal producers emit this malformed input.
- [ ] Review and commit `fix(transfer): report incomplete shared types truthfully`.

Focused causal red/green: `uv run pytest --no-cov -p no:cacheprovider tests/test_townlet/regressions/bac/test_partial_transfer.py -q`.

Exact test nodes:

- `tests/test_townlet/regressions/bac/test_partial_transfer.py::test_missing_meter_bias_is_partial_not_clean`
- `tests/test_townlet/regressions/bac/test_partial_transfer.py::test_strict_partial_refuses_atomically`

Coordinator commit subject after gates: `fix(transfer): report incomplete shared types truthfully`.

## Produced and consumed contracts

- Produces partial_transfer: P7 strict/partial per-parameter TokenRosterReport

- Consumes representation from T17: P4 linear/interaction encoder identity and exact learned parameter keys

- Consumes checkpoint_contract from T24: P7 load modes/numeric selected-run identity/prepared boundary
