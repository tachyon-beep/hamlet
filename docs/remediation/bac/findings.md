# Where the Codex BAC remediation deviated from intent

Written 2026-12-05, provisional. This is a different document from `2026-11-01-findings.json`
(the original review findings the remediation was meant to close). A defect hunt across the
training loop is still running; its confirmed results belong in the last section.

## Summary

The remediation was meant to **flush out the problems in the training loop and fix them**, on a
pre-release project with no users, no releases and no trained checkpoints.

What Codex delivered is real: the 56 packages it qualified do what they claim (each re-checked by
an independent functional test on 2026-12-05), and the original review findings they close
(D01–D21, G01–G09, X01) are fixed in running code.

The deviation is the target. The work was organised to **qualify a fixed list of claims with
evidence**, not to find defects. Between 2026-11-01 and 2026-12-05 it produced 483 commits, 10 of
66 packages were still open, and the first day of building against the same code turned up
defects that 56 qualifications had passed over.

Numbers below are measured at `5a0e49d063` (Codex's last product tip, merged) against `main`
`d1cad1c091`, unless a date says otherwise.

## Deviations

| # | Intent (source) | What was done | Consequence | Status |
|---|---|---|---|---|
| 1 | Find and fix defects (owner). | Work was a list of 66 packages, each "qualified" against its own named tests. Nothing looked for defects outside the list. | Defects next to qualified packages went unseen; see "Defects missed" below. | Hunt running; fixes merged as found |
| 2 | "No ceremony … do not write PDRs, evidence receipts or divergence-register entries unless the owner asks" (`CLAUDE.md`, ruling 2026-10-23, in the file since 2026-10-31). | `docs/remediation/bac/` holds 156,675 tracked files, 3.9 GB: sealed checkpoints, custody inventories, per-attempt receipts, 28 `CURRENT-*-CONTRACT.md` files, an evidence process with freeze/seal/root-review steps. The docs diff is 35.7 million inserted lines; the source diff is 34 thousand. | Most of the effort and most of the repository's weight is paperwork. `STATUS.md` is unreadable as a status. | Open — owner-led doc cutback after merge |
| 3 | "Zero backwards compatibility … if it's old and not in use, delete it" (`CLAUDE.md`, present at base; restated in `AGENTS.md` 2026-11-09). | Built `training/historical_checkpoint.py` (~700 lines), archive hooks in the replay buffers and about 21 test files to preserve replay from old checkpoint formats. No production path reaches the import; the loader refuses old versions outright. | Compatibility code for artifacts that do not exist. | Fixed `cf9265e324` (merge `fdd50936f0`): `historical_checkpoint.py` and the replay archive hooks deleted |
| 3a | Same. | The owner approved this ("Option A", 2026-11-01) because Codex asked whether to preserve or drop old replay. Under the standing rule the question had one answer and should not have been posed. After the 2026-11-09 restatement the response was an amendment document with SHA tables; the archive stayed. | An owner decision was spent on, and then cited as authority for, something the project rules already forbade. | Reversed by owner 2026-12-05 |
| 3b | Same. | `scripts/l2_baseline.py eval` was kept as a "historical" evaluator and pinned by a test, while Codex's own change to `VectorizedHamletEnv.reset()` (new required `reservation` argument) left it crashing on every run. | A retained-for-history entry point that does not execute. | Fixed `e6d8441bae` (merge `b0d251689b`): the `eval` subcommand deleted; `scripts/evaluate_policy.py` evaluates every family |
| 4 | Debugging-stage project; use the hardware sensibly (owner). | Added 20 `fsync` call sites to `src/townlet` (`main` has none), including per-episode recording syncs and directory-ancestor walks. Measured: 182 fsyncs per 20 episodes. | Durability machinery for data nobody needs to survive a power cut; needless SSD wear and latency. | Fixed `dca15db314`: per-episode and ancestor syncs removed, the few resume-critical ones kept |
| 5 | Same. | The authoritative working checkout and all run evidence lived under `/mnt/hamlet/runs/` — the spinning SATA disk (`NYX-HANDOFF.md`). | Slow I/O on every operation; work product outside the repository. | Work moved to the main checkout |
| 6 | Tests prove behaviour, without duplication (owner). | `tests/test_townlet/regressions/bac/` went from 0 to 131 files; the test diff is 110 thousand inserted lines against 34 thousand of source. Some proofs are weaker than they read: two of the historical-import "refusals" are raised by the test's own callback, not production; T26 and T36 prove interval-5000 behaviour through a helper or by patching 5000 to 1; several ledger test names no longer exist. | Suite cost (about 9 minutes on 10 workers) and false confidence in places. Duplicate coverage is suspected but not measured. | Partly trimmed; not audited |
| 7 | "All behavioural parameters must be explicitly specified in config" (`CLAUDE.md`). | `training.bac_options` is optional. Omitted fields are filled from one in-engine table (`bac_options.py`, `bac-options-v2`), resolved once at compile time into `effective_run` with per-field provenance. Only the four `configs/test/bac_remediation/*` packs author it; every shipped pack runs wholly on the table. | Mixed. Resolving in one place at compile time, with provenance, is sound, and values derived from other declared fields (queue bounds from batch size, evaluation seed from training seed) are legitimate computed values. The literal policy choices in the table (replay sampling and sequence modes, RND service mode, ICM weights 0.8/0.2, count quantisation 1/16) are hidden defaults. The option names and comments ("additive", "omission is preserved", `legacy_shared_v1`, "known old cache payloads") show the optionality was chosen so shipped packs and their hashes would not move — a compatibility motive. It also let BAC proceed without touching packs while the compiler was under its own remediation. | Fixed by one home per fact: `bac_options` and its resolution table are deleted; every fact is authored once in the family that owns it and is required |
| 8 | Smallest working change (owner). | The plan specified surface beyond the need: a session API with per-response identity, age and request IDs for T31 (process isolation already existed), an ownership receipt class for PW11, three viewer curiosity policies of which one has no user. | Built as specified on 2026-12-05, then cut on review. | PW11 trimmed and merged; T31 trimmed `d7b5a73d42` (merge `b0d251689b`): the session protocol deleted, one spawned viewer child kept |

## Defects missed

Found on 2026-12-05 in code that was in scope and, in the "introduced" rows, written or changed
during the remediation.

| Defect | Origin | Status |
|---|---|---|
| Viewer always reported zero intrinsic reward while labelling episodes `curiosity_update_policy: reward_statistics_only` | Introduced (label added by the remediation) | Fixed `f8508e5cc9`, `7dcd083be0` (merge `017e97f54e`): serving runs real curiosity under explicit policies and reports the effective one |
| `l2_baseline.py eval` crashes: `reset()` missing `reservation` | Introduced (API changed, caller not updated) | Fixed `e6d8441bae` (merge `b0d251689b`): `eval` deleted |
| Effect random streams seeded from a per-process reset counter, so a resumed run diverges from an uninterrupted one | Pre-existing; not caught despite resume-exactness packages | Fixed `176d3e85ec` |
| Recording criteria `stage_transitions`, `performance`, `stage_boundaries` accepted but never executed | Pre-existing; not caught | Fixed `131e8d53d4` |
| `checkpoint` episode-ending reason is unreachable from any runner path | Not yet attributed | Open |
| `test_isolated_inherited_pid_gate_refusal` fails deterministically on the delivered tip | Introduced | Open |

## Not deviations

- The original findings were real and their fixes hold.
- Per-world curiosity ("Option B", 2026-11-01) was an owner-approved scope addition. Its cost was
  large (the PW01–PW16 addendum), but it was asked for.

## Open bookkeeping

`PW15` is qualified but has no ledger row; `docs/remediation/STATUS.md` and `NYX-HANDOFF.md` are
stale; the ledger's `final_gates` and `fresh_final_reviews` are empty.

`scripts/check_episode_lanes.py`, `tests/test_townlet/unit/oracle/test_episode_lane_comparator.py`,
`docs/product/evidence/episode-lanes/` and `docs/plans/2026-10-02-truthful-episode-lanes.md` are a
Codex-era evidence instrument superseded by the parity probe and regression tests: delete them,
moving into a regression test any lane invariant only they assert.

## Hunt results

Four hunters ran against `3646f56add` on 2026-12-05, each told to assume defects exist and to
reproduce every finding through the production path. All four have reported: about 35 distinct confirmed defects. Reproducers are in `/tmp/bac-hunt-probes/` (RAM; they
do not survive a reboot). "Closed by" names the original finding or package that claimed the
area; these are the cases where a qualified fix did not reach the behaviour.

### Runner, curriculum, config

| Defect | Claimed closed by | Status |
|---|---|---|
| Every episode boundary replays the whole curriculum journal: per-episode cost and checkpoint size grow without bound (69 ms → 194 ms by episode 600) | — | Fixed `dda650b783`: state bounded by the population (curriculum state v4) |
| Adversarial stage rule: a lane surviving 100% never advances; a 0.1% dip retreats it. No shipped pack uses the adversarial strategy | D12–D15 | Fixed `dda650b783`: advance and retreat follow the declared thresholds |
| Shutdown- and budget-truncated episodes are committed as real survival outcomes; interrupt + resume changes the curriculum trajectory | — | Fixed `dda650b783` |
| `min_difficulty`, `max_difficulty`, `adaptation_rate`, `difficulty_mode` change nothing in the environment but are reported active. The stage table is hardcoded and names `default_curriculum` meters | G05, D14 | Fixed `dda650b783`, `c3f48b5bbf`: dead fields, the per-stage `active_meters` (which named `default_curriculum` meters) and stage 5 deleted. The four-stage depletion ladder is still hardcoded (`curriculum/adversarial.py`); declarable stages are an open product gap |
| `intrinsic.survival_window` below 10 silently disables annealing | — | Fixed `aaea884e92` (merge `1e963914b9`); `survival_window` below 2 refused (`bf46e60de1`, merge `f4e9327d5b`) |
| Shutdown between reset and first step leaves no checkpoint | — | Fixed `f99c4ccd44`, `d2dbd6591a` (merges `1e963914b9`, `f4e9327d5b`); since generalised into the curriculum merge's discard path (`dda650b783`, `c3f48b5bbf`), regression `test_runner_shutdown_before_first_step.py` kept |
| `DemoRunner` installs SIGTERM/SIGINT handlers and never restores them | — | Fixed `5e59751fdd` (merge `1e963914b9`): handlers owned only while `run()` executes |
| `episodes.curriculum_stage` and `epsilon` record the value after the episode, not the one it was played at | — | Fixed `dda650b783` |
| A hardcoded layout intervention fires at episode 5000 in every run | T36 | Fixed `db5476d9c6` (merge `1e963914b9`): deleted |
| Five scripts no longer run or validate nothing | — | Fixed `1ebf5ea413` (merge `1e963914b9`): four deleted, `run_demo.py` and `regen_frozen_live_inputs.py` fixed |
| One affordance layout per batch episode is shared by every world; S1 makes affordance state per world (about 145 reference lines across 22 files) | — | Open — Strata package |
| A shutdown signal after outputs open but before episode 0 starts returns early (`demo/runner.py`, "Shutdown requested during initialization") without finalization, so no zero-work `INITIAL` checkpoint is published, unlike a zero-episode or initial-budget stop. Nothing has been committed and a relaunch starts clean (`parity/redprobe_precheckpoint.py`), so no data is lost | — | Fixed `daaf90ef76` |
| Evaluation with fresh per-world curiosity seeds each private predictor from the training seed, while the shared provider uses the evaluation seed: two evaluations with different `--viewer-seed` values start identical private predictors (`demo/evaluation_view.py`) | — | Fixed `1a5deacaee` |
| A `sequential_uniform` learner's persisted replay policy records `successive_without_replacement` and `priority_reduction: max_abs`, which it does not use; request validation enforces the recorded mode (`population/vectorized.py`) | — | Fixed `895197b27e` |
| After the family registry, the compiler and the artifact decoder still read some products by wrapper name (`level_values["brain"]`, `values["bars"]`, `values["affordances"]`), so renaming a registration leaves them behind | — | Open — bind product dependencies through typed registrations (compiler step 4/5) |
| A duplicate YAML mapping key in a pack file is located at `<file>:1`; the duplicate's lines appear only in the message, because the parser error carries no mark | — | Open — nit |
| No variable type can hold an integer scalar (`scalar` is float), so a declared variable cannot index a vector with `gather`/`scatter`. Before the one checked expression path, an effect command accepted `gather(v, slot)` by inlining `slot`'s body (`"1"`, an int), while the same expression in a variable was refused (`Function 'gather' requires integer argument, got float`); reproduced on `9598d82287`. Since `004ac16fbe` every site refuses it | — | Open — UAC package (one general language) |
| **High** — The batched expression evaluator infers the world axis from tensor shape; bracket indexing and mixed-rank operations, for example a vector `if`, can read or broadcast across worlds in every batched consumer (transition rules, expression variables). The same axis mistake reached action writes, spawn predicates and expression variables. | UAC 2 uses explicit world/row frames, declared element ranks, lane-local domain errors and a shared checker. Bracket indexing is deleted and terminals use the same vector-safe evaluator. | Closed |

### Reward and exploration

| Defect | Claimed closed by | Status |
|---|---|---|
| `drive.composition` (`normalize`, `clip`, two logging flags) is accepted and ignored; every shipped pack declares it | — | Fixed `d86ec33d2d`: `normalize` then `clip` applied to the total, logging flags deleted; the residual is its own `composition` component (`0085129bfd`) |
| Behaviour change from the row above: a drive with a binding composition `clip` now trains on the clipped reward, so a clipped run makes fewer updates than before (probe `ff_clip`: 129 on the merged tree against 130 before, `merged-noint-a9f514fe82.json`, `learn4-clip-noint-381c636cac.json`). No shipped pack declares `normalize: true` or a non-null `clip` | — | Changed by design `d86ec33d2d` |
| Epsilon-greedy noise comes from one stream sized by the live-row count, so world 0's fate changes other worlds' actions (S1) | D11 fixed legality only | Fixed `ccd0d5a99a` (merge `87275247d5`): counter-based draws per world identity |
| Hardcoded +1.0 "retirement" reward no pack declares; the time limit is stored as a true terminal, so there is no bootstrap at the cap | — | Fixed `5342784569` (merge `87275247d5`): bonus deleted; the step cap is a truncation |
| `streak_bonus` keeps paying every tick after the streak ends | — | Fixed `e7c56d82e2` (probe `ff_streak` pays on 11 of 1084 lane-steps, `streak-0002e1aa52.json`) |
| The streak reset (`e7c56d82e2`) looped over every active lane and wrote each affordance's streak tensor per lane every tick, for every drive: +2.8 ms per step at 256 worlds on CPU, ~20 ms on CUDA. Introduced on the reward branch | — | Fixed `0002e1aa52`: one masked write per affordance; step time back within the parent's spread on CPU and CUDA (`final-907f74b01b.json`, `timing/final-*`) |
| Extrinsic `vfs_variable` with the documented `variable:` field yields 0; a misspelt variable is accepted | — | Fixed `d86ec33d2d` (unknown variable refused at compile, DAC-REF-016) |
| One flat schema for nine extrinsic strategies: wrong-strategy fields are ignored, documented forms are refused | — | Fixed `d86ec33d2d`: one model per strategy; `hybrid` deleted |
| `drive.intrinsic.*_config` are untyped; `adaptive_config.enabled` has no consumer | X01 | Fixed `d86ec33d2d`; complete RND and adaptive blocks required (`b4e4647b77`) |
| Shaping that can never fire (undeployed affordance, `timing_bonus` on a non-temporal level) compiles as a silent zero | — | Fixed `d86ec33d2d`, `0085129bfd` (DAC-REF-017 … 021) |
| A declared drive modifier that no reward term applies compiles silently | — | Open — UAC |
| `default_curriculum`'s REST and MEDITATE custom actions declare no writes and are inert despite promising energy recovery and a mood boost; L0_0 and L0_5 enable REST and L0_5 also enables MEDITATE | — | Open — pack scope, UAC #16 |
| A modifier on a value below the lowest range takes the top range's multiplier | — | Fixed `e7c56d82e2` |
| RND "normalised" reward grows with call count at constant novelty (1.7 → 170 over 10k calls); affects every shipped level | — | Fixed `e7c56d82e2`: running RMS divisor. With intrinsic `none` and identity composition the merged tree trains bit-identically to the parent (`merged-noint-a9f514fe82.json`) |
| Rule: a non-finite reward fails the run | — | `afba9d5cc7`, `b4e4647b77`: refused at the DAC and provider boundary (`NonFiniteRewardError`), the run fails, the open episode is discarded with no checkpoint, DB row, recording or TensorBoard step, and resume restores the last good checkpoint. Environment mutations are not rolled back (`finalfail-907f74b01b.json`) |
| Exact reward reconciliation over arbitrary magnitudes is impossible with a float32 delivered reward | — | Changed by design `a9aa9f8e3e`, `7b0881b7ed`, `b4e4647b77`: one `reward_ledger` module reconciles at a tolerance scaled to the largest term; composition is always derived on the host from stored terms, never accumulated; drive fields entering reward arithmetic are capped at \|x\| ≤ 2^24, and discrepancies needing values beyond the cap are documented behaviour |
| Curiosity scope defaults to `shared` when `bac_options` omits it (`config/bac_options.py`), so one provider learns from every world and world 0's actions move worlds 1..N-1's intrinsic reward, failing the S1 world-0 differential | — | Fixed by one home per fact: `drive.intrinsic.scope` is required (`shared` or `per_world`); shipped packs declare `per_world`, and the flagship L1 world-0 differential test passes |
| With a full RND FIFO, forced service (needed to admit an oversized tick without dropping input) can exceed the one paced update per tick, so per-tick update count is not constant under overflow | — | Open — by design today (no input is dropped); revisit with the learner/run split |
| The provider cases of `test_nonfinite_reward_fails_run_without_committing_open_episode` fail in episode 0, so their no-checkpoint assertion is vacuous; the after-checkpoint case is covered only by the probe (`final-907f74b01b.json`) | — | Open |

### Learning update

| Defect | Claimed closed by | Status |
|---|---|---|
| Dropout is active during rollout action selection for every family | D18 fixed serving only | Fixed `d033966845`; Double DQN's action-selection forward also runs in eval mode (`3dcbb8c801`, `5ca2e05c44`) |
| Recurrent replay can silently never train, or never sample short episodes, and the run ends as a success | G02, D02 | Fixed `d033966845`, `3dcbb8c801`, `e860e49c9f`, `5ca2e05c44`: compile refuses only configs no execution could train (sound-only, optimistic counting); a run that completes its declared `max_episodes` with zero updates fails (launch-limited and budget-cut runs are not judged) |
| A zero-update failure at the declared horizon commits that final episode (DB, TensorBoard, recording) and may checkpoint the failed verdict before raising; reopening neither trains nor adds rows (`final-907f74b01b.json`) | — | By design `714726105d`: a run-level failure, unlike the non-finite in-episode failure |
| PER beta annealing never reaches 1.0 when agents die before the cap | — | Fixed `d033966845`: beta anneals per completed batch episode over the declared `max_episodes`. With annealing off the learner is identical to the parent (`base-noanneal.json`, `learn-noanneal.json`); the beta schedule is the whole PER difference |
| Cosine schedule cycles past `t_max`; schedule units documented as episodes but are optimizer updates | — | Fixed `d033966845`: `eta_min` held after `t_max`; `brain.md` documents optimizer updates |
| Zero-width hidden layers accepted (T01 deliberately kept them valid) | D06 | Fixed `d033966845` |
| Five required `brain.yaml` fields are always overridden by `training.yaml` | G08 labelled them inactive | Fixed `d033966845`: deleted from the brain schema; `training.yaml` is their one home |
| Dead code in the population and legacy adapters in the replay buffers | — | Population dead code deleted `d033966845`, `3dcbb8c801` |
| Flat replay capacity below the population: a full tick writes lanes 0..capacity-1 and then wraps over slot 0, so lane 0's row never survives a full tick (0 samples from full ticks against 65–77 for lanes 1–4; `overcap-trace-parent.json`, identical on the learning tip). Pre-existing | — | Open — one-home package: refuse at compile a flat capacity smaller than one tick of rows |

### Save, resume, transfer

| Defect | Claimed closed by | Status |
|---|---|---|
| The launch stop limit sets the PER beta horizon and pins it: "run 1 episode, then extend to 8" gives a different learner from one run of 8 | — | Fixed `d033966845`: every PER resume pair equals the single launch (`merged-noint-per-a9f514fe82.json`) |
| A graceful stop commits the truncated episode into curriculum, annealing statistics and epsilon; SIGTERM-then-resume never matches the uninterrupted run, while `kill -9` does | — | Fixed `dda650b783`, `c3f48b5bbf`: a stop discards the open episode and nothing of it reaches a sink |
| Checkpoint state grows without bound beyond the curriculum journal (`accepted_bindings`, published-event sets) | — | Fixed `dda650b783`: only the latest committed batch is kept |
| A zero-episode invocation leaves the output directory unusable | — | Fixed `bc25797c19` (merge `7f272b1caf`) |
| A missing or mistyped checkpoint directory silently restarts from episode 0 | D04 area | Fixed `bc25797c19` (merge `7f272b1caf`): refused, naming the recorded location |
| A moved or copied run directory cannot be resumed (absolute paths in the output history) | — | Fixed `bc25797c19`, `d603867673` (merge `7f272b1caf`): durable records are run-relative; a run relocates only as a unit |
| Description-only edits to a pack refuse a resume | — | Fixed `13972fe971` (merge `7f272b1caf`): every identity hash omits `description` fields |
| A second restore path, a dead checkpoint DTO and `--force-new-vfs` have no caller | — | Fixed `47628d30f3` (merge `7f272b1caf`): deleted |
| Transfer has no entry point: a designer cannot reach it from config or CLI | D17 | Open — roadmap capability, kept |
| A scope-converted run (`ScopeConversionSource`) inherits the donor's declared-horizon verdict; a `TransferArtifact` receiver starts `pending` whatever the donor's verdict (`transfer-381c636cac.json`) | — | By design; scope conversion is deleted in the checkpoint-as-authority package, after which a fork or transfer always starts `pending` |
| With `bac_options.checkpoint.save_final: false` and a checkpoint interval that does not divide `max_episodes`, a zero-update failure leaves the latest checkpoint `pending`: each reopen forks a new output generation, replays the final episode and republishes its rows, so physical copies accumulate (identical on `8d1de903b3`, `c2only-8d1de903b3.log`). No shipped pack reaches it. Pre-existing | — | Fixed by checkpoint-as-authority (`f2b12cb781`): the declared-horizon verdict is checkpointed and reopening a judged boundary writes nothing (`test_failed_declared_horizon_is_checkpointed_and_not_replayed`, whole-tree equality). One home per fact then deleted `save_final`: every clean stop publishes |
| After `kill -9`, the demo database's WAL/SHM companions remain and the next start refuses the run (`inspect_existing_demo_schema`, `demo/database.py`, refuses any companion). Pre-existing | — | Fixed by checkpoint-as-authority (`9dd980624e`, `a67664fc14`): resume recovers the WAL under both writer locks, and a refused launch reads the frontier from a private copy, leaving `-wal`/`-shm` byte-identical (`kill9-cpa5af5.json`, `redprobe_kill_refusal`) |
| The reward branch changed three persisted shapes without moving their versions: compiled artifact (typed drive blocks, reward cap), demo DB (`composition_reward` column), reward telemetry. Introduced on the reward branch | — | Fixed `a9f514fe82`: compiled schema 1.51, demo DB 2, telemetry 1.1.0 (one constant); pins read the constant (`907f74b01b`). Every moved format number is listed in `136804aeab`'s message |
| Rule from the row above: a commit that changes a persisted shape moves that shape's version constant in the same commit, and tests pin the version through the constant, never a literal | — | In force |
| Checkpoint-as-authority review rounds: a stop before the first step duplicated startup TensorBoard summaries; refused launches created directories, appended `training.log` or folded the SQLite WAL; a refused rewind deleted checkpoints and cut the database before rejecting a legacy event file; reopening a failed or completed run deleted its terminal TensorBoard segment; a step-budget completion and an unwritable log escaped the judged/refusal paths | — | Fixed `65ddff524b`, `a67664fc14`, `f2b12cb781`, `05024b8667`; red probes `redprobe_*` in the salvage parity folder fail on the pre-fix tips and pass at the merge |
| After a resume, the TensorBoard terminal status of an attempt that failed mid-episode (non-finite reward) is truncated with the rest of that attempt; the resumed run writes its own | — | By design: that attempt lies past the checkpoint frontier, and every sink is cut to the frontier. The database `training_status` records the outcome |
| The live viewer follows the highest verified checkpoint sequence, so after a rewind its episode can go backwards | — | By design: the latest valid checkpoint is the authority (`test_serving_modes.py`) |
| Recording cleanup trusts a run namespace or lane directory an operator has swapped for a symlink: renaming a run directory aside and symlinking its name to a backup, or replacing a validated lane during the preflight hook, lets cleanup unlink files in the backup (learner/run review rev-lrf2 #1, #3). Needs hand-made filesystem changes; not reachable from config | — | Open: reject symlinks at the run-namespace component; pin validated lane descriptors through unlink (`demo/sink_truncation.py`) |
| Lock acquisition rewrites the persisted PID in `*.lock` before a schema refusal (rev-lrf2 #4) | — | By design: lock files are the allowed exception to "a refused launch writes nothing" |
| The metrics DB runs WAL with `synchronous=NORMAL`, so a power loss (not a process kill) can drop the admitted-root binding written just before the first recording in a new root | — | Open (`demo/database.py`) |
| A recording `output_dir` named like checkpoint staging (`.checkpoint-*`) was deleted recursively on reopen, pre-frontier recordings included (rev-lrf2 #2) | — | Fixed `dfb34cad588`: absolute, `..` and dot-prefixed components refused at compile |
| A compiled artifact's derived products are trusted on load where a hand edit can change them: VFS profile fields (a global or agent `initial_value`, profile variable order, an extra `dependencies` key), the effect catalog order against its position-keyed commands, the action runtime-id map against the name-keyed write records, and `vfs_evaluation_marks` (dropping `day_phase` freezes the clock). All of these are also accepted on `cec989fd052`, before compiler step 4. Step 4's load binding covers expression trees, command records and action writes. Tamper-only: honest stale caches refuse on the schema version, and a moved cache rebuilds on provenance | — | Fixed by compiler step 5 (`c195f868229`): load rebuilds every family hash, derived product and metadata field and refuses a disagreement (bind sweep 0 of 476 accepted; 13 before). Still open, for #19: a cache file rewritten as a consistent compile of a different config (for example `period_of` pointed at a second valid clock, every hash recomputed) loads, because nothing binds the cached declarations to the source files beyond `config_hash`. #19 decides whether the artifact is content-addressed over its sources. |

### Found sound

Q-target arithmetic (recomputed independently for all families); successor masks; save → resume
bit-exactness for all four families, uniform and PER; crash-then-resume (see the WAL row); action legality under
epsilon; epsilon decay; the extrinsic formulas other than `vfs_variable`; replay rewards equal
environment rewards. The core of what the original findings fixed is right.

### Compatibility code still present

One home per fact removed the `bac-options-v1`/`v2` labels, `legacy_shared_v1`, the pre-scope hash
serializer, `legacy_episode_length_with_replacement`, `ScopeConversionSource` and the orphaned
pre-scope fixtures. Still present: the `LEGACY_RECORDING_RUN` path (`demo/database.py`,
`recording/`), free-text `version` fields, and the frozen-baseline scripts `l2_baseline.py` /
`l2_token_regression.py`.

### Suspected, unconfirmed

The adversarial curriculum and the `bac_options.rnd.*` service options are deleted (one home per
fact). ICM raw novelty is about 500× smaller than RND's under the same weight. (The
shared affordance layout and replay capacity below world count are confirmed; see their rows.)

### Video renderer hardcodes default_curriculum's eight meter names (pre-existing)

`recording/video_renderer.py:_render_meters` labels bars from a literal list (energy, hygiene, satiation, …). A valid 2-D recording with any other meter count crashes in matplotlib (tick and label counts differ). With exactly eight meters of other names, it mislabels them silently. Recordings do not carry meter names, so the fix is either to record names in EpisodeMetadata or to retire the recording subsystem (issue `hamlet-16ae192d42`). Found by the Strata 1 fix-round review on 2026-12-06; not fixed there.

### Video meter bars assume a [0, 1] scale (pre-existing)

`recording/video_renderer.py` takes its meter labels and count from the recording (Strata 3d), but bar length still
assumes every meter lies in [0, 1]. A pack whose meters declare wider bounds renders clipped or misleading bars.
Bars should be scaled by each meter's declared bounds, carried in the recording.

### Strata 3d fix-round review: open Mediums (2026-12-07)

The independent review of the 3d fix round (5f43c2cfdda..757c2bfdb3f) found no High defects. Open:

- `recording/recorder.py:314` converts positions with `tolist()` before checking the dtype, so float64 continuous and
  int32 grid positions are accepted with their dtype lost. Check the dtype first.
- `recording/data_structures.py:302` compares affordance layouts by numeric equality, so a grid layout `[2.0, 3.0]`
  matches `[2, 3]`. Line 314 bounds-checks grid frames only; a continuous frame outside its bounds passes.
- `substrate/description.py`: `AspatialDescription.rank` accepts JSON `false` as `Literal[0]`, so a malformed recorded
  description compares equal to the served one (`live_inference.py:1010`).
- `universe/validation/semantics.py:444`: the item pocket rule ignores `spawn_count: 0`, so a rule that never spawns
  still forces pocket refusal.
- `frontend/src/stores/simulation.js:414` and `:372-383` keep live checkpoint progress, heat map, RND metrics and the
  affordance graph when replay starts.
- `demo/database.py:825`: opening `DemoDatabase` on a format-4 database fails with "Malformed immutable recording
  metadata" rather than naming the format. Path-based readers name it.
- `tests/test_townlet/unit/environment/test_vectorized_env.py:869` now enables all cardinal moves, so a regression that
  unmasks a disabled cardinal move would pass. Restore coverage on a grid where a disabled move keeps reachability,
  such as a wrap grid.

### UAC terminals

- `survival_time` reads a fast success as an early death. Curriculum and annealing gates still
  use elapsed steps and do not distinguish the terminal outcome. A later curriculum change
  can choose how a success contributes. The terminal-goal witness has no intrinsic reward.
- Float32 drift can delay a `<= 0.0` terminal threshold by one tick. With initial fuel `0.3`
  and passive depletion `0.1`, the third subtraction leaves about `1.49e-8`. The meter is
  still above its lower bound. Lowered lethal checks retain this behavior.
- Terminal predicates and payments cannot read `item.x` because no item is bound at the
  terminal check. This refusal is tested against declared item state. An item hook can
  publish the relevant fact to an agent variable for the terminal to read.
