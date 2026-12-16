# Hamlet 0.2.1: next steps, urgent bugs first (13 Dec 2026)

**16 December 2026.** Work through A42 and part of A43 landed in #212 or earlier. We reviewed
the 54 issues open at the start of T5 and T6. See [the integration record](WORKPLAN.md),
[the remaining priorities](ISSUE-REVIEW.md) and [the learning results](../../docs/experiments/learning-0.2.1.md).
The [owner decisions](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026) allow step B to start.
The [teaching follow-up](https://github.com/tachyon-beep/hamlet/issues/213) is separate from the original 54.

The order of work for 0.2.1. `ACTIVITIES.md` stays the catalogue of activities (A01-A49) and `RECONCILE.md` the evidence; where this file's order differs from ACTIVITIES.md's phases, this file wins (section D says why). Basis: `release-0.2.1` at `c155e443`, open issues #87-#178, open PRs #179-#185. Line references are at that commit; re-check before relying on them.

Implementation of every package goes to Codex on the sol model; the integration agent reviews each PR, and the migration train (section C) as a whole before it lands. Everything lands on `release-0.2.1` (sub-branches merge into it, never into `main`). No CI config changes are planned; a separate agent owns those.

**Checked in code at `c155e443`:** #146, #168, #166, #167, #99, #141, #92, the evaluator (`demo/policy_evaluation.py`), and the float32 terminal note. Each is confirmed as the issue describes it unless a line below says otherwise. The rest rests on the issue text and RECONCILE.md.

---

## A. The order at a glance

| # | Package | Kind | Waits on | Waits on the owner? |
|---|---|---|---|---|
| 1 | P0 Land the six small PRs (the docs, #185, have landed) | review only | nothing | no |
| 2 | U1 Freeze finished worlds' expression variables (#146) | urgent bug | nothing | no |
| 3 | U2 Refuse silent misconfiguration (#92, #95) | urgent bug | nothing | no |
| 4 | U3 Run custody: config snapshot (#99) | urgent bug | nothing | no |
| 5 | U4 Recording durability and cleanup (#167, #166) | urgent bug | nothing | no |
| 6 | U5 Remove global and silent fallbacks (#141, #140) | urgent bug | nothing | no |
| 7 | E1 Evaluation names terminal and outcome (A06, #176) | gap, no pack change | P0 | no |
| 8 | T Migration train: every pack-breaking change, one break (A05, A07, A08, A10-A16, A18, A19) | gap | P0, U1 | no (Q2 decided) |
| 9 | L Learning check on the final schema (A09) | gap | T | Q1 decided 16 Dec |
| 10 | R Compare command and reference packs (A17, A20) | gap | T | no |
| 11 | U6 Low-urgency integrity bugs (#168, #172, #169, #173) | bug | nothing | no |
| 12 | Phases 8-10 as ACTIVITIES.md has them (A32-A43) | gap / hygiene | T | Q4 only for filing |

Rows 2-6 and 11 run side by side with each other and with P0. Row 8 is the critical path.

---

## B. Urgent bugs, ranked

Ranking rule: first what silently changes recorded results or the evidence experiments rest on; then what loses the record of a run; then what weakens reproducibility; then defence in depth.

### P0. Land what is open (A01, A02). Review only, no Codex.
- **Status, 13 Dec:** #185 is done. It merged into `main` with the A01 edits, PR #187 put the same commit on `release-0.2.1`, and the owner ruled to leave `main` as it is. What remains of A01 is the DECISIONS.md fold below.
- **Scope:** retarget #179-#184 from `main` to `release-0.2.1`; review; merge under the gates. (#185 needed the A01 edits first (mark 12-13 Dec landings as built; q27, q30, q32, q58 as "built against the ruling, being undone"; README intent-vs-actual table with gap markers for held-out evaluation, authored position writes and run-time variables); they are in.)
- **Why first:** every later package cites a ruling, and until #185 lands the rulings aren't in the repo. The README today calls evaluation "held-out" and "Shipped" (README.md:355); that is the one claim an outside reader would act on wrongly, and A01 fixes it with a gap marker.
- **Also in A01:** fold the later 13 Dec rulings in `DECISIONS.md` into OPEN_QUESTIONS.md's 13 Dec section, then cut that section of DECISIONS.md to a pointer.
- **Note:** the six small PRs show no check runs on their heads; retargeting should start CI. If CI doesn't run, report it rather than touching workflows.
- **Done when:** as A01/A02 in ACTIVITIES.md.

### U1. Freeze expression variables after their world finishes (#146, A21). Rank 1.
- **Confirmed:** `vfs/evaluator.py:217-221` keeps the old value only for rows whose result is poisoned; every other row of a finished world is rewritten each step. Episodes run until every world is done (`demo/runner.py:1916-1917`), so a world that ends early keeps changing tick-derived and random expression values while the others step.
- **Why rank 1:** it changes what a run records about a world's final state (recordings, telemetry, observation values) with no error. It also sits under the measures family (A07): a per-episode measure read at batch end from an expression variable would read a drifted value. Fix it before measures exist.
- **Scope:** keep global and agent expression storage and its observation values at the final live step until reset; the live mask already reaches `evaluate_*_profile` and `commit_instant`. Per world now; step B generalises it per instance (q7).
- **Check:** draws are per-world streams (`_vfs_draws`), so skipping finished rows should not shift live worlds' random sequences. The test must prove it.
- **Done when:** the two-world test in #146 passes (tick and random expressions, one world ends early, live world's sequence unchanged, finished world's values frozen until reset).

### U2. Refuse silent misconfiguration at compile (#92, #95). Rank 2.
- **Confirmed (#92):** `EnabledActionsConfig.complete_set` (`config/curriculum_config.py:37`) treats any unknown name as a non-custom action and switches to complete-set mode, so a typo can make `INTERACT` illegal with no error.
- **Why rank 2:** both bugs let an experiment run a different setup from the one written, with no message. #95's zero budget refuses every effect spawn at runtime into an info field nothing reads.
- **Scope:** refuse unknown `enabled_actions.custom` names, naming the name and its line, as `enabled_affordances` already does; refuse `max_active_effects: 0` on a scope with a declared effect a pack spawns; add the upper bound on budgets in the stage-2 limits pass.
- **Change from ACTIVITIES.md:** it puts #92 in A16 (level fold) and #95 in A14 (schema break). Neither fix changes the schema, and both bugs are live in every pack today. Fix them now; A16 moves the field with its check intact.
- **Done when:** tests for a typo'd action name, a zero budget with and without declared effects, and an over-cap budget.

### U3. A run must not start without its config snapshot (#99, A28). Rank 3.
- **Confirmed:** `demo/unified_server.py:145-161` copies the whole pack, including `.compiled/`, and logs a failure as a warning.
- **Also found:** if `config_snapshot/` already exists it returns early, so a resumed run keeps the first snapshot. That is right only if resume refuses every pack edit. Check which families gate resume; if any edit can pass the gates, the snapshot no longer describes the run. Fix in the same PR: either refuse resume when the pack differs from the snapshot, or snapshot per resume.
- **Why rank 3:** custody. A run whose config record is missing or stale can't be reproduced, and nothing says so.
- **Done when:** snapshot excludes `.compiled/`; a copy failure stops the launch; a test covers resume after a pack edit.

### U4. Recording durability and cleanup (#167, then #166). Rank 4.
- **#167, confirmed path:** the new recording root is bound in a WAL transaction with `synchronous=NORMAL` before capture. Power loss can drop the binding while recordings survive, so the next resume doesn't know to clean that root, and recordings past the checkpoint stay in the run.
- **#166, confirmed path:** `plan_recording_cleanup` checks directories, then `truncate_recording_files` unlinks by stored path later (`demo/runner.py:490-522`). It needs the directory to be swapped between the two steps, so it is less likely than #167.
- **Why rank 4:** both lose or corrupt the record of a run, but only on power loss or a concurrent change, not in normal use.
- **Scope:** make the root binding durable before the recorder uses the root; keep deletion anchored to the verified directories (directory handles or a re-check at unlink); one PR, they touch the same code.
- **Done when:** the tests in both issues; ordinary resume still removes the intended recordings.

### U5. Remove the global and silent fallbacks (#141, #140). Rank 5.
- **Confirmed (#141):** `prioritized_replay_buffer.py:259` installs a "legacy-constructor" sampler that draws from NumPy's global RNG (`per_sampling.py:157-164`). The runner passes its own generator, so runner-driven training is fine; direct construction (scripts, tests, any new entry point) is not reproducible, and native RNG custody doesn't capture NumPy global state.
- **Why it matters beyond its label:** the 13 Dec ruling keeps live RNG custody (q34 revised). Custody that misses one generator isn't custody, and "legacy" paths break the no-backward-compatibility rule. Remove the legacy samplers outright.
- **#140:** the item manager silently skips an unknown compiled item type (`items/manager.py:766`). Make it refuse.
- **Done when:** no `np.random.choice` global path remains; direct sampling repeats with a seeded generator; resume behaviour unchanged; unknown item type raises.

### U6. Lower-urgency integrity bugs (#168, #172, #169, #173). Rank 6.
- **#168 is lower than its label suggests.** The cache hit compares the stored `config_hash` with the pack and folds the townlet source digest and tool versions into provenance (`universe/compiler.py:720-775`). The compiler writes the hash and the declarations together, so a mismatch needs a hand-edited or corrupted artifact. Worth fixing as defence in depth; it isn't making today's runs wrong.
- **#172:** false refusal of valid packs (zero-count random or grid rules). Blocks authors; doesn't corrupt results.
- **#169:** dtype check before `tolist()` in recording. Only matters if a producer hands the wrong dtype.
- **#173:** viewer shows live progress during replay. Misleads a person watching; doesn't touch data.
- Four small PRs or two pairs; any time.

---

## C. Capability gaps, in the order that unblocks the most

### E1. Evaluation names the terminal and its outcome (A06, #176).
- **Confirmed:** `_run_episode` records only `end_reason: "max_steps" | "done"` (`demo/policy_evaluation.py:91`), so two terminals with opposite outcomes look the same.
- **Scope:** name the terminal that fired and its declared outcome in every evaluation record; capped episodes count 0 on the success curve; same in curriculum completion metrics (#176). Changes output records, not packs, so it can land before the train.
- **Depends on:** P0. **Done when:** as A06.

### T. The migration train: every pack-breaking change in one break.
Ruled 13 Dec: the schema changes fold into one move so packs and checkpoints break once, and that covers every pack-breaking change. This is the main place the order differs from ACTIVITIES.md (see section D). Everything that changes what a pack or checkpoint looks like goes on one integration branch (for example `integrate/0.2.1-schema`, branched from and merged back into `release-0.2.1`), with one schema version bump and one migration of `configs/`.

Tracks (parallel Codex work into the integration branch, each reviewed as its own PR):

| Track | Activities | Rulings / issues | Notes |
|---|---|---|---|
| T1 Expression and run surface | A05 | q27, q32, q58; #117 (after A04 rewrite), #139 | `*_over(var, where:, empty:)` with `empty:` required; leave room for step B's `group`. Roster derived in the run, `--world-roster` gone. |
| T2 Measures | A07 | q16 (part) | Declared measures, user tier, no built-in measure. Needs U1. |
| T3 Held-out worlds and baselines | A08 | q56; #88 | Evaluation world set required and disjoint from training; baselines declared. Needs T1, T2. |
| T4 Network and tokens | A10, A11, A12 | q57, q30, q53a | Q head fields required; one `structure` token per region with required cap; item token's own slot field (keep the four v3 bans). |
| T5 Hidden defaults and dead schema | A13, A14 | q18, q25; #126, #131-#133, #152 | Verify `clamp`/`last_write_wins` before cutting (A14 note). #95 already done in U2. |
| T6 Renames | A15 | #151, #147, #113, #87 | |
| T7 Level fold | A16 | q46, q62; #150 | 80 `curriculum.yaml` into `level.yaml`. #92's refusal (U2) moves with the field. Largest migration; start it first. |
| T8 Measured clock and curiosity in the learner | A18, A19 | q19, q59; #175, #134, #164, #177, #128 | Both change pack config (annealing reads a measure; `drive.intrinsic` moves to the learner), so they belong in the train. Needs T2, T7. |
| T9 Float32 terminal timing | Advisory only | Q2 | Keep float32 comparisons and add a warning to `check`. No schema change. |

- **Migration mechanics:** one migration script, each track adds its step; the last integration PR runs it over every pack under `configs/` once. Old packs and checkpoints refuse with a message naming the change. #184's version checks are where the refusal reads.
- **Depends on:** P0 (docs say what to build), U1 (before measures). T3 needs T1 and T2; T8 needs T2 and T7. T7 and T4 are the longest; start them first.
- **Done when:** one version bump; every shipped pack migrated; CHANGELOG lists every break; old checkpoints refuse cleanly; CI green on the integration branch; the integration agent has reviewed the combined migration; one merge into `release-0.2.1`.
- **Terminal timing.** [Decided 15 Dec](../../docs/architecture/OPEN_QUESTIONS.md#15-dec-2026). Q2 no longer blocks the schema freeze.

### L. Learning check on the final schema (A09).
- Run after the train lands: held-out worlds, a declared measure, declared baselines. Report L0_0, L0_5, L1 and the Delirium A/B contrast.
- [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Step B may start. Track [teaching-level quality](https://github.com/tachyon-beep/hamlet/issues/213) separately.

### R. Comparison and reference packs (A17, A20).
- A17: compare two runs on one declared measure over the held-out worlds. A20: Zyjkl, then the A/B pair compared in CI, then #109's mechanics catalogue.
- Written once in the final schema, which is why they come after the train.

### Then
Phases 8-10 (A32-A43) as ACTIVITIES.md has them; all of them come after the train. A34 after T7; A41 after T4; A36 before A48. Phases 11-13 stay out of this round.

---

## D. Where this order differs from ACTIVITIES.md

1. **Packs break three or four times in its order, not once.** It says the Phase 3 schema break and the A16 fold ship together "so packs and checkpoints break once", but A05 (Phase 1) renames expression functions in packs, A08 (Phase 2) adds a required evaluation world set, and A18/A19 (Phase 5) move curiosity and annealing config. Each of those breaks packs again. All of them are in one train (T). Cost: the gate work (A07, A08) lands later than in its order. Benefit: one migration, one bump, and reference packs written once.
2. **A09 should run after the break, not before it.** Run in Phase 2, its checkpoints stop loading as soon as A10 changes the Q head, and the results describe a schema that no longer exists. Running it once after T gives the release a baseline that survives.
3. **#92 and #95 shouldn't wait for the schema break.** They are silent wrong-setup bugs in every pack today and neither fix changes the schema (U2).
4. **Phase 7 isn't all "any time".** #146 has to land before measures (A07), or the first measures read drifted values. #141 is required by the 13 Dec custody ruling, not optional hygiene.
5. **#168 is ranked too high by its label** (see U6), and #99 too low: it can start a run with no or a stale config record (U3).

## E. Flags

- **[CONFLICT] with the no-backward-compatibility rule:** `sample_legacy_units` and `sample_legacy_float32_units` (`training/per_sampling.py:157-164`) are kept explicitly as legacy. U5 removes them; no question for the owner unless they are wanted.
- **[CONFLICT] with "keep live RNG custody" (q34 revised):** custody captures Torch and Python but not NumPy's global state, which the legacy PER path uses. Keeping the ruling means fixing #141 (U5).
- **On the float32 drift (Q2):** meter storage is float32 everywhere (`vfs/evaluator.py:214`), so for plain rule arithmetic the drift is deterministic: two runs of the same pack see the same tick, so run comparisons inside Hamlet aren't broken by it (a reduction or fused kernel that differs between CPU and GPU could still differ; worth one test on both). What it does decide is whether `energy <= 0.0` fires when the author's decimal arithmetic says it should, and it would bite on export to a game that stores float64 (q36).

## F. Questions only the owner can answer

1. **Q1.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Step B may start. Track [teaching-level quality](https://github.com/tachyon-beep/hamlet/issues/213) separately.
2. **Q2, terminal timing.** [Decided 15 Dec](../../docs/architecture/OPEN_QUESTIONS.md#15-dec-2026). Keep float32 comparisons. Warn on sampled thresholds near the rounding error in `check`.
3. **Q3.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Review [item identity](https://github.com/tachyon-beep/hamlet/issues/135) now. The v3 observation rule still applies.
4. **Q4.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Open only the [teaching-quality issue](https://github.com/tachyon-beep/hamlet/issues/213). Other unfiled activities stay in this plan.
5. **Answered 13 Dec: one migration.** The owner ruled that schema changes fold into one move so packs and checkpoints break once. Consequence: held-out evaluation, measures and the learning check arrive after the whole break.
