# 0.2.1 release integration

The schema migration started from `release-0.2.1` at `1fda9994b73`, including
the urgent fixes and the terminal outcome report (#196). The eight tracks on
`codex/0.2.1-schema` landed together in #207. The [changelog](../../CHANGELOG.md)
lists the breaks. See [work after the freeze](#work-after-the-schema-freeze)
for the learning results and release checks, and the [issue review](ISSUE-REVIEW.md)
for the remaining work.

## Tracks in this integration

| Track | Change | What we checked |
| --- | --- | --- |
| T7 — Level settings | Replace the level-scoped curriculum declaration with one required `level` declaration per level. Keep the curriculum clock separate. Move clock and vision settings with their resume checks. Resolve #150 with `enabled_actions: {custom: []}`. | Migrate all 80 level files. Check action IDs, item and substrate masks, typo diagnostics, clock references, vision, declaration scope, telemetry and resume. Reject the old wrapper and null actions. |
| T4 — Network and tokens | Require Q-head activation, layer normalization and dropout. Publish one structure token per blocked region with an explicit grid cap. Give items their own slot alongside the holder slot. | Verify the actual forward path, invalid configurations, hash changes and transfer. Exercise connected walls, cap refusal, partial vision, ground and held item joins on CPU and CUDA. Check all packs share the token schema. |
| T1 — Expressions and run identity | Filter agents within one world, use the active level clock, keep one gradient noise function and derive training world IDs. | Test typed empty values, nonstandard day lengths, cache replay, migration, roster order and resume. |
| T2 — Measures | Let authors declare episode scores separately from reward. | Check sources, early terminals, caps, cuts, publication failures and agreement across training and evaluation. |
| T3 — Held-out evaluation | Score the checkpoint and declared baseline policies on one disjoint roster. | Test different training widths, world and episode draws, legal masks, baseline refusals and snapshot ownership. |
| T8 — Measured progress and learner rewards | Select the clock measure, move curiosity to the learner and declare the target transform. | Check both directions, time caps and cuts, scaling, late provider failure, exact resume, transfer and identity. |
| T5 — Explicit fields and write behavior | Remove hidden defaults and inert labels, require item behavior, and confine token advice to `check`. | Test omission and explicit nulls, write order and bounds, diagnostic labels, resume identity and the defaults ratchet. |
| T6 — Consistent names | Use one item profile vocabulary, label exposed variables, simplify recording and name checkpoint boundaries. | Check migration, source locations, clock and cache identity, recording selection, checkpoint discovery, resume and transfer. |

## Integration record

- **T7 (#199)** moved 80 declarations to `level.yaml`. This covers #150.
- **T4 (#198)** migrated 56 Q heads and 67 grid arenas. The new token encoding is
  `token-2.1` across all 77 compilable levels. A 900-cell wall produced one token.
  Tests covered visible geometry at wrapped boundaries, cap refusal and ground
  and held item joins on CPU and CUDA.
- **Q2 (#197)** kept the [float32 timing decision](../../docs/architecture/OPEN_QUESTIONS.md#15-dec-2026).
  Starting from 1.0 and draining 0.01, CPU and CUDA reached zero on tick 101.
  The checker warned once at tick 100. An exactly representable control was quiet.
- **T2 (#201)** added optional [episode measures](../../docs/config-schemas/measures.md).
  A pack or level can score a terminal, an outcome or a final scalar across worlds.
  A cap contributes a sample. A cut contributes none. An uncommitted episode has
  no score. The receipt records the declaration and its own hash. Only a
  measure selected for progress in T8 also gates resume.
- **T1 (#202)** replaced the six `*_agents` calls with [filtered reductions](../../docs/config-schemas/variables.md#agent-reductions).
  The filter and empty value are required. Each world still has one agent.
  `time_in_window` uses the executing level's clock, including after cache reload.
  `perlin_noise` is the sole gradient noise name. Training derives the ordered
  [roster](../../docs/config-schemas/run.md) from `run.identity.worlds`.
  `inspect`, the run record and checkpoints carry the same IDs.
  This covers #117 and #139.
- **T3 (#203)** scores a checkpoint or [named baseline](../../docs/config-schemas/evaluation.md)
  on the same ordered, held-out worlds. Each report identifies the selected policy, action
  counts, worlds, seed and source checkpoint. The live viewer retains its own roster.
- **T8 (#204)** assigns curiosity and [target transforms](../../docs/config-schemas/learner.md)
  to the learner. The static clock and adaptive RND take each world's selected
  [progress measure](../../docs/config-schemas/measures.md#measure-progress).
  The migration gives the 46 adaptive levels an explicit duration measure.
  Together T3 and T8 cover #88, #175, #134, #164, #177 and #128.
- **T5 (#205)** makes [rule inheritance](../../docs/config-schemas/rules.md) explicit
  and removes item tags and the redundant write compositions. Action writes,
  writes in one rule and writes across rules produced the same results with
  either old composition as with `overwrite`. The separate `clamp` bounds
  still affect execution and resume. The source check uses named field and
  function exceptions. The more general tier check belongs to A48.
  This covers #126, #131, #132, #133 and #152.
- **T6 (#206)** gives item types and item variables the same [profile reference](../../docs/config-schemas/items.md#declaring-item-members).
  Only exposed variables declare a semantic type. Run envelopes require an
  explicit recording block or null. The [checkpoint name](../../docs/config-schemas/run.md#checkpoints-and-recordings)
  identifies both the save number and the next batch episode. Discovery, rewind,
  transfer and evaluation check both numbers against the saved state.
  This covers #151, #147, #113 and #87.

In the T1 and T2 joint test, one world finished before dawn on a four-tick day and kept its
declared empty value of −5. The other reached dawn with 0. Training and evaluation
both reported −2.5 across two samples. In a 12-world CUDA run, resume preserved
the first two episodes, including the order of `w9`, `w10` and `w11`. All 16
TensorBoard measure values matched the four committed batch records.

For T3 and T8, both a feedforward learner with shared curiosity and a recurrent
learner with private curiosity ran four episodes on 12 worlds with prioritized
replay and running reward scaling. On CPU and CUDA separately, resuming after
episode two reproduced the uninterrupted networks, replay, optimizer, scale and
clock. Each checkpoint and the random and WAIT baselines then ran on the same
three held-out worlds for two episodes. The checkpoint and training receipts
were unchanged. This tested the comparison machinery. The held-out study
below measures policy quality on the frozen schema.

For T5 and T6, one test puts legacy variables and item types in the same file.
It removes hidden labels, renames both profile references, supplies omitted
fields and turns a disabled recording block into null. Repeating the migration
preserves every YAML byte. Compiling and reopening the artifact both reproduce
the original observation and resume identities of the corresponding current pack.
Recording can change across a verified resume, but a saved lane must belong to
its own roster. Reports and recordings cannot occupy checkpoint writer paths.

The [shared migrator](../../scripts/README.md#migrate-020-packs-to-the-021-integration-schema)
reproduced all 1,204 YAML files from the release inputs. A second pass made no changes.
The compiler checked 55 packs, including three expected failures. On the other 52 packs,
770 sampled steps across all 77 levels matched the original action IDs, masks, rewards
and terminal results. The clock is now part of checked expression identity, which
changes action and rule hashes even for expressions without a window.
A 1.93 artifact built from the release inputs requested a rebuild. All three
checkpoint loading modes refused the old filename and, separately, the saved
format 35 payload with a current filename and matching digest. Each refusal
directed the caller to retrain.

The release uses declaration schema `4.0.0`, compiled schema `1.94`,
checkpoint format `36`, effective telemetry v6, TensorBoard HParams v6 and
[`policy-evaluation-v9`](../../docs/config-schemas/evaluation.md#declared-measures).

## Verification and follow-up

The combined migration review covered all eight tracks and Q2. A local CUDA
run passed 14,697 tests. Four failures identified two stale declarations in
the explicit-field fixtures. With those corrected, the 92 affected tests
passed. Seven process-isolation checks and one video export check passed
separately. A33 later removed the remaining skip for integer indices.
On the corrected commit, PR #206 passed the CPU workflow (14,429 passed,
281 skipped), lint and configuration validation.

The [13 December rulings](../../docs/architecture/OPEN_QUESTIONS.md#release-021-decisions)
now live in the decision register. The five [triage records](issue-triage/)
are preserved here. The obsolete triage branch was retired after comparison.
Authored JSON under planning, documentation, tests and packs is visible to Git.
Generated database sidecars and example reports stay ignored.

The schema reached `release-0.2.1` in [one merge, #207](https://github.com/tachyon-beep/hamlet/pull/207).
The combined PR and its release commit both passed the CPU workflow with 14,429
tests and 281 skips. We closed the 18 linked issues on the release branch.
The [issue review](ISSUE-REVIEW.md) records the disposition of all 54 issues that
were open before T5 and T6. We close issues by hand after verifying the release
merge, since this branch is separate from `main`.

## Work after the schema freeze

The [release order](NEXT-STEPS.md#c-capability-gaps-in-the-order-that-unblocks-the-most)
let reference packs and the learning study use the same frozen schema. These
checks cover the rest of the 0.2.1 plan through A43.

- **R, A17 and A20.** [#208](https://github.com/tachyon-beep/hamlet/pull/208)
  added six [reference packs](../../configs/reference). Two real training runs
  and the comparison command reproduced the dispatch contrast. The primary
  scores were 1.0 and 0.0 on the same four world episodes with seed 1042.
- **U6 and A37–A39.** [#209](https://github.com/tachyon-beep/hamlet/pull/209)
  fixed recording, replay, reachability and cache validation. The compiler reports
  locations and stages, allows explicit cache control and answers schema and symbol
  queries. We checked 22 family schemas against 1,301 declarations.
- **A32–A36.** [#210](https://github.com/tachyon-beep/hamlet/pull/210)
  covered typed nulls, vector widths, exact integer indices, spatial fallbacks,
  expression-valued durations and multi-tick progress. We checked the integer
  operations on CPU and CUDA. The lunchbox example exercises a buff whose
  lifetime depends on state.
- **L, A09.** [#211](https://github.com/tachyon-beep/hamlet/pull/211)
  records the [study and follow-up checks](../../docs/experiments/learning-0.2.1.md).
  Twelve checkpoints and two baselines per checkpoint produced 36 reports across
  720 world episodes. L0_0 reached the cap on familiar layouts. L0_5 beat WAIT
  by 1.18 steps on average, with the same one win in 20 cases per training seed.
  L1 fell short by 2.15 steps. Without exploration, both L0_5 and L1 always chose
  WAIT. Neither trained Delirium arm encountered a low-energy decision.
- **A40–A42 and part of A43.** [#212](https://github.com/tachyon-beep/hamlet/pull/212)
  added [training-time transfer](../../README.md#transfer-a-policy), checked
  all 214 action heads across 25 token-based levels and covered rejection before
  launch. We verified bitwise replay of sampled checker branches and compared
  tokens before and after sharing visibility masks. The retired checkpoint ending
  is refused in every committed world.
- **A43, local compiler cleanup.** Typed family access now covers parsing, cache reads, behavior checks
  and arena replacement. We compared pre-rename artifacts and fresh builds for
  all 83 levels in 58 valid packs. The three negative packs still failed as
  expected. Re-evaluating copies of the 12 study checkpoints with the combined
  code reproduced all 36 reports after allowing for the added family hashes
  and local file paths. This used the original training runs.

## Handoff

At the 16 December stop, [#212](https://github.com/tachyon-beep/hamlet/pull/212)
was the last merge. Its PR passed 14,940 tests with 286 skips, plus lint and
configuration validation.

The rest of A43 landed through [#214](https://github.com/tachyon-beep/hamlet/pull/214),
which closes #101, #160 and #162. An independent review compared the compiled packs
before and after the change. Every pack and level hash was unchanged, and the artifacts
differed only in their provenance fields. HEAD still decodes an artifact written by the
release. The review fixes removed one unused property and recorded the removed v2.1 names
and the changed stage-1 message in the CHANGELOG. On the CPU candidate:

- Compiler CLI: 61 packs. 58 valid packs cover 83 levels, and the three negative fixtures fail as expected.
- ruff, black, mypy, the defaults lint at its 262 ceiling and `git diff --check` are all clean.
- 14,945 tests passed with 286 skips.
- The seven process-isolated parent-custody cases each passed in a fresh process
  with a verified receipt.

[#215](https://github.com/tachyon-beep/hamlet/pull/215) then landed the launch
overrides (#89), the aliased item types report and the item identity design (#135),
the required-field report prototype (#159) and the first two teaching-quality steps
(#213). It closes #89 and #159. With a seed override, a level's `run_hash` and its
checkpoints' seed take the values of a pack that declares that seed. No schema, format
or other hash moved. On the CPU candidate, 15,056 tests passed with 286 skips, the
gates above were clean and the seven process-isolated cases passed.

The cloud handoff covered CPU only. The landing gate includes both CUDA
partitions and the README quick start on CUDA and CPU. The separate teaching
study below retained its original CPU protocol.

## Decisions after the learning study

The [16 December decisions](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026)
allow step B to start. A44–A46 cover groups, the agent axis inside each world
and contention. The 0.2.1 tree includes A44 and retains one agent per world.

**Teaching-level quality is a separate open investigation, [#213](https://github.com/tachyon-beep/hamlet/issues/213).**
The first step is done and written up in
[the probe](../../docs/experiments/teaching-quality-213.md). A hand-authored
strategy that reads only the observation reached the step cap on every matched
start on L0_5 and L1, where waiting ends at step 99. The levels reward the
strategy, so they stay as they are for the next step. A [second step](../../docs/experiments/teaching-quality-213-representation.md)
fitted the declared network to the strategy's actions with supervised labels.
No run met its declared rule. With money as declared, the fitted network still
went to the bed, slept at low energy and outlasted the 180-step mark in 33 to 40
of 40 held-out episodes per seed, so the observation and the network's capacity
do not explain policies that wait. Money at its declared scale did not change
the fitted network's action. The six [declared L0_5 runs](../../docs/experiments/teaching-quality-213-training.md#results)
completed on CPU. With slower exploration decay, recorded low-energy SLEEP
episodes rose from 14, 17 and 12 to 28, 32 and 16. Seed 44 fell short of
20, giving rule C. Each greedy policy waited throughout its fresh cohort.
The original levels remain the controls. This study does not settle why
the learner failed to retain the strategy.

## Groups, collections and the encoder

[A44](../../docs/design/a44-groups-and-capacity.md#72-steps) implements
schema 5, explicit group capacities, an optional group selector, traits and
a checked choice of encoder join. The [production comparison](../../docs/experiments/a44-encoder-join.md#p3-confirmation-on-the-integrated-compiler-and-networks)
supports the value-weighted member projection on seen slots. Both settings
keep the slot coordinates under decision 4(a).

The [20 December clarification](../../docs/architecture/OPEN_QUESTIONS.md#authorship-and-collections)
replaced the provisional fixed inventory with general collection members,
selection and object commands. See [the examples](../../examples/collections/README.md)
for two policies and a per-tick update, all supplied as editable YAML.
[Both migration routes](../../scripts/migration_0_2_1/README.md#recheck-the-shipped-migration)
reproduce 1,233 shipped YAML files. Against the schema 4 checkout, 58 valid
packs covering 83 levels matched on 1,848 sampled steps plus 130 steps in
six item traces. Three negative fixtures retained their expected diagnostics.
See [the issue review](ISSUE-REVIEW.md#fix-now) for the other priorities.
