# 0.2.1 release integration

The integration branch is `codex/0.2.1-schema`, based on `release-0.2.1` at
`1fda9994b73`. This includes the urgent fixes and the terminal outcome report (#196).
The eight tracks share one migration. The [changelog](../../CHANGELOG.md) lists the breaks.

## Tracks in this integration

| Track | Change | Evidence required before integration |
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
- **T6 (#206)** gives item types and item variables the same [profile reference](../../docs/config-schemas/items.md#vfs-profile-mapping).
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
were unchanged. This tests the comparison machinery. The learning check will
measure policy quality after the schema freezes.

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
separately. The remaining skip concerns integer indices, covered by A33.
On the corrected commit, PR #206 passed the CPU workflow (14,429 passed,
281 skipped), lint and configuration validation.

The [13 December rulings](../../docs/architecture/OPEN_QUESTIONS.md#release-021-decisions)
now live in the decision register. The five [triage records](issue-triage/)
are preserved here. The obsolete triage branch was retired after comparison.
Authored JSON under planning, documentation, tests and packs is visible to Git.
Generated database sidecars and example reports stay ignored.

The schema reaches `release-0.2.1` in a single merge. Track the 18 issues
above against that merge. The [release order](NEXT-STEPS.md#c-capability-gaps-in-the-order-that-unblocks-the-most)
allows the held-out learning study and reference comparisons to run in parallel
afterward. Q1 follows the learning results.
