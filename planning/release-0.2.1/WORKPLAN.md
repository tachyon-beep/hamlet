# 0.2.1 schema integration

The integration branch is `codex/0.2.1-schema`, based on `release-0.2.1` at
`1fda9994b73`. This includes the urgent fixes and the terminal outcome report (#196).
Keep the release branch usable while the schema changes are reviewed together.

## First two tracks

| Track | Change | Evidence required before integration |
| --- | --- | --- |
| T7 — Level settings | Replace the level-scoped curriculum declaration with one required `level` declaration per level. Keep the curriculum clock separate. Move clock and vision settings with their resume checks. Resolve #150 with `enabled_actions: {custom: []}`. | Migrate all 80 level files. Check action IDs, item and substrate masks, typo diagnostics, clock references, vision, declaration scope, telemetry and resume. Reject the old wrapper and null actions. |
| T4 — Network and tokens | Require Q-head activation, layer normalization and dropout. Publish one structure token per blocked region with an explicit grid cap. Give items their own slot alongside the holder slot. | Verify the actual forward path, invalid configurations, hash changes and transfer. Exercise connected walls, cap refusal, partial vision, ground and held item joins on CPU and CUDA. Check all packs share the token schema. |

## Integration record

- **T7 (#199)** moved 80 declarations to `level.yaml`. Issue #150 stays open until
  the complete schema reaches the release branch.
- **T4 (#198)** migrated 56 Q heads and 67 grid arenas. The new token encoding is
  `token-2.1` across all 77 compilable levels. A 900-cell wall produced one token.
  Tests covered visible geometry at wrapped boundaries, cap refusal and ground
  and held item joins on CPU and CUDA.
- **Q2 (#197)** kept the [float32 timing decision](../../docs/architecture/OPEN_QUESTIONS.md#15-dec-2026).
  Starting from 1.0 and draining 0.01, CPU and CUDA reached zero on tick 101.
  The checker warned once at tick 100. An exactly representable control was quiet.

The [shared migrator](../../scripts/README.md#migrate-020-packs-to-the-021-integration-schema)
reproduced all 1,104 YAML files from the release inputs. A second pass made no changes.
The compiler checked 55 packs, including three expected failures. On the other 52 packs,
231 sampled steps across all 77 levels matched the original action IDs, masks, rewards
and terminal results. Old compiled artifacts requested a rebuild. All three checkpoint
loading modes refused the old format and requested retraining.

The integration branch uses declaration schema `4.0.0`, compiled schema `1.94`,
checkpoint format `36`, effective telemetry v6 and TensorBoard HParams v6. Keep those
versions for the remaining tracks. Extend the [changelog](../../CHANGELOG.md)
and the same migration as each track lands.

## Remaining dependencies

Follow [the release order](NEXT-STEPS.md#c-capability-gaps-in-the-order-that-unblocks-the-most)
and the [activity checks](ACTIVITIES.md). T1 changes expressions and derives the run
roster. T2 adds declared measures. Together they unblock T3 (held-out worlds and
baselines). T8 needs T2 and T7 for the measured clock and learner-owned curiosity.
T5 removes hidden defaults and unused fields, and T6 consolidates names. Both must
contribute to the same migration before the schema freezes.

Keep one version change per affected format across the entire integration branch.
Before the single merge into `release-0.2.1`, rerun the migration from the release
inputs, validate shipped packs, check the changelog, verify old-format refusals and
run the complete tests, lint and config workflows. Close linked issues when the work
reaches the release branch. A track merge alone leaves those issues open.
Run the learning check and reference comparisons only on the final schema.
