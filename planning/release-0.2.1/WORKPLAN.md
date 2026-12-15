# 0.2.1 schema integration

The integration branch is `codex/0.2.1-schema`, based on `release-0.2.1` at
`1fda9994b73`. This includes the urgent fixes and the terminal outcome report (#196).
Keep the release branch usable while the schema changes are reviewed together.

## First two tracks

| Track | Change | Evidence required before integration |
| --- | --- | --- |
| T7 — Level settings | Replace the level-scoped curriculum declaration with one required `level` declaration per level. Keep the curriculum clock separate. Move clock and vision settings with their resume checks. Resolve #150 with `enabled_actions: {custom: []}`. | Migrate all 80 level files. Check action IDs, item and substrate masks, typo diagnostics, clock references, vision, declaration scope, telemetry and resume. Reject the old wrapper and null actions. |
| T4 — Network and tokens | Require Q-head activation, layer normalization and dropout. Publish one structure token per blocked region with an explicit grid cap. Give items their own slot alongside the holder slot. | Verify the actual forward path, invalid configurations, hash changes and transfer. Exercise connected walls, cap refusal, partial vision, ground and held item joins on CPU and CUDA. Check all packs share the token schema. |

Develop these tracks in parallel. Review each against the same starting point, then check
the combined result. Each track contributes a step to one migration tool. Run it against
a clean copy of the starting packs, compare with the integrated declarations, then run it
again to catch repeated edits. Keep the old input intact. Old compiled artifacts must
request a rebuild and old checkpoints must request retraining.

The [float32 decision](../../docs/architecture/OPEN_QUESTIONS.md#15-dec-2026)
permits the existing timing. Verify the `check` warning on a decimal drain and an
exactly representable control. The simulation and training paths keep the same predicates.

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
