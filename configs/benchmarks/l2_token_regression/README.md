# L2 token regression templates

`scripts/l2_token_regression.py` trains one token-network cell on `default_curriculum`
`L2_partial_observability` and compares its greedy survival against the reference L2 baseline.

**The accept or reject verdict is historical.** The baseline (98.99 steps, with a threshold of 79.19) and the
step budgets were measured on the old raster observations, before the token observations and the
rebuilt engine. The threshold also cannot tell a brain that learned from one that ignores what it sees: always
waiting survives 99.00 steps. The [vision](../../../docs/vision.md#what-has-been-demonstrated) records the
measurements. The training, evaluation and curve commands still work, so you can use them to run a cell.
To test whether the current engine learns, use the [learning check](../../../scripts/learning_check/PROTOCOL.md).
To compare two checkpoints, use [compare_runs.py](../../../docs/config-schemas/comparison.md).

Each cell installs one complete brain from `brain_templates/` into the level. A recurrent cell
also installs `learner_templates/token_recurrent.yaml`, because a recurrent brain needs
sequential replay and the pack's learner is flat. The harness refuses a recurrent cell that has
no learner template; it never falls back to the flat learner. It synthesizes nothing.

Schema 5 makes the item join explicit. All four templates use `item_join: coordinates`
to retain the original coordinate binding. This edit changes the template digests.
Use a fresh run root when switching schema versions.

## Template changes that break comparison

For a given cell, results from before one of these changes are not comparable with results
after it.

- **The recurrent cells (`token_recurrent_mean`, `token_recurrent_attention`) gained their
  learner template.** They had not compiled since the replay buffer kind became declared
  (2026-12-05): their brain was installed over the flat learner, and that refuses as
  `REPLAY_KIND_INCOMPATIBLE`. They have no earlier results to compare against.
- **Every cell reads each declaration by its own learned embedding.** The four templates declare
  `slot_identity: learned` and an interaction-MLP row encoder (`hidden_width: 128`), each keeping
  its aggregator and memory. The hidden width is a choice, not a measured value: 128 matches
  the templates' `token_embed_dim` and head width, so the row encoder's hidden layer is no
  narrower than what it feeds. No other width was tried. L2's meters are declared alike, so the earlier linear row encoder
  under `slot_identity: none` could not tell them apart: the feedforward cells refused at compile,
  and a recurrent cell could tell them apart only from how they change over time. Every cell's
  parameters, initialization and results change.
