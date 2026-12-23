# Encoder join experiments (A44)

These scripts ask whether a token-set brain can bind an item's changing value to that item, and how well
`flat_mlp` reads an item's group. They produced the evidence for two pages:

- [Can a token-set brain bind a changing scalar to its item?](../../docs/experiments/a44-encoder-join.md) has the
  protocol, the results and the commands for `measure.py` and `confirm_flat.py`.
- [Groups and capacity](../../docs/design/a44-groups-and-capacity.md#62-pre-measurement-run-for-this-plan) has the
  earlier runs on reset observations and the commands for the other scripts.

This is a study record. Its recorded outputs are kept [at an earlier revision](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/a44_encoder_join/results).
`results/` holds the two files that `measure.py` and a test read, so do not edit or overwrite them. If you
run a study again, write the output to an unused directory outside the checkout.

All recorded results are **CPU-only**. Every fit is supervised regression on observations. Nothing here trains a policy.

## Files

| File | Role |
| --- | --- |
| `measure.py` | Runs the primary, redesign and production fits on observations from real environment steps. |
| `rollout.py` | Builds the packs and collects those observations and labels. |
| `join.py` | The experimental encoder joins. |
| `confirm_flat.py` | Reads four real item groups through the production `flat_mlp` input path. |
| `encoder_join_train.py` | Trains one join job on reset observations. |
| `flat_types_train.py` | Trains one `flat_mlp` job for each way of publishing an item's group. |
| `flat_spread_train.py` | Trains one `flat_mlp` job with items in the lowest rows or in random rows. |
| `merge_shards.py` | Merges the data shards that the reset-observation jobs read. |
| `flat_report.py`, `seed_table.py` | Tabulate a directory of jobs. |
| `pack_census.py` | Counts items, groups, members and row widths over the shipped packs. |
| `artifacts.py` | Checks the inputs and writes each job's result without overwriting another. |

The scripts import the pack builder, the sampler and the training loop from
[`item_identity_135/`](../item_identity_135/README.md), which imports `artifacts.py` and `merge_shards.py` from here.

## Results

| File | Produced by |
| --- | --- |
| `m1-primary.json`, `m1-redesign.json`, `p3-production.json` | `measure.py`, stages `primary`, `redesign` and `production` |
| `p3-flat.json` | `confirm_flat.py` |
| `encoder_join.txt`, `encoder_join_slot_lanes.txt` | `encoder_join_train.py` and the `state_train.py` control |
| `flat_types.txt`, `flat_spread.txt` | `flat_types_train.py` and `flat_spread_train.py` |
| `pack_census.txt` | `pack_census.py`, before the packs declared groups |

The `.txt` results come from the tree before groups were declared. Current scripts build different packs, so to
reproduce those files use revision `b22e40ffb1`, as the design page says.
