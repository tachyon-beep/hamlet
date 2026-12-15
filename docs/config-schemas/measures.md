# Declared episode measures

A measure scores a completed batch episode. For example, a pack can report how often
agents reached a goal and how much fuel they had left. Agents never observe a measure.
A level can select one measure to track training progress and adjust
[learner curiosity](learner.md#annealing). Remaining measures are for reporting.

The optional `measures:` declaration is a user setting. A pack declaration applies
to each level without its own declaration. A level replaces the whole mapping.
Write `measures: {}` at a level to opt out of all inherited measures. A pack with
no declaration has no measures.

## Try the example

The [example declaration](examples/terminal_goal/measures.yaml) works with
[terminal_goal](../../configs/test/terminal_goal). Run these commands from the
repository root to check a copy of the pack.

```bash
pack=$(mktemp -d)
cp -R configs/test/terminal_goal/. "$pack/"
cp docs/config-schemas/examples/terminal_goal/measures.yaml "$pack/"
python -m townlet.universe check "$pack" --level L0_goal --ticks 8 --seed 7
```

```yaml
measures:
  goal_rate:
    source: {terminal: goal, stat: rate}
    aggregate: {over: worlds, by: mean}
    empty: null
    better: higher
  fuel_left:
    source: {variable: fuel, stat: final}
    aggregate: {over: worlds, by: mean}
    empty: null
    better: higher
```

`check` validates every level's effective declaration. For the selected level it
also prints the last complete episode's values on one seeded trajectory. If the
sample ends before an episode finishes, `check` reports that the declaration
validated and leaves the episode unscored.

## Choose what to count

Every entry needs a unique identifier matching `[A-Za-z_][A-Za-z0-9_]*` and all
four fields shown above. Choose one source per entry.

| Source | One world's sample | Allowed `aggregate.by` |
| --- | --- | --- |
| `{terminal: goal, stat: rate}` | 1 if `goal` was the winning terminal, 0 otherwise | `mean` |
| `{outcome: success, stat: rate}` | 1 if the winning terminal declared `success`, 0 otherwise. Choose `failure` to count losses. | `mean` |
| `{episode: live_transitions, stat: final}` | Number of live steps, including the ending step | `mean`, `min`, `max` |
| `{variable: fuel, stat: final}` | The raw scalar at that world's last live step, before observation normalization | `mean`, `min`, `max` |

A named terminal or outcome must occur in the level's [terminal declarations](terminals.md).
Only the winner counts if several conditions fire on one step. A terminal that wins
on the last allowed step still counts. A world reaching the time cap without a
winner contributes zero to both success and failure rates and supplies its final
variable reading.

A variable must be a declared [global or agent scalar](variables.md). A stored
scalar and one computed by an expression both work, even when hidden from the
agent. To score a formula, declare it once as an expression variable and name that
variable. Scoring reads the stored result, so an early finisher keeps its own
last value while other worlds continue. Nothing evaluates the expression twice.

- Set `aggregate.over` to `worlds`. Each completed episode produces one result
  across its eligible worlds. Each world has equal weight regardless of duration.
- Set `empty` to a finite number or `null`. Budget, checkpoint and shutdown cuts
  contribute `null` per world and leave the denominator unchanged. If all worlds
  were cut in a committed batch, the result is `empty` with zero samples. An
  uncommitted or discarded batch publishes no measure.
- Set `better` to `higher` or `lower` to record which direction indicates improvement.
  This describes the result and never changes its sign.

Suppose one world reaches the goal with one unit of fuel and a second runs
out. The example reports 0.5 for both measures, with two samples each. If a
budget cut interrupts the second world before it finishes, both results are 1
with one sample each.

## Measure progress

Set `level.progress_measure` to a measure name or explicit `null`. A name
selects the per-world values that drive the curriculum clock. Only
`learner.intrinsic.strategy: adaptive_rnd` requires a name. With `null` the
clock has no progress samples, though the run still records outcomes.

To track success, include these fields in the corresponding declarations.

```yaml
# doc-guard: skip
level:
  progress_measure: goals
measures:
  goals:
    source: {outcome: success, stat: rate}
    aggregate: {over: worlds, by: mean}
    better: higher
    empty: null
```

A world that reaches the goal in three transitions scores 1. Failure in
three transitions scores 0. A time cap with no winner also scores 0.
A cut contributes no sample, even if the batch declares a numeric `empty`.
For a task where lasting longer is the objective, choose
`{episode: live_transitions, stat: final}` and `better: higher` instead.
The same three-transition success and failure both score 3 under that rule.

The clock records the world's latest value, total and sample count.
`learning_progress` is the improvement from its previous eligible sample,
with a positive change for a decrease on a lower-is-better measure.
[Adaptive RND](learner.md#annealing) uses the same individual scores.
`aggregate.by` controls the reported batch result. It never replaces the
individual samples in the clock or the annealing window.

## Read the results

Training records the following fields in the same receipt as the world outcomes.
Read the JSON value from the metrics database's `system_state` table. Batch
numbers start at zero.

```sql
SELECT value
FROM system_state
WHERE key = 'townlet.owned-batch:0';
```

| Field | Meaning |
| --- | --- |
| `measures_hash` | Identity of the selected declaration |
| `measure_declarations` | The effective named mapping, including direction and empty values |
| `lanes[].measures` | Samples keyed by measure name alongside each world's id, episode sequence and terminal |
| `measures` | One `{value, samples}` result per measure |

The live registry and TensorBoard's `Owned/Batch` text carry that same receipt.
TensorBoard plots each numeric result under `Measures/<name>` and skips nulls.
The selected progress measure and its declaration are part of the level's
resume identity. Other measure edits change only the reporting identity.
Earlier receipts keep their own declarations. Rewind removes later
scores with their episodes. Compare hashes before interpreting a chart that
spans a change.

[Policy evaluation](evaluation.md#declared-measures) uses the same sources and
aggregation for each episode. It adds no rolling window across episodes.
