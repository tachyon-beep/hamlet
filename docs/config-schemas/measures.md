# Declared episode measures

A measure scores a completed batch episode. For example, a pack can report how often
agents reached a goal and how much fuel they had left. The [drive](drive.md) still
determines reward. Agents never observe a measure, and scoring changes neither the
world nor the learner.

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
An edit changes the declaration hash independently of the checkpoint resume
identity. Earlier receipts keep their own declarations. Rewind removes later
scores with their episodes. Compare hashes before interpreting a chart that
spans a change.

[Policy evaluation](evaluation.md#declared-measures) uses the same sources and
aggregation for each episode. It adds no rolling window across episodes.
Neither curriculum progress nor curiosity annealing consumes these scores yet.
