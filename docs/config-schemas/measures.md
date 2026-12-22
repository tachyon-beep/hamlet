# Declared episode measures

A measure reports a reading across selected worlds at an episode boundary. For example, a pack can report how often
agents reached a goal and how much fuel they had left. Agents never observe a measure.
A level can select one measure to track training progress and adjust
[learner curiosity](learner.md#annealing). The same measure moves a [practice plan](practice.md).
A [training candidate](candidate.md) can use any declared measure. Remaining measures are for reporting.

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
    select: "true"
    perspective: actor
    better: higher
  fuel_left:
    source: {variable: fuel, stat: final}
    aggregate: {over: worlds, by: mean}
    empty: null
    select: "true"
    perspective: actor
    better: higher
```

## Choose what to count

Give each measure a unique name. All six fields are required.

| Source | Sample from one selected world | Allowed `aggregate.by` |
| --- | --- | --- |
| `{terminal: goal, stat: rate}` | 1 when `goal` selected the stop, 0 otherwise | `mean` |
| `{variable: fuel, stat: final}` | Final global or agent scalar | `mean`, `min`, `max` |
| `{expression: "where(event.goal, 1.0, 0.0)", stat: final}` | Final numeric VFS expression | `mean`, `min`, `max` |
| `{episode: live_transitions, stat: final}` | Number of actions including the final one | `mean`, `min`, `max` |

- `select` is a boolean [VFS expression](expressions.md). Write `"true"`
  for every eligible world. A false filter excludes the reading entirely,
  including its expression's domain checks for that world.
- `perspective` names whose question this is, such as `worker` or `bank`.
  It is a reporting label. The author supplies the calculation for each
  perspective. It grants no access to another world.
- `aggregate.over` is `worlds`. Each included world counts once, including
  a world whose own last action came earlier than the rest.
- `empty` supplies a finite number or `null` when there are no samples.
  A discarded batch publishes no result.
- `better` is `higher`, `lower` or `null`. Use `null` for an unranked reading.
  The preferred direction does not change a sampled value.

Both expressions can refer to the committed state and [event facts](terminals.md).
Read `event.goal` for a match, `rose.goal` for a rising edge and
`selected.goal` for an actual stop. A terminal rate requires an ID in
`terminals.stops`. A report-only match can contribute through an expression.
A fresh random draw is unavailable here. To reuse a draw, capture it in a
[declared variable](variables.md) and read that value.

A terminal reached on the last allowed action wins over the cap. Either
ending supplies a potential sample. A budget or shutdown cut leaves that
unfinished world out of the denominator. A fault cannot publish the failed
work. The old `outcome` source and a missing filter or perspective are
refused.

### A duration conditional on saving

Add this reading to [Schoolyard](../../openspec/recovery/examples/schoolyard/world.yaml)
under `measures`. Keep the existing `saved` rate and `ticks` mean.

```yaml
# doc-guard: skip
saver_duration:
  source: {episode: live_transitions, stat: final}
  select: "selected.saved_up"
  perspective: worker
  aggregate: {over: worlds, by: mean}
  better: lower
  empty: null
```

If one worker saves on turn 10, another reaches the cap at 50 and a
third is cut short, `saved` reports 1/2 and `ticks` reports 30. Both have
two samples and one exclusion. `saver_duration` is 10 with one sample and
two exclusions. With no savers it is `null` with zero samples. Add a
descriptive health reading with `source: {variable: health, stat: final}`,
`select: "true"` and `better: null`.

## Measure progress

Set `level.progress_measure` to a directed measure name or explicit `null`.
A neutral reading is valid for reporting and refused for this selection.
The clock receives only real selected samples. A numeric `empty` never
advances it. Choose `goal_rate` in the first example for 1 on `goal` and
0 on a different stop or the cap. Choosing duration would count the same
number of actions for two equally long episodes, regardless of stop.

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
| `measure_declarations` | The effective named mapping, including filter, perspective, direction and empty value |
| `lanes[].measures` | Samples keyed by measure name alongside each world's id, episode sequence and terminal |
| `measures` | One `{value, samples, excluded}` result per measure |

The live registry and TensorBoard's `Owned/Batch` text carry that same receipt.
TensorBoard plots each numeric result under `Measures/<name>` and skips nulls.
The selected progress measure and its declaration are part of the level's
resume identity. Other measure edits change only the reporting identity.
Earlier receipts keep their own declarations. Rewind removes later
scores with their episodes. Compare hashes before interpreting a chart that
spans a change.

[Policy evaluation](evaluation.md#declared-measures) uses the same sources and
aggregation for each episode. It adds no rolling window across episodes.

[Recordings](../manual/REPLAY_USAGE.md) and the viewer carry the world’s
sample and the aggregate alongside each declaration. The recorded
`world_count` must equal `samples` plus `excluded` for each measure.
The reader checks duration and terminal readings against the recorded
ending and final variable readings against available state columns. An excluded lane
has a `null` reading. A zero sample is a real numeric value. Compare
qualified pairs using only worlds included on both sides.
