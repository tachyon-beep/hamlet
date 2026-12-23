# Practice

A `practice` plan moves one learner between declared stages, forward and back, on
evidence from its own training. A stage changes world settings that you choose. The
rules, the action vocabulary, the brain and its inputs stay as declared.

The plan is optional. Without one a level has a single stage, 0, and trains as before.
A pack declaration applies to each level without its own. A level replaces the whole plan.

## Try the example

[practice_counters](../../configs/test/practice_counters) has one worker, a near counter
and a far counter. The plan opens one counter at a time.

```bash
uv run python -m townlet.universe validate configs/test/practice_counters
uv run python -m townlet.universe compile configs/test/practice_counters
uv run python -m townlet.universe inspect configs/test/practice_counters --level L0_counters
```

`inspect` reads the compiled artifact, so compile first. It says which stage opens what, lists every condition and names each reader of a
setting.

```yaml
practice:
  initial: near
  stages:
    - {name: near, set: {open_counter: 0}}
    - {name: far, set: {open_counter: 1}}
  window: {size: 10, on_change: clear}
  transitions:
    - {from: near, to: far, order: 1, when: "window_count == 10 and window_sum >= 8.0"}
    - {from: far, to: near, order: 1, when: "window_count == 10 and window_sum <= 3.0"}
  replay:
    eligible: "true"
    priority: null
    keep_reward_scale: null
```

Every field is required. Write `null` only where this page allows it.

## Stages and settings

A stage has a `name` and a `set` mapping. Every stage sets the same names. Each name is a
[variable](variables.md) with these properties:

- `global` scope and type `int`, `bool` or `scalar`
- `lifetime: episode`
- `expression: null`
- `writable_by: [engine]`

Each value must fit the variable's type and bounds. Read the setting wherever a world
expression is allowed. In the example each counter's `available_when` compares it with a number.

One stage covers every world of a batch. Its settings are written when an episode resets,
before the first mask, observation, item or formula reads them, and hold until the episode
ends. The layout is placed earlier and never depends on the stage. Nothing in the world may
write a setting. The compiler refuses a write from an action, rule, affordance, item, effect
or sample at that write.

Vision, exposure, clocks, geometry and capacities are fixed when the pack compiles. They
take literal values, so a stage cannot change them. The refusal shows the path from the
setting through each formula to the field. A fixed formula can read a setting, and an
observation can publish that formula. The example shows the worker which counter is open this way.

## Evidence and transitions

A plan needs a non-null [`level.progress_measure`](measures.md#measure-progress). Its
eligible samples enter the window one per world in roster order. A cut or excluded world
adds none. `window.size` caps the samples held. `on_change` is `clear` or `keep` and says
what a change of stage does to them.

The stage can change only when a batch is accepted, and the change applies from the next
batch. A batch that adds no sample changes nothing. Of the transitions leaving the current
stage, the lowest `order` whose `when` holds wins. If none holds the stage stays.

A `when` reads only these names:

| Name | Type | Meaning |
| --- | --- | --- |
| `stage` | int | Position of the current stage in `stages`, from 0 |
| `window_count` | int | Samples in the window |
| `window_sum` | float | Their sum |
| `batches_at_stage` | int | Accepted batches since entering the stage |
| `samples_at_stage` | int | Eligible samples since entering the stage |

The compiler refuses an unknown stage, a transition to its own stage, a stage that no
transition can reach, a repeated name and two transitions from one stage with the same order.

It warns with `PRACTICE_CONDITION_NEVER_HOLDS` when a condition is false for every count that the window size,
the worlds and the declared episodes allow. An example is `window_count == 10` with `size: 5`. Any value of
`window_sum` counts as possible. No warning does not prove that a transition can happen. A launch checks again
with the episodes it will play in all, so a longer run can clear the warning.

## Replay after a change

The learner keeps its earlier examples. The `replay` rules decide what a change of stage
does to them. Stages here are positions in `stages`, from 0.

| Field | Result | Reads | Null |
| --- | --- | --- | --- |
| `eligible` | bool | `collected_stage`, `active_stage` | Never |
| `priority` | float | `priority`, `max_priority`, `collected_stage`, `active_stage` | Exactly when [`learner.replay`](learner.md) has no priorities |
| `keep_reward_scale` | bool | `previous_stage`, `active_stage` | Exactly when `learner.reward_transform` is not `running_scale` |

Write `"true"` to practise on every example and
`"collected_stage == active_stage"` to practise only on the active stage's own.
An ineligible example stays in the buffer and can be used again after a retreat, if it has
not been overwritten. Write `priority: "priority"` to keep priorities and
`priority: "max_priority"` to raise them all. Every result must be a positive finite number. If one
is not, the run stops with an error at that change.

Rules over training records use double precision. Functions listed as float32 in the
[expression reference](expressions.md) keep that precision.

## Pay, curiosity and movement after a change

A reward term, the curiosity weight or a movement function can read a setting, directly or through a formula or
[function](functions.md). Its value then changes at once with the stage. The compiler and the launch warn with
`PRACTICE_CHANGES_OUTCOME`, show the path and let the experiment run. A setting that only opens targets or feeds
an observation gets no such warning.

- Examples already in replay keep their original payments and results.
- If `replay.eligible` admits both stages, one sampled batch can mix old and new payments. Write
  `"collected_stage == active_stage"` to keep them apart.
- There is no ramp, and no old payment is recalculated. [Scheduled reward changes](../architecture/CAC.md#scheduled-reward-changes)
  describes the planned form.

A change of stage does not reset exploration:

- Epsilon keeps its value and its decay for each completed batch.
- [Curiosity](learner.md#curiosity) keeps its predictor and its runtime weight.
- [Annealing](learner.md#annealing) keeps its own window, whatever `window.on_change` says. Samples from both
  stages can fill it. The weight only falls, so curiosity that reached `min_weight` on an easy stage stays there
  on the next. Set `min_weight` for the hardest stage.

## After a restart

Every checkpoint holds the active stage, the window and the counts as they stood after its last
accepted batch. The replay buffer holds the stage that collected each example. A run continues
from its latest save, or from an older one with
[`--rewind-to-sequence`](../manual/UNIFIED_SERVER_USAGE.md#resume-or-rewind). It then practises the saved
stage, and any batch after that save is played and decided again. The replay rules do not run
again for a change that the save already contains.

The viewer plays a loaded save on the stage it holds, and a fresh policy on `initial`. An operator
sees the stage's name with every decision. A participant does not.

## What each batch records

The metrics database keeps one receipt for each accepted batch, in `system_state` under
`townlet.owned-batch:N` for batch `N`. Its `practice` entry is null without a plan. Otherwise it holds

| Field | Meaning |
| --- | --- |
| `learner` | The level that trained |
| `stage`, `next_stage` | The stage this batch practised, and the one the next batch practises |
| `outcome` | `changed`, `hold`, or `no_samples` when the batch added none |
| `rule` | The `order`, `when` and file location of the transition that applied, else null |
| `measure` | The progress measure behind the samples |
| `samples_added` | Eligible samples from this batch |
| `window_count`, `window_sum` | The window the rules read, before a change could clear it |
| `batches_at_stage`, `samples_at_stage` | The counts the rules read, including this batch |

A [candidate](candidate.md#what-each-batch-records) is scored first, on the stage the batch practised.

## Identity

`practice_hash` stamps the plan. It gates resume, so a changed condition cannot continue an
old run. Listing the same transitions in another sequence counts as a change too. [Evaluation](evaluation.md) needs an explicit stage name on a level with a plan and
records it. `check` samples only the `initial` stage and says so.

To keep a model chosen from training results, declare a [candidate](candidate.md).
