# Try Schoolyard with one worker

This is an editable experiment draft. Can the worker save 100
before collapsing? Try changing the job's pay while keeping the worker's
reward and the question you are measuring fixed.

From the repository root, run

```bash
pack=examples/schoolyard
uv run python -m townlet.universe validate "$pack"
uv run python -m townlet.universe check "$pack" --level L0 --ticks 200 --seed 42
```

The first command checks the declarations. The second samples play and
reports suspicious results. In the review sample, the worker never saved
100. A directed walk reached the job in two moves and ten shifts paid
100. A short sample can miss a reachable ending.

## Change one thing

1. Copy this directory to a separate location outside the original pack.
   Point `pack` at your copy. Hamlet discovers nested YAML files.
2. In [world.yaml](world.yaml), change `money + 10.0` to `money + 5.0`
   in Job. Keep the threshold at 100. Run both commands again.
3. A worker now needs twenty paid shifts. Check whether the worker can
   still get there without resting. This arithmetic says nothing about
   which strategy a trained policy will discover.

| File | What the author controls |
| --- | --- |
| [groups.yaml](groups.yaml) | The worker's initial health, money, tiredness, bounds and visibility |
| [world.yaml](world.yaml) | How a [move](../../docs/config-schemas/movement.md) becomes travel, work, rest, fatigue, endings, the two measures and starting [execution limits](../../docs/config-schemas/effects.md#execution-limits) |
| [learning.yaml](learning.yaml) | Payment to the learner, brain, training and evaluation settings |
| [levels/L0/level.yaml](levels/L0/level.yaml) | The board, placement, time limit, progress measure and training run |

The worker earns money in the world. The brain receives +1 for saving
up or −1 for collapsing. The report counts how often the worker saved
up and the mean duration of eligible episodes. A quick collapse shortens
that mean. Only `saved` is selected for progress.

Try changing only `collapsed_pay.value` in `learning.yaml` to `"1.0"`.
The same walk still records `collapsed` with the same `saved` and `ticks`
readings. This change reverses the payment to the brain. Both stop IDs
are factual labels. For a descriptive reading with no ranking, set
`ticks.better: null`. Keep a direction on `saved` because it drives progress.
See the [design decisions](../../docs/design/worlds.md) and the
[observed runs](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#one-worker-from-declarations-to-training).
This draft has no balance or teaching claim. Increasing `worlds` creates
independent copies. The [second worker](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/GAP_ANALYSIS.md#the-second-worker)
needs a different capability.

## Turn in place

Use a fresh copy. This variation lets a worker face left or right and
reports whether Job and Bed are ahead within two steps. It exercises
part of the [camera design](../../docs/design/visualisation.md#give-an-agent-eyes)
using existing primitives. It produces no image.

1. In `levels/L0/level.yaml` set `level.active_vision` to `partial`,
   `level.vision_range` to `0.8` and `level.enabled_actions.custom` to
   `[TURN]`. Replace the following entries under `arena`.

```yaml
placement:
  resample: every_episode
  affordances:
    Job: {type: fixed, at: [4, 2]}
    Bed: {type: fixed, at: [0, 2]}
spawn: {type: fixed, at: [2, 2]}
```

2. Append the following entries to the agent’s `members` in `groups.yaml`.
   Copy `detect_Job` once and change both occurrences of `Job` in the
   copy to `Bed`.

```yaml
- id: facing
  type: scalar
  lifetime: episode
  initial_value: 1.0
  bounds: [-1.0, 1.0]
  expression: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
- id: detect_Job
  type: scalar
  lifetime: tick
  initial_value: 0.0
  bounds: null
  expression: 'where(in_range("Job", 2.0) and facing * gather(direction_to_affordance("Job"), 0) > 0.0, 1.0, 0.0)'
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: [agent]
  semantic_type: custom
  normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}
```

3. Replace the top-level `actions` declaration in `world.yaml`.

```yaml
actions:
  version: "1.0"
  labels: {preset: gaming}
  custom_actions:
    - name: TURN
      description: Reverse facing
      when: "true"
      source_affordance: null
      commands: []
      writes:
        - {variable_id: facing, expression: "-facing", composition: overwrite,
           phase: after_interactions, condition: null, priority: 0, clamp: null, telemetry_label: turn}
```

Validate the copy and run the sampled check above. The sampler may
move first. In the [directed check](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/visualisation-gap-analysis.md#turn-in-place),
two successive turns swapped the readings and then restored them.
The ordinary target observations still showed both objects. To test
the wall case, set `arena.blocked` to `[[3, 2]]` and
`arena.max_structure_regions` to `1`. The same readings persist.
Movement blocking and visibility need separate rules.

Both versions passed validation and the 200-tick check. The wall adds
a structure token, so the worker’s full inputs differ even though these
two readings agree. The check also warned that rounding near zero health
could delay collapse by one tick. That warning concerns the original
fatigue and health rules.
