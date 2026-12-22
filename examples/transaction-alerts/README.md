# When should a bank app interrupt you?

One agent sees a stream of synthetic bank transactions. It can raise an
alert or stay silent. Frequent alerts make the next interruption more
costly. There is no map, opponent, winner, leaderboard or declared ending.

This is an illustrative experiment using the current declaration schema. It uses invented
amounts. It reads no bank records and sends no notifications.

## Try it

Run these commands from the repository root.

```bash
pack=examples/transaction-alerts
uv run python -m townlet.universe validate "$pack"
uv run python -m townlet.universe check "$pack" --level L0 --ticks 200 --seed 42
```

The compiler lists three action slots. Only `ALERT` and `SILENT` are
available. The substrate also reserves `INTERACT`, which the check flags
as never legal because this experiment has no interaction targets.

## Follow one decision

1. [The world](world.yaml) shows the current amount and the recipient's
   fatigue. The first amount is 60. Later amounts come from the seeded
   VFS expression `uniform(0.0, 100.0)`.
2. An alert adds 0.25 to fatigue. Silence subtracts 0.25. Fatigue stays
   between 0 and 1. The world remembers the amount just handled and draws
   the next amount from the same phase entry state.
3. [The reward function](learning.yaml) pays zero for silence.
   For an alert it pays `handled_amount / 100.0 - fatigue`, using fatigue
   **after** this decision. The first alert earns 0.60 − 0.25 = 0.35.
4. [The run](levels/L0/level.yaml) limits each episode to 32 transactions.
   Reaching the limit leaves the stream unresolved. The next episode starts
   with fresh state.

## Change what the agent values

In a copy of the pack, change only the alert reward in `learning.yaml`
to `handled_amount / 100.0 - 0.25 * fatigue`. Keep the same seed and
responses to isolate the effect. At transaction three, after three
alerts, that changed the payment from −0.4242 to +0.1383. The transaction
and fatigue stayed the same. Retraining can change later responses.

Try changing the cost of an interruption in the reward function and
then changing how quickly fatigue dissipates in the world. Which edit
changes what the next decision sees when the responses are fixed?

To retrain both policies, [try the seed 43 pair](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#try-the-seed-43-pair).
The [three-seed comparison](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#three-seeds-two-rewards)
shows why another training seed can give a different answer. To vary
the actions while holding incoming amounts fixed, see
[the same events with different actions](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#the-same-events-with-different-actions).
Compare [large transactions with alerts on large transactions](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#which-events-count).
Both counts work in VFS. Using either count to schedule a gradual reward
change and rescore past experience remains a [design target](../../docs/design/execution-and-training.md#a-reward-change-without-an-episode-ending).

## Record response 500 and choose when to stop

The supplied pack runs 32 responses to a `cap` with no named ending and
no score. For a longer experiment, change `level.episode.time_limit` to
600 in a copy. Add this entry to `variables.declarations` in `world.yaml`.
Each transaction uses one tick, so the successor tick counts responses.

```yaml
- id: turns
  type: int
  lifetime: episode
  expression: tick
  initial_value: 0
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
```

Add the following top-level declaration in the same file.

```yaml
terminals:
  conditions:
    - {id: five_hundred, when: "turns == 500"}
    - {id: rested, when: "turns >= 500 and fatigue <= 0.0"}
  stops: [rested]
```

Raise alerts only on responses 498–500. Response 500 records
`five_hundred` with fatigue 0.75. Three silent responses bring fatigue
to zero, so `rested` ends the episode on response 503. Change only
`stops` to `[five_hundred]` to end on 500. Both runs pay the same amount
for the alert at 500 because `alert_value` declares `eligibility: live`.
Use `stops: []` to keep both records and continue to the time limit.

## Read one fact in several ways

To add a bonus for the selected ending, leave `stops: [rested]` and
append the following entry to `drive.extrinsic` in `learning.yaml`.

```yaml
- {id: quiet_bonus, kind: terminal, terminal: rested, when: "true", value: "1.0", weight: "1.0"}
```

For a bonus independent of the stopping rule, replace that entry with
this one. It pays when the condition becomes true, including on the
stopping transition. It can pay again if the condition lapses and returns.

```yaml
- {id: quiet_bonus, kind: step, eligibility: live, when: "rose.rested", value: "1.0", weight: "1.0"}
```

With `stops: []` and more silent responses, `rose.rested` pays once
at 503. Changing `when` to `"event.rested"` pays on 503 and 504.
A [measure](../../docs/config-schemas/measures.md) can read the same
fact or select only worlds ending at `selected.rested` when it is a stop.

## Remember an earlier reading

To store the [answer at an earlier phase](../../docs/design/authoring-from-primitives.md#reuse-a-named-predicate-or-save-its-answer),
declare an agent Boolean `saved_ready` with `initial_value: false`,
`expression: null`, episode lifetime and the same bounds and access as
`turns`. Add this write to `next_transaction`.

```yaml
- {variable_id: saved_ready, expression: "turns >= 500 and fatigue <= 0.0", composition: overwrite,
   condition: null, clamp: null, phase: null, priority: null, telemetry_label: null}
```

This uses the current phase's entry readings. The terminal phase reads
`turns` after its successor expression has committed. See
[why timing matters](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#the-rule-and-its-saved-answer).

The amounts and penalties are uncalibrated. All banking rules live in this pack.
