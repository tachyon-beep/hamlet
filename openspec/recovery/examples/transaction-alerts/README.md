# When should a bank app interrupt you?

One agent sees a stream of synthetic bank transactions. It can raise an
alert or stay silent. Frequent alerts make the next interruption more
costly. There is no map, opponent, winner, leaderboard or declared ending.

This is an illustrative experiment for Hamlet 0.2.1. It uses invented
amounts. It reads no bank records and sends no notifications.

## Try it

With the project environment active, run these commands from the repository root.

```bash
pack=openspec/recovery/examples/transaction-alerts
python -m townlet.universe validate "$pack"
python -m townlet.universe check "$pack" --level L0 --ticks 200 --seed 42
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

To retrain both policies, [try the seed 43 pair](../../execution-gap-analysis.md#try-the-seed-43-pair).
The [three-seed comparison](../../execution-gap-analysis.md#three-seeds-two-rewards)
shows why another training seed can give a different answer. To vary
the actions while holding incoming amounts fixed, see
[the same events with different actions](../../execution-gap-analysis.md#the-same-events-with-different-actions).
Compare [large transactions with alerts on large transactions](../../execution-gap-analysis.md#which-events-count).
Both counts work in VFS. Using either count to schedule a gradual reward
change and rescore past experience remains a [design target](../../execution-review.md#a-reward-change-without-an-episode-ending).

## Try a stopping rule

For a sample of 500 responses, change `level.episode.time_limit` to
500 in a copy. That is a cutoff. For an authored ending, use a fresh
copy and make these edits.

1. Set the time limit to 600 so the experiment has room to keep going.
2. Add this entry to the agent's `members` in `world.yaml`.

```yaml
- id: turns
  type: scalar
  lifetime: episode
  expression: null
  initial_value: 0.0
  bounds: [0.0, 600.0]
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
```

3. Add this entry to the `writes` of `next_transaction`. Each response
   advances the counter once.

```yaml
- {variable_id: turns, expression: "1.0", composition: additive_delta,
   condition: null, clamp: null, phase: null, priority: null, telemetry_label: null}
```

4. Add a top-level declaration in `world.yaml`. The release requires
   the `outcome` label. Here it says only that the chosen condition fired.

```yaml
terminals:
  conditions:
    - {id: finished, when: "turns >= 500.0 and fatigue <= 0.0", outcome: success}
```

5. Add this second entry to `drive.extrinsic` in `learning.yaml`. The
   release skips ordinary step payments at a terminal, so repeat the
   alert calculation to keep the last payment consistent.

```yaml
- id: final_pay
  kind: terminal
  terminal: finished
  when: "alerted > 0.0"
  value: "handled_amount / 100.0 - fatigue"
```

For a fixed ending, change the predicate to `turns >= 500.0`. To sample
either version, point `pack` at the edited copy, validate again and
increase `--ticks` to 600. A sampled policy may never clear fatigue
before the limit. In the [controlled comparison](../../uac-gap-analysis.md#who-decides-when-to-stop)
only transactions 498–500 raised alerts.

## Use one condition for stopping and reward

Start from the dynamic ending above. To pay a bonus when `finished`
ends the episode, add this entry to `drive.extrinsic` beside `final_pay`.
It uses the selected ending directly. Change the ending condition in one
place and the bonus follows it.

```yaml
- {id: quiet_bonus, kind: terminal, terminal: finished, when: "true", value: "1.0"}
```

To reuse the condition even while play continues, give it a name.
Move the expression from the terminal into a new agent member in
`world.yaml` and set the terminal's `when` to `"ready"`.

```yaml
- id: ready
  type: bool
  lifetime: episode
  expression: "turns >= 500.0 and fatigue <= 0.0"
  initial_value: false
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
```

Now change only the terminal's `when` to `"turns >= 505.0"` and replace
the bonus with this step term. Leave the `ready` member as it is.

```yaml
- {id: quiet_bonus, kind: step, when: "ready", value: "1.0"}
```

That pays for each eligible step while ready. To pay only when readiness
begins, copy the `ready` member, name the copy `became_ready`, set its
expression to `"rising_edge(ready)"` and use `when: "became_ready"` in
the step term. If readiness lapses and returns, the bonus can fire again.
Compare [the payments on turns 503 and 504](../../uac-gap-analysis.md#one-condition-for-reward-and-stopping).

## Save the answer at a chosen point

Keep `ready` as the [named rule](../../design-review.md#reuse-a-named-predicate-or-save-its-answer).
To remember what it said earlier, copy its declaration in `members`,
change the copy's ID to `saved_ready` and set `expression: null` on
the copy. Keep its initial value `false`. Add this entry to the
`writes` of `next_transaction`.

```yaml
- {variable_id: saved_ready, expression: "ready", composition: overwrite,
   condition: null, clamp: null, phase: null, priority: null, telemetry_label: null}
```

This samples the condition **before** the counter increment in the
same phase. To sample it afterward, move only the `turns` increment
into a separate rule at `after_tick`, which runs before `after_effects`.
See [why the timing matters](../../uac-gap-analysis.md#the-rule-and-its-saved-answer).

See the [design comparison](../../uac-examples.md) and
[training observations](../../uac-gap-analysis.md#a-stream-with-no-verdict).
The numbers are uncalibrated. No behaviour is built into Hamlet for banking.
