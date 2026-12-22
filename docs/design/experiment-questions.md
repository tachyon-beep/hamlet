# What does the person running the experiment want to learn?

[Universe as Code](worlds.md) · [Capability map](capability-map.md)
· [What runs in 0.2.1](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md)

**The player wants a surprise they can explain. The ML practitioner
wants a comparison they can trust.** Both need to change one thing,
see its consequences and retrace a decision without programming.

| Question | Playing with Schoolyard | Prototyping a bank widget |
| --- | --- | --- |
| What makes the first session worthwhile? | “I added five burger stores. Why are both workers still visiting the original?” | “Can I cut interruptions without missing the transactions I care about?” |
| What should be quick? | Copy a world, place five stores, press play, rewind and try a different price. | Keep a transaction stream fixed, replace a reward or policy, compare the decisions that changed. |
| What would mislead me? | The tool silently retrained the workers, moved the original shop or hid unused shops. | A different stream, a score using the next transaction or a report that counts only changes of action. |
| What counts as success for me? | Discover a behaviour and understand how to change it. A ridiculous strategy may be the best result of the afternoon. | Identify a promising trade-off or rule out a bad idea quickly enough to guide the next prototype. |
| When am I finished? | I might stop to rewind the interesting moment while the town still runs. | I might end a comparison after a fixed sample or wait for a pending response to settle. |

These are example workflows. The operator defines every world rule,
reward, comparison and stopping condition with general primitives.
A starter can supply editable VFS definitions. Neither workflow needs a
Python hook or a built-in definition of success.

## Schoolyard with two workers

**Start with the [one-worker world](../../examples/schoolyard/README.md).**
Add a second worker in the same world. Give both copies of the same
trained policy and their own observations and state. Hold the number
of worlds fixed. Adding a worker alone creates no scarcity.

**Set up one burger store.** For this variation a visitor pays 2 and
reduces tiredness by 0.1. Those numbers are choices in an example. The
author could make a visit cost time, replenish a different variable or
have no benefit at all. Use the same declarations for every location.

**Check the starting cell.** With random spawn avoiding stores,
[8 of 32 starts moved](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#where-the-worker-starts)
in a one-worker trial. A matching seed alone cannot isolate the effect
of adding stores. Fix the start or include the changed route in the
explanation.

**Now add five more.** Keep the original store, job, bed, workers,
prices and learning settings fixed. Allow the player to choose where
the new stores go. Compare play with the original trained policy first
where its interfaces are compatible. Show any incompatibility before
launch. Training again answers a second question about adaptation.

| What the player sees | What to check next |
| --- | --- |
| Both workers walk past a new store. | Pause before the choice. Was it visible, reachable, open and affordable? Could the worker distinguish it from another store? |
| Both still choose the old one. | Trace the actual alternatives and travel cost. Swap two locations, preserving store identities. Does the preference follow a location or a store? |
| The new stores get no visits. | Count all six, including zeros. Try free meals. Work may already pay enough for the workers to ignore fatigue. |
| Both arrive for one remaining meal. | First allow both to buy. Then add [one shared unit](schoolyard.md#two-requests-for-one-unit) and an authored allocation rule. Only the successful buyer pays in this variation. |

**Where second-order effects matter.** A nearby meal can save walking
time but leave the worker short of money. An extra shift can increase
fatigue, which may make another visit attractive. Trace purchases, routes
and closing times before telling the player why a worker did something.
These are hypotheses to explore.

**Optional leaderboard.** Imagine East has 100 and tiredness 0.9. West
has 80 and tiredness 0.2. A VFS ranking by money puts East first. An
operator ranking by `money - 50.0 * tiredness` gets 55 and 70, putting
West first. The operator chooses the population, sampling time, order
and treatment of ties. Switch between these displays or remove both.
With the same seed and actions, balances, observations, rewards and
stopping decisions must remain unchanged. If the author wants workers
to react to rank, expose it explicitly and test that different experiment.

## One bank agent without a map

**Try the [transaction alert experiment](../../examples/transaction-alerts/README.md).**
A synthetic transaction arrives each tick. An agent decides whether to
interrupt the account holder. It sees the amount and accumulated alert
fatigue. Staying silent lowers fatigue. Today's choice changes the cost
of the next interruption. No chessboard, movement, opponent or win
condition is involved.

The prototype uses transaction amount as an intentionally simple proxy
for importance. A practitioner can replace the proxy. No conclusion
about real customers follows from this toy stream.

### Inspect the third transaction

In the [CPU run](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#a-stream-with-no-verdict), the third
amount was about 32.579. The response was an alert in all three cases.

| Earlier responses | Fatigue after transaction three | Cost charged in the reward | Reward |
| --- | ---: | ---: | ---: |
| Alert, alert | 0.75 | 0.75 | −0.4242 |
| Alert, silence | 0.25 | 0.25 | +0.0758 |
| Alert, alert, with a lower penalty | 0.75 | 0.1875 | +0.1383 |

The first comparison changes the history. The second use of the same
alert history changes only the reward function. Neither comparison
establishes whether anyone actually wanted that notification.

### Decide whether to take the prototype further

1. **Replay the same inputs.** Compare always alert, always silent and
   a learned policy. Pair transactions by world, episode and event.
   Keep repeated identical actions visible. Preserve the amount the
   agent saw separately from the next amount.
2. **Define an independent question.** For illustration, the operator
   might mark transactions of 80 or more as important. Count alerts,
   important transactions left silent and interruptions during high
   fatigue. Show raw counts and denominators. No important transactions
   means no evidence about the miss rate.
3. **Change one definition.** Compare the original reward with a smaller
   fatigue penalty on the same responses. Then train separate copies
   and evaluate on the same held-out streams. Distinguish a change in
   payment for a fixed choice from a change in the learned choices.
4. **Inspect disagreements.** Show the evidence available before each
   decision, the chosen response, its consequences and the contribution
   to each measure. The practitioner decides which trade-off merits
   another iteration. A high training return alone cannot decide it.

**A second comparison for the practitioner.** Replace the exact amount
with a flag for amounts of 80 or more, keeping both calculations in both
experiments. How much detail does the widget need? This changes only
the information published to the policy. In a [trial with two trained
checkpoints](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#same-transactions-two-different-reports)
both saw matching transaction streams through their respective views.
The comparator refused the pair. Keep that question separate from the
effect of changing the reward or the fatigue rule.

Steps 2–4 describe the desired workflow. The runnable pack deliberately
omits measures. It establishes that the agent can act and receive reward
without them.

**Bring your own sequence.** [Execution decision 4](execution-and-training.md#give-the-world-a-recording)
allows a declared recording to supply the amounts. At the third
transaction of [the same four amounts](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#the-same-events-with-different-actions),
an alert paid 0.20 or 0.70 depending on earlier responses. That trial
encoded the list by hand. An efficient input reader still needs work.
Keep each policy’s fatigue, memory and cursor across [reporting windows](execution-and-training.md#learn-without-resetting-the-world).
The bank widget and live connection stay with the developer.

## Two chess players as a control

Take the same model on both sides. Blue is being trained as a deliberately
weak opponent for children. Red wins by checkmate under the declared
rules. Blue might receive positive reward. Whether Blue produced a good
teaching game requires a separate criterion. Attributing the result to
the model would give one model both sides of the match.

- On Red’s turn, Blue may have no decision due. This differs from a
  required decision with no legal action, which is a defect.
- A checkmate can end one game. In a series, the experiment may reset the
  board and keep the series going. A loss by one participant on a board
  of 500 has no automatic consequence for the other 499.
- An authored game with no notion of victory needs none of those labels.
  Reuse the same world, action, reward and reporting primitives.

## What makes an experiment stop?

**The operator defines a VFS rule and its scope.** The world supplies
facts. The experiment decides when those facts end a participant's
involvement or an episode. The trainer separately tracks its run budget.
A reward, a rank and an ending can all read the same value without
triggering one another.

| Operator intent | Example definition in words | Check at the boundary |
| --- | --- | --- |
| Observe 500 turns | Use a constant limit of 500 completed turns. | Count turn 500 once. At a sampling cutoff retain the successor for learning. |
| Play a game whose rules settle the result after 500 turns | Use the same count in an authored terminal condition. | The situation is resolved. No future value follows that terminal. |
| Finish the round once 500 turns have elapsed | Require at least 500 completed turns and a completed round. | If the round finishes at 503, do not cut at 500 or miss 503 by testing equality. |
| Reward the same event that ends play | Define one VFS condition. Use it to end the episode and award a bonus through BAC. | In the [bank trial](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#one-condition-for-reward-and-stopping), the final bonus and the stop both occurred on turn 503. |
| Allow a requested stop at a safe point | Require both a pending request and no outstanding responses. | An empty queue alone leaves the experiment running. A pending response delays this requested stop. |
| Let East retire after saving 100 | Apply the condition to East. Define West's participation and world closure separately. | Test East reaching 100 first, both reaching it together and neither reaching it. |

Try [editing the bank example](../../examples/transaction-alerts/README.md#record-response-500-and-choose-when-to-stop)
to compare a time cap, a fixed ending and a state-dependent ending.
These are illustrative compositions. Define whose turns count and when
the predicate reads state. If a dynamic condition never holds, a separate
resource limit can still interrupt the run. Record the actual reason.
A condition for orderly stopping cannot suppress an error or forced
shutdown. See [the gap in the current terminal path](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#who-decides-when-to-stop).

## Design checks

Use the same questions when reviewing each subsystem. The checks describe
the target. The last column limits what can be claimed for 0.2.1.

| Area | Schoolyard | Bank widget | Evidence so far |
| --- | --- | --- | --- |
| UAC and Strata · WO1, WO4, AG1–2 | Two independently acting workers share one map. Six stores can use one definition. | One actor can respond without geometry or movement. | [Separate stores and one worker](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#one-burger-store-or-six) worked. Two workers remain the first post-recovery milestone. |
| VFS · WO2–3, AG3–5 | A purchase changes the right worker and stock. A spectator can rank either worker by authored criteria. | A response changes later fatigue. Replaying actions preserves the seeded stream. | [The transaction trace](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#a-stream-with-no-verdict) worked. A shared-world leaderboard remains open. |
| BAC · BR2, EX2 | Change a brain’s incentives without changing store economics. | Change alert cost while keeping inputs and actions fixed. | One level's reward can change. Per-brain composition remains partial. |
| Compiler · AU1–5, AU7 | Expand the store definition and check the saved policy before reuse. | Validate the stream, reward and stopping expression before training. | The store edit changes observation width. [Both experiments ran without their packs](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/compiler-gap-analysis.md#running-without-the-original-pack) through the engine. The launcher still needs a directory. |
| Execution and training · EX1, EX3 | One worker can finish while the other continues. | Distinguish a completed task, a sampling limit and an interruption. | The time cap worked. Independent participant endings and arbitrary scoped stopping rules remain open. |
| Execution and training · EX3, EX7–8, TR1 | Save a worker mid-shift after a complete tick. Resume and get exactly one payment. | Continue the stream across reports. Compare three training seeds. | [Exact episode restart](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#stopping-at-transaction-62) required repeating work. [Separate comparisons](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#three-seeds-two-rewards) exposed seed variation. |
| Visualisation · OB1–5 | Replay two routes and inspect all six stores. | Compare individual alerts against the same stream without skipping repeated actions. | [Only one of four identical actions appeared](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/visualisation-gap-analysis.md#count-events-in-the-world). The [six-store view](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#what-the-viewer-can-hide) remains incomplete. |

A game developer has a further test. Can the trained policy keep its
meaning and continue training in their game through their own plugin?
These examples exercise the assumptions behind that handoff. They do
not establish [external transfer](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/GAP_ANALYSIS.md#e-what-can-travel-between-runs).
