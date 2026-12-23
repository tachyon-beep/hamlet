# Schoolyard, from one worker to two

[Capability map](capability-map.md) · [Authoring from primitives](authoring-from-primitives.md)

> Give a worker health, money, tiredness, a job and a bed. Can they save enough
> before collapsing? What changes when another worker joins the same world?

**What was decided.** Start with one worker. The author will be able to add
a second in the same world through a straightforward configuration change.
All behaviour, including any rules about sharing, comes from general
primitives. Authors write no code. Hamlet has no special knowledge of
workers, jobs, beds or shifts.

The page has two parts. [What runs today](#what-runs-today) is the
editable one-worker draft and the variations that run with it.
[Future worked designs](#future-worked-designs) describes experiments
that need features on the [roadmap](../roadmap.md). Each design names
what it requires.

## What runs today

The [reference sketch](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/experiments/reference-experiments-audit-2026-12-11.md#1-schoolyard)
supplies the numbers below. They remain uncalibrated. The earlier
[one-worker declaration](../architecture/AGENTS.md#6-what-an-author-writes)
and the reference's later multi-agent aim describe successive steps here.

### Run the one-worker draft

[Try the editable one-worker pack](../../examples/schoolyard/README.md)
in `examples/schoolyard/`. From the repository root, run

```bash
pack=examples/schoolyard
uv run python -m townlet.universe validate "$pack"
uv run python -m townlet.universe check "$pack" --level L0 --ticks 200 --seed 42
```

The first command checks the declarations. The second samples play and
reports suspicious results. The pack's README records what that sample
found, shows how to change the wage in a copy and says which file holds
each part of the experiment.

An author can also declare [a shift that refunds its deposit when interrupted](../config-schemas/affordances.md#restarting-a-three-tick-interaction)
and [opening hours the worker can see](../config-schemas/affordances.md#opening-hours).
The [closing-time design](#the-job-closes-at-five) composes the same hours
from `tick % 24` with ordinary VFS arithmetic.

### What the draft declares

| Change the author makes | What the general operations do | What the author can check |
| --- | --- | --- |
| Place a worker, a job and a bed on an empty 5 × 5 grid. | Choose orthogonal movement, boundaries, random placement and spawn rules. Bind a policy to members of the worker group. | Can the worker reach each target? What does the policy see? |
| Give each worker three bounded values. | Initialise health to 1, money to 0 and tiredness to 0 per instance. | Does each new worker start with their own state? |
| Give work and rest different consequences. | On a successful instant interaction at the job, add 10 to the actor's money and 0.2 to tiredness. At the bed, subtract 0.5 from tiredness. | Does the same interaction choice do the right thing at each target? |
| Make exhaustion costly. | Add 0.01 tiredness each tick. In a later phase, subtract 0.02 health if tiredness exceeds 0.8. Apply the declared bounds. | Does the rule read the intended value after work or rest? |
| Name the endings. | Test money ≥ 100 before health ≤ 0. A 500-step limit truncates an unresolved episode. | Which conditions fired and which one ended the episode? |
| Define the worker’s reward in BAC. | Pay +1 for saving up and −1 for collapse using VFS. | Can I change what the worker values without changing wages or endings? |
| Choose what to report. | Count episodes that end in saving up. Report elapsed time for eligible episodes. | How would time among savers differ from time among everyone? |

The [ordering rule](../architecture/UAC.md#47-facts-and-stopping)
gives `saved_up` priority if both conditions hold in this sketch.
Halving the wage in the draft changed the [direct route](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#one-worker-from-declarations-to-training)
from 12 to 22 ticks. Both routes paid the brain +1. A separate [reading](worlds.md#a-question-with-no-preferred-answer)
can ask whether everybody is still alive and mobile. Define whom to
count before excluding workers who have left. On a mapless version,
a worker with no movement commands could still accept a job.

**Keep the town running.** In this pack the experiment ends when the
worker saves 100 or collapses. Another author will be able to display the same
balance on a [VFS leaderboard](experiment-questions.md#schoolyard-with-two-workers)
and keep playing once [leaderboards](../roadmap.md#viewer) are built. A [stopping rule](experiment-questions.md#what-makes-an-experiment-stop)
can refer to that balance without making progress, payment and stopping
the same decision.

**Before interpreting a run**, check what the numbers permit. Suppose the job
can be repeated immediately and nothing obstructs travel. Even from the opposite
corner, eight moves and ten interactions suffice. Losing 0.02 health on *every*
one of those 18 steps would still leave 0.64. A worker can succeed without
resting. This example says little about whether a learner can plan for recovery.
An author interested in that question can change the consequences.

### Which way is the worker looking?

Put Job on the right, Bed on the left and the worker between them.
[Try two turns in place](../../examples/schoolyard/README.md#turn-in-place).
Watch the readings change without moving either target. The ordinary
observation still includes both targets, so the worker might still know
exactly where they are.

The [camera design](#attaching-a-camera-to-the-worker) is a future
worked design.

## Future worked designs

The designs below describe design intent unless they say that something
runs or link to a trial. A second worker is not built. The compiler
refuses an agent group with a capacity above one.
[Two workers in one world](../roadmap.md#two-workers-in-one-world) is the next
milestone. Each design begins with what it requires. Its steps describe
the experiment an author will run once those features exist.

### One worker, then two

This design is the [next milestone](../roadmap.md#two-workers-in-one-world).
It requires an agent group with room for two.

**Prepare the level once.** The [editable draft](../../examples/schoolyard/groups.yaml)
has capacity one. For the [second worker](../architecture/AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending),
the author will reserve two places in the group with one worker active
and bind the level’s brain to all active workers with `per_agent: shared`.
That binding is a sketch. The compiler accepts no `per_agent` field today.
The author will also declare placement, access, departure and
[how requests interact](#two-requests-for-one-unit).

**Change the active count from one to two.** The author will keep world
count, capacity, brain and rules fixed, recompile and start the new
experiment. Inserting a worker into a running world is a separate
capability.

| Independent choice | What adding a worker means |
| --- | --- |
| World and policy | Two instances share one world. Each can act from its own observations using the same policy. A second world would isolate the workers. |
| Position and access | Spawn and blocking rules govern where workers can stand. The author separately describes which use of a target affects anyone else. |
| Reward and ending | Under q3, each worker earns its own reward unless team terms are declared. A group member leaving under q7 and a world ending are different events. |
| Information | Another worker's presence conveys only what the author exposes and spatial visibility permits (q8, q39). |

A rule copied for each worker, a separate brain required for each copy, or a
table of every possible pair would defeat the simple edit. Investigate the
[primitive gap](authoring-from-primitives.md#when-a-primitive-is-missing) even if such a
workaround gives the expected answer for two.

**Add five burger stores.** The design keeps the original store, worker
count and prices fixed. Can a player [rewind and explain a choice](experiment-questions.md#schoolyard-with-two-workers)
without losing the original policy? In a [one-worker trial](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#one-burger-store-or-six)
the extra stores widened the observation from 29 to 54 values while the
action list stayed fixed.

**Check the cost beyond two workers.** The compiler will be able to bind a
rule to the worker group once. Each worker still needs its own observation and decision.
If 100 workers send one request each to the same target, there are 100
requests. Comparing every unordered pair would take 4,950 comparisons.
Does the chosen policy require pairwise comparisons, or could one selection
serve all the consequences? Prefer extra work at compile time when it saves
work every tick. [Other examples](authoring-from-primitives.md#what-the-runtime-would-pay)
follow the cost through observations and learning. Count
[pool slots per exposed field](../architecture/VFS.md#91-capacity-and-storage),
wall rows, projections per observer and what replay retains. Keeping
only the nearest few targets changes the available information and
requires an explicit author choice.

#### A skipped turn

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world).

Suppose A decides at ticks 10 and 13 while B acts every tick. The
world advances three times in that interval. A stays present and
receives the usual tiredness increases. No WAIT or extra selection
draw is implied for A at 11 or 12.

For one possible learning rule, give A rewards of 1, 0 and 2 on the
transitions starting at 10, 11 and 12. Use a per-tick discount γ. The sample for
A’s choice at 10 contains `1 + γ² × 2` and uses `γ³` for the value at
13, with A’s observation and permitted choices then. Declare the
accumulation, discount unit, sample eligibility and successor rule.
The author’s date or shift clock is [another reading](#the-job-closes-at-five).

Now let A leave on the transition from 11 to 12. In this variant A’s
last sample ends there with no future value. B can still act. The
pack explicitly stops when both have left.
Give a time limit its own rule for the final observation and value.

**Check isolation.** With B’s inputs, memory and policy fixed, skipping
A’s turn must preserve B’s selection draws. Changing A’s action can
affect B through the world. In a second world with unchanged actions
and external inputs, require identical state and random draws. A later
shared update can affect both policies. Preserve [draw ownership](../architecture/AGENTS.md#51-dependencies-for-several-agents)
across storage reordering and restart.

#### After the last worker leaves

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and a declared rule
for what follows the last departure.

Compare two authored VFS policies in the [shared-world design](worlds.md#3-define-stopping-conditions-through-vfs).
The last worker leaves at tick 12. Two orders remain in a world-owned
queue. Both workers’ slots stay absent until episode end (q7).

| Author's rule | Consequence |
| --- | --- |
| Stop when the last worker leaves | End at tick 12. No later order is processed in this episode. |
| While unattended, clear one order per tick and stop when the queue is empty | Clear one order at tick 13 and the other at 14, then stop. Record both world changes without inventing a worker, WAIT, wage or policy draw. |

Remove the stop and the unattended policy. The engine must explain
which behaviour is missing. [The decision](../architecture/DECISIONS.md#evaluation-and-participant-decisions)
also permits a policy that advances the world until a new participant
arrives. A running world needs separate admission support for that
variant. An incoming worker has its own lifetime and cannot silently
inherit the previous worker's pending actions.

### Two requests for one unit

This design is the second step of the [next milestone](../roadmap.md#two-workers-in-one-world) (A46).
It requires a declared tie-break that is seeded and recorded.

This variation tests the language. Scarcity is an author's choice. The
design starts with two eligible workers at a target that permits both to
interact. With independent
effects, each can earn 10. Now let the author declare one remaining unit of
stock, with one payment for the successful request. Keep movement, population,
brain and reward design unchanged.

| Point in the step | A possible authored outcome |
| --- | --- |
| Choose | A and B each see one unit at entry. Both can legally attempt to interact. Identify each request by world, participant lifetime, decision and target. |
| Check | Both are in reach at resolution and meet the requirements. Group their requests for this unit in this world. |
| Settle | Use the author’s seeded tie-break once. B wins and delivery succeeds. Record both requests, the draw and the result for each before applying any effect conditional on that result. |
| Apply | Consume one unit. Pay B 10 and add 0.2 tiredness to B. Both get the ordinary 0.01 increase. A earns nothing. Score each worker’s reward under its declared terms. |
| Repeat | Stock is zero. A previous success gives B no new payment. New attempts have their own outcomes. |

Two independent checks of “stock greater than zero” can both pass on the same
snapshot. Clamping the final stock at zero hides the double payment. A numeric
total of one also leaves the actor unidentified. If a rule instead charges
everyone for *trying*, the author needs a way to refer to the attempt separately.
Start both balances at 5. Charging 1 per attempt leaves A with 4 and
B with 14. Charging 1 per completed delivery leaves A with 5 and B
with 14. Both variants use exactly the same settlement.

**When can another offer qualify?** Today [ordered interaction](../architecture/AGENTS.md#1-the-definition)
can pass over an offer whose requirements fail. Here both requests
qualify and A loses. A gets no second target in this example. Specify
any fallback explicitly. If movement can change eligibility, declare
when to test reach and how to handle blocked moves, shared cells and
swaps. Winning a move and receiving stock are independent decisions.

**What if delivery fails?** Give B a full destination. One author
could exclude full destinations before selection. Another could let
B win, then release the undelivered unit and pay nobody. A third
could offer it to the next eligible requester in a recorded order.
Declare that order, any further draw and which costs still apply.
Use the final settlement for delivery, payment and conditional hooks.
Reversing storage order must preserve the authored outcome.

**Who saw the result?** Let A see only its own refusal. Let B see
the receipt. Reserve priority, request order, other participants
and reasons for an authorised observer. Change a hidden priority
while holding permitted facts fixed. Check each worker’s inputs
and [viewer projection](visualisation.md#share-the-view-you-intended),
including masks, labels and ordering. Shared weights give neither
worker permission to see the other’s evidence.

**Later, compare alternatives.** A unilateral comparison varies A’s
choice while holding B’s proposal fixed. A joint comparison can
vary both. Repeat the declared resolution from the same entry state
and identify the draw convention. Compare named outcomes such as
delivery and balances. Report which legal combinations were covered.
For sampled continuous controls give the range, sampling rule and
omissions. Equal results on a sample leave other choices untested.

**Vary the brains.** After the simple population change, the design
tries [one trained model in two different brains](brains.md#one-trained-model-two-brains),
which requires [several brains and vetoes](../roadmap.md#brains).
Use that model for both workers. Give B alone a rule that vetoes work when
tired **and an alternative is available**. B’s author includes both tests
in the [veto condition](brains.md#when-a-rule-insists-on-a-forbidden-choice).
If B declines, A can take the last unit uncontested. If both submit, the
same contention rule still applies. Check the decision trace before
attributing the outcome to the tie-break.

#### Can the proposed operations express it efficiently?

First try grouping eligible requests, choosing once and letting later rules
read that selection. For a single request per actor at one target, a reference
to the selected actor could suffice if it belongs to this resolution and has
an explicit empty case. A stale holder or a separately repeated random draw
would give the wrong answer. For more than one unit, the author needs to know
which requests succeeded, even if their values were identical.

The [phase design](../architecture/VFS.md#62-the-phase-graph-and-the-order-of-a-step)
lets later phases see a committed value. Earlier interaction effects cannot
depend on a later claim. The [occupancy example](../architecture/VFS.md#64-occupancy-claims)
binds a write to an affordance and leaves the subsequent cost and healing
unconditional. It does not establish how a general rule can use the result.
Finding the first free slot also leaves the choice between simultaneous
requests unexplained.

**Selecting a free slot differs from choosing a winner.** A repeated request
by the current holder can leave the holder unchanged. Paying on ownership
alone would pay twice. With one worker per world, an author can
[select a place once](../config-schemas/enabled_actions.md#selecting-a-place-once)
and let later writes and rewards read that result. Choosing between
simultaneous requesters in one world is not built. Try the same composition
when two queues request the last free processor. If the outcome cannot be
referenced, examine access to that result first. If only selection is missing,
isolate that operation. Either way, leave stock, wages, queues and allocation
policy in the declarations. No new primitive has been chosen.

### Controlling duration and intensity

This design requires [direct continuous control](../roadmap.md#space) and rules
that respond along the path. An author will be able to give the worker
control of duration and intensity.
A [burst that weakens as health falls](space.md#how-hard-to-push)
will be able to carry the worker past Job. A [rule will be able to respond on the way](space.md#passing-the-job).
The next brain decision waits for a tick. A full lap of a wrapped board
ends where it started, so position alone cannot show whether a worker moved.

### Two symbols and a hidden job status

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [signals](../roadmap.md#brains).

[Decision 5](brains.md#can-agents-learn-a-convention) lets the author
choose how each worker sends and interprets signals.
The design varies whether the job is open between trials. Only the first worker can
see its status before setting out. Let that worker choose between two
symbols. The other worker receives the symbol. Leave both symbols without
any declared meaning. Does the second worker learn when to set out?

For comparison, give the sender a rule that sends a circle when the job
is open and a triangle when it is closed. Can the receiver learn what to
do? Reverse the experiment by fixing the response and letting the sender
learn which symbol to send. The author can also write both rules to
establish a baseline.

Check what each worker can see, including any clues from legal actions.
Verify who sent and received each symbol before interpreting behaviour.
If the receiver acts differently when the symbols are scrambled, inspect
the decisions that changed. A difference alone cannot tell us what either
worker understood. This variation adds no communication rule to the basic
two-worker example. Q41 concerns two brains within one agent.

### Nine workers estimating the present and planning ahead

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [estimates of the present and foresight](../roadmap.md#brains).

Use [the circle signal](#two-symbols-and-a-hidden-job-status) from a
worker who saw the job open earlier. By the time the signal arrives,
the job may have closed. Another worker returns without a wage. Did it
find the job closed, or did it choose to wait?

**The design runs nine copies of the same trained brain against each other
in one world.** There is one shift left. Keep the learned weights, signal rules,
memory settings and observation permissions fixed. Each worker has its
own history. Vary only [how it estimates the present](brains.md#what-does-the-worker-believe-is-happening-now)
and how it looks ahead.

| Worker | Belief estimation | Foresight |
| --- | --- | --- |
| B1 | Learned | Learned |
| B2 | Learned | Authored |
| B3 | Learned | Disabled |
| B4 | Authored | Learned |
| B5 | Authored | Authored |
| B6 | Authored | Disabled |
| B7 | Disabled | Learned |
| B8 | Disabled | Authored |
| B9 | Disabled | Disabled |

For the authored belief, let the latest signal determine whether the
worker thinks the job is open. Lower its confidence when it sees a
rival return unpaid. For authored foresight, use the [optimistic estimate
of the cost of working](#the-job-closes-at-five). Both rules are examples
an author will be able to build from VFS primitives.

- **B3, B6 and B9** have no foresight. Compare how they react to the
  unpaid rival. B9 can remember both clues without producing an explicit
  estimate of whether the job is open.
- **B7, B8 and B9** have no explicit belief estimate. B7 and B8 can
  still forecast the consequences of asking for work.
- **B2 and B4** swap which task uses a learned model. Check whether
  a mistaken decision began with a wrong belief about the job now or
  a wrong forecast of what would happen next.

Show the actual job status to the reviewer alongside what each worker
could see, its estimate and any confidence it supplied. Check whether
the available actions give the answer away before the worker sets out.
For this comparison, keep moving towards the job and waiting available
whether the job is open or closed. Reveal the status on arrival.
If the job is open, [resolve competing requests once](#two-requests-for-one-unit).
Rotate starting positions and the sender role between matches.

### Four decision models with different inputs

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [inputs per component](../roadmap.md#brains).

The design runs **four copies of the same trained brain in one world**. Keep the
weights fixed. All four workers receive the same earlier circle and
see a rival return unpaid. Let every belief estimator use both clues
to estimate whether the job is open. Change only [which inputs reach
the decision model](brains.md#which-evidence-reaches-each-part-of-the-brain).

| Worker | Observations | Beliefs | What reaches the decision model |
| --- | --- | --- | --- |
| A | Yes | No | The original clues |
| B | No | Yes | The estimate derived from the clues |
| C | Yes | Yes | The clues and the estimate |
| D | No | No | Neither source |

For this comparison, turn foresight off and withhold any other changing
inputs to the decision model, including memory of the clues. D can still
act on learned preferences using a [constant input](brains.md#learning-without-observing-the-world).
Keep moving towards the job and waiting legal for all four. The world
still decides whether an actual request succeeds.

Let all four compete for the last shift. When the estimate is wrong,
does C do better than B? Inspect what each component received before
comparing choices. Rotate starting positions and try again.

### One signal in place of three

This design requires [signals](../roadmap.md#brains) between [two workers in one world](../roadmap.md#two-workers-in-one-world) and [inputs per
component](../roadmap.md#brains). Its coarser report already runs as a local VFS expression.

In another variation, a report will carry a symbol and the time it was
sent. The author defines the symbols below. Apply [a general VFS condition
and membership test](authoring-from-primitives.md#masking-values-with-ordinary-vfs-expressions)
to the symbol supplied to one component. Here `obscured` means fog.

| Delivered code | Meaning | Clear view | Fog |
| --- | --- | --- | --- |
| 0 | Closed | 0 | 0 |
| 2 | One shift available | 2 | 9 |
| 5 | Two shifts available | 5 | 9 |
| 8 | Three shifts available | 8 | 9 |
| 9 | Work available, count unspecified | 9 | 9 |

Try three independent changes to the decision model’s view.

- **Full mask.** Withhold the whole report, including its timestamp.
- **Partial mask.** Pass the symbol but withhold the timestamp.
- **Modified view.** In fog, pass code 9 for any member of the list
  `[2, 5, 8]`. Otherwise preserve the code. Retain the timestamp.

The same brain’s belief estimator can still receive the original report
if authorised. Check what its output gives away. The sender’s choice,
the delivered report and the actual stock stay unchanged. No report
is different from a report of zero. Hamlet needs no built-in meaning
for fog, shifts or code 9.

**Check the result against the recipient.** The decision model accepts
codes 0, 2, 5, 8 and 9. All ten results in the table are valid.
A [VFS expression](../config-schemas/expressions.md#show-a-coarser-report)
produces the table from local values. Delivery between workers is not built.
To isolate the value of detail, [compare two experiments](variables.md#what-did-the-worker-learn)
that publish different views under otherwise matched conditions.

Now restrict both the sender and the recipient to 0, 2, 5 and 8.
Every clear report still fits. The compiler should reject the fog
rule before launch and show the author a case that fails.

> In fog, the rule maps code 5 to 9. The decision model accepts only 0, 2, 5 and 8.

It makes no difference if the world starts in clear weather. A full
mask also needs a valid representation of missing input. Silently
inserting 0 would tell the worker the job is closed.

If a calculated replacement instead produces an unexpected code at
runtime, [halt with a stack trace](authoring-from-primitives.md#a-valid-result-or-a-clear-failure).
Show the turn, worker, input code, condition, computed result and allowed
codes at the component that would have received it.

### What the workers remember after the fog

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [signals](../roadmap.md#brains) and [memory rules per
component](../roadmap.md#brains).

The design runs three copies of one compatible trained brain in the same world.
Keep the weights fixed. Each worker saves the report it received on
turn 4, code 8 for three shifts. On turn 5, fog changes the new report
to code 9 for work available. Keep the new report separate from the
saved one. Change only [how each worker treats the earlier report](brains.md#what-happens-to-information-already-remembered).

| Worker | Rule when fog arrives | Turn 5 input | Earlier report after the fog clears |
| --- | --- | --- | --- |
| A | Keep the report | 9 | Code 8, turn 4 |
| B | Clear the whole report | 9 | Absent |
| C | Replace the count, keep the time | 9 | Code 9, turn 4 |

C uses the same [membership test](#one-signal-in-place-of-three) on the
saved symbol. Its timestamp still says when the worker heard the news.
B needs a declared way to represent absence. No worker gets to look up
the real number of shifts.

**Try a temporary mask instead.** During fog, show A’s decision model
only code 9 from its saved report. A and C now present the same earlier
report to their decision models. Lift the mask before any further
report arrives. A can read 8 again. C still reads 9. Check the values
before comparing who wins the last shift.

For this comparison, keep other clues to the old count out of the
decision. Clearing B’s record would not erase a belief or a separate
learned memory that had already used it. Inspect the saved fields,
the VFS rule and what each component actually received.

### Two rivals return for another episode

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [memory that outlives an episode](../roadmap.md#brains).

The design puts **two copies of the same trained brain in the same world**. Both
workers compete for the last shift and need to rest before they can
work. Keep their weights fixed. Give both the same local vision, actions
and rewards. Change only [whether their recurrent memory survives an
episode reset](brains.md#can-learned-memory-survive-an-episode-reset).

| Worker | Start of episode 1 | During each episode | Start of episode 2, before the first observation |
| --- | --- | --- | --- |
| A | Empty | Updates its own memory | Empty |
| B | Empty | Updates its own memory | Own final memory from episode 1 |

Let both workers see the bed in episode 1. Start them out of sight of it
in episode 2. Neither receives a saved coordinate, a signal or another
record of the earlier sighting. A can learn where the bed is again as
it explores. B may have retained a useful clue. Keeping recurrent state
does not guarantee that the brain encoded the location or will use it.

Run the contest with the bed in the same place, then repeat the pair of
episodes with the bed moved between them. Compare each worker’s first
move, time to reach the bed and success in claiming the shift. Swap their
starting positions in a repeat. Keep each result with the history that
led to it.

**Check the boundary directly.** Compare an uninterrupted match with
one resumed from the checkpoint between episodes. Before either worker
observes the new episode, A must be in its declared initial state and B
must have its own earlier state in both runs. Inspect the reset and the
source of the state even if both workers make the same first move.

### Who learns from four workers

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [several brains](../roadmap.md#brains).

The design makes a second independent copy of the world. Each has an East and a
West worker. Start all four with the same trained model and separate
acting memories. Let only East in world 1 supply a lesson. Assume the
update changes a weight used by every worker who shares that learner.
With no other training, who can use the new weight on their next turn?

| Binding | Learners | Who receives the update? |
| --- | --- | --- |
| One trainable brain for everyone | 1 | East and West in both worlds |
| One trainable brain per slot across worlds | 2 | East in both worlds |
| A separately trainable copy for every worker in every world | 4 | Only East in world 1 |

The first row is the [agreed first step](../architecture/AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending).
The other rows explain why [the wording of “separate” matters](brains.md#keep-distinct-ways-of-sharing--ag1-br2-br46-ex3).
All three experiments can evaluate four workers together. Only a declared
training relationship lets one worker change another's model. A batched
forward pass alone cannot establish that relationship.

Under the [initial update rule](../architecture/DECISIONS.md#later-learning-choices),
each trainable parameter set has one accountable updater. In the
first row an author could change the VFS rule to let East and West
contribute examples with different weights to a single update.
In the second row two independent updaters
need distinct parameters even if they begin with identical values.

Now repeat the first row with private curiosity. East in world 1 can
change the shared policy without teaching the predictor in world 2 that
a location is familiar. To compare [novelty](brains.md#preserve-private-and-shared-curiosity--br2-ex2-ex3),
hold world 2's actions and experience fixed. Otherwise a different route
caused by the new policy could explain a different bonus.

### Two brains swap workers

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [named brains bound to agents](../roadmap.md#brains) and
[memory per component](../roadmap.md#brains).

East and West are two workers in one world. In episode 1, brain copy B
controls East and copy C controls West. They use the same trained weights.
Only East saw the bed and heard the [report of three shifts](#one-signal-in-place-of-three)
on turn 4. Give the workers three separate persistent memories. Leave
West’s empty.

In episode 2, B controls West and C controls East. Check the result
of [each ownership rule](brains.md#who-keeps-a-memory-when-two-brains-swap-workers)
before either worker receives a new observation.

| Memory | Rule on reassignment | East with C | West with B |
| --- | --- | --- | --- |
| Bed location | Stay with the worker | Known | Absent |
| Report symbol | Follow the brain copy | Absent | Code 8 |
| Time of the report | Clear on reassignment | Absent | Absent |

Here the author permits West to receive the symbol. The trainer should
warn before the swap that West will learn the count even though West
never received the original report. If the assignment is still unknown,
warn about the possible transfer and show the resolved pairing when
it is known.

**Vary the permission.** Allow West to learn only that work was available.
Have the author apply the [VFS replacement rule](authoring-from-primitives.md#masking-values-with-ordinary-vfs-expressions)
to transfer code 9 instead. Passing the original code 8 would violate
the declaration. Refuse that transfer. A warning cannot grant access.

**Keep the pairings unchanged** in a separate trial. East should still
remember turn 4. The author chose to clear that memory on reassignment,
so an episode ending alone cannot clear it. On resume, check the same
owners and values before the first move.

### Three students follow different teachers in one world

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [several brains and teaching](../roadmap.md#brains).

The design adds **three students to the same world as East and West**. All five
workers play together throughout [the swap](#two-brains-swap-workers).
Brain copies B and C use the same trained weights. Their identities
matter even if they choose identical actions.

Give the students the same starting weights and imitation objective.
For this comparison, each learns only from new examples from
[its chosen source](brains.md#who-teaches-the-student-after-a-swap).
Keep earlier examples out of these updates. The students can still
act and earn rewards in all three episodes.

| Student | Learns from | Episode 1 | Episode 2 after swap | Episode 3 after swap back |
| --- | --- | --- | --- | --- |
| 1 | East under any controller | East with B | East with C | East with B |
| 2 | Brain copy B on either worker | East with B | West with B | East with B |
| 3 | B only while controlling East | East with B | No new examples | East with B |

Suppose East waits in episode 2 and West requests the last shift.
Student 1 can imitate waiting. Student 2 can imitate the request.
Student 3 receives neither example. Its rule requires both identities
to match on the same decision. When B returns to East, all three
can learn from the very next eligible decision.

**Check the lesson.** Warn before training if a swap can leave student
3 without new examples. For each student, inspect the eligible decisions
and those actually used.

**Now let student 3 [replay a saved lesson](brains.md#can-a-student-replay-an-earlier-lesson-during-the-swap).**
Keep one East/B decision from episode 1. Change only the VFS condition
for sampling that decision.

- Require the recorded pairing alone. Student 3 can practise the old
  lesson while B controls West in episode 2.
- Also require B to control East now. The saved lesson is ineligible
  in episode 2 and eligible again in episode 3.

In both cases student 3 receives no new examples in episode 2. Check
whether it practised an old lesson by looking at the examples it used.

### Teaching the first move of a new episode

This design requires [teaching from demonstrations](../roadmap.md#brains) and
[memory that outlives an episode](../roadmap.md#brains).

The design gives two copies of one trained brain the same recorded lesson. Both
keep their own memory across episodes when they play. Change only the
[history each learner replays](brains.md#can-an-earlier-episode-supply-learning-context).

The recorded worker saw the bed on step 100 of a 500-step episode.
It never saw it again. In episode 2 it started out of sight of the
bed and headed towards it. Score only that first move.

| Learner | Earlier steps replayed | Includes the sighting | Scored choice |
| --- | --- | --- | --- |
| A | None | No | Episode 2, step 1 |
| B | 1–500 | Yes | Episode 2, step 1 |

Now explicitly change B’s lesson to use only the last 50 steps.
Steps 451–500 omit the sighting. A trainer that shortened the lesson
to save time would change the question the learner faces. The worker
could still have other clues. Seeing the bed during replay does not
guarantee a better choice.

Check which episode and steps supplied the evidence, which choice was
scored and how much [work the lesson requires](authoring-from-primitives.md#when-a-valid-experiment-is-expensive).
Keep the two students’ live memory settings unchanged throughout.

### Teaching a worker what to remember

This design requires [teaching](../roadmap.md#brains) and a [learning span per component](../roadmap.md#brains).

The design repeats [the first move lesson](#teaching-the-first-move-of-a-new-episode).
This time **every learner replays all 500 earlier steps**. Each scores
only the first move of episode 2 against the same teacher. Keep the
starting weights, inputs, memory during play and objective weights fixed.

Give four copies of one brain a recurrent belief estimator and a
recurrent decision model with separate parameters. Each keeps its own
history of permitted observations. Both contribute to the scored choice.
Vary only [how far back the training signal can travel](brains.md#can-todays-lesson-train-how-yesterdays-memory-was-formed)
in each component.

| Copy | Earlier steps for belief estimator | Earlier steps for decision model | Which computation at step 100 can the new error reach? |
| --- | --- | --- | --- |
| A | None | None | Neither |
| B | 1–500 | 1–500 | Both |
| C | 1–500 | 451–500 | Belief estimator only |
| D | 451–500 | 1–500 | Decision model only |

All four can use a memory of seeing the bed on step 100. For A, the
learner treats the memory carried into episode 2 as a fixed input.
It can still update both models on the new move. In C and D the last
50 steps include no sighting. A component trained through those 50
steps can learn how to use or retain an earlier clue, but the error
cannot reach its original processing of the sighting along that path.

Inspect the permitted paths separately from the updates that occurred.
A long path can still yield no useful signal. Keep yesterday’s actions
unscored and the episode rewards separate.

### Replaying a decision after the brain has changed

This design requires [teaching](../roadmap.md#brains) and [memory per component](../roadmap.md#brains).

At version 7 a worker saw the bed on step 100. Save its permitted
observations and each component’s memory immediately before the first
move of episode 2. Continue training to version 12. The same observations
may now lead to a different memory.

Start four copies from version 12. Teach each the same recorded move.
Keep the two components compatible and their earlier inputs independent
for this comparison. [Choose the source of memory for each component](brains.md#which-memory-should-the-learner-start-from).
Here **recorded** means reading the saved state from version 7.
**Reconstructed** means replaying the 500 earlier steps with version 12.

| Copy | Belief estimator | Decision model |
| --- | --- | --- |
| A | Recorded | Recorded |
| B | Reconstructed | Reconstructed |
| C | Recorded | Reconstructed |
| D | Reconstructed | Recorded |

Score only the new move. Set both [backpropagation spans](#teaching-a-worker-what-to-remember)
to zero for earlier steps. Compare predictions before the update.
All four use version 12 to make the new choice. None is guaranteed
to reproduce the original choice.

**Illustrative warnings for C**

- **Compiler.** “The belief estimator will use a saved memory. The
  decision model will rebuild its memory from 500 earlier steps.
  The two memories may describe the same experience differently.”
- **Trainer before launch.** “Worker C will use the belief memory
  recorded by version 7 before episode 2, step 1. The decision model
  will reconstruct that history with version 12. To rebuild both
  memories with version 12, change the belief estimator’s source.”

If the compiler already knows the versions, include them there too.
If version 7’s memory is incompatible, stop before training and explain
the mismatch. Quietly rebuilding both memories would turn C into B.

### Four brains sending and interpreting signals

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [several brains, rules as brains and signals](../roadmap.md#brains).

The design puts four workers in one world with the same trained decision
model in four different brains. Every worker sends a signal and interprets one.
Keep the decision weights fixed for this comparison.

| Worker | Chooses what to send | Interprets what arrives |
| --- | --- | --- |
| P | Authored | Authored |
| Q | Authored | Learned |
| R | Learned | Authored |
| S | Learned | Learned |

Give each worker a view of one job site. Each must decide whether to
travel to a different site whose opening status it cannot see. For this
example, send one symbol around each link in **P → Q → R → S → P**.
On the next tick each worker receives its neighbour’s symbol and decides
whether to visit that neighbour’s site. All sites draw on one shared
unit of work. Only one worker can earn the payment.

P and Q send a circle for open and a triangle for closed. P and R read
those symbols using the same rule. A report that a site is open still
leaves the worker free to stay home. R and S use learned behaviour to
choose their symbols. Q and S use learned behaviour to interpret them.

Watch S in particular. It sends its own signal to P and receives one
from R. If P acts on a misleading report, inspect what S saw, what it
sent, what P received and how P’s rule interpreted it before looking
at who got paid.
The delivery pattern, symbols, timing and shared payment are all author
choices for this example.

### Eight brains choosing whom to tell

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [addressed signals](../roadmap.md#brains).

The design keeps the four ways of sending and interpreting a symbol and
gives each an
[authored and a learned way of choosing the recipient](brains.md#choosing-who-receives-a-signal).
Put all eight workers in **one shared world** with one remaining payment.
Use the same trained decision model, unchanged, in all eight brains.

| Worker | Select a recipient | Choose a symbol | Interpret a received symbol |
| --- | --- | --- | --- |
| P | Authored | Authored | Authored |
| Q | Authored | Authored | Learned |
| R | Authored | Learned | Authored |
| S | Authored | Learned | Learned |
| T | Learned | Authored | Authored |
| U | Learned | Authored | Learned |
| V | Learned | Learned | Authored |
| W | Learned | Learned | Learned |

Replace the fixed ring with two permitted contacts per worker. For this
trial, each worker sends one symbol to one contact. Expose the positions
of both contacts. The authored rule picks the nearer one and uses the
declared contact order to break a tie.

Suppose P and T can each contact Q or V. W stands closer to P than either
of them but is outside P’s permitted set. If Q is nearer than V, P sends
to Q. T might pick V even if Q is nearer. Both may send a circle by the
same rule. The choice of recipient can change who races for the job.

If both pick Q, let Q receive both reports with their senders identified
on the next tick. V gets neither of those reports. Check who actually
received a symbol before interpreting anyone’s response. These delivery
rules are choices for this trial.

### Sixteen brains, one last shift

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [signals with a declared cost](../roadmap.md#brains).

The design uses the [eight communication setups](#eight-brains-choosing-whom-to-tell)
twice. Keep the same trained decision model in **sixteen different brains**
and bind them to sixteen workers in one shared world. Within each
[pair](brains.md#when-sending-consumes-an-action), use the same methods
for choosing recipients, sending and interpreting signals.

| Workers | Choice at tick 16 |
| --- | --- |
| P1, Q1, R1, S1, T1, U1, V1, W1 | Send a signal or take an ordinary action. Sending uses that tick’s action. |
| P2, Q2, R2, S2, T2, U2, V2, W2 | Send a signal alongside an ordinary action in the same tick. |

Let all sixteen reach the same job. There is one unit of work left and
[the job closes at tick 17](#the-job-closes-at-five). In this variation
workers may stay silent. Hold delivery timing fixed across the two groups.

Suppose P1 and P2 each send a circle to report that the job is open.
P1 has given up its last chance to claim the shift. P2 can also request
work at tick 16. Resolve P2’s request together with every other request
for that same unit. Only the successful worker gets paid. P2’s signal
still goes out if another worker wins.

If the recipients read both reports at tick 17, both reports were true
when sent and both are now stale. Check the sender’s legal combinations,
what it chose, which requests succeeded and when each signal arrived.
Rotate the starting positions and contacts before attributing an advantage
to the ability to send and work together.

### 48 brains, one world

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [signals with a declared delay](../roadmap.md#brains).

The design gives each of the sixteen setups three delivery rules. Use one trained
decision model in [48 distinct brains](brains.md#when-a-signal-arrives)
at the same time, subject to the available hardware. For this variation,
use an 8 × 8 grid with room for 48 workers. Keep one unit of work left
and the same closing time for everyone. All 48 can affect who gets paid.

In this example each sender’s setup determines the delay for its outgoing
signals. Suppose P1N, P1F and P1C all report at tick 13 that the job is
open. Each spends its action on sending. All three reports are true.

| Sender | Example delivery rule | First readable tick |
| --- | --- | --- |
| P1N | Deliver on the next tick. | 14 |
| P1F | Wait two ticks. | 15 |
| P1C | Wait one tick plus the number of grid steps to the recipient at send time. The recipient is three steps away. | 17 |

The job closes at tick 17. The last report arrives too late even if
nobody has claimed the shift. Either of the first two reports could also
be stale if someone claimed it before arrival. Compare with P2N, P2F and
P2C, who can try to take the job on the same tick they report it open.

Trace the sender, recipient, send tick, calculated or fixed delay, first
readable tick and the recipient’s next decision. Keep the observation
rules explicit. A viewer seeing the delivery time does not automatically
give the recipient access to the original timestamp.

### Attaching a camera to the worker

This design requires [authored sensors and images as inputs to a brain](../roadmap.md#viewer).

The design attaches [a camera](visualisation.md#give-an-agent-eyes)
to the worker’s face. A second copy of the same brain gets the same
view with identifying features masked. Compare their inputs at the
same decision. Turn the spectator’s camera. Neither worker should
receive a different reading. Turning the worker’s head can change
what it sees even if the spectator has closed the browser.

### The job closes at five

The opening hours in this design run today with one worker. The comparisons
between workers require [two workers in one world](../roadmap.md#two-workers-in-one-world) and [foresight](../roadmap.md#brains). A filter veto requires
[rules as brains](../roadmap.md#brains). A schedule for each worker requires the
[clocks and shifts library](../roadmap.md#world-rules).

The original job is always available. For this optional variation,
compose the hour in [VFS](../architecture/PRIMITIVES.md#clocks-and-dates)
as `tick % 24` and open from 9 inclusive to 17 exclusive. Sample
the hour at decision entry. The author will be able to use [the same clock](variables.md#one-clock-many-schedules)
with a different schedule for each worker. The current
[window helper](../architecture/STRATA.md#9-time) uses a level
period. This example needs only ordinary VFS arithmetic and comparisons.
Exhaustion can still accumulate in a world without a day cycle.

Imagine two otherwise identical worlds at tick 16. In one, the job closes at
17. In the other, it closes at 21. The worker is one move away. Moving and
interacting take separate decisions. Both jobs are open now, but only the
second will be open when the worker can next interact.

1. **World.** Can the worker reach the target? Does availability allow an
   interaction? Are any further requirements met when it resolves?
2. **Information.** The author might reveal just “open now”, or expose the
   remaining time derived from the same schedule. Can they change the closing
   time once without maintaining a second copy for the observation?
3. **Decision.** The sketch uses one `INTERACT` choice at the job and bed.
   A filter that vetoes that choice everywhere could also prevent rest.
   Can the policy distinguish the relevant target using permitted information?
4. **Explanation.** The viewer should distinguish a closed job, a failed
   requirement, a filter veto and another choice. Seeing a clock in the viewer
   tells us nothing about whether the worker saw it.

These are author choices about what the experiment tests. Hamlet needs
general ways to express and inspect them. The [interaction specification](../../openspec/specs/interaction-resolution/spec.md)
shows opening windows written as requirements.

**Vary [foresight](brains.md#configurable-foresight).** The design puts two
workers one move from the same job at tick 16. There is one unit of work left.
Both use the same trained decision model, see the same opening schedule
and can move now or wait a tick. Give one brain explicit foresight and turn
it off for the other. Both can draw on what they learned during training.

At a closing time of 17, even an immediate move leaves no time to work.
At 21, either worker can reach the job in time, but the rival may take the
last unit first. Compare each forecast with what happens on the chosen
path. Swap which worker has foresight. The comparison makes no assumption
about which brain will win.

**Change only the [source of prediction](brains.md#learned-and-authored-world-models).**
Give both workers foresight with the same depth and candidate count.
Keep the same trained decision model in both brains. One world model
learned to forecast the cost of work from experience. In the other, the
author declares that working adds 0.1 tiredness. The real job still adds
0.2 for either worker, plus the usual per-tick change. The forecast may
change a choice. Only the real interaction can consume the last unit.

### Nine workers using world models for training and play

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [imagined experience and foresight](../roadmap.md#brains).

A worker waited on a previous shift. What would have happened if it had
asked for work? The record tells us what happened when it waited. A
world model can supply a prediction for the choice it never made. The
student can [learn from that imagined experience](brains.md#learning-from-imagined-experience)
and can independently use predictions to plan its next real move.

**The design starts with nine copies of one trained brain.** Give them the same saved
decisions for practice. In this example, keep the learned predictor fixed
and use the same authored rule wherever an authored model appears. It
predicts that a successful shift adds 0.1 tiredness. The real increase
is 0.2, plus the usual per-tick change. Let each copy’s decision model
learn independently.

| Worker | Imagined experience during training | Foresight during play |
| --- | --- | --- |
| W1 | Learned | Learned |
| W2 | Learned | Authored |
| W3 | Learned | Disabled |
| W4 | Authored | Learned |
| W5 | Authored | Authored |
| W6 | Authored | Disabled |
| W7 | Disabled | Learned |
| W8 | Disabled | Authored |
| W9 | Disabled | Disabled |

**All nine then play together in one world.** Give them one remaining shift.
Keep foresight depth and candidate count the same wherever enabled.
Pause learning for this match so the author can see what each worker
brought from practice. Only actual requests enter the [contest for the
shift](#two-requests-for-one-unit). Pay the winner once.

- **W3, W6 and W9** act without foresight. Does W6 request work more
  often when tired after practising with the optimistic rule?
- **W7, W8 and W9** trained on real examples alone. Does W8 attempt a
  shift it would otherwise have avoided because its forecast is optimistic?
- **W2 and W4** swap the roles of the learned and authored models. Inspect
  the predictions used to teach each worker separately from the ones
  it consulted before acting.

Rotate starting positions across matches. Compare forecasts with results
for actions actually taken. A worker that waited has no observed result
for the request it imagined. Keep [predictions about rivals](#nine-brains-one-trained-model)
fixed across this experiment.

### Four ways to use confidence

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [imagined experience and foresight](../roadmap.md#brains) and
[teaching weights](../roadmap.md#brains).

The worker’s world model predicts it will get the last shift. A rival
is also close to the job. The model gives this forecast a confidence
of `0.25` on a scale from zero to one. That score is illustrative.
It carries no guarantee that the worker will win one race in four.

The design starts four copies of the same trained brain. All four practise on
imagined examples and use foresight. Vary only [how they use confidence](brains.md#confidence-in-an-imagined-future).
Try this with a learned world model and again with an authored one.

| Worker | Use confidence during training | Use confidence during play | Weight of this imagined example | Bonus for this forecast |
| --- | --- | --- | --- | --- |
| A | No | No | 1.0 | 4.0 |
| B | Yes | No | 0.25 | 4.0 |
| C | No | Yes | 1.0 | 1.0 |
| D | Yes | Yes | 0.25 | 1.0 |

**During practice**, use the constant VFS weight `1.0` for A and C.
For B and D, use the training forecast’s confidence as the weight for
this objective in the decision model. Keep the weights for real examples
fixed.

**During play**, the author gives a predicted win a bonus of `4.0` in
the score for requesting work. C and D use `4.0 * confidence` instead.
Use the current forecast’s confidence here. The table assumes both
forecasts happened to have the same confidence. The bonus changes how
the brain ranks choices. The job still pays the same wage.

Run all four workers together for one shift. Inspect the forecasts,
scores, actual requests and the winner. A worker that waited cannot
tell us whether its prediction of winning was right. For another
experiment, favour uncertain choices with `4.0 * (1.0 - confidence)`.
The worker must still respect any active veto.

### Changing goals before closing time

This design requires [several brains in one worker](../roadmap.md#brains).

For this variation, the worker **starts tick 16 at the job**. It arrived
on the previous move. Its goal of reaching the job is complete, and
there is one shift left. The job closes at tick 17. The author has
declared that the worker must have the goal of earning a wage to request
work. Hold the worker’s information and the opening hours fixed.

| How the author divides the decisions | At tick 16 | At tick 17 |
| --- | --- | --- |
| One brain chooses both the goal and the action. | The brain selects “earn a wage” and can request work immediately using the same observation. | The job is closed. Any request at tick 16 was subject to the usual rules for competing workers. |
| One brain chooses the goal and a second follows its instructions. | The first brain selects “earn a wage”. The second still sees the previous instruction. | The second brain can now read “earn a wage”. It has missed the shift. |

[Decision 6](brains.md#choosing-a-goal-and-acting-on-it) explains the
difference. Inspect when the goal changed, when the acting brain could
use it and whether the worker actually requested work. An immediate
request can still lose to a rival. In either case, the worker can pursue
another goal while the episode continues.

### Two copies of one trained arbiter

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [arbitration inside one agent](../roadmap.md#brains).

The design puts East and West at the same job in **one world** with one shift left.
Each worker has two local brains, A and B, competing to choose its action.
Both requesting work and waiting are legal. Give each worker a copy of
[the same trained arbiter](brains.md#can-a-learned-arbiter-see-the-current-proposals).
Freeze the weights for the match and keep each copy’s memory separate.

| Worker | A proposes | B proposes | What the arbiter sees this tick |
| --- | --- | --- | --- |
| East | Request work | Wait | A and B and their proposed actions |
| West | Request work | Wait | A and B with both proposed actions withheld |

Both copies can choose A or B. East can see who wants to work. West can
use permitted observations and history to guess. Keep the candidate order
fixed. Use the model’s declared representation for missing proposals.
A score, mask or ordering derived from a hidden choice could give it away.

**Swap the proposals.** Repeat the decision with A waiting and B requesting
work for each worker. Hold the earlier observations, memories and random
draws fixed. West’s arbiter must pick the same **brain** as before. If it
picked A both times, West now waits. East’s arbiter could switch to B and
still request work. Seeing the proposals need not change its choice.

Inspect the selected brain and each worker’s resulting action. If both
request work, [resolve the contest once](#two-requests-for-one-unit).
Winning the shift is a separate outcome from winning control of a worker.

### An exception to a veto

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [vetoes](../roadmap.md#brains).

The design places two workers at the same job and offers each two legal actions,
work and wait. The author explicitly declares waiting. Let each worker
see its tiredness and the time left before the job closes at tick 17.
For this example the author defines exhaustion as tiredness above 0.8.

Give two brains the same trained model. Change only the condition under
which each brain vetoes work. The table compares decisions with tiredness
held at 0.9. Each row is a separate starting state.

| Tick | A vetoes work when exhausted | B vetoes work when exhausted and another working tick remains |
| --- | --- | --- |
| 15 | Only wait remains. | Only wait remains. |
| 16 | Only wait remains. | Work and wait both remain. |

At tick 16 a rule insisting on work cannot make A work. Random exploration
cannot pick work for A either. B’s veto condition is false on that tick.
Without the instruction to work, B can either request work or wait.
At tick 17 the world closes the job for both.

[Decision 7](brains.md#when-a-rule-insists-on-a-forbidden-choice)
keeps the exception inside B’s condition. Inspect the legal actions, the
inputs to each condition, which vetoes applied, and the choices left
before selection. This distinguishes an exception from a broken veto.

Use tick 16 as the successor of a prior decision. Suppose the value
estimates are 9 for work and 4 for wait. For a [constrained maximum](brains.md#which-choices-can-teach-a-value),
A uses 4 and B uses 9. The VFS veto applies to A's successor even
when the teacher once recommended working. Learning an unrestricted
estimate requires a separate explicit objective.

### When the worker cannot choose

This design requires [vetoes, an author's default action and a decision trace](../roadmap.md#brains).

The design uses worker A from [the veto comparison](#an-exception-to-a-veto).
For this variation, the author declares a simple policy that requests
work at tiredness 0.8 or below and otherwise makes no proposal. Name
**wait** as the [default action](brains.md#an-author-specified-default-action).
Keep the veto on work while exhausted and add a veto on waiting on
the last tick before closing.

**Before the run**, suppose the author mistakenly names “pause”.
This experiment defines work and wait. The compiler must reject the
unknown default and point to its declaration. Correct it to “wait”
and compare these starting states.

| Tick | Ordinary proposal | Result |
| --- | --- | --- |
| 15 | None. Tiredness is 0.9. | Wait is legal and permitted. Record that the author’s default supplied the action. |
| 16 | None. Tiredness is 0.9. | Wait is legal but vetoed. Report the defect. No action fires. |
| 16 | Work. Tiredness is 0.3. | The worker requests work. The default is unused, so its veto causes no error. |

[Decision 7a](brains.md#when-no-choice-survives) calls for a trainer
diagnostic for the exhausted worker on tick 16. Here is one way it
could read. The identifiers and rule names are illustrative.

> **Worker A cannot take its default action, wait.** Both legal actions
> were vetoed.
>
> Schoolyard · world 3 · episode 8 · tick 16 · worker A · brain A
>
> The policy made no proposal. The author named **wait** as the default.
>
> - **Work** was legal. The rule “No work while exhausted” excluded it.
>   Tiredness was 0.9, above the declared limit of 0.8.
> - **Wait** was legal. The rule “No waiting on the last tick” excluded it.
>   The job closes at tick 17. This was the last working tick.
>
> No action was selected. Review the two conditions in brain A.

Show the author where each rule was declared. Use the state at the
decision, before any further change to tiredness or the clock. An
author can now decide whether the worker should be allowed to wait
or work in that situation. The trainer cannot infer which rule to relax.
Without a declared default, the same conflict on tick 16 would still
be an error. The trainer would report that no default was specified.

If the trainer silently waited, an observer might conclude the worker
was saving its energy. The experiment would also let another worker
claim the job unopposed. The substitution would change what both
workers could learn from this match.

### Teacher and student in one world

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [a policy made of rules and teaching](../roadmap.md#brains).

[Teaching from a non-ML policy](brains.md#learning-from-a-non-ml-policy)
asks a different question. “Working adds 0.1 tiredness” predicts a result.
“Wait when tired, otherwise take the job if available” describes choices.
For a small example, allow both workers at the job. Give them two choices,
taking work when available and waiting. Expose the remaining stock. Define
“tired” with an authored threshold. In this variation one tick of waiting
can lower tiredness below the threshold.

The design trains a model from that policy. Bind the original teacher to one worker
and its student to the other in a **single shared world** with one unit
of work left. Let the student act without the teacher directing it. If
they both try to work, resolve the conflict once. If the student takes
the job while the teacher waits, the teacher should see that the job
has gone when it is ready to work.

Keep the job open for another tick. Repeat with two units of work. If the
student again takes one while the teacher waits, the teacher can now
request the remaining unit. Compare its choices across the two trials.
The student may copy the teacher, find a better strategy or fare worse.

### One teacher and two students

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [teaching](../roadmap.md#brains).

The design keeps the teacher’s rules and trains [two separate models](brains.md#one-teacher-two-learning-objectives)
from that same policy. For this variation, let the author reward a successful
claim with +1 and an unsuccessful attempt with 0. These rewards are separate
from the worker’s money.

Suppose the teacher sees one unit of work, asks for it and loses the
tie-break. For imitation, the example says “request work”. For learning
from experience, it says “this request earned 0 and left no work available”.
Neither student can tell from this example alone what waiting would have
earned.

Now allow three workers at the job. Bind the original teacher, the imitation
student and the experience student to one worker each. Start with one unit
left. If all three request it, apply the [contention rule](#two-requests-for-one-unit)
once across all three requests. Only one worker gets paid. If one waits,
the other two can still compete with each other. All three see the effect
on the remaining stock at the next decision.

Compare **who made the same choice as the teacher** with **who earned the
reward**. A student can match the teacher exactly and lose the tie-break.
Look at the requests as well as the result.

### Two students with different observations

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [teaching](../roadmap.md#brains).

[Decision 8](brains.md#learning-without-observing-the-world) changes
what students can see. In this variation **both students learn by
imitation**. The teacher requests work at tiredness 0.8 or below and
waits above it. Keep the job open and give both students the same
examples of the teacher’s executed actions.

| Teacher’s tiredness | Input to student A | Input to student B | Action both learn to imitate |
| --- | --- | --- | --- |
| 0.2 | 0.2 | Constant | Work |
| 0.4 | 0.4 | Constant | Work |
| 0.7 | 0.7 | Constant | Work |
| 0.9 | 0.9 | Constant | Wait |

These four examples illustrate the information available to each student.
A can associate a different choice with higher tiredness. B receives the
same input for all four examples, so it can learn a general preference
but cannot tell which example calls for waiting. The example counts do
not prescribe the students’ eventual choices.

**The three-way match.** Put the original teacher and both trained
students at the same job with one shift left. The teacher applies its
rule to its own tiredness. A now sees its own tiredness. B still receives
the constant input. Give neither student memory, a clock, a veto tied
to tiredness or access to another worker’s choice. Freeze the students’
weights for this comparison.

Work and wait are both legal for all three. Resolve all requests for
the shift [together](#two-requests-for-one-unit) and end the trial after
this decision. If the teacher and A both wait while B requests work,
B gets the shift. If all three request it, any one can win the declared
tie-break. A single win says little about what each student learned.

Repeat on held-out starting states with rested and tired workers. Compare
each student’s preferences and actions against the teacher’s rule at
**that student’s own tiredness**. Score who won the shift separately.
The viewer can use tiredness for this comparison without revealing it
to B. These controls illustrate one experiment and leave [learning during
play](#learning-from-rivals-during-play) available in other matches.

### Why did the worker wait?

This design requires [a decision trace with an optional self-reported reason](../roadmap.md#brains).

The design takes [student B](#two-students-with-different-observations), whose
policy input stays constant. For this example, the author gives B
a rule that emits the same reason symbol whenever it chooses to wait.
The author labels that symbol “I’m too tired”. B can follow this rule
without knowing its tiredness.

| Viewer entry for the same decision | What the viewer can show |
| --- | --- |
| Worker state | B’s tiredness is 0.2. The author’s exhaustion threshold is 0.8. |
| Input to B | A constant. B received no tiredness value. |
| Decision trace | Work and wait were legal. B chose wait. No veto or default supplied that choice. |
| B’s self-report | “I’m too tired.” |

The report conflicts with the state visible to the spectator. Now
raise B’s tiredness to 0.9. If B waits again, the same report fits the
facts. In both cases the rule depends only on the chosen action.
Agreement alone cannot show that B sensed tiredness. Disagreement
alone cannot establish deception.

Try the same decision with reporting disabled. The viewer should still
show the recorded facts and leave B’s reason blank. If a [veto](#an-exception-to-a-veto)
forces a different worker to wait, show the veto in that worker’s trace.
Only a reason supplied by the worker’s brain counts as a [self-report](brains.md#what-a-decision-trace-can-show).

### A manual curriculum

This design requires [teaching from demonstrations](../roadmap.md#brains), [new lessons
during training](../roadmap.md#training-and-evidence) and [saves after a completed tick](../roadmap.md#training-and-evidence).

A student misses the last shift. Did it wait too long to ask for work?
Did a rule block its request? Did another worker get there first?
An author will be able to use [saved demonstrations](brains.md#reusing-demonstrations-from-an-earlier-run)
to teach those distinctions one at a time.

In an earlier experiment, save the teacher’s decisions, the observations
behind them and what happened next. Include the original proposals where
the teacher made them. In a new experiment, choose lessons and put them
in the order you want the student to study them.

| Lesson | Examples to select | What to look for |
| --- | --- | --- |
| 1 · When to work | The teacher asks for work when rested and waits when tired. | Does the student change its choice when its tiredness changes? |
| 2 · When a rule intervenes | The teacher proposes work while exhausted. A veto excludes work and the teacher waits. | Does the student copy the proposal or the executed action? |
| 3 · When a rival wins | Two workers request the last shift. Keep examples where the teacher wins and where it loses. | Can the student distinguish requesting work from getting paid? |

**Teach by hand.** Start with lesson 1. If the student still tries to
work while exhausted, make lesson 2 its next exercise. If it waits at
the right times but keeps losing the last job, try lesson 3. You can
choose the next lesson between runs without setting a score threshold.

**Record a lesson after training starts.** If the student misses a shift
in a way you have never seen, record another teacher handling it. Use
the [declared teaching input](compiler.md#a-new-lesson-during-training)
to offer that recording to the current student. A student imitating
proposals needs the original proposal, even when the teacher waited.
If it is missing, explain the refusal and keep the current lesson.
If accepted, mark the run hand-steered and save the exact examples,
recipient and time of the change for resume.

**Pause a long match.** Save after [a completed tick](execution-and-training.md#save-the-turn-you-just-finished)
while a shift is still in progress. Resume without paying twice or
losing the lesson. If a validation match becomes teaching material,
record its new role. Keep [the final comparison](execution-and-training.md#choose-which-save-to-test)
separate from the examples that helped select the student.

**Reuse the same material.** Train two fresh students from the same
saved decisions. A imitates proposals and B imitates executed actions.
For this comparison choose examples with both targets recorded. Keep
the order and training budget the same. Alternatively, keep the objective
fixed and vary the lesson order to see whether it affects learning.

**Play the match.** Bring both students and the original teacher into
one shared world with a fresh shift to claim. The teacher now responds
to both students. Compare their decisions on examples held out of the
lessons and record who wins the shift separately.

### Training a deliberately weak player

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and a new learner that starts from
[trained features with fresh action scores](../roadmap.md#training-and-evidence).

Train a worker to earn money. In a new run, penalise every tick above
0.8 tiredness. Keep the [job, bed and available choices](#one-worker-then-two)
unchanged. A tired worker who accepts another paid shift still earns
money. The new reward discourages that perfectly valid choice.

The design puts two students in the same world. Give both a copy of the same trained
encoder, which turns observations into features. Change only how they
[start scoring actions](brains.md#what-can-a-new-learner-inherit-when-the-reward-changes).

| Student | Starting parameters for action scores | Reward during further training |
| --- | --- | --- |
| A | Fresh | Penalise exhaustion |
| B | Copied from the worker trained to earn money | Penalise exhaustion |

Compare their choices before further training and after equal practice.
When each can legally take a shift while already tired, how often does
it do so? Record those opportunities, requests, earnings and penalties
separately. Losing a contest for the shift can hide a worker’s preference.

The author might want an opponent who reliably overworks. A student who
earns less reward can be the better fit. The old weights might help
produce that behaviour. The match tests whether they do.

### One trained brain, three workers

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [objectives and freezes per component](../roadmap.md#brains).

A trained worker keeps underestimating how tiring work is. Would it
benefit more from learning to forecast the cost or from learning when
to wait? Save the whole brain once. Make two independent copies from
that save and [choose what each copy can learn](brains.md#teaching-one-part-of-a-brain).

| Worker | World model | Decision model | Lesson before the match |
| --- | --- | --- | --- |
| Original | Unchanged | Unchanged | Keep the saved brain as it was. |
| A | Train | Unchanged | Predict tiredness after the next tick from recorded requests and waits. Include both successful and unsuccessful requests. |
| B | Unchanged | Train | Use the same examples to imitate the teacher’s executed choices between requesting work and waiting. |

Keep every other learned component fixed. Before the match, check the
two copies against the original. On fresh examples, compare A’s forecasts
with observed tiredness and B’s choices with the teacher’s. A correct
forecast of the cost of working need not make a worker choose to rest.

**All three then play together.** Bind one brain to each worker in the
same world. Give them the same foresight settings and one remaining shift
between them. Turn learning off for this comparison. Each worker still
observes, remembers and acts independently. Resolve competing requests
using the [same rule for everyone](#two-requests-for-one-unit).

Compare what each worker predicted, what it requested and who got paid.
If A starts waiting, its unchanged decision model may be responding to
a new forecast. If B wins, check whether it won a tie. Repeat with the
starting positions rotated. The two lessons use different objectives,
so a match alone cannot tell us which component is generally worth training.

### Five brains competing for one shift

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [several brains and objectives per component](../roadmap.md#brains).

The design starts with [the original, A and B](#one-trained-brain-three-workers)
and builds **C** by [combining the two trained components](brains.md#combining-parts-from-separately-trained-brains).
Use A’s world model and B’s decision model exactly as saved. At this point the author
will be able to run a four-worker match to see how well they work together.

Now copy C to make **D**. In D alone, [train both models together](brains.md#training-the-combined-brain).
For example, use fresh demonstrations to practise predicting tiredness
and choosing when to work in the same lesson. Keep the rest of the brain
fixed. Save D separately so C is still available for comparison.

| Worker | World model | Decision model | What the worker brings to the match |
| --- | --- | --- | --- |
| Original | Original | Original | The trained brain before either lesson |
| A | Retrained in A | Original | Practice predicting the cost of work |
| B | Original | Retrained in B | Practice deciding when to work |
| C | From A | From B | Both lessons, with no further training |
| D | From C, trained jointly | From C, trained jointly | Practice using the two models together |

**All five play in one world at the same time.** Give each worker its own
observations and memory. Keep the rules and foresight settings identical.
Pause learning for this match. There is one shift left. If several
workers request it, [resolve the contest once](#two-requests-for-one-unit)
and pay only the winner.

**Compare C and D.** Did D learn to wait when a shift would exhaust it?
Check the forecasts on fresh examples and the decisions each worker made.
D had extra practice. To ask whether training *together* helped, give
another copy of C the same practice with the models trained separately
and compare again. A single win can also come down to the tie-break.

### Two copies of C with different teaching weights

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [objectives and weights per component](../roadmap.md#brains).

The design makes two fresh copies, **C1** and **C2**, of [C as first assembled](#five-brains-competing-for-one-shift).
Use the same teacher demonstrations, lesson order and training budget.
Both copies train both models. Change just one setting. How much should
imitating the teacher influence the world model?

The author can [set a weight for each objective in each component](brains.md#which-objectives-can-change-each-component).
Read down each column. The first two rows give the original comparison.
Add the third to see how the decision models can [learn from experience](#learning-two-ways-from-one-teacher)
at the same time. Each entry gives the value of a constant VFS weight
function. For example, the author writes `3.0` for a weight of three.

| Objective | C1 world model | C1 decision model | C2 world model | C2 decision model |
| --- | --- | --- | --- | --- |
| Predict tiredness after the next tick | 3 | 0 | 3 | 0 |
| Imitate the teacher’s executed choice | 0 | 3 | 1 | 3 |
| Learn from the consequences of the teacher’s choice | 0 | 1 | 0 | 1 |

Both decision models give imitation three parts to one part experience.
C1’s world model learns only from forecast errors. C2’s world model gives
forecasting three parts to one part imitation. Both decision models can
use forecasts, even when imitation has zero weight for the world model.

For example, both copies might correctly predict how tired the teacher
will be after waiting, yet prefer to work when the teacher waited.
Only C2 allows that disagreement to train its world model. To give it
more influence, raise the **1** in C2’s world model column to **2**.
Every other declared weight stays the same.

**Race three workers in one world.** Run C1 and C2 against each other
and the unchanged original brain from [before A and B](#one-trained-brain-three-workers).
For a closer comparison with their starting point, use untouched C as
the third worker in a second match. Keep learning off during evaluation.
Check forecast accuracy and agreement with the teacher on fresh examples,
then compare who requests the last shift and who gets paid.

### A weight that changes during a lesson

This design requires [teaching weights calculated with VFS](../roadmap.md#brains).

Return to [C2](#two-copies-of-c-with-different-teaching-weights). Let the
teacher’s choices influence the world model early on. Gradually leave
that model to learn from the accuracy of its own forecasts. Keep the
decision model’s mix of imitation and experience fixed.

Change the [VFS weight function](brains.md#calculating-teaching-weights-with-vfs)
for imitation in C2’s world model from the constant float `1.0` to a
function of progress.
Here `p` represents the fraction of the planned lesson completed, from
0 to 1. The name illustrates a declared training input.

```text
clamp(4.0 * (1.0 - p) ** 2.0, 0.0, 2.0)
```

The expression uses the existing syntax. It does not compile as a
teaching weight today, because teaching weights and the training input
`p` are not built.

| Lesson completed | World model forecast weight | World model imitation weight | Decision model imitation weight | Decision model experience weight |
| --- | --- | --- | --- | --- |
| 0% | 3 | 2 | 3 | 1 |
| 50% | 3 | 1 | 3 | 1 |
| 75% | 3 | 0.25 | 3 | 1 |
| 100% | 3 | 0 | 3 | 1 |

The cap keeps imitation at two early in the lesson. Halfway through,
the weights match the fixed example. At the end, the world model still
has a forecast objective. The decision model can still learn to imitate.
The shift pays the same wage throughout.

### Mixing a lesson down to zero and freezing a component

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [objectives and freezes per component](../roadmap.md#brains).

**The design runs two copies of the same trained brain in one world.** Take one
checkpoint of [C2](#two-copies-of-c-with-different-teaching-weights).
Give East and West independent copies, including the same initial
optimiser history. Let them compete for the last shift. Both can consult
their world models. Both decision models keep learning with the same
teaching weights.

[Enable conditional freezing explicitly](authoring-from-primitives.md#advanced-primitives-and-explicit-enablement)
in the experiment. Apply it only to East’s world model. Set every teaching
weight for West’s world model to the VFS constant `0.0`. The three weights
below follow C2’s forecast, imitation and experience objectives.

| Worker | World model teaching weights | World model freeze | What a scheduled update can change |
| --- | --- | --- | --- |
| East | 3, 1, 0 | Active throughout the match | Neither the world model’s learned parameters nor its optimiser state can change. |
| West | 0, 0, 0 | Off | No new teaching signal. Existing momentum can still move parameters and the optimiser can advance. |

**Inspect the first update.** Suppose a parameter starts at 0.60 in both
copies. For this example, the optimiser’s stored momentum would add 0.02
on a step with zero new gradient. East stays at 0.60. West reaches 0.62.
Without that momentum both might stay at 0.60. Check the freeze condition,
optimiser step count and state as well as the parameter. A win or a change
of action alone cannot establish whether the world model learned.

**Try a conditional trigger.** Instead of keeping East’s freeze active
throughout, use [a VFS condition](brains.md#does-zero-teaching-weight-pause-the-optimiser)
that holds when East consults its forecast. An unused forecast computed
in advance does not count.

**Now try delayed learning.** A worker consults the forecast on turn 16.
There is no update that turn. On turn 30, the learner samples turns 16
and 17 together. Compare three declarations for its world model.

- Freeze on turn 16 alone. The freeze has expired by turn 30.
- Give turn 16 zero teaching weight when replayed. Turn 17 can still teach.
- Freeze the component for any update containing a turn that used the
  forecast. Neither example can change that component in this update.

**Try the third rule through a library.** Conditional freezing requires
explicit opt-in whether the author writes the rule directly, selects a
Hamlet starter or imports a community library that uses the starter.
Without the experiment’s opt-in, all three must produce a
[compiler explanation](authoring-from-primitives.md#example-compiler-message).
Check that it names the primitive, explains why turn 17 also loses its
lesson and shows the author exactly what to add to the experiment.
Once enabled, all three forms should freeze the same updates.

### Practising a mistake until it gets easier

This design requires [teaching weights calculated with VFS](../roadmap.md#brains).

The design gives extra weight to examples where a tired teacher waited and the
student misjudged how tired the teacher would be at the next tick.
Start again with C2’s fixed weights. This time change only the world
model’s forecast weight from `3.0` to a [function of three inputs](brains.md#weighting-an-example-when-it-is-reused).

- `tiredness` is the teacher’s recorded value when it chose to wait.
- `error` is the absolute difference between the student’s current forecast
  and the recorded next value, calculated before the update.
- `p` is the fraction of the lesson completed.

For the saved waits, use this illustrative VFS expression.

```text
if tiredness > 0.8 then 3.0 + 4.0 * error * (1.0 - p) else 3.0
```

The expression uses the existing syntax. It does not compile as a
teaching weight today, because teaching weights and the inputs `error`
and `p` are not built.

| Update | Saved wait | Tiredness | Current error | Progress | Forecast weight |
| --- | --- | --- | --- | --- | --- |
| First | A | 0.5 | 0.25 | 0% | 3.0 |
| First | B | 0.9 | 0.25 | 0% | 4.0 |
| Later | B | 0.9 | 0.125 | 50% | 3.25 |

The first update includes both waits. Only B gets extra weight. Halfway
through the lesson the same B receives less because the forecast is
closer and the lesson has advanced. The saved example stays unchanged.
The author can inspect the difference without sampling B more often.

### Learning to change a confidence score

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [teaching weights](../roadmap.md#brains).

The design puts two copies of the same trained brain in one world. East and West
compete for the last shift. Give both a saved example of a worker
accepting a shift and the tiredness recorded afterwards. Each world
model predicts the worker’s tiredness and reports its **current**
confidence in that forecast.

For both, multiply the forecast loss by that confidence. [Enable training
through the weight](brains.md#can-a-lesson-train-the-model-that-sets-its-weight)
in the experiment and select the extra path for West alone. Give both
models the same starting state and leave both unfrozen.

| Worker | Forecast loss | Live confidence | Weighted loss | What this lesson can train directly |
| --- | --- | --- | --- | --- |
| East | 1.0 | 0.8 | 0.8 | The forecast. Confidence scales the lesson. |
| West | 1.0 | 0.8 | 0.8 | The forecast and, through its weight, the confidence report. |

**What if confidence falls to 0.2?** With the same forecast loss of 1.0,
either worker would now score 0.2 on the weighted loss. Only West’s
lesson directly rewards lowering confidence. East’s confidence could
still change if the two outputs share parameters. A lower weighted loss
alone tells us little about the accuracy of either forecast.

Compare forecast errors and confidence on fresh examples. Inspect the
training paths and the workers’ choices in the match. The experiment
allows West to learn to reduce its own penalty. It makes no prediction
that West will do so.

**Check the boundary.** Replacing the current score with a saved score
removes the path back to the model that produced it. Freezing West’s
world model blocks changes to it even with the extra path enabled.

### Only West can train the teacher

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [several brains and teaching weights](../roadmap.md#brains).

The design runs East, West and a learned teacher together in one world. Both students
practise predicting tiredness after a shift. This time, the teacher
computes a fresh confidence score for the same saved example during
training. Use that score to weight both students’ forecast losses.

[Enable learning through the weight](brains.md#can-a-lesson-train-the-model-that-sets-its-weight)
and explicitly connect **West’s forecast loss to the teacher’s confidence
component**. East has no such connection. Each brain has its own learner.

| Student | Forecast loss | Teacher confidence | Weighted loss | May this loss train the teacher? |
| --- | --- | --- | --- | --- |
| East | 0.25 | 0.8 | 0.20 | No |
| West | 1.00 | 0.8 | 0.80 | Yes, through the confidence score |

Both students can improve their own forecasts. Only the teacher’s learner
can change its confidence model. For this comparison, give that component
no other training objective. Inspect the signal from West before the
teacher updates. Changing East’s error alone must leave that signal
unchanged when all other inputs and the teacher version stay fixed.

**Look one lesson ahead.** If the teacher learns to report less confidence
after West’s error, both students may receive a lower weight next time.
That change in East’s lesson does not imply East trained the teacher.
Compare each student’s accuracy as well as its weighted loss.

**Freeze the teacher’s confidence component.** The teacher can still
supply scores. [West’s permission](brains.md#can-a-students-loss-train-a-separate-teacher)
remains declared, but its loss cannot change the frozen component.
Repeat with a recorded score to see the separate case where no live
calculation connects the lesson to the teacher.

### A random weight each turn

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [teaching weights calculated with VFS](../roadmap.md#brains).

The design trains a student against a strong, already trained opponent in
the same world. Keep the opponent’s learned weights fixed. It can still react to
the student. Let the student learn from its own experience and imitate
the opponent’s decisions.

**What happens if the importance of imitation changes at random each
turn?** Use two [VFS weight functions](brains.md#calculating-teaching-weights-with-vfs)
for the student’s decision model. Give its own experience a constant
`1.0`. For imitation, [draw a uniform value](../config-schemas/expressions.md#sampling)
from zero up to, but excluding, one.

```text
uniform(0.0, 1.0)
```

`uniform` is an existing sampling function. It cannot yet set a
teaching weight, because teaching weights are not built.

| Opponent’s turn | Illustrative imitation weight | Experience weight |
| --- | --- | --- |
| 14 | 0.20 | 1.0 |
| 15 | 0.90 | 1.0 |
| 16 | 0.40 | 1.0 |

Here the author wants **one draw per opponent decision**. Retain that
draw with the example. If the learner sees turn 15 twice, both uses
have weight 0.90. Drawing afresh each time the learner studies turn 15
would ask a different question. The weight affects the student’s update.
It leaves the opponent’s policy, the wage and the job’s tie-break alone.

**Repeat with the same seed.** Under the [VFS determinism rule](authoring-from-primitives.md#determinism-within-a-seed),
an identical run gives the same weights on turns 14, 15 and 16. Resume
from the same checkpoint and the sequence continues where it left off.
The values above illustrate the rule. They are not measurements from a run.

For comparison, start the same student again with imitation fixed at
`0.5`, the mean of the uniform distribution. Compare what it learns
against the same opponent. The author can try both experiments by changing
one expression, even if neither produces a better player.

### Learning from rivals during play

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [learning from rivals](../roadmap.md#brains).

The design runs another three-worker match, this time for training. Keep both students’
earlier learning. [Choose who teaches each student](brains.md#who-learns-from-whom-during-play)
while they compete. Give A examples from the teacher and B. Let B learn
only from its own play.

Suppose all three request the last job and B wins. The world pays B once.
A can train on the teacher’s unsuccessful request and B’s successful one.
B can train on its own win. If A wins next time, B can learn from its own
failed attempt without receiving a copy of A’s winning decision.

Now remove B from A’s list of sources. B can still take the job from A.
Look at which workers supplied the examples used in A’s updates. The
authored change affects the flow of examples while leaving all three
workers in the same contest.

### Learning two ways from one teacher

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [teaching](../roadmap.md#brains).

Return to the match with both rivals teaching A. B still learns only from
its own play. A can [combine objectives](brains.md#combining-objectives-for-one-student)
for the teacher while using only experience from B.

Suppose the teacher asks for the last job and B wins. The teacher’s single
attempt gives A two things to learn at once. It can learn to make the same
request and learn that the request earned zero on this occasion. B’s win
remains a separate example from B’s perspective.

| Try these relative weights for A’s teacher | Imitation | Experience |
| --- | --- | --- |
| Emphasise the teacher’s choice | 3 | 1 |
| Give both objectives the same weight | 2 | 2 |
| Emphasise the outcome | 1 | 3 |

These examples keep the sum of the two weights at four. Keep the settings
for B’s examples and the job rules fixed. Inspect each objective’s
contribution to A’s training. Then compare how often A agrees with the
teacher and how often A gets paid. A 3 to 1
weighting makes no prediction that A will copy three moves out of four.

### One teacher, two imitation targets

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [vetoes and teaching](../roadmap.md#brains).

Keep A, B and the teacher in the same training match. Change the teacher’s
rule so it proposes work whenever the job is open. At tick 15 it proposes
work. Its tiredness is 0.9, so [a hard veto](#an-exception-to-a-veto)
excludes work. The teacher waits and B takes the last shift.

[Decision 7c](brains.md#learning-from-a-corrected-choice) lets A use
**both targets together** for this one teacher decision. A can also
learn from the consequences of waiting. B still learns only from its own
play. Keep A’s settings for learning from B fixed.

| Example settings for A | Imitate the proposal to work | Imitate the executed wait | Learn from the experience of waiting |
| --- | --- | --- | --- |
| Emphasise the proposal | 3 | 1 | 2 |
| Give both imitation targets equal weight | 2 | 2 | 2 |
| Emphasise the executed action | 1 | 3 | 2 |

Each row trains **one student**. The four parts of imitation and two
parts of experience are illustrative. They keep the total imitation
weight fixed while the author changes what A imitates. In the first row, the weight on
the proposal is three times the weight on waiting in the same update.
The student’s eventual choice frequencies depend on what it learns.

Inspect how each target contributed to the update. In later decisions
where the teacher’s proposal and action differ, compare A’s agreement
with each separately. The teacher’s experience tells A what happened
when it waited. B’s successful request is a different participant’s
experience.

Now use [the earlier rule that made no proposal](#when-the-worker-cannot-choose)
at tick 15. The same wait came from the teacher’s declared default.
This example has an executed action to imitate and no proposal to copy.

### When to reduce imitation

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world), [teaching weights](../roadmap.md#brains) and
[curriculum plans](../roadmap.md#training-and-evidence).

The design starts A with three parts imitation to one part experience from the teacher.
Keep all three workers in the same world. All three plans use VFS weight
functions. [Curriculum controls](brains.md#changing-the-balance-during-training)
can determine when a change begins.

| Plan | What the author declares |
| --- | --- |
| Fixed | Use the constant floats `3.0` and `1.0` throughout training. |
| Scheduled | After 50 training episodes, gradually reverse the weights over the next 20. |
| Based on performance | Count jobs won by A and the teacher in successive blocks of 10 training episodes. Start the same gradual change the first time A wins more jobs than the teacher in two consecutive blocks. |

A tie breaks the streak in this example. If the condition never occurs,
the starting weights stay in effect. Use training results to guide training.
Keep the held-out worlds for comparing the resulting students. The counts
and weights illustrate the choices an author can make.

### Four brains, one trained model

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [predictions of another agent](../roadmap.md#brains).

In this variation, the design gives each of four workers a different [brain](brains.md#anticipating-another-agent)
using the same trained decision model. Keep its weights fixed for the
comparison. Let all four compete for the last job in one world.

| Worker | What its brain explicitly predicts about a rival |
| --- | --- |
| A | The rival’s next move. |
| B | The goal the rival is pursuing. |
| C | Both the next move and the goal. |
| D | Neither. D still sees whatever the rules expose. |

Give all four the same visibility rules and foresight settings. Each
worker sees the world from its own position and has its own history.
If D takes the last job, A, B and C all lose that opportunity. Giving
each worker its own copy of the job would remove this interaction.

Repeat with the brains rotated through starting positions. Inspect the
forecasts, what the workers actually tried and how competing requests
were resolved. Winning a tie-break tells us little about prediction quality.

### One move, two possible goals

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [predictions of another agent](../roadmap.md#brains).

The design places the job and the bed east of D. The first step east can lead to
either destination. C sees D approach and has to decide whether to race
for the last job.

Suppose C predicts “east next, heading for work”. D moves east, turns
toward the bed and rests. The next move was predicted
correctly. If the rival had a recorded goal of resting at the time, the
goal prediction was wrong. Without such a record, the rival may simply
have changed plans. Show the prediction separately from what happened.

### Nine brains, one trained model

This design requires [two workers in one world](../roadmap.md#two-workers-in-one-world) and [predictions of another agent](../roadmap.md#brains).

Keep A–D and use learned predictors for their enabled predictions. Add
five workers to cover [all nine combinations](brains.md#choosing-each-prediction-source)
of learned, authored and disabled prediction. Bind the **same trained
decision model** to all nine brains. Give all nine workers one job with
one unit left in the same world.

| Added worker | Predict the next action | Infer the goal |
| --- | --- | --- |
| E | Authored | Disabled |
| F | Disabled | Authored |
| G | Learned | Authored |
| H | Authored | Learned |
| I | Authored | Authored |

Try two deliberately fallible rules. Predict that a moving rival will
repeat its last visible move. Infer that it wants the job if that move
reduced its distance to the job, or the bed otherwise. Give the observers
the movement and position information these rules need.

G can learn to predict D’s turn toward the bed while its authored rule
still points to work. H can expect D to keep moving east while inferring
that D wants to rest. Either worker could be wrong. Compare their forecasts
with D’s next choice and any recorded goal. If I takes the last job before
any of them arrive, all eight rivals face that same consequence.

### Choosing a target in one decision

This design requires a way to [choose among offers that share a place](../roadmap.md#world-rules).

The design puts two eligible opportunities within reach at tick 16. The author wants the
worker to choose which one to take before one closes at 17. This tests a
different capability from two workers competing for the same opportunity.

- A single undirected interaction can express a rule such as “take the nearest”.
  If the world always picks the nearest, the brain never chooses between them.
- An action for each possible target lets a flat policy make the choice in one
  tick. Its output width then depends on how many targets the author allows.
  A template can generate the names without reducing that width.
- Selecting a target on one tick and acting on the next loses the closing
  opportunity. Multiple internal calculations within one decision would
  preserve the timing if they use the same information and world state.

**Open design question.** Should an author be able to give the brain one
decision over both operation and target while keeping the list of operations
independent of the number of targets? A second use is choosing which worn
tool to hand over. The policy still needs to distinguish eligible targets
and may need to score each of them. A short action list alone cannot
establish a runtime saving. See [the cost of per-slot actions](authoring-from-primitives.md#what-the-runtime-would-pay).
