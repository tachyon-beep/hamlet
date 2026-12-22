# Designing a world

[Capability map](capability-map.md#world) · [What is built](../architecture/UAC.md#status-at-a-glance)

This page covers the design of rewards, endings, stopping rules, actions,
objects and effects. A world holds one agent today. Several agents in
one world are design.

**Can an experiment run without anyone winning?** Yes. An agent can
have VFS state and a BAC reward calculated from that state through VFS.
A complex world can have consequences nobody knows how to reduce to a
win or loss. Neither the world nor the agent needs a verdict field.

Start with [two people using Hamlet](experiment-questions.md). One player adds
five burger stores and watches two workers. An ML practitioner prototypes
a bank widget with one agent, no map and no declared goal. The author
can change the question, reward or stopping rule independently.

Imagine training a deliberately weak chess opponent for a children's game.
The child delivers checkmate. That event can settle the match, earn the
model a reward under its teaching policy and count as a loss in the match
record. A second measure can say whether the opponent met the designer's
teaching goal. A loss alone proves little about that goal.

| Question | Who defines it? | What the experiment can change independently |
| --- | --- | --- |
| What happened to whom? | Universe as Code (UAC) | The participants, legal moves, state changes and any named events under the rules |
| What should stop now? | The experiment author | A VFS condition and the scope of the stop, independently of reward and ranking |
| What did each brain value? | [Brain as Code (BAC)](brains.md#reward-functions-belong-to-brains) | A reward function expressed through VFS for each brain, including any shared terms |
| What do I want to know? | Authored [measures](../architecture/EXPERIMENTS.md#3-measures) | The perspective, eligible population and reading, with a scoring rule only when judging results |
| How does the learner update? | BAC and the trainer | Optimisation, learning objectives, their weights and the transformation of the training target |

Strata supplies geometry and resolves movement. The runtime supplies
the exact decision tick. Authors use VFS to define [clocks, dates,
operating windows](variables.md#one-clock-many-schedules) and progress.
Delayed work needs no calendar. The compiler checks how these rules fit together.
A viewer must be able to trace a result without leaking spectator
information to a worker.

## Decisions from the walkthrough

### 1. Define reward in BAC with VFS

**John's decision · EX2, BR2, EX5, OB2, TR2–4.** The author can define
the final reward the brain receives. Warn when a transformation loses
the usual benefit of potential shaping, which can otherwise help learning
without changing which policy is optimal.

The historical name **Drive as Code** came from an early experiment in
expressing reward through VFS primitives. An earlier design grouped
reward with world rules. [UAC now supplies committed facts](../architecture/UAC.md#48-payment-at-the-brain-boundary).
BAC binds each brain’s reward function to those facts through VFS.
The [runnable example](../../examples/schoolyard/learning.yaml)
names its [`drive`](../config-schemas/drive.md) in `brain.reward`. Each
level runs one brain with one reward. Separate rewards for several
brains in one world are not built.

**Try the same work shift three ways.** A shift adds 10 to the worker's
money in every experiment. For this illustration, the brain gets 2 for
work and 1 for novelty. Use a one-step learning target with no future term.

| Configuration | Delivered reward, replay and report | Reward used in the training target |
| --- | ---: | ---: |
| Add both contributions | 3 | 3 |
| Limit the delivered sum to 2 through VFS | 2 | 2 |
| Deliver the sum and limit only the learner's target to 2 | 3 | 2 |

Limiting the work term alone to 2 still gives 3 after novelty. The
[`delivery` expression](../config-schemas/drive.md#2-semantics) therefore
reads the combined value. Replay and reports keep the inputs, calculation
and delivered result separate from the training transformation. The
compiler and the trainer's pre-run report [warn](../config-schemas/drive.md#66-potential-based-shaping)
when `delivery` transforms a reward with potential shaping.

**Carry forward the existing choices.** Q3 and q40 allow individual and
team credit. Q4 gives each trainable brain its discount. Q59 keeps
curiosity with the learner. Q16 and q55 govern which terms are fixed
and how a curriculum may change weights. Moving reward to BAC changes
who owns the definition. It leaves those controls and the
[replay requirement](execution-and-training.md#a-reward-change-without-an-episode-ending) intact.

### 2. Name the ending and let the author judge it

**John's decision · EX1, OB3, EX4, OB5.** Where the rules define a
named ending, UAC records what happened and whom it concerns. No
universal win, loss or compulsory participant score follows. Authors
can use VFS to judge success for each perspective, ask a question
without preferring either answer or omit scoring entirely.

**Whose result is it?** Consider 500 players on one board. The rules
say that Blue has been eliminated by Red. This settles Blue’s standing
in that contest. Whether Red has won, Blue leaves play or the board
resets depends on further authored rules. There may still be 499 players
contending. The world has no single win or loss to distribute.

The distinction matters even with two players. Chess rules can establish
that Blue lost by checkmate. That result belongs to Blue, even if two
brains advised Blue, control changed hands halfway through or Red used
another copy of the same model. The author can ask which controller
contributed to the loss. That requires the control history and a credit
rule. Counting the model itself as both winner and loser loses the
distinction.

| Hold the play fixed | What can change? |
| --- | --- |
| Blue lost to Red under the rules. | A different BAC reward can encourage Blue to offer a child chances to win. The recorded loss stands. |
| Blue received a positive reward. | A teacher can still judge the match too easy. A reward of either sign tells us only what that reward function paid. |
| The world continues after Blue leaves. | One measure can count everyone who entered. Another can describe those still present. Preserve the population and time for each. |

**What if there is no result to record?** Keep the state and its
consequences. When another rule needs a fact, make it available through
VFS. When only a spectator needs it, a reading can suffice. For example,
an [optional leaderboard](experiment-questions.md#schoolyard-with-two-workers)
can rank the same workers in opposite orders under two operator-defined
VFS expressions. Changing that display alone must preserve the decisions,
world state and rewards. No custom Python or privileged scoring library
is involved.

**What follows for endings**

- **Record the event.** Record which conditions held, when they held and
  which event the declared resolution selected. Preserve the distinction
  between an agent leaving, an episode ending and a run being interrupted.
- **Assign credit.** Each brain can value that result differently. A
  deliberately poor opponent can be the intended product. An unexpected
  strategy calls for investigation only when there is evidence of a defect
  or the author wants to change the objective.
- **Measure it.** Keep the child's result, the opponent's result and a
  teaching measure separate. The author decides whether a draw counts,
  earns partial credit or falls outside a particular comparison. Record
  the denominator and the handling of an empty selection.
- **Handle a time limit.** A declared draw at the end of a round is a
  real ending. A training cutoff can leave the simulated situation
  unresolved. Treating one as the other changes what the learner can
  infer about the next state.

### A question with no preferred answer

“Are all agents alive and mobile?” can be a live reading with no
reward, ranking or termination attached. Let the author select the
population, time and predicates. For example, count everyone who started
this round. Filtering first to those still alive would hide a death.
If members can leave, retain enough history to answer the question.
Report an empty population according to the declared rule.

- **Alive** might mean positive health, continued membership or another
  authored condition. A world need not have health at all. Any
  [authorised consumer](../architecture/VFS.md#4-access-control-and-exposure)
  with the necessary inputs can use the predicate. Calling it `alive`
  triggers no action, payment or publication.
- **Mobile** could mean able to change position now. A worker who stood
  still by choice could still move. On a wrapped line a [legal full lap](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#passing-the-job)
  consumed health and left the worker at the same coordinate.
- **Immobile in an aspatial experiment** can mean that nobody has a
  spatial move. The worker can still take a job. If the author means
  unable to act, check the available actions separately. A [dispatcher](space.md#who-is-in-the-yard)
  can also be explicitly aspatial while workers move. No invented
  positions, failed episodes or implicit survival scores follow.

A measure can describe that state. A consumer that ranks runs or advances
a curriculum needs an explicit criterion. A trainer can report how much
reward a brain received. Calling the amount good or bad requires a
comparison the author chose. [Named endings](../config-schemas/terminals.md)
carry no verdict, and a [measure](../config-schemas/measures.md#choose-what-to-count)
with `better: null` is reported without a ranking.

The example in [Schoolyard](schoolyard.md#one-worker-then-two) uses
`saved_up` and `collapsed`. An author studying exhaustion might count
collapses without changing the endings or pay. [Reversing the reward
for collapse](../../examples/schoolyard/README.md#change-one-thing)
changes what the brain is paid. The same walk still records the same
ending and the same measures.

### 3. Define stopping conditions through VFS

**John's direction · EX1, EX2, AG1, EX3.** The experiment author can say
“500 turns” or use a dynamic VFS predicate. The world supplies the facts
needed to evaluate that rule. Success, loss, leader position and reward
carry no automatic instruction to set `done`.

**Define a condition once and choose what uses it.** Because BAC reward
functions use VFS, the operator can deliberately tie a payment to the
same condition that ends an episode. In this example both read the
same committed value. Authors can also [save an earlier answer](authoring-from-primitives.md#reuse-a-named-predicate-or-save-its-answer)
for use later in the turn. Preserve a shared draw when the predicate
depends on a seeded value.
A different brain can ignore it. The [bank example](../../examples/transaction-alerts/README.md#read-one-fact-in-several-ways)
shows three choices. Pay when an ending is selected, while a condition
holds, or each time it becomes true. These can give different rewards.

**Separate the trigger from the scope.** A worker reaching 100 could
update a display, finish that worker's participation or end the episode.
The author can choose any of those consequences independently. Keep
[per-instance departure](../architecture/AGENTS.md#51-dependencies-for-several-agents)
distinct from stopping a world or a training run.

**After the last departure · owner decision, 21 December 2026.**
An authored world stop can close the world on that transition.
Otherwise, [continuing without participants](../architecture/OPEN_QUESTIONS.md#evaluation-and-participant-decisions)
requires explicit VFS rules for advancing the world and its pending
work, with a declared route to closure or admission of another
participant. Diagnose an absent rule where the omission is known.
At execution identify the world and tick if no policy covers the
actual departure. A valid rule can depend on future events.

Record the departing participant's final result once. Preserve the
world clock, pending work and world-owned random streams across
unattended ticks. No choice, payment or replay row arises solely
because the roster is empty. A tick with participants present and
no decision due is a separate case. See [the two closing policies](schoolyard.md#after-the-last-worker-leaves).

**A permission can differ from a trigger.** “Stop when the queue empties”
can fire every time it empties. “When asked to stop, finish the queue”
also needs a pending request. Both are ordinary predicates. The
[examples](experiment-questions.md#what-makes-an-experiment-stop) illustrate how
to count turns, handle a sampling cutoff and preserve the reason for
stopping. The [bank example](../../examples/transaction-alerts/README.md#record-response-500-and-choose-when-to-stop)
ends on turn 500 or 503 depending on the predicate.

## Working through the original design

### Start with one worker

[UAC's authoring test](../architecture/UAC.md#2-the-authoring-test-uac-must-pass)
asks for one worker, three bounded values, a job and a bed. Start with the
[editable pack](../../examples/schoolyard) and change one number. The author
should be able to see the consequences without writing a learner from scratch.
The next [milestone](../roadmap.md#two-workers-in-one-world)
adds a second worker to the same world.

Q17 requires both a named versioned starter expanded visibly by the
compiler and a way to write its full files for editing. Q10, q14 and
q60–61 preserve composition from ordinary primitives. A starter can
supply the learner and evaluation settings. The author can inspect and
replace them. No starter or library can enable an advanced operation on
the author's behalf.

### Follow one action through the world

An open job can accept applications that a worker cannot afford.
A worker can choose to avoid a legal job. A paid shift can still be
interrupted. Preserve the facts needed to distinguish these events.

| Point in the decision | What the author needs to control |
| --- | --- |
| Offer | Which targets are available and what each actor can see |
| Choose | Which eligible target the actor means, even when several occupy one place or there is no map |
| Resolve | What still qualifies, what the actor attempted and which request succeeded |
| Continue | Whether commitment persists, what each elapsed tick costs and what can interrupt progress |
| Settle | When to pay, release a reservation or refund a deposit exactly once |

Today [`INTERACT`](../architecture/UAC.md#46-affordances)
takes the first available offer in authored order that passes `requires`.
Keep that option. The [target design](schoolyard.md#choosing-a-target-in-one-decision)
also lets an author give the actor a choice of operation and target
in a single decision.

**Change the offer after selection.** Let Job and Bed be reachable.
Close Job with an `after_movement` rule and let its `requires` hold.
Job still qualifies on its entry availability. Change the rule to make
the requirement fail instead and Bed can run. Reverse the availability
change and confirm that an initially closed Job stays out of that
attempt. Record the entry mask, chosen subject and subsequent mask
separately. Compare the cost of scoring eligible targets with exposing
one choice per slot, including a mapless world.

Q13 treats a named interaction such as a bed as a composition of a
passive group, available actions and conditions. The reusable need is
tracking a commitment across ticks. An author can already write
[a deposit and refund](../config-schemas/affordances.md#restarting-a-three-tick-interaction)
for an interrupted shift. The recipe also works for a machine reserving
an input while processing a batch.

**Keep time and choice distinct.** A three-tick task can exist in a
world with no day or night. Charging once at the start, continuing while
the actor stays in place and requiring a fresh choice each tick are
different experiments. An older name, `dual`, cannot tell us which an
author intended. Requiring a second decision merely to select a target
can change a game when the window closes on the next tick.

**Design amendment · 21 December 2026.** Apply the [experiment value
rule](authoring-from-primitives.md#experiment-values) to each step above. Change a
job from three uninterrupted ticks to a quantity of work. One author
uses live energy to set the rate, another saves the starting rate, and
a third pauses work at the end of the shift. Preserve the participant,
target, elapsed ticks, actual progress and interruption reason separately.
The author can complete, refund or release once on the chosen outcome.
Two interrupted attempts cannot be reported as a completion by adding
their elapsed ticks.

If two workers claim the last place, distinguish an intended target,
eligibility, each request and the resulting allocation. Use a declared
VFS policy over eligible contenders. Preserve any tie-break draw. The
author decides whether to share, wait or refuse. Settlement, measures
and the permitted readers must agree on what happened.

The [current timeline](../architecture/VFS.md#62-the-phase-graph-and-the-order-of-a-step)
commits the interaction hooks before phase 2 occupancy writes. For
shared work, a consequence conditional on winning must wait for that
result. Make the winning destination full. Specify whether the author
releases the unit, allows partial delivery or makes a new offer. A
failed delivery alone supplies no fallback order or second draw.

### Follow an object past its owner

A transferable tool can belong to one list, appear on a second list
and be physically attached to a worker. Removing one reference must
not silently select the fate of the others. A study of scarcity could
leave a tool in place and let two workers independently remember it.
A study of possession could move the same tool into an exclusive bag.
The author supplies the policy.

Ask what happens when a container expires. Does the author want its
contents released, retained elsewhere or destroyed? A second reference
can keep an item accessible. A surviving object without any remaining
path to it can still consume capacity. Check each outcome independently.
Today every new object [needs a free ground place](../config-schemas/items.md#three-capacity-checks),
so a printer cannot create a ticket for an inbox while the floor is full.

The design separates identity allocation from placement. Give the author
the new subject or an explicit refusal, including capacity exhaustion.
Let a VFS inventory library move three units out of a stack of seven
subject to its chosen mass, reference and destination rules. When the
author requires the whole transfer to succeed, failure must leave all
seven and no partial credit at the destination. The same typed selection,
filtered reduction, empty result and dependent writes serve a queue.

**Exercise admission as one operation.** Put the source stack in a
bag and on a repair list. Count its mass once when reducing over the
bag. Give the destination room for only two units. For an all-or-nothing
request of three, preserve both lists, the source quantity and the
destination. If the author permits a partial transfer, five stay at
source and two arrive. Use the actual result for payment. Keep any
declared attempt fee separate. Repeat with a full object pool, denied
write access and a competing reservation. Preserve the declared draw
order and leave unrelated worlds unchanged.

**Exercise reuse.** Remove the object while it has an attached effect
and a pending write. [Live memberships and pending work](../../openspec/specs/object-references/spec.md)
must not follow the next occupant. An ordinary [`item_ref`](../architecture/VFS.md#33-scopes-and-the-s1-world-axis)
is only a row coordinate. Check unplaced objects too. Today's
[despawn](../../src/townlet/items/manager.py#L646-L694) detaches children
and discards attached effects. A general replacement needs a point
where the author can still dispose of contents safely.

Define arrivals, expiry, cooldown and retries in VFS. Two objects of
the same type can have independent replacement deadlines. An author
can also choose one shared request. Distinguish a blocked first arrival
from a later retry and a committed creation. Preserve draw site, owner
and order within the world. The engine may index pending work by deadline.

### Authoring retries and placement candidates

**Owner decision · 21 December 2026 · WO6.** Periodic retries
[keep their declared interval](../../openspec/specs/spawn-attempts/spec.md)
and a single scheduled replacement requests one random placement
candidate. Both rules are fixed today. The target VFS design must let
authors write both rules themselves, vary either one independently and
supply alternatives without changing Python.

#### When to retry

Authors SHALL be able to compute the next deadline after a refused
request in ordinary VFS using the attempt tick, reason and permitted
state. Waiting one period and retrying next tick are two possible
expressions. An author can choose a different delay for a full group.

#### How many candidates to try

Authors SHALL be able to compute a bounded candidate count in VFS
independently of the initial batch and the number of objects requested.
An author can explicitly bind two counts to a shared definition. No
implicit link follows from the initial quantity. One replacement stops
on its first success or when it runs out of candidates. Each actual
refusal counts once.

#### Changing either rule independently

One replacement is due at tick 5. Placement reaches a full group that
refuses every candidate. Use a period of five. The table shows the
outcome of the first request with the same starting state in all cases.

| Authored deadline after refusal | Candidate limit at tick 5 | Group refusals at tick 5 | Next attempt |
| --- | ---: | ---: | ---: |
| Attempt tick plus period | 1 | 1 | 10 |
| Attempt tick plus period | 3 | 3 | 10 |
| Attempt tick plus one | 1 | 1 | 6 |
| Attempt tick plus one | 3 | 3 | 6 |

The refusal of three candidates schedules one retry for the request.
If the first candidate succeeds instead, admit one object, draw no
unused candidates and leave no retry. Require the same results for
handwritten VFS and an expanded VFS library. Check the next draw,
the recorded counts, the deadline after resuming from a supported save
and the unchanged state and draws of an unrelated world. Keep geometry,
authority, capacity and draw isolation under engine control.

Also vary both rules within one run. For example, let a worker try up to
three positions according to its remaining search budget. After refusal,
retry a full store at its next opening and an occupied position next tick.
The pack supplies the budget, opening time and response to each reason.
Authors must be able to write new policies beyond the four examples.

### Follow a temporary effect

Start two identical tools and put a visible effect on only one. Swap
the target without moving either tool. If the author discloses that
relationship, can a worker identify which tool will wear out first?
If the author hides it, can a spectator still explain the difference?

Check initial application, reapplication, scheduled work, interruption
and expiry separately. The author may want to charge for attempting
an effect or only for a successful application. When a declared budget
is full, the outcome of that attempt matters. A timer alone cannot
say which application succeeded or who received it.

Duration, intensity and creation quantity should all accept typed VFS
values. Check counts, ranges and finite results at the receiving field.
Bind a named subject by its typed identity. Distinguish deliberate row
selection. A delayed action can capture the amount at scheduling or read
it again at delivery. Preserve cancellation, order and the intended
instance across supported saves. Slot reuse must never redirect it.
See the [current command limits](../architecture/UAC.md#55-values-at-request-and-delivery).

**Branches and order.** With x initially zero, the parallel pair
x ← 1 and y ← x leaves y at zero in either order. The same ordered list
leaves y at one. The rule [covers reads in synchronous hooks](../config-schemas/effects.md#independent-branches).
The compiler refuses two writes to x even if one is an immediate hook.
Authors can compute independent values then explicitly combine them in a
single later VFS write. A zero-delay assignment to x follows the immediate
assignment, whatever their declaration order. Two live assignments due
together execute in [enqueue order](../../openspec/specs/command-delivery-order/spec.md).
Changing a delay expression's input in a sibling cannot change its due tick.
John [approved these semantics](../architecture/OPEN_QUESTIONS.md#independent-branches-and-bounded-allocation)
on 21 December 2026.

**What to test.** Reverse the branches and compare the results. Repeat
through a spawn hook, a replacement's interrupt hook, a nested branch
and a scheduled command. Check the [linked mutations](../../src/townlet/effects/parallel.py)
on fresh compilation and reload. Preserve explicit sequential commands
where order is intended.

**How much can run in one tick?** The compiler checks [unconditional
spawn cycles](../../src/townlet/universe/validation/spawn_cycles.py). The pack
declares its [cascade depth, longest delay, pending entries and work per
tick](../config-schemas/effects.md#execution-limits). A delay
carries its spawn depth. A pending count alone does not bound total
work as [draining](../../src/townlet/effects/delayed.py#L143-L165)
frees queue space. The declared [work limit](../config-schemas/effects.md#delayed-work)
covers both drains, including reapplication hooks and delivered blocks
whose subjects were cancelled. [Exhaustion](../../openspec/specs/command-execution-bounds/spec.md)
fails the step and names the world, tick and command chain. No partial
step is published.

## What comes next

The decisions above establish target behaviour. They do not schedule
every missing feature. The [roadmap](../roadmap.md) lists planned work. Keep
independent worlds isolated and one-worker authoring working as the
design grows. Check that a working alternative exists before retiring
any old spelling.
