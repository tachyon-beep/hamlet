# Variable and Feature System recovery review

**20 December 2026** · [Capability map](capability-map.md#world)
· [Audience matrix](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-audience-matrix.md) · [0.2.1 findings](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md)

**Can a worker know that a shift is available without knowing how many remain?**
Start with one worker, one job and one experiment. Change the number of shifts.
Then change only what the worker sees. Finally change which reading a rule uses
when a shift is taken. These edits test three different promises about state.

The [Variable & Feature System](../architecture/VFS.md) gives an author
a way to declare facts, compute other facts from them, change them and control
who can use the results. The author supplies the meaning of a shift. The same
operations should describe fuel in a fleet or an example’s weight in a lesson.

| Try it in Schoolyard | What the change tests | Map |
| --- | --- | --- |
| [Give the job a counter](#a-job-with-three-shifts) | 1 · State and lifetime, 2 · derived values, 3 · phase order | WO2–3, EX1–2 |
| [Change the report](#what-the-worker-can-know) | 4 · Access, 5 · masking, 6 · valid results, 7 · cues and messages | AG3, AU4, AU6, OB1–2 |
| [Move a worn tool](#the-tool-changes-hands) | 8 · Identity, 9 · collections, 10 · filtered questions | AG4–5, WO6 |
| [Add a second worker](#east-and-west) | 11 · Contention, 12 · relationships | AG1–3, AG5 |
| [Repeat and vary the lesson](#yesterday-and-the-next-draw) | 13 · History, 14 · random draws, 15 · work per step | EX3, TR1, AU7 |
| [Follow a participant’s result](#one-event-with-several-readers) | Apply 4, 10–12 and 14–15 to one event with several readers | EX1–2, AG5, OB3 |
| [Change what the lesson tests](#what-did-the-worker-learn) | 16 · Generalisation, 17 · paired comparisons | OB4–5, TR2–4 |

Numbers index this walkthrough and its matrix. The map IDs remain the
requirements. The [owner rulings](../architecture/OPEN_QUESTIONS.md)
and [standing guidance](authoring-from-primitives.md#standing-guidance-for-new-capabilities)
settle most of the design. Recommendations below identify the review’s
judgement. Examples are uncalibrated and confer no delivery date.

## What a consumer needs

Use [C1–C6](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#2-connect-consumers-to-vfs) to follow a definition to
each operation that reads it. Identify the permitted forms, type and
shape, subject and reader, binding time and failure outcome. Trace an
edit to the affected compiled products and continuation checks. Compare
one-time work with storage, simulation, publication and learning cost.

| Example | Current limit | What a general replacement must demonstrate |
| --- | --- | --- |
| Two machines with different deadlines | Affordances repeat one roster. Only scalar initial values may differ between them. An effect cannot directly read its offer's variables. | Bind each deadline on creation and read the exact integer on the affected machine at delivery. Reject a missing or unauthorised member at its use. |
| Update a vector of stocks | Ordinary vector and tensor writes accept a constant fill. | Check a computed update against its element type and axes. Distinguish an explicit fill from one value per element. Diagnose a missing axis before execution where known. |
| Private opening window | Current window and display paths share a level period. | Expand a VFS clock using fixed inputs and live time. Hiding it must preserve the schedule, the authorised display and independent permission for delayed commands. |
| Transfer into a queue | Creating an object requires room on the ground. | Check the live pool and intended destination at admission. Capture the accepted identity, preserve refusal reasons and keep later work bound to that life. |

When replacing a dedicated path, exercise its existing behaviour and
a second policy with the same general operations. A more flexible
declaration that loses a reader, timing guarantee or failure outcome
does not cover the original use.

## One clock, many schedules

**Design amendment · 21 December 2026.** Begin with an optional VFS
library deriving time of day from the world tick. Its editable expansion
uses the same ordinary operations as the rest of the pack. For a positive
period, the remainder gives the hour and the integer quotient counts
complete days. An exact rollover counter also works. Choose whether to
expose a date, a cyclic phase, a predicate or nothing.

Give each worker a start and a length. With 24 turns per day and eight
hours per shift, a worker starting at 22 is still on duty at midnight.
The worker starting at 08 is off. At 06 the night shift has ended.
Changing one worker’s start leaves the other worker’s schedule and the
world clock alone. The [arithmetic](../architecture/VFS.md#one-clock-and-two-workers)
also handles zero-length and all-day shifts. These are illustrative
semantics. A different author can change them in the library.

| Change the experiment | Required observable result |
| --- | --- |
| Draw each initial schedule once at creation. | Resume preserves the schedule and the next draw. A later edit to a worker’s start persists until another write or the declared reset. |
| Change the pay rate after acceptance. | A captured quote retains the old amount. A live calculation at completion sees the new rate. The author chooses which feeds the payment. |
| Give the actor only an on-duty reading. | The private hour stays out of the actor’s inputs. The compiler explains any additional clues in action masks or related rows. A permitted viewer can see a different projection. |
| Award XP when a shift completes. | Two interrupted attempts can consume energy without completing a shift. Compare the exact integer count even if the actor sees only a band. A cyclic encoding cannot distinguish totals a period apart. |
| Apply the predicate to a machine. | Initialise an instance, bind its own integer deadline and compute availability from that member. Replacement in the same slot must not inherit an old pending event. |

The current branch supports single-worker arithmetic and stored state.
Two workers in the same world, general computed object members and
non-cyclic integer publication are targets. See [what remains before
and after recovery](../roadmap.md). Neither a calendar switch nor a
dedicated Python library is part of this design.

## A job with three shifts

**1 · Give every fact an owner and a lifetime.** The target has three shifts.
The worker has tiredness. The clock belongs to the world. An attempt lasts a
turn, stock can reset with the episode and an author might keep a worker’s reputation
across episodes. Resume must restore what the author chose to keep. A second
independent world gets its own values and random draws.

The old survival kit combined storage, depletion, costs and consequences.
Under q12, q24, q26 and q28, an author can expose a bounded value, hide it,
charge a cost against it, or let a separate rule end the episode. An engine
write needs permission too. A raw threshold of 2 and a fraction of 0.2 coincide
on a 0–10 scale. Change the maximum to 20 to see which the author meant.

**2 · Name a calculation without changing its meaning.** Give the job a
capacity of ten. A restock changes stock from two to eight. A later rule
checks whether at least half the shifts are available. With bounds 0–10,
`stock / 10.0` and `fraction(stock)` should both yield 0.8. Giving the
second formula a name [changed the answer in 0.2.1](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#which-stock-did-the-rule-read).
The [expression repair](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/first-three-repairs.md#vfs) restores the consumer’s
snapshot for pure formulas. Extending the available inputs at a use site
is separate work. Diagnose a missing live input there. Reading an earlier
sample requires an explicit choice.

**What should the compiler substitute?** In the
[bank example](../../examples/transaction-alerts/README.md#read-one-fact-in-several-ways)
`ready` means `turns >= 500.0 and fatigue <= 0.0`. The author defines this
[compound primitive](authoring-from-primitives.md#reuse-a-named-predicate-or-save-its-answer)
once. The compiler can bind names and types and resolve fixed inputs.
The threshold is fixed. The Boolean result depends on the live count and
fatigue. A named definition is immutable even when its answer changes.

The author can deliberately copy that answer into a variable. The copy
keeps the value from the chosen phase until a write or reset. On the
[500th turn](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#the-rule-and-its-saved-answer) it matters
whether the copy and increment share a phase. Changing the sampling
point changes the question. Merely naming a pure calculation should
preserve the answer.

**3 · Make the instant of the read apparent.** Ordinary action writes
and rules share the [phase entry snapshot](../architecture/VFS.md#62-the-phase-graph-and-the-order-of-a-step).
Simultaneous readers see two. A later phase sees eight. In the
[current commit step](../../src/townlet/vfs/vtc.py#L272-L315), purely additive
changes are summed in ascending value order per cell. Other admitted mixes
use priority, writer and index. Apply the variable bounds to the combined result. Explicitly sequential commands
can see earlier commands’ effects.

**How to preserve the distinction.** An author who wants yesterday’s stock or the last
published sample should reference that reading deliberately. A need for
bounds metadata alone gives no reason to change the instant of a read.
For a formula combining current stock with a sampled rate, show when each
input was sampled. Preserve the sample when calculating against new stock.
Never take another draw merely to expand a formula. For example, name
the draw `rate` and let a rule read `stock * rate`. A rule that instead
reads a stored expression containing the draw can reuse an earlier
sample of the **whole product**, including the old stock. Inspect
[which values are stored](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#yesterday-and-the-next-draw)
before treating these expressions as interchangeable.

## Exact membership in a sparse set

[Recovery item 2](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#2-give-a-reusable-rule-one-meaning) calls for an immutable
typed set prepared once for use by several predicates. [`one_of`](../config-schemas/expressions.md#logic-and-masks)
implements this contract for integer codes.

- Use exact signed 64-bit integers for keys and queries. Reject overflow,
  floats, Booleans and implicit rounding. A well-typed miss returns
  false, including a lookup in a typed empty set. An invalid query
  follows the expression's error rules.
- Reject duplicate declarations after resolving constants, locating both
  entries. The semantic identity covers the key type and unordered
  contents. Reordering keeps the meaning. Retain the original sources
  separately. A changed key invalidates dependent products and the
  applicable identity checks follow each use.
- Use the same effective set in a visibility predicate and a transaction
  rule. For {2, 5, 1,000,003}, query each key and its neighbours. Include
  consecutive keys above 2⁵³ and both int64 endpoints in a second case.
  Check agreement after reload and after a permitted level override.
- Vary maximum key, number of entries and world count independently.
  Show storage per distinct set and repeated work per query. Avoid
  per-world tables indexed through the maximum key or a comparison
  per declared key on every query. A transfer that changes a live
  collection must affect the next eligible read of that collection.

## What the worker can know

**4 · Follow a fact to each reader.** A rule can use the true stock to
decide whether work succeeds. The author can publish a separate availability
flag. Test each route independently.

| Reader | Question to ask |
| --- | --- |
| Engine rule | May the rule read the source and write this target? |
| Worker | May it read the named value? Does the observation actually contain it? Is the entity visible? |
| Acting component | Which authorised inputs arrive, in what form and at what time? Could a belief, prior memory or legal action reveal more? |
| Trainer | Which extra inputs are declared for training only? Can the deployed brain still act without them? |
| Viewer | Which state can a person inspect alongside the worker’s actual view? |

Q8, q29, q39 and q64–66 keep exposure per experiment and access relative
to the observing instance. Changing the controlling brain grants no new
observation rights. A critic can have declared training privileges. A mask
on new input leaves [prior memory](brains.md#what-happens-to-information-already-remembered)
alone unless the author changes it too.

An S1 grant to `agent` cannot always be translated to `self`.
Try a global clock, an offer shared by two workers and a tool with
no position. Identify the intended observers for each, including a
dispatcher without a location. A repair list may identify a tool
without granting sight of its wear. Hold authorised facts fixed while
varying the private state and compare masks, joins, row order, memory
inputs and permitted replay views. Then vary just an authorised clue,
such as whether a purchase can succeed.

**5 · Keep the original report.** In [Schoolyard fog](schoolyard.md#one-signal-in-place-of-three),
codes 2, 5 and 8 all become 9. Zero still means closed. An absent report differs
from a report of zero. The author can retain the timestamp, hide just that
field or withhold the report. The same membership test could select types
of cargo or outcomes that earn extra teaching weight.

**6 · Check the receiving end.** If a worker accepts only 0, 2, 5 and 8,
the replacement 9 is a defect. Check all reachable cases the compiler can
establish. A live mismatch halts with the stack, origin, receiving declaration,
world, turn and relevant values. A declared display scale can merge values.
It cannot certify that a code belongs to a vocabulary.

**7 · Separate evidence from communication.** A tired worker might visibly
slow down without choosing to tell anyone. Another worker could infer fatigue
from that cue, receive an addressed report later or see neither. A spectator
can have a warning in all three cases. The archived cue designs describe a
useful experiment. Ordinary conditions, permitted projections and visibility
should express the cue. [Addressed signals](brains.md#when-a-signal-arrives)
also need a sender, eligible recipients, delivery timing and handling of
absence. A message slot alone answers none of those questions.

A [camera attached to a worker](visualisation.md#give-an-agent-eyes)
can publish structured readings or images. Use [the two-target check](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/visualisation-gap-analysis.md#turn-in-place)
to find the limits of composing this efficiently from named spatial expressions.

## The tool changes hands

**8 · Follow one instance.** Two tools look alike. One has 20% life left,
the other 90%. Exchange their wear, then exchange their holders. Check the
tool each action selects, the wear attached to that instance and what the
policy can distinguish. An author may deliberately conceal the difference.
Inspect the [item identity rulings](../architecture/OPEN_QUESTIONS.md#item-identity)
before inferring what a network can recover from a row number.

**9 · Give the author control of ownership.** Put one tool in a bag and on a
repair list. Removing it from the list need not destroy it. Destroy the tool
and both live memberships must clear. Reuse its storage for a new tool and
check that the old lists stay empty. A reference to a storage row and a
promise to follow a particular live object have different lifetimes.

An exclusive bag, a shared depot and a list of repair jobs are authored
uses of the same pieces. The pack defines permission, carrying limits,
stacking and transfer consequences. A [library](authoring-from-primitives.md#inventory-from-vfs-primitives)
may supply those rules. The author can change them without Python.
[Explicit opt-in](authoring-from-primitives.md#advanced-primitives-and-explicit-enablement)
applies inside a library too. Show the missing primitive, which definition
needs it and how to enable it.

When a tool leaves, let the author decide how to replace it. Bind the
[candidate limit and retry deadline](worlds.md#authoring-retries-and-placement-candidates)
separately. One request can try several positions and still create at
most one replacement. A refusal can schedule another attempt using the
worker’s state and the reason for refusal.

**10 · Ask a question before changing anything.** Can the worker pick up a
tool? Sum the mass of carried items matching a predicate, add the candidate
once and compare with a declared limit. Define what an empty set returns.
Check a second use by averaging the health of living workers. Keep the
observer’s permitted subset distinct from an engine calculation and from
a measure over completed episodes. A loop that updates a running total must
also keep it correct on every transfer, expiry and change of mass.

## East and West

**11 · Resolve one request once.** [Add a second worker by configuration](../roadmap.md#two-workers-in-one-world).
Both workers can use the same job. Scarcity requires another authored rule.
For [one last shift](schoolyard.md#two-requests-for-one-unit), identify the
requests for this target this turn, apply the declared seeded tie-break
once and let stock, wages and tiredness read that result. An author can
charge for trying as well as reward success. A previous holder can lose a
new request. Keep attempts, outcomes and lasting ownership distinguishable.

**Approved repair.** At `027b471b57b` a hidden numeric vector can supply
two slots, but its elements have no world-local reference check or
remapping. A reference has no slot axis and rejects this composition.
Use ordinary typed references and VFS selection. For example, read the
two places of the bound subject, choose an eligible destination once,
record the selected index or refusal and let guarded writes use that
decision. Releasing one place must leave the other untouched. Authors
can reverse the search order or change repeat admission without Python.

**Acceptance.** Follow the [typed two-place example](../config-schemas/enabled_actions.md#selecting-a-place-once)
from authoring through compilation, reload, use and a permutation of
persistent world rows. Separately follow [`capacity_claim`](../architecture/VFS.md#64-occupancy-claims)
with a numeric vector. The [write check](../../src/townlet/vfs/vtc.py#L617)
must prove both the expression's row axes and the target's slot axis.
A hand-built tensor exercises only the operation.
Check a full target, repeated claimant, release and reclaim. Require
located diagnostics for a scalar target, missing capacity and a
fractional, negative or oversized slot count. Separate physical width,
authored admission and numeric bounds.

**12 · Let a relationship have state.** East can owe West two units while
West owes East zero. A recorded zero and no relationship can mean different
things. Transfer control of East to another brain. A debt attached to the
worker stays with East. A prediction about a controller needs that
controller’s identity. Restrict who can read each relationship.

[The old pair store](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#what-survived-only-in-older-code)
handled sparse directed values. The [new proposal](../architecture/VFS.md#93-relations-between-instances)
uses bounded records with two typed references. Test both debt and a route
between depots before choosing a representation. Two links among a thousand
endpoints should be cheap to store **and query**. Materialising every possible
pair on every turn defeats the point.

Specify the key and whether repeated links update one obligation or
create distinct records. Exercise a full store, concurrent settlement
and expiry of a permission link. Define who can read a link and what
happens to it when an endpoint leaves. A replacement in the same row
cannot silently assume the departing worker's debt.

## Yesterday and the next draw

**13 · Keep histories separate.** Stock one turn ago, the worker’s remembered
estimate and a replayed training example can all disagree. Declare the source,
initial reading, update point and reset boundary for each. Let a rule compare
today’s stock with yesterday’s while a brain starts with no memory. Advancing
one world must leave the other world’s history untouched. A rule reading
a [stored lag](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#yesterday-and-the-next-draw) can be looking
one sample further back than the last observation.

**14 · Give random choices an identity.** A constant weight and
[a seeded draw each turn](schoolyard.md#a-random-weight-each-turn) are both
VFS definitions. Name one draw to reuse it twice. Two independent draws
can differ. Replaying the same inputs, resuming, moving a world to another
batch slot or adding an unrelated draw must preserve the relevant result.
An explicitly ordered sequence has different dependencies. Show authors
which operations share one. Keep a saved lesson’s inputs distinct from
current learner state when re-evaluating its weight.

**15 · Make reuse efficient.** Eight successive doublings give 256 from 1.
An author who names each intermediate value has already described eight
additions. The [measured expansion](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#what-one-rule-costs)
shows why a short definition can still make every turn expensive.
Plan shared calculations once for the same snapshot, permissions, active
rows and draw identity. Show the cost of histories, publication and storage
before launch. Preserve [explicit budgets and technical limits](authoring-from-primitives.md#when-a-valid-experiment-is-expensive).

## One event with several readers

Start with the [bank agent](experiment-questions.md#one-bank-agent-without-a-map).
State and reward suffice. The world needs no concept of a winner. In
the [bank example](../../examples/transaction-alerts/README.md#read-one-fact-in-several-ways),
the operator can stop on `rested` or keep going. If the run continues
and the agent stays rested, a live step term using `event.rested` pays
on both responses 503 and 504. Using `rose.rested` pays only on 503.

**Check the first transition.** Suppose a Boolean variable `ready` is
true at reset and stays true. Let an event named `available` test `ready`.
On transition one, `rose.available` is true because the [previous event
reading](../config-schemas/terminals.md#precedence-and-payment)
starts false. The [history operator](../config-schemas/expressions.md#temporal)
`rising_edge(ready)` returns false because the reset value was true.
Today it runs in a global or agent variable expression. A reward can
read the stored result.

**Check the last transition.** Let the last ticket expire and schedule
a replacement on the same step. The [current order](../architecture/VFS.md#62-the-phase-graph-and-the-order-of-a-step)
lets a named event see the empty inbox after the last rule phase.
A rule that tested emptiness earlier can miss it. Payment and a closing
measure can reuse that match even when the observer sees a new ticket
on the ground. To count earlier occurrences, [T7](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#later-learning-assessment-and-presentation)
needs the committed matches, rises or selected stops over the declared
interval. Check that two matches on one step can select only one stop.

In the continuing-world design, bind payment, reporting and [schedule
progress](execution-and-training.md#a-reward-change-without-an-episode-ending)
to the same committed occurrence when they must agree. The operator can
also create a [spectator leaderboard](experiment-questions.md#schoolyard-with-two-workers)
from VFS criteria without giving a player access to it.

Now add an [authored result](worlds.md#2-name-the-ending-and-let-the-author-judge-it).
Blue loses to Red on a board with 500
players. One controller advised Blue and another took over before the loss.
The board continues.

- Record which contest, participant and turn the result concerns. Preserve
  the causal participants and the control history needed to attribute it
  later. The model that advised both sides is an ambiguous subject.
- Ask whether everyone who started the round is still alive and mobile.
  Choose the cohort **before** testing the condition. Filtering out those
  who left can erase a loss. A person can inspect that result without
  ranking it, rewarding it or disclosing it to a policy.
- Let each brain’s reward function use the realised contributions, including
  novelty. Apply an authored transform to the combined amount once. A
  subsequent learner adjustment changes only the training target.

A result for two participants need not visit all 250,000 ordered pairs.
The same principle applies to one job commitment or the target of one
effect. [Follow the references and costs](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#one-event-with-several-readers)
before proposing any new primitive.

## What did the worker learn?

**16 · Change labels and relationships separately.** The historical design
asked whether a learner could recognise structure in unfamiliar tasks.
Keep the following experiments distinct.

| Change | Hold fixed | What success could tell us |
| --- | --- | --- |
| Activate another need in a declared pool | Capacity, allowed operations and observation contract | The policy copes with another active instance. |
| Replace familiar names with unseen names | Causal rules, values, ordering and relevant observable traits | The result survives relabelling. Check whether names ever reached the learner. |
| Reserve an unseen combination of familiar relationships for evaluation | Available operations and the declared split | The learner can handle that combination. This requires a separate test. |

Q6 fixes capacity at compile time. Activation inside that capacity survives
the withdrawal of open-ended schema mutation. Check positions, embeddings
and action order for accidental clues. Changing a name in YAML while leaving
every learner input identical tests the compiler more directly than the
learner. A studio taking a brain into a game needs the same meanings, units,
timing and missing-value conventions to continue training there. The studio
owns the adapter.

**17 · Compare different information.** Give one worker exact stock and
another only the fact that work is available. Running them together lets
them change each other’s opportunities. Masking a component inside a fixed
experiment changes one consumer. Changing publication for the entire
experiment creates a separate pack under q29.

**John’s decision, 20 December 2026 · OB5.** Allow a **labelled information
comparison** across the two experiments. Both packs can calculate exact
stock and availability. Change only which fact reaches the worker. Record
the publication difference and both experiment identities. Check each
checkpoint against its own experiment.

| Verify before pairing | Example that breaks this comparison |
| --- | --- |
| Physical rules and vision match | One job restocks sooner or one worker sees farther. |
| Ordered held-out worlds, episodes and external draws match | A new draw shifts the next external event in one run. |
| Evaluation protocol and selected measure match | One side gets longer to find work or scores a different outcome. |
| The declared information difference is isolated | One pack also changes a cost or who can write stock. |

The workers can take different actions and produce different outcomes.
If Hamlet cannot establish the conditions above, report separate scores.
The [bank comparison](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#same-transactions-two-different-reports)
changes publication from the exact amount to a single threshold flag.
Those inputs can have exactly the same width and different meanings.
A pair of checkpoints alone says little about variation across training
seeds. See the [current comparison boundary](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#can-these-results-be-paired).
