# Can authors build the experiment they want?

[Capability map](capability-map.md) · [Schoolyard](schoolyard.md)

This page sets out how authors compose experiments and what Hamlet owes them
in return.

**What runs today.** For one agent per world, authors can already use
[expressions](../config-schemas/expressions.md), [functions](../config-schemas/functions.md),
masks, seeded draws, worlds with no fixed limit on axes and [cost warnings](../config-schemas/declarations.md#resource-estimates).
The [one-worker path](capability-map.md#what-you-can-run-today) uses them in a pack you can edit.

**What is still design.** Explicit opt-ins, templates, several agents per world and the
[brain pipeline](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
are not built. The [future research scenarios](capability-map.md#future-research-scenarios)
collect the experiments they are for, and the [roadmap](../roadmap.md) lists the work.

Authors build experiments from [general primitives, without code](../architecture/PRIMITIVES.md#2-what-a-primitive-is).
The author supplies the scenario. On this page that
rule reaches the learner and the viewer as well as the world. It
applies equally to a beginner, a studio and the person writing a library.

**Assume authors need configurability.** This has been a general
VFS principle since 20 December 2026. When a rule can vary, first look for a way
to express that variation with generic VFS primitives. Keep alternatives
composable in the same world. If the existing rules let authors choose
either behaviour, document the example under the decision it illustrates.
Raise a new design question only for conflicting meanings, choices that would
exclude an intended experiment or unexpectedly high costs. Distinguish
an illustrative setting from a default built into Hamlet.

## Standing guidance for new capabilities

**Decided 20 December 2026.** Apply these choices to each feature.

- Use [VFS definitions](#prefer-vfs-for-definitions) and the same rules
  for [reproducible draws](#determinism-within-a-seed) across subsystems.
- Let compatible authored and learned components work together. Hold a
  trained model fixed while varying one rule. Check meaning, shape,
  units, timing, permissions and how the recipient recognises absence.
- Allow [full, partial and conditional masking](#masking-values-with-ordinary-vfs-expressions)
  and transformations wherever VFS defines a value. Apply the same
  [validity checks](#a-valid-result-or-a-clear-failure) to every result.
- Check [explicit opt-ins](#advanced-primitives-and-explicit-enablement)
  after expanding libraries. Hamlet’s own starters follow the same rule.
  Report each missing primitive, why it is needed and how to enable it.
- [Warn as early as the facts allow](#warnings-before-a-run). Show
  known consequences during compilation and relevant warnings in
  the trainer before starting or resuming a run.
- [Warn about expense](#when-a-valid-experiment-is-expensive) throughout
  Hamlet. Reserve hard limits for technical constraints and explicit
  resource budgets. Investigate avoidable work as a possible
  [primitive gap](#when-a-primitive-is-missing).

## Prefer VFS for definitions

**Design principle, 20 December 2026.** Across Hamlet, start with the
[Variable & Feature System](../architecture/VFS.md#7-expressions)
when an author defines a value, condition or transformation. That gives
authors the same arithmetic, conditions, bounds and more advanced
transformations wherever the necessary inputs are available. Each
subsystem can reuse those operations without inventing its own formulas.

For example, an author could use `clamp(2.0 * x - 1.0, 0.0, 1.0)` to
scale the upper half of a range from zero to one. In a world rule, `x`
could be a worker’s tiredness. In a learner, it could be progress through
a lesson. The same transform works in both places. Each supplies its own
declared inputs, determines when they are available and checks the result
it needs. Access to the transform gives a worker no access to learner data.

For [objective weights](brains.md#calculating-teaching-weights-with-vfs)
the choice is settled. Every weight is a VFS function, including a constant
float. If an author cannot express or use a definition faithfully and
efficiently, check the receiving field and the compiler plan first.
If the language still falls short, add the [smallest general operation](#when-a-primitive-is-missing)
that also works in a second setting. Keep the policy in the experiment
or an editable VFS library. The engine can index pending deadlines.
The author decides when a tool expires and whether to replace it.

### Experiment values

**21 December 2026 · [amendment](../architecture/DECISIONS.md#experiment-values-and-level-overrides).**
An author must be able to implement **any experiment state value** in VFS.
Health, energy, XP, interaction progress and time of day all qualify.
Use VFS for the values and conditions of UAC settings wherever their
inputs exist, including fixed quantities supplied to Strata at compilation.
Keep each brain’s reward definition in BAC using the same language.
The purpose is to let someone change the experiment without new Python.

Start with [the operating window](variables.md#one-clock-many-schedules).
An author can turn it into a shift system by adding variables to each
worker. A machine can use the same calculation for maintenance. Ask the
following questions whenever another subsystem consumes an experiment value.

| Question | Consequence for the design |
| --- | --- |
| Can the author define the value? | Support the needed type, owner, units and operations. Preserve exact counts through comparisons, including in commands and hooks. |
| Can the intended reader use it? | Bind the subject, permitted inputs and result at the receiving field. A movement amount that a physics call always replaces with a fixed step still leaves the experiment impossible. |
| When must the answer exist? | Resolve constants before allocation. Distinguish initialisation, a live read, a captured answer and a later report. A fixed formula can produce a different answer on every turn. |
| Can the author extend it efficiently? | Inspect library expansion, storage and repeated work. Improve the compiler plan first. If the language forces the cost, supply the smallest general operation that also works in another setting. |
| Which part stays with the engine? | Enforce permissions, identity, shape, physical feasibility, phase and draw order, safe interruption and world isolation. Expose relevant facts through typed inputs. The pack supplies the policy. |

For example, a pack can choose which arrivals to retry and what a
failed transfer costs. The engine provides an unambiguous outcome and
commits the admitted writes consistently. A declaration cannot authorise
itself to read another worker’s private state. A report across independent
worlds cannot feed the current decision in one of them.

See [the VFS contract](../architecture/VFS.md#experiment-values),
[level overrides](compiler.md#level-overrides) and the
[compiler quality requirements](compiler.md#compiler-quality).

#### Which declarations consume VFS values?

This table applies the design to the [registered families](../../src/townlet/universe/families.py).
It describes the target boundary. For current inputs see the
[declaration reference](../config-schemas/declarations.md).

| Families | What authors should be able to define | What the engine must still guarantee |
| --- | --- | --- |
| `experiment` | Shared constants, library selections and parameters | Schema, provenance and identity of the published experiment |
| `stratum`, `arena`, `level` | Fixed geometry inputs, eligible starts, movement, reach and visibility | Feasible geometry, bounds, level selection and action layout |
| `variables`, `groups` | Initialisers, clocks, computed members, exact counters, relations, reductions and conditional publication | Types, lifetimes, storage limits and access |
| `actions`, `rules`, `affordances` | Targets, costs, legality, progress, interruption and settlement | Vocabulary, phase order, conflict resolution and evidence of each outcome |
| `items`, `items_appearance`, `effects` | Inventory libraries, expiry, arrivals, retries, effect operands and captured payloads | Instance identity, capacity, placement, cancellation and isolated draws |
| `terminals`, `drive`, `measures` | Events, stop predicates, each brain’s rewards and delivery, optional reports | Ordered decisions, payment evidence and reporting provenance |
| `brain`, `learner` | Fixed dimensions, controllers, filters, teaching weights and training transforms | Compatible inputs and outputs, gradient permissions, numerical operations and replay safety |
| `run`, `evaluation`, `evaluation_worlds` | Fixed counts, progress, save and capture criteria, evaluation baselines | World identities, budgets, seeds, held-out evidence and safe shutdown |
| `functions`, `movement` | Named calculations to reuse, and the function that decides each action's move | A call means the same as writing its body in place, and every action is covered |
| `practice`, `candidate` | Stages that change world settings on training evidence, and which saved model to keep | The rules, action vocabulary, brain and its inputs stay as declared, and each move is recorded |
| `presentation`, `action_labels` | Status, dates, units and views derived from permitted facts | Audience boundaries, formatting and faithful transport of readings |

A fixed capacity can come from a VFS constant while remaining a hard
storage limit. An author can change what a shift pays without changing
how the ledger reconciles. A library can supply a date without choosing
which observer is entitled to see it.

Follow [one value to each consumer](variables.md#what-a-consumer-needs).
For example, the same completed job can play four different roles.

| Use | Which reading and authority? | Consequence of an edit or missing evidence |
| --- | --- | --- |
| World rule | The permitted resolved completion on this tick, with the subject and instance still identified | A new predicate can change the world. Count a repeated event only when it actually occurs again. |
| Practice | The learner's directed measure over accepted, eligible outcomes, ordered by the declared clock | Preserve the window and rule for continuation. An unfinished lane supplies no score. |
| Candidate | Results eligible at the author's selection boundary and the corresponding parameter version | Keep selection identity and history. Apply the declared tie and missing-score rules independently of the next task. |
| Display | The audience's permitted event fields for this attempt, with publication status | A label edit cannot change learning. Show a gap when a reading was never captured. |

Compile the required type, dimensions and reader for each use. A saved
amount must survive as long as its outstanding request. A live formula
can instead read a later balance. Charge retained history and repeated
work to the uses that need them. An optional display cannot become the
only source of learning evidence.

### Authoring the eight decisions

**[Decision · 21 December 2026](../architecture/DECISIONS.md#decisions-from-the-three-audits).**
Ultimately an author must be able to change experiment behaviour in VFS.
Apply this to the settings a learner consumes and the rules a study
uses, as well as to a worker's world. A supplied policy must expand to
ordinary declarations. A fixed menu that covers only the examples below
would leave the author unable to extend the experiment.

| Decision | An edit the author must be able to make in VFS | What Hamlet must guarantee |
| --- | --- | --- |
| [Lesson replay](../../openspec/specs/practice-progression/spec.md) | Use both tasks, then restrict examples to the active task by comparing it to the collection task. Specify how priorities and scale respond. | Use permitted retained history only. Keep the original task, payment and draws. Reproduce the next sample on continuation. |
| [Unattended world](schoolyard.md#after-the-last-worker-leaves) | End the world on departure or let pending work finish before closing. | Require an advancement rule and a route to closure or admission when the world stays open. Fabricate no decisions. |
| [Inherited exposure](execution-and-training.md#choose-which-save-to-test) | Select a cohort, exclude additional cases or require a stricter evidence predicate. | Preserve otherwise valid descriptive pairs. Withhold unseen-case claims unless relevant exposure is demonstrably disjoint. |
| [Constrained learning](brains.md#which-choices-can-teach-a-value) | Change a veto condition or define a separate unrestricted learning objective. | Apply the permitted successor set to constrained valuation. Extra estimates grant no acting rights. |
| [Shared parameters](execution-and-training.md#who-learns-on-this-tick) | Change which permitted losses contribute to a shared update, when and with what weight. | Initially allow just one accountable updater per live trainable parameter set. Enforce freezes and gradient permissions. |
| [Direct Q head](compiler.md#which-head-settings-apply) | Supply a fixed head layout and the applicable layer settings. | After resolution, reject inapplicable fields on the direct variant in the next schema. |
| [Evolution](execution-and-training.md#change-the-lesson-or-the-population) | Select parents and explicitly define each component's inheritance at replacement. | Require a compatible, authorised source for every inherited component. Preserve lineage and ownership. |
| [Training outside Hamlet](execution-and-training.md#hand-the-model-to-a-developer) | Change the reward or action rule before producing a compatible new model and interface. | For the first profile, preserve the declared behaviour and demonstrate a real update from new play using a stateless token-set encoder, Q head and one-step DQN. |

Resolve fixed inputs before building the affected product. At run time,
bind only the facts available to the relevant actor, learner or evaluator
at that point. Keep the expression, its dependencies, permissions and
effective outcome inspectable. If a consumer cannot accept a value, fix
the binding or supply the smallest efficient general operation. A VFS
predicate cannot make missing evidence true or grant extra authority.

### Reuse a named predicate or save its answer

**VFS decision · 20 December 2026 · AU2, WO2–3, EX1–2.** Authors
can name a composition and use it like any other building block
where its inputs are available. This is called a **compound primitive**.
Its meaning comes entirely from general VFS operations. Authors can
reuse it in a larger expression, share it through an ordinary library
or refer to it directly from a rule, reward and stopping condition.

| What the author defines | What stays fixed | What can change |
| --- | --- | --- |
| A constant such as a 500-turn threshold | The effective value for the compiled consumer | A new compilation may apply an authorised [level override](compiler.md#level-overrides). |
| A named predicate such as `ready` | The expression `turns >= 500.0 and fatigue <= 0.0` | Its answer follows the state visible at the evaluation point. An action cannot assign a new answer to the predicate. |
| A Boolean such as `saved_ready` | The declared type, lifetime and write permissions | An authorised rule can store the answer every turn, only at a checkpoint in play or on another declared condition. The value holds until a write or reset. |

An author can use both forms together. Define the rule once, then
sample it when needed. In the [bank comparison](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/uac-gap-analysis.md#the-rule-and-its-saved-answer),
two reads on the same turn saw different answers because they occurred
on opposite sides of a state change. Show authors when each read occurs.

The compiler can share work for equivalent reads of the same state.
Preserve scope, access, phase, history and the identity of seeded draws.
A reusable name alone should never force a second draw, a new persistent
value or disclosure of a hidden input to a policy. A rule that reads a
named pure formula gets [the same answer](../config-schemas/variables.md#transition-phases-and-evaluation-order)
as one that spells the formula out. Repeated reads in one expression
share the work, so a chain of eight named doublings costs
[at most eight additions](../../openspec/specs/vfs-expression-evaluation/spec.md).
Check both correctness and cost when resolving a compound primitive.

## Masking values with ordinary VFS expressions

**Design principle, 20 December 2026.** Wherever an author can define
a value with VFS, they can also hide detail or change how that value is
presented. The same operations apply to a signal, an observation, a
belief, a world rule or a learning weight. Each expression can use the
inputs permitted in its context.

**List membership and conditional replacement** are useful together.
If a value belongs to an author’s list and a condition holds, return X.
Otherwise return the original value, or another result the author chose.
The author can also suppress an entire input or selected parts of it.

For a small, fixed list of codes, the [expression reference](../config-schemas/expressions.md#logic-and-masks)
describes the operations in this example.

```text
if obscured and one_of(code, 2, 5, 8) then 9 else code
```

| Where the author uses it | What the list selects | What the result means |
| --- | --- | --- |
| [Schoolyard](schoolyard.md#one-signal-in-place-of-three) | Reports of one, two or three shifts | In fog, show only that work is available. |
| Inventory | Item types that a worker cannot distinguish in poor light | Show one generic appearance and preserve the actual item. |
| Training | A group of outcomes the author wants to emphasise early | Give each the same teaching weight during the first lesson. |

**The general operation.** An author names the list in a
[function](../config-schemas/functions.md), edits it once and reuses
the membership test. The [type reference](../config-schemas/expressions.md#type-system-reference)
mentions limited list support and [future extensions](../config-schemas/expressions.md#future-extensions)
include array types. The fixed set in `one_of` is prepared once, and each
check is [one short search](variables.md#exact-membership-in-a-sparse-set).
Mutable memberships need live reads at the selected instant. Apply the [primitive test](#when-a-primitive-is-missing)
to both the representation and repeated work.

## A valid result or a clear failure

**Rule, 20 December 2026.** Every VFS definition must produce a valid
result wherever it is used. Check the receiving declaration’s type,
shape, bounds, allowed values and whether absence is permitted. This
applies to ordinary values, replacements and the representation of a
withheld input. A mask gives no permission to send an invalid value.

**Catch mistakes before launch wherever possible.** Check each possible
output against its destination. Use declared bounds, known lists and
conditions to reject a reachable mismatch even if the starting state
does not exercise that branch. Point to the expression, the offending
case and the receiving declaration. In [Schoolyard](schoolyard.md#one-signal-in-place-of-three),
the compiler can check every value in a fixed list and both fog settings.
The author can see the failure without waiting for the first foggy turn.

**If a mismatch occurs at runtime, halt the run with a stack trace.**
Keep a runtime check wherever compilation cannot establish validity.
Report what was expected, what was produced, the expression and its
inputs, the recipient and the relevant state at the point of failure.
An author must be able to trace the error back through a template to
the declaration they can edit. Never silently coerce an invalid result,
substitute a fallback or continue with the next tick.

An author can deliberately use a VFS transformation to produce a valid
result. If that transformation itself fails, the same rule applies.
See also the [invalid default action](brains.md#an-author-specified-default-action).

## Determinism within a seed

**Design principle, 20 December 2026.** VFS is deterministic throughout
Hamlet, including when a definition asks for randomness. Repeat the same
calculation with the same seed, inputs, history and event identity under
the same execution conditions and the result must agree exactly.

The [documented VFS draw](../config-schemas/variables.md#random-draws)
depends on the run seed, world, episode, tick, element and draw site.
The draw site identifies the declaration and the particular call in it.
Two calls in one turn can produce different values. To use the same draw
twice, name the result once and reference it in both places.

In [Schoolyard](schoolyard.md#a-random-weight-each-turn), turn 15 keeps
its draw across inspection and resume. Moving a world to a different
batch position, reordering independent declarations or adding an unrelated
draw must leave it unchanged. A later turn has its own draw. Restore the
state needed to continue at a supported checkpoint, including the live
random streams covered by [revised q34](../architecture/DECISIONS.md)
(208–210).

An author can also use [current learner state](brains.md#weighting-an-example-when-it-is-reused).
If that state changes, a deterministic function can yield a different
weight for the same saved example. Its inputs have changed.

## Advanced primitives and explicit enablement

**Decision 15a, 20 December 2026 · AU1–5.** This is a design. Opt-ins and the
libraries that would need them are not built. The experiment
author must explicitly enable each primitive that requires opt-in.
A library can declare that it needs an opt-in primitive. Selecting that
library cannot enable the primitive. Apply this rule to Hamlet’s own
starters and standard library, community and studio libraries, pack-local
templates and direct use across all subsystems.

An **Advanced** label helps authors find specialised features and carries
no restriction on its own. Keep advanced primitives discoverable and
show them in experiments that use them. [Settings tiers](../architecture/EXPERIMENTS.md#5-settings-tiers-and-no-hidden-defaults)
still identify where each field belongs. [Cost warnings](#when-a-valid-experiment-is-expensive)
remain a separate concern.

[Conditional freezing](brains.md#does-zero-teaching-weight-pause-the-optimiser)
requires explicit opt-in. Enabling it makes the primitive available.
The VFS condition on each component determines when it freezes.
[East and West](schoolyard.md#mixing-a-lesson-down-to-zero-and-freezing-a-component)
play in the same experiment with only East’s world model frozen.

[Training through a live teaching weight](brains.md#can-a-lesson-train-the-model-that-sets-its-weight)
requires a separate opt-in. Reading a live value in an ordinary VFS
weight remains available without it. Identify the objective, the live
value and the component that could learn to change that value. A saved
score supplies evidence but has no training path to its original producer.

[Sending a training signal to another brain](brains.md#can-a-students-loss-train-a-separate-teacher)
also requires explicit permission for each direction and each connection.
When a weight uses a teacher’s live score, show both permissions. The
author needs to see which student objective can change which component
of the teacher. The teacher’s learner retains control of its updates.

### What the compiler must tell the author

Expand nested templates and compare the primitives actually used with
the experiment’s explicit declarations. If any required opt-in is missing,
stop compilation and report **all missing primitives together**. For each,
show the author three things.

1. **Which primitive** needs enabling. Give the exact name used in the
   declaration. Group repeated uses under that name.
2. **Why it is needed.** Describe what the rule does in this experiment.
   Trace each use from the author’s declaration through any versioned
   libraries to the rule that requires it. Include the source locations.
3. **How to enable it.** Identify the experiment file and field to edit.
   Show the precise change, preserving any primitives already enabled.

Leave the explanation and expansion available for inspection. Never
enable a primitive automatically or silently drop a rule. Recheck the
effective requirements when a library changes, even on a cached build.
Resolve this during compilation so it adds no work to simulation ticks.

### Example compiler message

Here a [Schoolyard starter](schoolyard.md#mixing-a-lesson-down-to-zero-and-freezing-a-component)
introduces a conditional freeze through a second library. The names,
locations and declaration syntax illustrate the required diagnostic.

> **Compilation stopped. Enable `freeze_component` to use this starter.**
>
> Your lesson freezes the world model for the entire update when any
> example used a forecast. Other examples in that update cannot train it,
> even with positive teaching weights.
>
> `experiment.yaml:8` selects Hamlet’s `std/starter/practice@1`, which
> uses `std/training/pause@2`. Its rule in `pause.yaml:12` requires
> `freeze_component`.
>
> In `experiment.yaml`, add `freeze_component` to `enabled_primitives`.
> Keep any existing entries. If this is the first, add this line and
> compile again.
>
> `enabled_primitives: [freeze_component]`

If the starter also uses the [confidence lesson](schoolyard.md#learning-to-change-a-confidence-score),
include both missing opt-ins in the same report. For example, the
additional diagnostic could read as follows.

> **West’s lesson also requires `train_through_weight`.**
>
> The rule in `std/training/confidence@1` at `lesson.yaml:6` lets West
> reduce the penalty by lowering its confidence. The forecast can remain
> just as inaccurate. The same starter at `experiment.yaml:8` selected
> this rule.
>
> To use both rules, include both entries in `experiment.yaml`.
>
> `enabled_primitives: [freeze_component, train_through_weight]`

If [a separate teacher supplies West’s confidence score](schoolyard.md#only-west-can-train-the-teacher),
explain the additional connection in the same report. For illustration,
a starter could require this declaration.

> **West’s forecast loss can train the teacher.**
>
> The lesson at `lesson.yaml:6` uses the teacher’s live confidence.
> To let West’s errors change that score, enable `cross_brain_training`
> in `experiment.yaml` and list the connection under `training_connections`.
>
> `- {from: west.forecast_loss, to: teacher.confidence}`
>
> This connection gives East no training access to the teacher.

The example assumes the starter explicitly requests that connection.
A student can use a teacher’s score for ordinary mixing without one.

## When a primitive is missing

The [primitive test](../architecture/PRIMITIVES.md#2-what-a-primitive-is)
says when to look for a gap and how small the new operation should be. The
earlier q10 test asked whether a composition can preserve the intended meaning.
**The test was extended on 20 December 2026** to cover efficiency, so a workaround
that gives the right answer can still reveal a gap. An optional library can
save authoring effort but cannot excuse inefficiency underneath.

**Optimise for runtime over compilation.** Ask
what the author has to repeat, what the compiler can settle once and what
each world, actor, tick or learning update must still pay for. Include memory
traffic and stored experience. A short configuration can be expensive to run.

1. **Make the change by hand on paper.** Can one general rule cover any
   eligible instance? What grows when a collection or population doubles?
2. **Inspect the implied work.** A compiler can resolve stable references,
   prepare indexed access and plan shared calculations. It cannot precompute
   which objects will be present or who wins a future contest.
3. **Locate the constraint.** If the language already preserves the necessary
   information, an inefficient execution plan may be fixable in the compiler.
   If the representation forces repeated work, examine the primitive or
   interface now. A correct result alone cannot close the question.
4. **Try the smallest change in another setting.** Could the same operation
   move an object between collections and a request between queues? Leave
   wages, carrying limits and service policies up to the author.

Keep the evidence proportional. A count of unavoidable operations or rows can
expose a design choice. Measure a representative case later if the choice
depends on actual throughput. No numerical performance budget has been agreed.

## Inventory from VFS primitives

The [object and object-array decisions](../architecture/PRIMITIVES.md#3-a-candidate-catalogue-of-primitives)
and [UAC inventory decision](../architecture/UAC.md#64-inventory-as-an-authored-program)
put inventory design in the author's hands. Under q11 a bounded collection
starts as a member of a group. Here is one possible inventory.

| Author's rule | General operation to look for |
| --- | --- |
| Carry the blue tool, which already has some wear. | Select an instance by reference. Retain its state independently of its holder, type, position in a collection and what an observer sees. |
| Carry at most three things. | Count present entries, then test the proposed addition against a limit. The storage bound and this particular rule have separate meanings. |
| Change to a weight limit. | Sum the selected members' weights, using zero for an empty collection. Test the new weight against a declared value. Leave movement and wear alone. |
| Hand the tool to someone else. | Select a source, member and destination. Check eligibility. On success change membership consistently. A failed exchange leaves the tool where it was. |
| Drop, recover and use the same tool. | Remove and insert the chosen reference. Update that instance's wear. Distinguish moving it from destroying it. |

Try these rules directly, through a user library and through a library supplied
by Hamlet. All three must be possible with the same VFS primitives. The author
can replace a library with its expansion and edit any rule. Stacking, splitting,
ownership conventions and use commands add no special behaviour to the engine.

**Open question.** Can an author change membership consistently across the
affected collections without specifying every pair of positions? Check what
happens if two actors request the same object. Follow the winning reference
through each dependent write. The [Schoolyard example](schoolyard.md#two-requests-for-one-unit)
isolates the selection problem without using an inventory.

## What the runtime would pay

These are consequences of *design choices* and illustrative calculations.
They are not measurements.

| Vary one thing | What the design implies | What to examine before committing to it |
| --- | --- | --- |
| Grow two collections from 4 to 16 slots each. | Enumerating all possible source and destination pairs grows from 16 to 256 cases. A move between two known positions still identifies just two entries. | Can a general operation address the selected member directly? A short template that generates every case may still leave a large action set or scan. |
| Give each of 64 slots a use and a drop action. | With [one score per action](../architecture/BAC.md#22-brain-slots), the brain needs 128 additional outputs even with an empty collection. A mask does not shrink the head. | Can the author express a joint choice of operation and target efficiently? Preserve legality, exploration and decision timing. Splitting one decision over two ticks changes the problem. |
| Expose state for more object types. | In [A44 §2.7, example X](a44-groups-and-capacity.md#27-four-designs-for-the-core-mechanism), 22 pooled slots × 6 groups × 1 exposed member reserve 132 member rows. At most 22 can be present. | Check whether the representation must reserve every group’s fields at every slot. Distinguish fixed layout, replay storage and processing of absent rows. |
| Check the same collection limit in many choices. | Repeating one full count for every slot can turn a linear scan into quadratic work. The predicate itself need not require that. | The compiler could plan one count per owner and unchanged snapshot. Reuse after a change, across owners or across worlds would be wrong. |

In example X, 132 counts only the member rows. The design's **176 total** also
includes 22 object and 22 effect rows. Dense processing and storage can multiply
that cost across observations, replay samples and training updates. A fixed
logical layout alone does not require every backend to process every absent
row. Preserve the [18 December pooling decision](../architecture/DECISIONS.md#a44-groups-and-capacity)
while investigating which costs are necessary. A different encoding would need
to preserve the association between each object and its values, visibility,
learned input meanings and the external handoff.

## Warnings before a run

**[Decision 12k](brains.md#when-should-the-author-see-a-warning),
20 December 2026.** Tell authors what they are about to do while they can
still change it. Name the affected level, agent or component, identify
the setting, explain the consequence and point to the choice they can
edit. Use concrete values as soon as they are known.

| When | What to show | Example |
| --- | --- | --- |
| Compiler | Warnings supported by the declarations and compiled plan. Preserve them when reusing a cached artifact. | One component uses recorded memory while another reconstructs it. Identify both and the requested history. |
| Trainer pre-run | Applicable compiler warnings for the selected level plus new facts from the actual launch, model, checkpoint, overrides and available resources. Show them before training or changing saved results. | [Copy C](schoolyard.md#replaying-a-decision-after-the-brain-has-changed) combines a memory from version 7 with a reconstruction using version 12. |
| Trainer before resume or rewind | Recheck the selected save and the effective settings. Describe any results the operation will discard before it happens. | A [rewind](../manual/UNIFIED_SERVER_USAGE.md) to save 3 would discard later checkpoints, metrics and recordings. |

Keep warnings visible to the person launching a previously compiled
experiment. Combine repeated notices about the same setting at that
stage. A warning leaves a valid choice available and does not demand
confirmation. Keep [errors](#a-valid-result-or-a-clear-failure) distinct.
A required recording that cannot be read or a memory that fails the
receiving component’s contract blocks the operation.

This updates [q25](../architecture/COMPILER.md#6-diagnostics)
on **where** advisories appear. Compilation still accepts or refuses.
Keep [`check`](../architecture/COMPILER.md#7-check-versus-compile)
for diagnostics and observations from sampled play. An author should
see a known consequence even if they never run that command.

## When a valid experiment is expensive

**[Decision 12g](brains.md#should-cost-alone-limit-an-experiment),
20 December 2026.** Expense alone warrants a warning throughout Hamlet.
This covers all six pillars, execution, training and
visualisation. [Show what generates the work](#warnings-before-a-run)
at compilation when known and in the trainer before launch. An author
who has the resources can run the experiment as declared.

| Declaration | Work to show the author | What a shortcut would change |
| --- | --- | --- |
| [Replay earlier observations](schoolyard.md#teaching-the-first-move-of-a-new-episode) for 32 examples | With one independent pass per example, 50 earlier steps each means 1,600 context steps per update. At 500 each it is 16,000. | Taking only the last 50 drops the only sighting of the bed. |
| [Declare a grid with ten dimensions](#spatial-dimensions-without-a-fixed-ceiling) | Two directions per axis give 20 movement commands. With one score per command, a batch of 32 decisions produces 640 movement scores. | Dropping a pair of commands removes travel along an axis. |

The movement count excludes interaction, item and custom actions.
The [100D example](#spatial-dimensions-without-a-fixed-ceiling) scales
the same calculation. These counts describe work. Elapsed time also
depends on the execution plan and hardware.

- **Valid but costly.** Report the settings that drive the work and
  the effect of an edit. Distinguish a known count from an upper bound.
  For variable history, use the declared horizon, retention and batch
  settings. Show actual lengths during training. Reuse repeated work
  only if the inputs, model state and learning rules allow it.
- **Impossible as declared.** Reject a known incompatibility before
  launch. A learner requiring 500 prior steps cannot obtain them from a
  sole source that keeps only 50. Name the source and both sizes.
- **Explicit resource budget.** If an operator sets a hard limit, refuse
  a launch that must exceed it. If exhaustion can only be detected
  during execution, stop and report the limit and the state. Never
  shorten a lesson or remove commands to fit.

Review any fixed limit against the constraint it protects. A global
ceiling on history length can exclude a small batch that fits and admit
a much larger batch of shorter histories. A cost estimate alone cannot
establish that execution is impossible. Keep the rules for invalid
[values and transformations](#a-valid-result-or-a-clear-failure) intact.

## Spatial dimensions without a fixed ceiling

**[Decision 12h](brains.md#how-many-dimensions-can-a-world-have),
20 December 2026.** The author declares a finite number of axes for a grid
or a continuous world. Hamlet must support 100D and higher when resources
allow. Keep each world’s layout explicit at compile time. The number of
axes in another experiment should have no effect on this one.

| Dimensions | Movement commands with two directions per axis | Movement scores for 32 decisions, one score per command |
| --- | --- | --- |
| 8 | 16 | 512 |
| 10 | 20 | 640 |
| 100 | 200 | 6,400 |
| 101 | 202 | 6,464 |

Grids and continuous worlds with 100 axes compile and run. The
[resource estimates](../config-schemas/declarations.md#resource-estimates)
show what they cost and which limits remain.

**Try a sparse 100D grid.** Give each axis two positions. Put a worker
at the origin and a bed one step away along the last axis. Use fixed
placement, no walls, no wrap and no rule that requires a value per cell.
There are `2^100` possible cells. A point needs 100 coordinates. Look for
any operation that forces the author or the engine to list every cell
just to place two objects, measure distance or make that move.

- **Strata and VFS.** The bed and worker differ only on axis 100.
  With full visibility the distance is one grid step. The direction
  has 99 zeroes followed by a positive component. Only the positive
  move on that axis reaches the bed in one step. Repeat with a
  continuous displacement on the last axis and check the declared
  interaction radius.
- **Observation and action.** Check the last coordinate in the
  observation, legality, selected move, replay and viewer. A viewer
  can show selected axes while identifying the slice and letting the
  author inspect the remaining coordinates. A temporary view must
  leave the underlying state intact.
- **Transfer.** Derive shapes and action meanings from the compiled
  declarations. Preserve feature reuse across ranks for compatible
  token types. Ranks above eight [widen the token schema](../config-schemas/declarations.md#level-arenas),
  so check compatibility. A complete policy or a game plugin also
  needs compatible inputs and actions. Never silently drop axes or
  reinterpret an action index.
- **Cost.** Repeat with 101 axes to catch a ceiling at 100.
  Recheck a small world for unnecessary padding. Distinguish the 200
  commands in the 100D grid from the subset legal at a particular cell.

## Five design subsystems

The five sections below cover VFS, UAC, Strata, BAC and the compiler.
[Curriculum](#curriculum-and-the-three-layers) has a separate section
and retains its own compilation and record under q45. The [architecture](../architecture/HLD.md#2-the-six-pillars-and-the-kit-around-them)
counts all six pillars. Distinguish proposed designs, accepted decisions
and what is built throughout.

### VFS · Variable & Feature System

The [VFS walkthrough](variables.md) follows a job’s stock, a report,
a tool and a debt.
[Paired comparisons across publication changes](variables.md#what-did-the-worker-learn)
were approved on 20 December 2026, subject to matching physical and evaluation conditions.

Relate [typed state](../architecture/VFS.md#3-variables), references,
presence, [permissions](../architecture/VFS.md#4-access-control-and-exposure),
filtered reductions and [phased writes](../architecture/VFS.md#63-write-semantics).
A total can answer “how much?” without answering “which request succeeded?”.
A claim on one bound interaction target leaves open how that result can be
used elsewhere. Look for a result that several consequences can read once
resolved, without rerunning arbitration. Check the same operation in a
mapless experiment. Keep world-local state separate from cross-world reports.

### UAC · Universe as Code

[UAC defines the rules](worlds.md) that make a move legal, cause a
capture or settle a contest for particular players. A result can belong
to one player while hundreds keep playing. Record the participants,
timing and consequences independently of brain assignments. An author
can measure [whether everyone can move](worlds.md#a-question-with-no-preferred-answer)
without declaring a preferred answer or ending the world.

A complex world may have no meaningful winner. Each agent has VFS
state and each brain can receive a VFS-defined reward. An operator will be able to
add a [leaderboard](experiment-questions.md#schoolyard-with-two-workers) with
VFS criteria, once [leaderboards](../roadmap.md#viewer) are built. [What stops and when](worlds.md#3-define-stopping-conditions-through-vfs)
is a separate experiment definition. Compare an authored count with a
condition that first becomes true after the requested count. Keep
information about rank private from policies unless explicitly exposed.

A bounded value plus change rules can describe fatigue or heat (q12). A
passive target, [action and conditions](../architecture/UAC.md#44-actions-and-legality)
can describe a bed or cooling pad (q13). Distinguish permission to attempt,
requirements at resolution and the consequences of completion. For a task
lasting several ticks, q13 identifies general support for progress and
interruption, including refunds. Authors set the amounts and conditions.
A [three-tick job with a refund](../config-schemas/affordances.md#restarting-a-three-tick-interaction)
runs on elapsed ticks and needs no calendar. Author-defined rates, pauses
and completion rules remain a wider [design requirement](worlds.md#follow-one-action-through-the-world).
For [timed effects](../architecture/UAC.md#5-effects),
trace first application, overlap and expiry before deciding which operations
must be primitive.

### Strata · Space and time

The [Strata design](space.md) covers worlds without space,
discrete and continuous spaces from one dimension up, and extended
[network space](space.md#which-places-connect). Selectable
moves and direct continuous control are core. A [VFS movement profile](space.md#how-hard-to-push)
can turn the worker’s requested duration and intensity into a burst.
Rules can respond to crossings. Brains choose on declared ticks.
One-dimensional grids, networks, direct control, rules along a path and
aspatial participants in a spatial world are [not built](../roadmap.md#space).

A [dispatcher can be explicitly aspatial](space.md#who-is-in-the-yard)
in a spatial world. Diagnose an omitted location when there is no
such declaration. Access and targeting still need their own rules.

Both GridND and ContinuousND have [no fixed upper limit on axes](#spatial-dimensions-without-a-fixed-ceiling).
The [paired movements](../architecture/STRATA.md#5-topology-boundaries-distance)
add two commands per axis. Count them separately from the number
of possible positions.

Separate [movement and blocking](../architecture/STRATA.md#10-several-agents-per-world-on-one-stratum-target-not-built),
visibility and access to a resource. The stratum owns position and movement
(q31). Groups specify blocking participation and spawn rules (q33). A wall
can prevent travel without necessarily hiding a target. The current
`time_in_window` helper uses the level’s period (q32). An [authored
schedule](variables.md#one-clock-many-schedules) can take its own
period, independently of other schedules and delayed work.

Scale an empty town from 5 × 5 to 50 × 50 with the same entities and global
vision. Travel takes longer. The [coordinate representation](../architecture/STRATA.md#71-canonical-bounded-position-encoding)
can keep its width. Finding two known entities need not scan 2,500 cells per
actor per tick. Similar normalised offsets can still represent very different
travel times. With Job and Bed at the far ends of the two axes,
[both initial observations matched exactly](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#four-steps-or-49).
Walking to Job took four turns on one board and 49 on the other. Try the same exchange
[without space](../architecture/STRATA.md#4-the-0-d-stratum-aspatial-is-a-first-class-case).

### BAC · Brain as Code

[BAC owns reward functions](brains.md#reward-functions-belong-to-brains)
expressed through VFS. Include the operation that produces the delivered
total. Warn if it compromises the guarantee of potential shaping.
A learner can separately transform a training target. A match result,
a reward and a measure of teaching quality can all disagree.

The [brain design](brains.md) records which parts of a brain can change
while the trained model stays the same. Today each level has
[one neural brain and one learner](../architecture/BAC.md#2-what-exists-today).
The rest of this section, including [what a student observes](#what-the-student-can-observe),
[what a brain reports](#what-a-brain-reports) and [signal delivery](#delivery-time-and-capacity),
covers future designs and what each would require of the compiler and runtime.

**[Belief estimation](brains.md#what-does-the-worker-believe-is-happening-now)**
uses permitted evidence to estimate the present. In
[the nine-worker comparison](schoolyard.md#nine-workers-estimating-the-present-and-planning-ahead),
six workers estimate current state and six use foresight. Four use both.
Can the compiler prepare each combination without retraining the saved
brain or inventing an estimate for a worker that disabled it? An absent
belief, a belief that the job is closed and a low-confidence estimate
are different. Resolve the permitted inputs once. When several candidate
futures start from the same current estimate, can they reuse that estimate
without changing the worker’s memory or sharing it with a rival?

**[Remembered evidence](brains.md#what-happens-to-information-already-remembered)**
can change independently of the next observation. In the
[three-worker example](schoolyard.md#what-the-workers-remember-after-the-fog),
one worker changes only the symbol in a saved report. Can the compiler
identify the affected fields and prepare the transformation once? What
would force the runtime to reread an entire history for every worker?
A named value and its timestamp suffice for this particular example.

**[Memory across episodes](brains.md#can-learned-memory-survive-an-episode-reset)**
has a declared owner. In the [two-rival match](schoolyard.md#two-rivals-return-for-another-episode),
both copies can use the same fixed weights. They need separate recurrent
state. At reset, one copy keeps its state while the other starts empty.
For a fixed-size recurrent model, saving that state takes space per
continuing copy even when weights are shared. It need not grow with
the number of episodes. [Decision 12f](brains.md#can-an-earlier-episode-supply-learning-context)
lets each learner choose how much earlier history it uses independently.
See [the work per update](#when-a-valid-experiment-is-expensive).

**[Memory on reassignment](brains.md#who-keeps-a-memory-when-two-brains-swap-workers)**
is a separate choice for each memory that survives an episode.
Resolve each owner from the recorded pairing before and after a change.
In [Schoolyard](schoolyard.md#two-brains-swap-workers), East keeps the
bed location, West receives the signal through brain copy B and both
lose the old timestamp. Can a batch update all three without giving
another worker a view of the unmasked record, even temporarily?
Warn about permitted transfers. Refuse incompatible or forbidden ones.

**[Backpropagation through time](brains.md#can-todays-lesson-train-how-yesterdays-memory-was-formed)**
can cover a different span for each trainable component. In the
[four-copy lesson](schoolyard.md#teaching-a-worker-what-to-remember),
copies C and D read all 500 steps but give opposite components the
longer span. Can the compiler reuse a calculation without also changing
which earlier steps receive a training signal? Check the permitted
paths through shared parameters. Report the extra storage or work
needed to reconstruct intermediate values. A cost warning must never
shorten the requested span.

**[Foresight](brains.md#configurable-foresight)** gives the author
control over depth and candidate count. With four candidate sequences of
six steps, a simple forecast that predicts one step at a time could evaluate
24 steps per decision. Four choices at every branch would produce 4,096
six-step paths. Those are different requests. Look for a way to compile the
bounds once, batch the requested work and skip planning at decision time
for actors with foresight off. Actual runtime depends on the prediction method.

A [learned or authored world model](brains.md#learned-and-authored-world-models)
can supply predictions for the same trained decision model. Keep forecasts
separate from live state. Check that a rule written to predict one object's
change does not force a copy of every world for every possible action.

[Decision 11](brains.md#learning-from-imagined-experience) also lets a
world model supply training examples. In the [nine-worker match](schoolyard.md#nine-workers-using-world-models-for-training-and-play),
six workers use imagined experience and six use foresight. Four use both.
Can the compiler plan the two uses independently? A worker with foresight
off can still need predictions during a learning update. Check whether
learners can reuse a forecast when the model version, permitted inputs,
history and candidate actions agree. Preserve [draw identity](#determinism-within-a-seed)
for any stochastic prediction. Never let imagined actions change live
state, rewards or random draws.

When [confidence affects training and play](schoolyard.md#four-ways-to-use-confidence),
keep each estimate attached to the sequence that produced it. The learner
might use a saved forecast while the actor consults a different model.
Can the compiler reuse an estimate for the same forecast without running
the predictor again? If only the learner needs confidence, avoid making
the acting brain compute it. Inspecting an estimate gives other agents
no new information.

[Decision 10a](brains.md#teaching-one-part-of-a-brain) lets an author
train one component of a saved brain. In the [three-worker match](schoolyard.md#one-trained-brain-three-workers),
both copies start from the same save. Which parameters can each lesson
update without changing a frozen component? Resolve that question at
compile time. Can the copies share read-only weights while keeping updates,
learner state and each worker’s memories independent? A frozen component
can still supply inputs that a trainable component needs.

In the [five-worker match](schoolyard.md#five-brains-competing-for-one-shift),
C combines A’s world model and B’s decision model. D starts as a copy of
C and trains both together. Check compatibility and record the sources
when assembling C. Can the runtime reuse unchanged weights across A, B
and C while D learns independently? Each worker still needs predictions
from its own observations. Sharing weights alone cannot justify reusing
another worker’s forecast.

[Decision 13](brains.md#what-can-a-new-learner-inherit-when-the-reward-changes)
distinguishes a compatible policy transfer from initialising a new brain.
For the [deliberately weak player](schoolyard.md#training-a-deliberately-weak-player),
check the parameter structure, action meanings and changed reward before
training. These checks concern the saved brain and its destination.
Keep them out of the per-tick decision. Report how the player behaved
alongside its reward so the author can judge whether it fit the role.

In the [four-worker comparison](schoolyard.md#four-brains-one-trained-model),
suppose each worker sees all three rivals. A and C each predict three
actions. B and C each infer three goals. That gives six forecasts of each
kind. It need not require twelve separate model calls. Can the compiler
plan the enabled outputs once, batch compatible work and avoid forecasting
for D? Keep each observer’s history and permissions intact. A larger world
with limited visibility should prompt a check for needless work on pairs
that cannot see each other.

With [nine workers](schoolyard.md#nine-brains-one-trained-model) and
everyone visible, six brains predict actions for eight rivals each and six
infer goals for eight rivals each. That gives 48 forecasts of each kind,
half learned and half authored. The same decision model can serve all nine.
Check whether the compiler can group compatible work without repeating
the whole decision process for each rival. These counts describe outputs.
They set no target for the number of model calls.

In the [four-worker signalling example](schoolyard.md#four-brains-sending-and-interpreting-signals),
four workers each send one symbol to one neighbour. That makes four
deliveries. Sending to every other worker would make twelve. Can the
compiler prepare the four declared links once and avoid visiting every
possible pair each tick? Keep the cost of delivering a symbol separate
from the cost of deciding what it means.

In the [eight-worker trial](schoolyard.md#eight-brains-choosing-whom-to-tell),
each worker can choose between two permitted contacts. That gives sixteen
eligible sender and recipient pairs and eight deliveries. Can the compiler
prepare the fixed contact lists once and leave each brain free to choose
at runtime? Check that two senders choosing the same recipient can both
reach it without one report silently overwriting the other.

The [sixteen-worker trial](schoolyard.md#sixteen-brains-one-last-shift)
tests **which actions can occur together**. Sending and requesting work
are each legal for P1 and P2. The pair is legal only for P2. Checking
each choice in isolation misses that constraint. Keep the trained model’s
inputs and action meanings compatible across both variants. Check the
choices actually taken and how they are recorded for learning.

Can the compiler plan the allowed combinations once without making the
model score every combination of ordinary action, recipient and symbol?
Try the same idea with a robot that can move and grip together while two
tools need the same hand. The example tests general action composition.
It leaves the representation open.

A [non-ML policy](brains.md#a-non-ml-policy-is-a-complete-brain) can
run as a complete brain. Can the same declaration control a worker, teach
a learner and then face it in a shared world? Compile its rules once.
The author should have no need to copy them into a second teaching format
or run an unused neural network on each decision.

For [two students of the same policy](brains.md#one-teacher-two-learning-objectives),
check the cost of using the same examples twice. Can the compiler identify
the observations, actions and outcomes each learner needs, so one teacher
run can serve both? If they use the same records, can each learner sample
them independently without copying the entire history or changing the other
learner’s priorities? The three competitors still need independent decisions.

[Choose sources per learner](brains.md#who-learns-from-whom-during-play).
If A learns from the teacher and B while B learns only from itself, can the
compiler plan those selections once? Look for unnecessary copies of every
participant’s history to every learner. Preserve the source of each example,
including when several learners use it and when a learner changes sources.

[Decision 12m](brains.md#who-teaches-the-student-after-a-swap)
allows a source to name an agent, a brain copy or their exact pairing.
In the [three-student comparison](schoolyard.md#three-students-follow-different-teachers-in-one-world),
one East/B decision can teach all three students. After the swap, one
East/C decision and one West/B decision each match a different student.
Neither matches the third. Can the compiler prepare the selection rules
once and use the recorded bindings as they change? Preserve the original
pairing when decisions enter replay. A temporary lack of new examples
should be visible to the author. The trainer cannot choose a substitute.

For [replay during the swap](brains.md#can-a-student-replay-an-earlier-lesson-during-the-swap),
separate the recorded pairing from any VFS condition on the current
pairing. Check whether changing a binding forces a scan of every saved
example. If the only changing fact is who controls East, the trainer
can check that fact once per reassignment before sampling.

When [two objectives use one example](brains.md#combining-objectives-for-one-student),
look for work they can share. If both need the same inputs and model output,
can a single evaluation serve both? Preserve any separate computations the
objectives require. Changing the relative weights leaves the world’s reward
rules intact. A student’s loss can train its teacher only through an
[explicitly authorised connection](brains.md#can-a-students-loss-train-a-separate-teacher).

[Each objective can have a different weight for each component](brains.md#which-objectives-can-change-each-component).
In [Schoolyard](schoolyard.md#a-weight-that-changes-during-a-lesson), imitation
can fade for the world model and stay constant for the decision model.
A single weight for imitation across the whole brain cannot express this.
Check for shared parameters that make the requested separation impossible.

[Conditional freezing](brains.md#does-zero-teaching-weight-pause-the-optimiser)
protects a component across every training path. A compiler can omit
updates for a component frozen throughout a run. It must preserve any
forecasts other components use. Zero teaching weights alone do not justify
skipping an optimiser step. Record triggers for replay when later lessons
need them. If the condition is
“consulted the forecast”, reusing a cached forecast must count the same
as computing it again. An unselected branch must leave the trigger alone.

Apply [the same definition rule](#prefer-vfs-for-definitions) to every
objective weight. Can the compiler resolve inputs and types once, fold
constant floats and share a progress calculation across many weights?
For [individual examples](schoolyard.md#practising-a-mistake-until-it-gets-easier),
the learner can reuse recorded values. A weight that depends on current
prediction error needs a fresh value when the model changes. Can it use
the forecast already computed for the lesson?

In the [confidence comparison](schoolyard.md#learning-to-change-a-confidence-score),
both copies start with the same numerical loss. The compiler must preserve
the distinct training paths even if both computations can share work.
Check for a supported derivative on the requested path. If a path is
impossible, identify the blocking operation before training. A valid
derivative can still be zero on an individual example.

In the [two-student lesson](schoolyard.md#only-west-can-train-the-teacher),
the compiler can resolve the permitted connections once. Sharing the
teacher’s calculation must preserve West’s training path and exclude
East’s. Check the extra cost of keeping that calculation available until
West’s signal reaches the teacher’s learner.

**What did the lesson change?** To measure improvement, compare West’s
forecast errors on the same held-out examples before and after practice.
That change can inform a later lesson. It cannot by itself establish
which part of the teacher’s behaviour caused the improvement.

**Engineering note.** Differentiating a later result through West’s
optimiser step would trace how changing the lesson could change what
West learned. This can require retaining or recomputing intermediate
training state. Decision 17 covers the live calculation in the current
lesson. The earlier BAC designs do not establish a requirement for
differentiation through optimiser steps.

In [the random weight experiment](schoolyard.md#a-random-weight-each-turn),
`uniform(0.0, 1.0)` has constant arguments but a fresh draw each turn.
The compiler can resolve the [draw site](#determinism-within-a-seed) once.
A training draw must leave the world’s random streams and the opponent’s
selection draws untouched.

Keep training inputs within the learner’s declared permissions
([q64](../architecture/VFS.md), 1208). A measure computed across
worlds must stay outside each worker’s observations and rewards.

[Decision 7c](brains.md#learning-from-a-corrected-choice) gives one
teacher decision two possible imitation targets. Can the learner reuse
one evaluation of the student when both targets use the same inputs and
outputs? Check that two targets do not force the runtime to copy the
whole transition. A missing proposal must remain distinguishable
from a proposal that matched the final action. Show which contributions
were present and their effective weights. The precise treatment of
missing targets in a batch remains a design question.

[Decision 6](brains.md#choosing-a-goal-and-acting-on-it) separates
selecting a goal from choosing actions to pursue it. In an example with
one goal selection and six actions, check that the brain can retain the
goal without running the selector six times or recording six selections
for training. Keep completion checks as frequent as the author declares.
A separate cooperating brain must still wait a tick to read a new goal,
even if both brains share trained weights or run in the same batch.

[Decision 14](brains.md#can-a-learned-arbiter-see-the-current-proposals)
allows a learned arbiter to choose among this tick’s proposals. In the
[two-copy match](schoolyard.md#two-copies-of-one-trained-arbiter), compile
each copy’s permitted inputs once. East’s selection must wait for its
rivals’ proposals. West can choose a proposer in parallel with its rivals
when all inputs are already available. Both still need the selected
proposal before acting. Avoid a second world observation. Check whether
batching the two copies together makes unrelated decisions wait.

Under the [decision pipeline](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built),
the policy sees permitted observations and acts within world legality.
A filter that suppresses work but permits rest must be able to distinguish
those choices. Privileged training data cannot supply a hidden cue.

[Decision 7](brains.md#when-a-rule-insists-on-a-forbidden-choice)
puts exceptions in the author’s VFS condition. In [Schoolyard](schoolyard.md#an-exception-to-a-veto),
compare the same two vetoes with a forced proposal and with exploration.
Can both selection paths use the same remaining choices without rerunning
the rules on each attempted draw? Retrying until a choice passes can loop
forever when every action is vetoed. [What the learner can imitate](brains.md#learning-from-a-corrected-choice)
after an intervention is a separate question. Q44 concerns competing brains.

[Decision 7a](brains.md#when-no-choice-survives) requires the trainer
to diagnose a missing choice when an agent must act. Prepare the links
from compiled conditions to their declarations once. On failure, show
[the actual state and competing rules](schoolyard.md#when-the-worker-cannot-choose)
before they change. Check whether the trainer can explain the conflict
without rebuilding every actor’s full history on every tick. Keep
diagnostic information separate from the observations a brain may use.

[Decision 7b](brains.md#an-author-specified-default-action) gives the
author one instruction, “do this”. Bind the optional default to the
compiled action once. Reuse the legality and veto results for the
decision when that default is needed. Keep the source of the choice
visible so a default cannot be mistaken for a learned strategy.

A shared policy can serve two workers with separate observations, memory and
experience. [Evolution](../architecture/BAC.md#45-evolution-belongs-in-the-box)
also deserves the primitive test. A no-code requirement alone cannot establish
that a whole selection strategy must be built in. Separate fitness, selection,
retention and variation. Identify what general operations must efficiently
access learned parameters.

### What the student can observe

[Decision 12a](brains.md#which-evidence-reaches-each-part-of-the-brain)
lets each component take a different view of permitted inputs.
Use [ordinary VFS masking](#masking-values-with-ordinary-vfs-expressions)
to hide, select or transform them. Keep the original available to other
authorised consumers. A signal’s sender, recipient and delivery time can
stay fixed while the recipient’s components see different detail.
Check whether the compiler can prepare compatible views of a single
trained brain without copying the full observation per component.

[Two students](schoolyard.md#two-students-with-different-observations)
can learn from the same teacher even when their inputs differ.
[q29](../architecture/DECISIONS.md#q29) sets exposure for the
experiment. [q64](../architecture/DECISIONS.md#q64) and [q65](../architecture/DECISIONS.md#q65) keep
access specific to the variable and observer and reserve declared
privileged reads for training. Declare both workers’ views in one
experiment. Keep the [level interface](../architecture/BAC.md#42-what-a-brain-declaration-must-carry-to-support-binding)
compatible with the brains bound to it.

For A, use the demonstrator’s tiredness when training and A’s own
tiredness during play. For B, use the same constant input in both.
Keep the teacher’s choice on the training side. [Derived values and
rewards](../architecture/VFS.md#42-what-it-means-today) can reveal hidden
information. Also check whether a changing list of legal actions,
a state-dependent filter or an incoming signal reveals the answer.
In this comparison, hold the legal choices fixed and omit those cues.

Can the compiler plan the distinct inputs once and avoid constructing
a full observation for B just to discard it? Even if B’s trained scores
can be reused, its action selection, legal choices and random draws
still belong to B. The [viewer](capability-map.md#observation-and-comparison)
should distinguish what changed in the world from what reached each
student.

### What a brain reports

[Decision 9](brains.md#what-a-decision-trace-can-show) gives the
author a way to inspect a brain’s own account. Use the same decision
identity for the [report and trace](schoolyard.md#why-did-the-worker-wait).
Can a viewer follow the selected worker live and see the same report
in a recording of that decision? A recording may omit a field. A brain
may also have supplied no reason. Distinguish those cases from a
reported reason that contradicts the facts.

In the symbol example, the author can supply labels once. Can the
runtime record a compact value only when needed and let the viewer
resolve its label? Keep the reporting path separate from the actions
available in the world. A worker keeps its action when a spectator
views its report. Access for rivals still depends on the experiment’s
declared observations and signals.

### Delivery time and capacity

In the [48-worker experiment](schoolyard.md#48-brains-one-world), recipient
selection, sending and interpretation can each be authored or learned.
Add two action rules and three delivery rules. Can an author declare
the varying parts once and inspect the 2 × 2 × 2 × 2 × 3 combinations
before running them? Requiring 48 copies of the full brain declaration
would merit a review of the authoring primitives.

For a concrete capacity check, use one recipient per send and at most one
send per worker per tick. On the example grid without wrapping or obstacles,
the longest orthogonal distance is 14 steps. The example delays are bounded
by 1, 2 and 15 ticks respectively. With 16 senders in each group, at most
16 × (1 + 2 + 15) = 288 deliveries can be in transit just after arrivals
are removed and new sends are admitted. Delivered history, per-worker
memory and model execution have separate costs. These numbers are specific
to the example.

Check whether compatible decisions can share model weights while preserving
each worker’s information and history. Plan fixed work at compile time.
If the hardware cannot accommodate the declared experiment, make the
constraint visible. Dropping participants, shortening delays or moving
workers to isolated worlds would change the experiment.

### Compiler

The [compiler design](compiler.md) follows an experiment from the
author’s files to a [standalone compiled experiment](compiler.md#what-the-recipient-gets).
In that design a recipient with a compatible installation can inspect the
expanded declarations, choose a level and run it without the original pack.
A [published original stays fixed](compiler.md#what-a-fork-changes).
Remix it in an identifiable fork. Today a compiled file loads without its
pack, but [a launch still needs the pack directory](../architecture/COMPILER.md#sharing-an-experiment).

[Templates](../architecture/PRIMITIVES.md#4-templates-target-not-built)
are optional content. Resolve explicit versions, nested dependencies and
overrides. Show the expansion. Trace errors to both the use and the definition.
Equivalent expansions should have the same world meaning while retaining
their own sources. [Cache identity](../architecture/COMPILER.md#9-identity-and-hashes)
serves a different purpose. Under [q35](compiler.md#what-can-be-reused),
a compatible build can reuse work when unchanged inputs move to another
directory. Keep local source locations accurate. A cache hit alone
cannot establish that a saved learner can resume.

Use compilation to resolve stable references, check types and phase order,
and plan repeated work. The [compiler quality pass](compiler.md#compiler-quality)
explains how to report a reference to a live input where a compile-time
constant is required. Reject a default action that does not exist, pointing to the
author’s declaration. For an action that exists but can become unavailable,
the trainer must report the state if the default fails when needed.
An event unseen in a short sample warrants a different
[diagnostic](../architecture/COMPILER.md#7-check-versus-compile).
The compiler must have no special path for a particular library or scenario.

## Curriculum and the three layers

This page groups the design into five subsystems. [Curriculum as Code](../architecture/CAC.md#1-why-a-subsystem)
also has an earlier decision ([q45](../architecture/DECISIONS.md#q45)) calling it a sixth pillar. Keep its own
compilation step and record. The grouping here leaves that decision intact.

### Manual curricula

[Decision 10](brains.md#reusing-demonstrations-from-an-earlier-run)
will let an author select lessons for individual learners. Learning from saved
demonstrations is [not built](../roadmap.md#brains). In [Schoolyard](schoolyard.md#a-manual-curriculum),
the teacher will be able to be absent while a new student learns from earlier play.
The author will be able to reuse a lesson without changing the job, the workers or
the rewards.

| Author’s choice | Design consequence |
| --- | --- |
| Choose saved examples and order them before launch | Record the source and the planned order. Hand-picking the material does not make the run hand-steered. |
| Plan a change of lesson before launch | BAC defines the learner, inputs and objective. Curriculum as Code governs stage changes within the compiled limits and preserves the brain interface (q45, q47–48, q51). |
| Intervene during training | [Q49](../architecture/CAC.md#7-changing-a-run-by-hand) records the manual stage and marks the run as hand-steered. Record which lesson changed for which learner and when. |

[Compiler decision 2](compiler.md#a-new-lesson-during-training)
will allow a new recording through a teaching input declared in advance.
Check compatibility and permissions before admitting it. Save the
exact selection, order and timing for resume. A new objective or
input format outside the compiled plan needs compilation.

A lesson can use selected decisions without losing the earlier observations
a recurrent student needs for [context](brains.md#which-experience-trained-the-decision--br1-br2-ob2).
Check compatibility before training. Could multiple students reference
the same saved examples while using different targets, instead of copying
a complete run for each learner? Keep the original examples identifiable
when an author revises a lesson.

### Scheduling and comparison

The [execution and training design](execution-and-training.md) separates
[continuing worlds](execution-and-training.md#learn-without-resetting-the-world),
saves after complete ticks, [recorded world inputs](execution-and-training.md#give-the-world-a-recording)
and recorded lessons. A [trial plan](execution-and-training.md#run-a-set-of-trials)
will be able to vary training seeds and incentives. [Validation](execution-and-training.md#choose-which-save-to-test)
will be able to select a checkpoint without using the final comparison worlds.
Today one learner can [move between declared stages](../config-schemas/practice.md) and keep a
[candidate](../config-schemas/candidate.md) chosen on training evidence. The rest is
[planned](../roadmap.md#training-and-evidence).

For [decision 3d](brains.md#changing-the-balance-during-training),
check how a VFS weight function uses progress within a stage and how
the curriculum changes stage when a measure crosses a threshold. A control
can use a count of successful claims in Schoolyard or deliveries in
Dispatch. The author supplies the measure. Can the compiler resolve the
affected learner, source, objectives and components once? Record which
stage applied and which values the weight functions returned.

When a stage changes the reward for work itself, two recorded moves that
once paid the same can be worth different amounts. [Replay keeps each
reward term](../config-schemas/learner.md#replay), as q55 requires, but
[rescoring old experience](../architecture/CAC.md#scheduled-reward-changes)
is not built. Preserve the weights on the learner's objectives too. In a continuing
world the author can [advance that change on ticks or VFS events](execution-and-training.md#a-reward-change-without-an-episode-ending).
Counting completed shifts lets two workers reach different incentives in
the same number of turns.

| Layer | Follow a planned change from one worker to two |
| --- | --- |
| Design | Declare the group and its binding. A separate experiment can change its population. For a change during training, compile every declared stage within the allowed bounds and preserve the brain interface (q47–48, q51). |
| Execution and training | Apply the chosen roster and record any stage transition. Keep each world isolated. Attribute each attempt, outcome, reward and learning update. A policy that received no updates needs a different diagnosis from one that learned an unexpected strategy. |
| Visualisation | [Inspect one turn](visualisation.md#follow-one-choice) from the spectator’s view and each worker’s permitted inputs. Preserve the legal choices at entry and the target and result of each action. |

**Two further boundaries matter.** [Exposure](../architecture/VFS.md#44-experiment-wide-exposure-and-per-observer-masks)
is per experiment (q29). When comparing two versions that reveal different
information, identify what changed and how the [physical comparison](../architecture/EXPERIMENTS.md#4-comparing-experiments)
can hold the problem fixed. For a [studio handoff](../architecture/EXPORT.md#scope),
preserve observations, units, actions, filtering, timing and the choice
of which memories survive an episode reset.
For a [camera observation](visualisation.md#give-an-agent-eyes),
include the sensor’s pose, timing, projection and preprocessing.
For [direct controls](../architecture/EXPORT.md#authored-sensors-and-direct-controls),
distinguish the requested movement from the result. Preserve which
values were captured at entry and which were read as the action unfolded.
The developer owns the plugin and must be able to keep training the brain.
Exact restoration of the original training history remains a separate question.
