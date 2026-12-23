# Hamlet capability map

This page lists what authors should be able to do with Hamlet: 60 capabilities
in [seven areas](#reading-the-catalogue). It starts with [what you can run
today](#what-you-can-run-today), then holds the [future research
scenarios](#future-research-scenarios) and the full catalogue.

The catalogue describes the design. A row does not
say that a capability is built. The [status table](../architecture/HLD.md#4-honest-status)
says what works now and the [roadmap](../roadmap.md) lists what is planned.

## What you can run today

A world holds one worker. You can edit its rules, choose what it sees,
train it, watch it and compare two versions. Everything in this section runs.

### One worker in Schoolyard

**“Garry's Mod but for ML.”** Start with a game mechanic or a learning question.
Give a worker a job and a bed. Does the worker bother to sleep? Change a consequence,
watch what happens and try a new idea without writing code.

1. **Check the world.** From the repository root, run the
   [one-worker pack](../../examples/schoolyard/README.md).

   ```bash
   pack=examples/schoolyard
   uv run python -m townlet.universe validate "$pack"
   uv run python -m townlet.universe check "$pack" --level L0 --ticks 200 --seed 42
   ```

   `validate` compiles the declarations. `check` samples random legal play. In this
   sample the worker never saves 100, which says nothing about what a trained worker can do.
2. **Change one thing.** [Copy the pack](../../examples/schoolyard/README.md#change-one-thing),
   point `pack` at the copy and halve the pay for a shift. Run both commands again.
   You can also change [what the worker sees](../config-schemas/groups.md),
   add [opening hours](../config-schemas/affordances.md#opening-hours) or
   [refund an interrupted shift](../config-schemas/affordances.md#restarting-a-three-tick-interaction).
3. **Train it and watch.** Start a short run, then
   [open the viewer](../manual/UNIFIED_SERVER_USAGE.md) in a second terminal.

   ```bash
   uv run scripts/run_demo.py --config "$pack" --level L0 \
       --episodes 200 --inference-port 8766 --watch-world w0
   ```

4. **Compare two versions.** Keep the world fixed and change only the
   [reward](../../examples/schoolyard/README.md#change-one-thing). Train both and
   [score them in the same held-out worlds](../config-schemas/comparison.md).

Try the same rules elsewhere. A worker accepting a shift and a robot accepting a task
can both exchange one quantity for another. A change of setting should be an edit to
declarations. No custom simulator or plugin is needed.

### An experiment without a map

Run the [bank agent](../../examples/transaction-alerts/README.md), then try
[prototyping a bank widget](experiment-questions.md#one-bank-agent-without-a-map).
Replay identical transactions with a different penalty for each alert.
Then retrain. What changed because of the reward calculation, and what
changed because the agent made a different decision?

Mapless worlds, authored measures and the [comparison of two runs](../config-schemas/comparison.md)
work today.

### A new run from a trained model

A trained model can start a [new run inside Hamlet](../config-schemas/brain.md#transfer-a-trainable-policy-inside-hamlet)
and keep learning. Hamlet checks what is compatible and records what changed.
This needs a [`token_set` encoder](../config-schemas/brain.md). Schoolyard's small network
uses `flat_mlp`, so follow the token example in that guide.

## Three ways through the map

Each route links the areas of the catalogue in the order a reader would need them.

### Play with an idea

**Today** you can play with [one worker](#one-worker-in-schoolyard). Competing workers come with the
[shared world](../roadmap.md#two-workers-in-one-world). Teaching, rule-based brains,
predictions and signals are [later work](../roadmap.md#brains). The
[future scenarios](#future-research-scenarios) show what they are for.

**Route** · [Start or remix](#authoring) → [compose rules](#world) →
[choose what agents know](#agents) → [vary memory](#brains) →
[run a trial](#experiments) → [watch and compare](#observation-and-comparison) → try again.

### Take a trained brain into a game

**Pre-train on a small but faithful decision problem. Keep learning in the real game.**
The same primitives must suffice to describe the miniature. Hamlet owes the studio a
trainable model and guidance on reproducing its decision interface. The developer owns
the game plugin and chooses whether to continue training. Inference alone falls short.

**Today** a trained model can start a [new run inside Hamlet](#a-new-run-from-a-trained-model).
A rival in the same world and the [export package](../roadmap.md#export)
are not built. The [Stellaris example](#a-rival-for-a-studios-miniature) shows
how the pieces will fit together.

**Route** · [Isolate the decision](#world) → [represent rivals and information](#agents)
→ [assign policies](#brains) → [train](#experiments) → [evaluate the trade-off](#observation-and-comparison)
→ [hand off a trainable brain](#continuity-and-export).

### Keep the research path open

**“For but not with.”** Preserve the possibility of an industry-standard compiler for
declarative ML experiments. Replace a survival world with a mapless counter. Can the
author still define what changes, what counts as success and how to compare two runs?

**Today** the [bank agent](#an-experiment-without-a-map) and the
[mapless counter](../../configs/reference/zyjkl/world.yaml) both run.
[Declared sets of trials](../roadmap.md#training-and-evidence) are planned.

**Route** · [Make assumptions visible](#authoring) → [separate the task from its learner](#brains)
→ [declare the protocol](#experiments) → [compare like with like](#observation-and-comparison).
The research column commits Hamlet to no researcher interface, benchmarks or adoption targets.

## Future research scenarios

**None of these scenarios runs today.** They are the experiments the design has to
support. Each one gives its question, the capabilities it exercises and the
work it needs first. The capability IDs lead to the [catalogue](#reading-the-catalogue).
Scenarios with more than one worker need [two workers in one world](../roadmap.md#two-workers-in-one-world).
Those with different brains also need the [brain work](../roadmap.md#brains) that follows it.

| Scenario | Capabilities | Needs first |
| --- | --- | --- |
| [Two workers in one town](#two-workers-in-one-town) | AG1–5, BR4, OB2 | [Shared world](../roadmap.md#two-workers-in-one-world) |
| [A strategy, its students and their rivals](#a-strategy-its-students-and-their-rivals) | BR2, BR3, BR8, EX4 | Shared world, [rules as brains and teaching](../roadmap.md#brains) |
| [A curriculum chosen by hand](#a-curriculum-chosen-by-hand) | BR1, BR8, BR16, EX4–5 | Shared world, [teaching](../roadmap.md#brains), [new lessons](../roadmap.md#training-and-evidence) |
| [One trained model in four or nine brains](#one-trained-model-in-four-or-nine-brains) | BR1, BR4, BR9, TR2 | Shared world, [several brains and predictions of another agent](../roadmap.md#brains) |
| [Beliefs, foresight and imagined practice](#beliefs-foresight-and-imagined-practice) | BR7, BR11, BR12 | Shared world, [foresight and beliefs](../roadmap.md#brains) |
| [Signals, from four brains to 48](#signals-from-four-brains-to-48) | AG3, BR10, WO4 | Shared world, [several brains and signals](../roadmap.md#brains) |
| [Training one part of a brain](#training-one-part-of-a-brain) | BR2, BR4, BR8, TR2 | Shared world, [several brains and teaching](../roadmap.md#brains) |
| [Goals and arbiters](#goals-and-arbiters) | BR1, BR5 | [Rules as brains, cooperation and competition](../roadmap.md#brains) |
| [A rival for a studio's miniature](#a-rival-for-a-studios-miniature) | AG1–5, BR4, OB3, TR3–4 | Shared world, [export](../roadmap.md#export) |

### Two workers in one town

*What changes when a second worker joins the same world?*

An author will be able to change the number of
workers from one to two in the same world. The author will decide whether they compete.
The next variation will [add five burger stores](experiment-questions.md#schoolyard-with-two-workers).
Will the author be able to see why both workers still walk past the new stores?

The first two workers will [share one brain](../architecture/AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending)
and can take different actions from their own observations.

### A strategy, its students and their rivals

*Can a student beat the strategy that taught it?*

The design requires [teaching from a non-ML policy](brains.md#learning-from-a-non-ml-policy).
An author will declare a strategy they understand, train a model from it, then put the original
strategy and its student in [the same world](schoolyard.md#teacher-and-student-in-one-world)
and watch them compete. The author can then add a [second student](schoolyard.md#one-teacher-and-two-students).
One will learn to imitate the teacher. The other will learn from the consequences of
the teacher’s choices. During a [training match](schoolyard.md#learning-from-rivals-during-play),
one student will be able to learn from both rivals while the other learns only from its own play.

One student will also be able to [combine both objectives](schoolyard.md#learning-two-ways-from-one-teacher).
When a veto changes the teacher’s decision, that
student will be able to [imitate both the proposal and the action](schoolyard.md#one-teacher-two-imitation-targets)
with different weights. The author will be able to [reduce imitation](schoolyard.md#when-to-reduce-imitation)
on a schedule or when the student consistently beats its teacher.

### A curriculum chosen by hand

*Does the better imitator win?*

An author will be able to [build a manual curriculum](schoolyard.md#a-manual-curriculum) from
earlier runs, choose what to teach next and keep a rare example for
the next student. [Two students will train from the same examples](schoolyard.md#two-students-with-different-observations).
Only one will see its tiredness. Both will then race their teacher for one last
shift. If a worker waits, the author will compare
[its stated reason](schoolyard.md#why-did-the-worker-wait) with what
it could see.

### One trained model in four or nine brains

*Which worker gets the last job, and what did it predict about its rivals?*

**[Decision, 20 December 2026](brains.md#one-trained-model-two-brains).**
An author must also be able to put the same trained model in two different brains and run
them against each other in one world. In Schoolyard the model scores choices.
The complete brain includes the rules that govern how it acts on those scores.
[A policy made entirely of rules](brains.md#a-non-ml-policy-is-a-complete-brain)
is also a complete brain in this design. It will be able to act, teach, cooperate and compete without a network.

An author will put [the same trained model in four brains](schoolyard.md#four-brains-one-trained-model)
in one world, then check whether the winner predicted
what a rival would do, guessed the rival’s goal, did both or did neither.
The larger version [runs nine brains together](schoolyard.md#nine-brains-one-trained-model),
with an authored rule for one prediction and a learned model for the other.

### Beliefs, foresight and imagined practice

*A worker saw a signal earlier. Does it believe the job is open now?*

[Nine copies of one trained brain](schoolyard.md#nine-workers-estimating-the-present-and-planning-ahead)
will show how that belief affects choices with and without foresight.

Authors will be able to vary [foresight](brains.md#configurable-foresight)
and choose [how each brain predicts the world](brains.md#learned-and-authored-world-models).
They will also be able to [vary predictions about other agents](brains.md#anticipating-another-agent)
while keeping the world model fixed.

An [explicit belief](brains.md#what-does-the-worker-believe-is-happening-now)
estimates what is happening now. A worker will be able to update this estimate without
planning ahead. It will also be able to plan from observations without producing an
explicit belief.

A world model will also be able to [generate imagined experience](brains.md#learning-from-imagined-experience).
An agent could learn from predicted outcomes, then play without planning.
Or it could plan while learning from actual experience alone. Both choices
fit in [one nine-worker match](schoolyard.md#nine-workers-using-world-models-for-training-and-play).
A learned or authored model will also be able to report [confidence in each forecast](brains.md#confidence-in-an-imagined-future).
The author will choose separately how it affects learning and live decisions.

### Signals, from four brains to 48

*Do the workers agree on what a circle means? Can a true warning arrive too late?*

[Choosing recipients](brains.md#choosing-who-receives-a-signal),
[sending and interpreting signals](brains.md#can-agents-learn-a-convention)
will be separate choices within each brain. [Spending an action](brains.md#when-sending-consumes-an-action)
and [waiting for delivery](brains.md#when-a-signal-arrives) will have distinct effects.
The scenario grows one choice at a time and uses one trained model throughout.

| Workers in one world | What will vary | What the author will look for |
| --- | --- | --- |
| [Four](schoolyard.md#four-brains-sending-and-interpreting-signals) | How each worker sends and interprets [two symbols](schoolyard.md#two-symbols-and-a-hidden-job-status). | Do all four agree on what a circle means? |
| [Eight](schoolyard.md#eight-brains-choosing-whom-to-tell) | Whom each worker tells. | Who gets the last job? |
| [Sixteen](schoolyard.md#sixteen-brains-one-last-shift) | Only half will be able to signal and claim the job on the same tick. | Does it help to signal and work together? |
| [48](schoolyard.md#48-brains-one-world) | Each of the sixteen setups will have three delivery rules. | Can a true warning arrive too late? |

The 48 workers will compete in the same world, subject to available hardware.

### Training one part of a brain

*Would a worker benefit more from a better forecast or from better choices?*

An author will be able to [train one component at a time](brains.md#teaching-one-part-of-a-brain)
in independent copies of a saved brain. One copy will train only the world model and
another only the decision model. [Both will run against the
original in one world](schoolyard.md#one-trained-brain-three-workers).
The author will then [combine the two trained parts](brains.md#combining-parts-from-separately-trained-brains)
in a fourth brain, copy it and [train both models together](brains.md#training-the-combined-brain)
in the fifth. [All five will run at once](schoolyard.md#five-brains-competing-for-one-shift).

[Two more copies of the fourth brain](schoolyard.md#two-copies-of-c-with-different-teaching-weights)
will vary how much imitation trains the world model. A [VFS weight function](schoolyard.md#a-weight-that-changes-during-a-lesson)
will be able to reduce that influence while the decision model keeps its own
objective weights. The simplest weight function is a constant float.
A function will also be able to [give extra weight to a difficult example](schoolyard.md#practising-a-mistake-until-it-gets-easier)
using recorded state, current learner state and training progress.
[Ordinary mixing and training through the weight](schoolyard.md#learning-to-change-a-confidence-score)
can produce the same score while teaching different things.
[Two students will be able to use one teacher’s score](schoolyard.md#only-west-can-train-the-teacher)
while only one is allowed to train the teacher through it.
A further match [compares a frozen world model with zero teaching weights](schoolyard.md#mixing-a-lesson-down-to-zero-and-freezing-a-component).
Both will still make forecasts. Only the freeze guarantees that the
world model’s parameters and optimiser state stay fixed.

### Goals and arbiters

*When can a brain act on a goal it has just chosen?*

One brain will be able to [choose a new goal and act on it in the same tick](brains.md#choosing-a-goal-and-acting-on-it)
using its current observation. A separate cooperating brain will read that
choice one tick later. An [arbiter choosing between rivals](brains.md#can-a-learned-arbiter-see-the-current-proposals)
will be able to inspect the proposals they just made. The [BAC review](brains.md#experiments-for-discussion)
also covers the experiments still under discussion.

### A rival for a studio's miniature

*Can a rival change the value of the next choice?*

In the hypothetical Stellaris example, a studio models the choice between investing
minerals in industry and retaining them for defence. A rival might exploit that choice.
The author will be able to omit most of the game while preserving the threat, information, costs
and timing that make a reserve valuable. The [reference sketch](../architecture/REFERENCE_EXPERIMENTS.md#3-stellaris-like)
describes the competing empires.

## What the design asks of every capability

**The author supplies the meaning.** Hamlet supplies [general primitives](../architecture/PRIMITIVES.md#2-what-a-primitive-is)
for describing and running ML experiments without code. A person can
combine a number, an action and a rule into a wage. Only the experiment knows
that the number is money. A built-in exception for wages would fail this design,
even if the worker earned exactly the expected amount.
Apply the [standing guidance](authoring-from-primitives.md#standing-guidance-for-new-capabilities)
on VFS, interoperability and masking across subsystems. Check that different
rules can coexist in one world where the experiment calls for it.

The [eight approved decisions](authoring-from-primitives.md#authoring-the-eight-decisions)
extend VFS authoring through lesson changes (EX4), unattended play
(EX1), comparison evidence (OB4–6), learning and head configuration
(BR1–3), inheritance (EX6) and external training (TR4). The author can
change the experiment within the declared permissions and supported
interfaces.

**The design must be efficient to use and run.** A short template could conceal
rules or runtime work for every pair of slots just to move one object. Check
the author's effort and [what the runtime would pay](authoring-from-primitives.md#what-the-runtime-would-pay).
Prefer extra compilation work once over repeated work in simulation and training.
Fill a primitive gap with the
[smallest reusable operation](authoring-from-primitives.md#when-a-primitive-is-missing).
Authors build inventories from VFS primitives. Hamlet can supply optional
libraries of these compositions outside the engine.

**[Warn about expense throughout Hamlet](authoring-from-primitives.md#when-a-valid-experiment-is-expensive).**
Hard limits need a technical constraint or an explicit resource budget.
Preserve the author’s declared experiment. In particular, [spatial dimensions
have no fixed ceiling](authoring-from-primitives.md#spatial-dimensions-without-a-fixed-ceiling).

## Where each subsystem is explained

Start with [Schoolyard](schoolyard.md) for a worked example or the
[five subsystem reviews](authoring-from-primitives.md) for the reasoning behind the map.
The [Brain as Code review](brains.md) separates recorded decisions from older experiments.
The [Universe as Code review](worlds.md) separates world facts,
brain rewards, optional measures and conditions for stopping.
The [VFS walkthrough](variables.md) examines how to define a calculation
once and control who sees it and when.
The [Strata walkthrough](space.md) traces a worker’s movement
from a brain’s request through a VFS calculation to the path taken.
The [Compiler walkthrough](compiler.md) follows a shared
experiment, a fork and a new lesson introduced during training.
The [execution and training walkthrough](execution-and-training.md) follows
a continuing world, a pause and a comparison across training seeds.
The [visualisation walkthrough](visualisation.md) follows the
worker’s own view, a spectator and a shared replay.
These are alpha designs. The examples have no assumed calibration,
learning outcome or release commitment.

## Reading the catalogue

The seven areas group **user outcomes**. The [subsystem review](authoring-from-primitives.md)
maps them onto five design subsystems, execution and training, and visualisation.
Each capability has a stable local ID. The design column tells you where to look.
The three reader columns say what each person would use the capability for, built or not.

- **Compose** sketches the general operations an author could combine. The example
  supplies the policy. A template may abbreviate only what an author can express directly.
- **System** identifies work the compiler, runtime, viewer or handoff must do for any
  suitable declaration. It gives none of them permission to recognise a scenario.
- **Open** identifies a specific question about whether the proposed composition
  is faithful and practical. Try varying the example and look for work that grows
  with the number of participants, pairs or slots. Read the
  [earlier primitive test](../architecture/PRIMITIVES.md#2-what-a-primitive-is)
  with the [20 December clarification](authoring-from-primitives.md#when-a-primitive-is-missing).

These labels are review judgements. They do not grant primitive status or describe
implementation progress. The [candidate catalogue](../architecture/PRIMITIVES.md#3-a-candidate-catalogue-of-primitives)
contains proposals. The linked sources anchor each row at the discussion snapshot
`84cee601d48`. Read numbered decisions on the [decisions page](../architecture/DECISIONS.md)
with their [dated amendments](../architecture/DECISIONS.md#later-amendments). A decision
settles only the point it addresses.

| Area | Question for a reviewer |
| --- | --- |
| [Authoring](#authoring) | Can I build and change the same experiment efficiently without the starter? |
| [World](#world) | Which general operations give my idea its consequences? |
| [Agents](#agents) | Who acts in this world, who can see what, and whose action took effect? |
| [Brains](#brains) | What chooses an action, constrains it and learns from what happened? |
| [Experiments](#experiments) | What ends an episode, what gets rewarded and what may change during training? |
| [Observation and comparison](#observation-and-comparison) | Can I see what happened and tell whether the change helped? |
| [Continuity and export](#continuity-and-export) | What must survive across sessions, experiments or an external game? |

## Authoring

A [template](../architecture/PRIMITIVES.md#4-templates-target-not-built) is an
editable composition. The same expansion rule applies to a starter, a studio library and
a [demonstration world](../vision.md#the-demonstration-world). The editor can
hide detail until requested. The compiler must account for every behavioural choice.
Only the experiment author can [enable an opt-in primitive](authoring-from-primitives.md#advanced-primitives-and-explicit-enablement).
Selecting a Hamlet starter, a local template or a third-party library never grants that opt-in.

In the sharing design, the [published original](compiler.md#what-a-fork-changes)
stays fixed and inspectable. A recipient can change a separate copy.

| Capability | Design basis | Enthusiasts | Game developers | Keep open for research |
| --- | --- | --- | --- | --- |
| **AU1** [Start and remix](../architecture/EXPERIMENTS.md#53-starters-target-not-built) · q17 | **System** · Expand a named, versioned starter. Record and show every value. Provide a command that writes the full editable files into the pack. Mark an [editable fork](compiler.md#what-a-fork-changes) with its origin and changes. | Remix a world without setting up a learner by hand. | Replace the example rules with studio rules. | A short declaration can describe a complete experiment. |
| **AU2** [Compose reusable mechanics](../architecture/PRIMITIVES.md#4-templates-target-not-built) · q10, q14, q60, q61 | **Compose** · Write directly or use optional, versioned libraries. Expand nested templates to the same primitives. Equivalent ordered expansions give the same world identity. [Filenames](compiler.md#let-the-author-organise-the-files) cannot set behavioural priority. | Make an inventory yourself or adapt an optional library. | Share studio libraries across packs. The compiler treats bundled and local definitions alike, including nested opt-in requirements. | Check the effort and runtime cost of the expanded declarations. |
| **AU3** [Control effective settings](../architecture/EXPERIMENTS.md#5-settings-tiers-and-no-hidden-defaults) · q15–18, q29, q46, q62 | **System** · Show each setting’s source, scope and value. Reject hidden behavioural defaults and record external settings. At compile time, trace every direct and indirect use of a [pack constant](compiler.md#level-overrides). Allow level overrides for level-scoped products. Each affected shared product must support specialisation by level and the author must explicitly declare it. | See what came from a starter and what you changed. Find [advanced primitives](authoring-from-primitives.md#advanced-primitives-and-explicit-enablement) and see which ones require explicit opt-in. | Separate physical rules, run choices and machine settings. | Recover the settings that define the result. |
| **AU4** [Find and fix mistakes](../architecture/COMPILER.md#6-diagnostics) · q23, q25, q52 | **System** · Check types, references, timing, permissions, unsupported fields and [possible results](authoring-from-primitives.md#a-valid-result-or-a-clear-failure) before launch. Halt with a stack trace and relevant state on any runtime mismatch. Reject an [unknown default action](brains.md#an-author-specified-default-action) at compile time. Locate errors in the declaration and any template it used. [List all missing opt-ins](authoring-from-primitives.md#what-the-compiler-must-tell-the-author), why each primitive is needed and how to enable it. | Find the rule that refers to an unknown value. If two rules conflict during play, [see the state that triggered them](schoolyard.md#when-the-worker-cannot-choose). | Build editor guidance from the compiler’s own declaration schema. [Trace a dependency through a starter](authoring-from-primitives.md#example-compiler-message). | Distinguish an invalid expression from an event absent in a sample. |
| **AU5** [Compile and inspect](../architecture/HLD.md#3-one-artifact-and-the-provenance-contract) · q35 | **System** · Compile one artifact for the pack. Plan repeated work once, inspect each level and select one at launch. Preserve source history. A compatible installation can inspect expanded declarations and run a [standalone experiment](compiler.md#what-the-recipient-gets) without its source pack. [Warn about costly declarations](authoring-from-primitives.md#when-a-valid-experiment-is-expensive) at compilation when known and in trainer pre-run. | Preview choices and see which settings make a level expensive. | Use compiled layouts and set explicit resource budgets for unattended runs. | [Reuse compatible work](compiler.md#what-can-be-reused) across copies. Distinguish shared content, changed presentation and exact continuation. |
| **AU6** [Test list membership and transform values](authoring-from-primitives.md#masking-values-with-ordinary-vfs-expressions) | **Compose** · Wherever VFS defines a value, test whether it belongs to a list and choose a replacement under an author-defined condition. Use only permitted inputs. | [Collapse several reports into one](schoolyard.md#one-signal-in-place-of-three) when fog hides the details. | Give many items one appearance without changing their identity. | Apply the same weight to a group of outcomes during one part of training. |
| **AU7** [See warnings before a run](authoring-from-primitives.md#warnings-before-a-run) · [q25 amended](brains.md#when-should-the-author-see-a-warning) | **System** · Show warnings during compilation as facts become available. Before starting or resuming, show relevant warnings for the selected level, checkpoint and launch settings, even with a cached artifact. | See what will happen and which setting to change. Try a [mixed memory source](schoolyard.md#replaying-a-decision-after-the-brain-has-changed). | See which saved results a rewind would discard before committing to it. | Identify versions and assumptions behind each comparison. Keep valid experiments runnable. |
| **AU8** [Edit and run from the web interface](visualisation.md#make-an-edit-and-check-it) · q52 | **System** · Use the same declarations, templates and compiler as the command line. Inspect an expansion, edit a copy, preview, fix errors and launch. | Add five stores and follow one worker without writing code. | Check a mechanic against the studio’s declarations. | Keep the experiment reproducible with no browser running. |

## World

Try the [one-worker world](../../examples/schoolyard/README.md). Change its reward
while holding the world fixed and follow the consequences.

Use ordinary declarations to construct a job, a clock-dependent opportunity, a spell
or a factory. Changing a noun should leave the operations intelligible. A recurring
window needs a period. Counting three elapsed steps is a different requirement.

| Capability | Design basis | Enthusiasts | Game developers | Keep open for research |
| --- | --- | --- | --- | --- |
| **WO1** [Choose space and time](space.md#what-belongs-in-the-design) · q30–33, q62, q63 | **Compose** · Choose no map, a grid, continuous space or an [authored network](space.md#which-places-connect). Choose placement, movement and distance. Grids and continuous spaces start at one dimension with [no fixed dimension ceiling](brains.md#how-many-dimensions-can-a-world-have). Strata owns position. Rules can read it. The runtime supplies the exact decision tick. Authors compose [clocks, dates and windows](../architecture/DECISIONS.md#clocks-and-dates) in VFS. | Try a mapless economy or [find a bed on axis 100](authoring-from-primitives.md#spatial-dimensions-without-a-fixed-ceiling). GridND generates two movement commands per axis. | Match reach, travel time, costs and boundaries. Support selectable moves and [continuous control](space.md#how-hard-to-push). Keep continuous walls ([deferred, q30](space.md#what-belongs-in-the-design)) separate from grid obstacles. | Keep position, elapsed steps and the day cycle distinct. Preserve [feature transfer across dimensions](authoring-from-primitives.md#spatial-dimensions-without-a-fixed-ceiling). |
| **WO2** [Define state](../architecture/VFS.md#3-variables) · q24, q26, q28 | **Compose** · Define [experiment values in VFS](../architecture/VFS.md#experiment-values), from typed constants resolved before allocation to live readings and values captured at an event. Declare bounds, references, lifetime, permissions, initial values and derived expressions. [Name a predicate or save its answer](authoring-from-primitives.md#reuse-a-named-predicate-or-save-its-answer). | Give a [tool wear](variables.md#the-tool-changes-hands) and a worker fatigue. | Specify which actor or world owns each value. | A variable can exist without being published to a policy. |
| **WO3** [Describe change over time](../architecture/VFS.md#6-transitions-the-vfs-transition-compiler-vtc) · q12, q32 | **Compose** · Combine predicates, ordered phases, writes and [deterministic VFS draws](authoring-from-primitives.md#determinism-within-a-seed). Each phase reads [one entry snapshot and commits once](../config-schemas/variables.md#transition-phases-and-evaluation-order). | Make cold drain energy outside shelter. | Compose writes before applying variable bounds. Read committed results in a [later phase](variables.md#a-job-with-three-shifts). | Keep the order and randomness recoverable. |
| **WO4** [Offer meaningful actions](../architecture/UAC.md#44-actions-and-legality) · q13, q26 | **Compose** · Bind actions to targets and conditions. Let an actor [choose among eligible targets](schoolyard.md#choosing-a-target-in-one-decision) in the same place or without a map. Declare [which choices can occur together](brains.md#when-sending-consumes-an-action) per participant. Separate eligibility, attempt, resolution and completion. Declare multi-step commitments and what happens on interruption. [Path crossings](space.md#passing-the-job) can trigger rules between decisions. | Try a price, an opening window or [a refund if interrupted](../config-schemas/affordances.md#restarting-a-three-tick-interaction). | Distinguish effort spent on an attempt from a price paid on success. Trace reservations and refunds. | Trace a world restriction separately from a policy veto. |
| **WO5** [Apply temporary effects](../architecture/UAC.md#5-effects) | **Compose** · Combine an affected instance, a trigger, a duration, update rules and an end condition. The exact primitive boundary for timed effects needs review. | Change how overlapping meals affect energy. | Specify reapplication, interruption and expiry. [Disclose which tool is affected](worlds.md#follow-a-temporary-effect) when permitted. | Check when an effect first and last changes state. |
| **WO6** [Build an inventory](../architecture/UAC.md#64-inventory-as-an-authored-program) · q5, q11, q14 | **Compose** · Build an inventory entirely from [VFS primitives](authoring-from-primitives.md#inventory-from-vfs-primitives). Use objects, a bounded collection, references, predicates and changes of membership. Check [membership, placement and storage costs](../config-schemas/groups.md#declare-a-collection) separately. | Choose weight, slots or another rule. Drop a worn tool and recover it. | Keep identity and state as objects move. Reuse or replace the library. | A collection supports many meanings. Stacking and carrying rules belong to the author. |
| **WO7** [Use recorded world inputs](execution-and-training.md#give-the-world-a-recording) | **Compose** · Bind typed external events to permitted VFS inputs. Preserve source, timing and each world’s position in the stream. Recompute the consequences of new decisions. | Play the same rush of customers with two prices. | Replay arrivals from a match inside a miniature. The studio owns the game adapter. | Pair exogenous events while the policies produce different outcomes. Keep recorded answers outside acting inputs unless declared. |

## Agents

An [agent](../architecture/AGENTS.md#1-the-definition) combines instance state,
available actions and a brain binding. Adding a second worker will change one world.
Adding a second independent world repeats an experiment. Only the first will let workers
affect each other. See [Schoolyard](schoolyard.md#one-worker-then-two).
That shared-world experiment is the
[next milestone](../roadmap.md#two-workers-in-one-world).

| Capability | Design basis | Enthusiasts | Game developers | Keep open for research |
| --- | --- | --- | --- | --- |
| **AG1** [Populate a world](../architecture/AGENTS.md#3-instancing-several-agents-target-not-built) · q1, q5–7, q48 | **Compose** · Declare a group, per-instance state, population, compiled maximum, actions and binding. Change one worker to two in the same world through configuration. | Add another worker to the town yourself. Give an [aspatial dispatcher](space.md#who-is-in-the-yard) no location. | Control spawning, presence and departure. Diagnose missing placement in a spatial world unless explicitly aspatial. Declare what happens if one agent finishes early. | Keep instance count distinct from the number of parallel worlds. |
| **AG2** [Resolve contention](../architecture/AGENTS.md#51-which-open-questions-now-come-first) · q33, q38 | **Open** · Compose sharing from state, conditions and transitions. Can [one resolution](schoolyard.md#two-requests-for-one-unit) govern all dependent changes for the right actors and target? | Let both use a place or make them compete. Change only the authored rules. | Separate spatial blocking, instance bounds and use limits. | If the author chooses a seeded tie-break, apply it once per conflict and record who succeeded. |
| **AG3** [Control information](../architecture/VFS.md#4-access-control-and-exposure) · q8, q24, q28, q29, q39, q64–66 | **Compose** · Declare access and exposure for the experiment. Visibility and presence can vary by observer and level. A level override cannot expose a private variable. Separate acting inputs, legality, privileged training data and spectator information. A [mask](brains.md#masking-and-transforming-inputs) cannot grant access to hidden inputs. Give two students [different observations](authoring-from-primitives.md#what-the-student-can-observe) in one world. | Hide money, show reputation or send a [signal to one worker](brains.md#choosing-who-receives-a-signal). Who can read it and when? | Reproduce what the actor knows. Could a signal change with the light at the same distance? | Keep training-only information out of acting. Could agents learn the meaning of a signal? |
| **AG4** [Identify the right thing](../architecture/DECISIONS.md#item-identity) · q53a, [18 Dec decision](../architecture/DECISIONS.md#a44-groups-and-capacity) | **Compose** · Join each instance to its state. Separate presence, instance, observable type and current holder. Declare which types are interchangeable. | Which of two boxes is empty? Can the brain link the reading to the right box? | Preserve identity across changes of owner or position. Report changes in trait membership on transfer. | Two different entities may legitimately look alike. |
| **AG5** [Reason about groups](../architecture/VFS.md#101-two-different-reductions) · q27 | **Compose** · Select instances in a world, filter them and reduce a value. Declare the empty result. | Measure the wealth of surviving empires. [Check whether everyone is still alive and mobile](worlds.md#a-question-with-no-preferred-answer). | Use selected group totals in the rules. | World rules cannot read other worlds. Reports can aggregate across them. |
| **AG6** [Give an agent eyes](visualisation.md#give-an-agent-eyes) | **Compose** · Define a camera’s pose, attachment, range and permissions through VFS. Supply structured readings, images or both. Keep the spectator camera independent. | Turn the worker’s head in place. Check [what else it can still see](schoolyard.md#which-way-is-the-worker-looking). | Reproduce the sensor and preprocessing in the game plugin. | Compare image input with explicit features. Record the cost, source and sampling time. |

## Brains

Today each level has [one neural brain and one learner](../architecture/BAC.md#2-what-exists-today).
The [design sequence](../architecture/AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending)
continues with two agents sharing one brain. They will take different actions from their
own observations. Different brains in one world follow.

The [future scenarios](#future-research-scenarios) put these capabilities to work.
[Training from a non-ML policy](brains.md#learning-from-a-non-ml-policy) is part of the
enthusiast journey.

| Capability | Design basis | Enthusiasts | Game developers | Keep open for research |
| --- | --- | --- | --- | --- |
| **BR1** [Describe a decision maker](brains.md#a-non-ml-policy-is-a-complete-brain) · [Network choices](../architecture/BAC.md#22-brain-slots) · q57 | **Compose** · A brain can use rules alone or include a learned model. Use permitted inputs and keep any memory per agent. [Select a goal and act on it in one tick](brains.md#choosing-a-goal-and-acting-on-it). Optionally [report a reason](brains.md#what-a-decision-trace-can-show). [Show before use](brains.md#decisions-to-preserve) when a level changes the pack’s brain. | Run a deterministic strategy or add seeded choices without ML. Try memory in a partially visible town or [learn with constant inputs](brains.md#learning-without-observing-the-world). | Match the real input flow and memory resets. | Vary foresight independently of memory. Vary [predictions of a rival’s next move and goal](brains.md#anticipating-another-agent) independently. |
| **BR2** [Choose how it learns](../architecture/BAC.md#24-the-learner) · q4, q19, q59 | **Compose** · Give each trainable brain a learner. Define [what it values](brains.md#reward-functions-belong-to-brains) through VFS. [Explicitly authorise each training connection between brains](brains.md#can-a-students-loss-train-a-separate-teacher). [Train one component](brains.md#teaching-one-part-of-a-brain) or [train both models together](brains.md#training-the-combined-brain). Choose [whose play trains each learner](brains.md#who-learns-from-whom-during-play). For each source, [combine objectives](brains.md#combining-objectives-for-one-student), [set relative weights per component](brains.md#which-objectives-can-change-each-component) and [choose when they change](brains.md#changing-the-balance-during-training). Define every weight with [VFS expressions](brains.md#calculating-teaching-weights-with-vfs), from a constant float to a [function evaluated per example](brains.md#weighting-an-example-when-it-is-reused). [Weight the proposal and executed action](brains.md#learning-from-a-corrected-choice) separately for imitation. [Choose replay context across episodes](brains.md#can-an-earlier-episode-supply-learning-context) independently of acting memory. Opt in separately to [conditional component freezing](brains.md#does-zero-teaching-weight-pause-the-optimiser) and [training through a live weight](brains.md#can-a-lesson-train-the-model-that-sets-its-weight). Declare targets, replay, discount, loss, optimiser, exploration, curiosity and update schedule. | [Train just the world model](schoolyard.md#one-trained-brain-three-workers), [taper imitation for it alone](schoolyard.md#a-weight-that-changes-during-a-lesson) or [draw a random weight each turn](schoolyard.md#a-random-weight-each-turn). [Learn from two rivals](schoolyard.md#learning-from-rivals-during-play) at once. Let [one student train a teacher](schoolyard.md#only-west-can-train-the-teacher). [Teach the first move](schoolyard.md#teaching-the-first-move-of-a-new-episode) with or without yesterday’s sighting. Choose private or shared novelty across worlds. | Check which experiences trained each decision. Compare [zero teaching weights and a component freeze](schoolyard.md#mixing-a-lesson-down-to-zero-and-freezing-a-component). Compute potential shaping with that brain’s discount. | Separate context from scored steps in [recurrent replay](brains.md#learning-and-transfer). Track the examples and updates each learner receives when only one learns from rivals. |
| **BR3** [Constrain and explain a choice](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built) · q9 | **Compose** · Declare [hard vetoes](brains.md#when-a-rule-insists-on-a-forbidden-choice) through VFS conditions. Overrides and exploration respect them. A [default action](brains.md#an-author-specified-default-action) must also be permitted when needed. If [no choice survives](brains.md#when-no-choice-survives), the trainer reports the defect. | Veto work while exhausted. [Allow a last-tick exception](schoolyard.md#an-exception-to-a-veto) by changing the condition. | Trace scores, conditions, excluded actions, selection and the interaction that resolved. Can a filter distinguish targets behind the same interaction action? | Compare a veto with discouraging work while preserving the reward and leaving work available. [Distinguish imitation targets from observed outcomes](brains.md#learning-from-a-corrected-choice). |
| **BR4** [Assign brains to agents](../architecture/AGENTS.md#4-binding-brains-to-agents-target-not-built) · q2, q42, q54 | **Compose** · Bind a brain to all agents, half, one, a named group of individuals or a random set. For random assignments declare per run or per episode, seed the draw and record it. | Let two workers compete in one world using the [same trained model in different brains](brains.md#one-trained-model-two-brains). | Require an explicit choice. Shared parameters come first, separate networks next, before cooperation. | With two agents in each of two worlds, does separate mean two learners or four? [Swap two brain copies](schoolyard.md#two-brains-swap-workers) and trace their memories. |
| **BR5** [Cooperate or compete](../architecture/AGENTS.md#41-cooperating-and-competing-brains) · q3, q40, q41, q44 | **Compose** · Split simultaneous decisions or arbitrate rival proposals. Start with fixed priority, then allow [an arbiter brain](brains.md#can-a-learned-arbiter-see-the-current-proposals) to choose with or without access to this tick’s proposals. Attribute the executed action and experience. | Choose a drink and pour it one tick later, or let several brains move different limbs together. Try [changing goals before closing time](schoolyard.md#changing-goals-before-closing-time) or [run two copies of one trained arbiter](schoolyard.md#two-copies-of-one-trained-arbiter). | Declare shared, individual or mixed credit for cooperating brains. A cooperating brain reads a choice on the next tick, with no mid-tick re-encoding. | Losing trainable brains learn off-policy from the action taken. [Vetoes within one brain](brains.md#when-a-rule-insists-on-a-forbidden-choice) constrain its own choices. |
| **BR6** [Play against earlier policies](../architecture/AGENTS.md#41-cooperating-and-competing-brains) · q43 | **Compose** · Select uniformly from the last N frozen checkpoints. Declare N, seed the draw and record the selection in the run identity. | Challenge today’s agent with earlier versions of itself. | Keep the sampled opponent fixed while the live policy learns. | Separate self-play from independent evaluation. |
| **BR7** [Vary foresight](brains.md#configurable-foresight) · 20 Dec decision | **Compose** · Turn foresight off or choose a [learned or authored world model](brains.md#learned-and-authored-world-models) for each brain. Declare how many candidate futures to consider and how far ahead to look. Choose [imagined training](brains.md#learning-from-imagined-experience) independently. Use [forecast confidence](brains.md#confidence-in-an-imagined-future) to favour or discount uncertain choices, or ignore it. | Run the same trained model against itself in one world. Try a learned forecast against one you wrote, then turn foresight off for one rival. | Vary planning depth without retraining the decision model. Check the cost at the game’s decision rate. | Compare two depths at a fixed candidate count, then vary the count alone. Separate predictions from observed outcomes. |
| **BR8** [Learn from a non-ML policy](brains.md#learning-from-a-non-ml-policy) · [Two objectives](brains.md#one-teacher-two-learning-objectives) | **Compose** · [Reuse saved demonstrations](brains.md#reusing-demonstrations-from-an-earlier-run) to teach new students. Train two models from one teacher. Vary the method or [what each student can see](schoolyard.md#two-students-with-different-observations). A single student can also [learn both ways at once](schoolyard.md#learning-two-ways-from-one-teacher). Bind the teacher and one or both students to competing agents in one shared world. | [Challenge your own strategy](schoolyard.md#teacher-and-student-in-one-world), then [play all three together](schoolyard.md#one-teacher-and-two-students). [Imitate both proposed and executed actions](schoolyard.md#one-teacher-two-imitation-targets) in one student. | Balance imitation of a designer’s choices against learning from their consequences. | Check which examples each student saw. Vary starting positions and compare with a learner trained from scratch. |
| **BR9** [Anticipate another agent](brains.md#anticipating-another-agent) · [Nine combinations](brains.md#choosing-each-prediction-source) | **Compose** · For next-action prediction and goal inference, independently choose learned, authored or disabled. Use the same trained decision model in all nine brains in one world. | [Run all four together](schoolyard.md#four-brains-one-trained-model), then [compare all nine](schoolyard.md#nine-brains-one-trained-model). Can a worker predict [the right move for the wrong reason](schoolyard.md#one-move-two-possible-goals)? | Combine known movement rules with learned estimates of a rival fleet’s purpose. Use only what the opposing empire can observe. | Compare one row or column of the nine combinations. Hold visibility rules and foresight fixed. Score inferred goals only when a reference exists. |
| **BR10** [Send and interpret signals](brains.md#can-agents-learn-a-convention) · [Recipient selection](brains.md#choosing-who-receives-a-signal) | **Compose** · Choose authored or learned behaviour separately for recipient selection, sending and interpretation. Combine both action rules with [next tick, fixed or calculated delivery](brains.md#when-a-signal-arrives). | [Try four brains](schoolyard.md#four-brains-sending-and-interpreting-signals), [eight choosing recipients](schoolyard.md#eight-brains-choosing-whom-to-tell) and [all sixteen](schoolyard.md#sixteen-brains-one-last-shift) with different action rules. With enough hardware, [run 48 together](schoolyard.md#48-brains-one-world) using one trained model in one world. | Keep existing orders and reporting rules. Let a commander learn which eligible ally to warn. | Separate delivery from use. [Scramble the symbols](schoolyard.md#two-symbols-and-a-hidden-job-status) and check for information available through other observations. |
| **BR11** [Learn from imagined experience](brains.md#learning-from-imagined-experience) | **Compose** · Choose a learned, authored or disabled world model for training independently of foresight during play. [Weight imagined examples using VFS](brains.md#calculating-teaching-weights-with-vfs), optionally using the [confidence of each forecast](brains.md#confidence-in-an-imagined-future). Identify the model and preserve the distinction between predictions and actual outcomes. | [Run all nine copies in one world](schoolyard.md#nine-workers-using-world-models-for-training-and-play). Try [four ways to use confidence](schoolyard.md#four-ways-to-use-confidence). See how a model can [lower its penalty by changing its confidence](schoolyard.md#learning-to-change-a-confidence-score). | Train with an expensive predictor and leave it out of live decisions. Check performance in the real game. | Hold real examples fixed. Compare imagined practice with planning at decision time. Report the cost of each. |
| **BR12** [Estimate the present](brains.md#what-does-the-worker-believe-is-happening-now) | **Compose** · Choose learned, authored or disabled belief estimation independently of foresight. Use permitted observations and memory. Inspect the estimate and optional confidence without giving an actor hidden state. | [Run all nine combinations](schoolyard.md#nine-workers-estimating-the-present-and-planning-ahead) in one world. Can a delayed signal leave a worker convinced the job is still open? | Keep a unit’s estimate of an unseen rival’s location separate from the actual position. | Hold weights fixed and vary estimation at each foresight setting. Compare beliefs against current state and forecasts against observed outcomes. |
| **BR13** [Choose inputs per component](brains.md#which-evidence-reaches-each-part-of-the-brain) | **Compose** · Select observations and beliefs independently for the decision model. Apply [full, partial or conditional masks](brains.md#masking-and-transforming-inputs) to permitted inputs for each component. | [Four copies of the same trained brain](schoolyard.md#four-decision-models-with-different-inputs) compete with observations, beliefs, both or neither. | Let a unit estimate distance precisely while its controller sees only near or far. Preserve the trained input format. | Hold estimation fixed. Trace what the decision model receives, including possible clues from other inputs. |
| **BR14** [Control what an agent remembers](brains.md#what-happens-to-information-already-remembered) | **Compose** · Use VFS to keep, clear or transform all or part of a named memory. Mask what a component reads independently of what remains stored and what arrives next. [Choose recurrent memory lifetime per copy](brains.md#can-learned-memory-survive-an-episode-reset). On reassignment, [keep each persistent memory with its agent, move it with its brain copy or clear it](brains.md#who-keeps-a-memory-when-two-brains-swap-workers). | [Watch three workers after the fog clears](schoolyard.md#what-the-workers-remember-after-the-fog). [Race two rivals across episodes](schoolyard.md#two-rivals-return-for-another-episode) with only one retaining memory. | Preserve the time of a sighting while reducing the precision of its location. Keep returning characters’ memories separate. | Compare a temporary mask with a change to a stored record. Hold weights fixed when varying memory lifetime. Identify linked episodes. |
| **BR15** [Choose how far back each component learns](brains.md#can-todays-lesson-train-how-yesterdays-memory-was-formed) | **Compose** · Select [recorded or reconstructed memory](brains.md#which-memory-should-the-learner-start-from) per compatible component. Set backpropagation through time independently for each trainable component. Allow none, part or all of the replayed history. Select scored decisions separately. | [Teach four copies from the same first move](schoolyard.md#teaching-a-worker-what-to-remember). Which can learn from the original bed sighting? | Give the belief estimator a long span and the decision model a short one. Inspect the cost of each. | Hold evidence and loss weights fixed. Trace which earlier calculations a training signal can reach, separately from the resulting parameter updates. |
| **BR16** [Choose who supplies each lesson](brains.md#who-teaches-the-student-after-a-swap) | **Compose** · Select sources per learner by agent, brain copy or exact pairing. Preserve both identities at decision time. Set [replay eligibility](brains.md#can-a-student-replay-an-earlier-lesson-during-the-swap) separately through VFS. | [Three students learn in one world](schoolyard.md#three-students-follow-different-teachers-in-one-world). Follow East, B or only B controlling East. | Follow a unit across controller changes or a controller across units. | Compare eligible examples with those used. A student can keep acting and replaying old lessons while the pairing supplies no new examples. |

## Experiments

In Dispatch, sorting can earn a larger reward even when shipping is the goal.
The author separately declares what ends the episode, what the learner earns and
which outcome, if any, counts as progress. The [bank agent](../../examples/transaction-alerts/README.md)
runs without a verdict or a progress measure. [Curriculum decisions](authoring-from-primitives.md#curriculum-and-the-three-layers)
constrain how an experiment may change while it runs. Authors will be able to
also [select lessons by hand](authoring-from-primitives.md#manual-curricula) and change
what a learner studies while the world stays fixed.

The [execution and training design](execution-and-training.md) follows a
single run through pausing, learning, validation and comparison.
[One tick](execution-and-training.md#who-learns-on-this-tick) may yield many
decisions. A report can cover part of a continuing world.

| Capability | Design basis | Enthusiasts | Game developers | Keep open for research |
| --- | --- | --- | --- | --- |
| **EX1** [Define an ending](worlds.md#3-define-stopping-conditions-through-vfs) · q7, q16 | **Compose** · Use VFS to define what stops and when. Order terminal predicates. Record [named events](worlds.md#2-name-the-ending-and-let-the-author-judge-it) independently of any verdict. Separate an instance leaving, a world ending, a time limit and an interrupted run. A goal can end while the episode continues. | Decide whether saving up or collapsing takes priority if both happen together. [Stop at 500 turns or finish the round](experiment-questions.md#what-makes-an-experiment-stop). | One player can lose while 499 others keep playing. Specify when the board resets. | A cap without a terminal allows learning from the successor. The [scoring rule](../architecture/EXPERIMENTS.md#2-episode-boundaries) distinguishes it from stopping the run. |
| **EX2** [Set incentives](worlds.md#1-define-reward-in-bac-with-vfs) · q3, q4, q16, q40, q59 | **Compose** · Define each brain’s reward in BAC through VFS, including the delivered total. Combine step, terminal and shaping terms. Keep curiosity with the learner and declare any team credit. | Pay for progress or completion. See if agents exploit the difference. | Inspect each contribution and learner transformation. Warn when the shaping guarantee no longer holds. | Preserve the delivered reward separately from the training target. |
| **EX3** [Run repeatable trials](../architecture/RUNTIME.md#2-purpose-and-boundaries) · q34 revised, q58 | **System** · Record levels, seeds, world rosters and budgets. Restore each continuing agent’s [persistent memory](brains.md#can-learned-memory-survive-an-episode-reset) on resume. [Reproduce random weights](brains.md#random-weights-within-a-seed) for the same turns. Hold other actions fixed. Changing one world leaves other simulations and their draws bitwise identical. | Repeat a trial or try another seed. A shorter launch leaves the learning schedule intact. | Separate world isolation from shared learning. [Shared curiosity](brains.md#decisions-to-preserve) can change another world’s bonus. | State the conditions for reproduction. Device and training seed matter. |
| **EX4** [Stage a curriculum](../architecture/CAC.md#2-the-drift-plan) · q19, q45–48, q51 | **Compose** · [Build a manual curriculum](schoolyard.md#a-manual-curriculum) from saved examples. Declare stages, triggers and teaching inputs. VFS weight functions can use progress within a stage. [Individual examples](schoolyard.md#practising-a-mistake-until-it-gets-easier) can carry different weights. A schedule or measure can trigger a stage change. Compile every stage within fixed bounds. Preserve the brain interface and fixed world definitions. | Activate rivals within the compiled capacity after a score threshold. [Reduce imitation](schoolyard.md#when-to-reduce-imitation) when the student gets ahead. | Keep visibility and clock definitions fixed during training. Their VFS readings can vary by worker and tick. | Keep the plan separate from the level. Record when it advanced. |
| **EX5** [Steer a run](../architecture/CAC.md#7-changing-a-run-by-hand) · q49, [q55](../architecture/CAC.md#3-what-can-drift-the-limits) | **System** · Log [manual changes during training](authoring-from-primitives.md#manual-curricula) and mark the run as steered. Admit [new lessons](compiler.md#a-new-lesson-during-training) through a declared input after checking compatibility and permissions. Only a declared stage can ramp reward weights. Count completed batch episodes or, in continuing worlds, [ticks or events defined through VFS](execution-and-training.md#a-reward-change-without-an-episode-ending). Keep terms fixed and rescore replay per term. | Teach a missed shift with a recording made after the run began. | Retain the settings, counts and weights in force at each point. | A declared progress measure keeps changing incentives distinct from success. |
| **EX6** [Select across generations](../architecture/EXPERIMENTS.md#6-evolution-in-the-box-target-not-built) · q21, q50 | **Open** · After per-brain learners, use a declared measure for fitness. What general operations make selection, retention and variation efficient? | Vary descendants of the best performers. | Specify tournament or truncation selection, elites and weight noise. | A curriculum can schedule a generation. Selection determines its membership. |
| **EX7** [Train in a continuing world](execution-and-training.md#learn-without-resetting-the-world) | **System** · Train and measure over bounded windows without an episode reset. Retain live state, memories and input position. Keep context and scored decisions separate. | Watch a neighbourhood over many days without restarting it when a chart fills up. | Train a recurrent policy on a running game. Close a learning window without inventing an ending. | Measure successive intervals without treating them as independent trials. |
| **EX8** [Run a declared set of trials](execution-and-training.md#run-a-set-of-trials) | **System** · Expand variants, training seeds, starting conditions, budgets and evaluation rules into identifiable runs. Retain failures and interventions. | Repeat a promising experiment with a different start. | Train several variants of a miniature together. Plan hardware use separately from trial count. | Show differences across independent training seeds separately from repeated plays. Keep missing pairs visible. |
| **EX9** [Record a human demonstration](visualisation.md#show-a-student-how-to-do-a-shift) | **System** · Collect choices in a separate session with the role’s permitted inputs and normal rules. Admit examples through declared teaching inputs. General human play stays deferred. | Show a worker how to reach Job. Teach one student by imitation and another from consequences. | Demonstrate a manoeuvre in the miniature. | Identify the demonstrator, proposal, execution, context and permitted reuse. |

## Observation and comparison

A spectator can have information the agent lacks. Separate what the world permitted,
what reached the policy, what it chose and what happened. To investigate learning,
also check whether any updates took place. In the design a brain can
[report its own reason](brains.md#what-a-decision-trace-can-show). Keep that account
distinct from the observations and decision trace.

The [visualisation design](visualisation.md#decisions-from-this-review) says what the
viewer shows today. Following the worker with a camera and supplying its eyes
as a model input (AG6) have different effects.

| Capability | Design basis | Enthusiasts | Game developers | Keep open for research |
| --- | --- | --- | --- | --- |
| **OB1** [Watch and replay](visualisation.md#follow-a-world-while-it-trains) | **System** · Follow completed training ticks in a selected world. Identify delays, gaps and separate checkpoint play, evaluation and replay. Pause viewing independently of training. Keep [presentation](../config-schemas/presentation.md) independent of experiment semantics. | Watch live, replay a surprise or show someone the recording. | Identify world, actor, tick and policy. Revisit the evaluated checkpoint after training advances. | Distinguish live inference, held-out evaluation and a recording. Separate [occupancy from novelty](visualisation.md#what-does-a-heat-map-count). |
| **OB2** [Understand a decision](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built) · q9 | **System** · Trace [inputs and legal choices at decision time](visualisation.md#follow-one-choice), goal changes, values, proposals, filters, exploration, use of a default, executed actions, resolution and credited experience. For training updates, show whose examples were used and each objective’s contribution [and effective weight per component](schoolyard.md#two-copies-of-c-with-different-teaching-weights). Inspect the inputs for a [single example](schoolyard.md#practising-a-mistake-until-it-gets-easier). | Did the job close, was it unseen or did the worker choose something else? [Inspect conflicting vetoes](schoolyard.md#when-the-worker-cannot-choose) at the moment of failure. Compare [a worker’s self-report](schoolyard.md#why-did-the-worker-wait) with the trace. | Distinguish zero updates, poor results and unexpected success. | Inspect [forecast confidence](brains.md#confidence-in-an-imagined-future) separately from reported reasons, recorded goals and results. Separate disagreement from a missing report. Learning claims need comparisons. |
| **OB3** [Measure the outcome](../architecture/EXPERIMENTS.md#3-measures) · q16, q19, q27 | **Compose** · Choose perspective, population, sampling time, aggregation and empty case. [Report a fact without ranking it](worlds.md#a-question-with-no-preferred-answer). Add an optional [leaderboard with VFS criteria](experiment-questions.md#schoolyard-with-two-workers). Define success or a preferred direction when needed. Declare any use for training progress. | One success, one cap without a winner and one budget cut give one success in two eligible results. A [deliberately weak player](schoolyard.md#training-a-deliberately-weak-player) can meet the author’s goal while earning little reward. | Count the last transition in elapsed time. Distinguish duration for all episodes from time among successes. | Keep the evaluation score outside the policy’s inputs. |
| **OB4** [Evaluate against baselines](../architecture/RUNTIME.md#10-evaluation-and-serving) · q53, q56 | **System** · Evaluate checkpoints and declared baselines on the same held-out worlds under a stated selection protocol. | Compare with waiting, a random legal choice or [a trained student without changing observations](brains.md#learning-without-observing-the-world). | Retain per-world results and ending reasons. | Fresh world IDs alone cannot establish novel layouts. Test unfamiliar combinations of relationships separately. |
| **OB5** [Compare variants](../architecture/EXPERIMENTS.md#4-comparing-experiments) · q20, q22, q29, q56 | **System** · Pair episodes and show differences. For a [labelled information comparison](variables.md#what-did-the-worker-learn), vary only publication. Match physical rules, vision, ordered held-out worlds and episodes, external draws, protocol and measure. Check each checkpoint against its own experiment. | Change one incentive or [vary the precision of a report](variables.md#what-did-the-worker-learn). | Keep the reference problem and scoring rule fixed. | A checkpoint pair describes two policies. Measure training variability across [independent trials](execution-and-training.md#run-a-set-of-trials). |
| **OB6** [Choose a checkpoint on validation worlds](execution-and-training.md#choose-which-save-to-test) | **System** · Score candidate saves on separate validation trials using an authored measure. Protect the latest save used to resume. Keep the final held-out set separate. | Pick a chess opponent that gives a child a chance. | Compare candidates against a game-specific objective. | Record which data influenced selection before claiming a result on unseen cases. |
| **OB7** [Capture and share a perspective](visualisation.md#share-the-view-you-intended) | **System** · Capture a declared interval around a VFS event. Offer a standalone interactive replay containing only authorised information. Keep video export available. | Send a friend the lead-up to a missed shift. | Inspect the shared recording without distributing the game model. | Identify participants, capture coverage, omissions and the source of every reading. |
| **OB8** [Navigate a world](visualisation.md#find-the-worker-in-space) | **System** · Show lines, planes, a 3D camera and slices, higher-dimensional projections and network routes. Keep aspatial events and relations free of invented geometry. | Find the job on another floor. | Trace a continuous burst through a crossing. | Check hidden axes and aggregation before inferring proximity. |
| **OB9** [Test a frozen brain](visualisation.md#ask-a-frozen-brain-a-question) | **System** · Vary declared inputs in isolation. Hold other context fixed and identify synthetic cases. Preserve the source model, memory, world and draws. | See [when a bank model alerts](experiment-questions.md#one-bank-agent-without-a-map). | Test a policy at the edge of its valid input range. | Separate hypothetical scores from frequencies and realised rewards. |
| **OB10** [Explain a state change](visualisation.md#what-changed-this-value) | **System** · Follow a reading to the rules that can affect it. Show the conditions, writes, order and bounds that actually applied where captured. | Find out why a shift added more tiredness than expected. | Locate a repeated cost or missed effect. | Distinguish compiled dependencies, recorded writes and later reconstruction. |

## Continuity and export

**Replay** shows a recorded event (OB1). **Resume** continues the same run.
**Transfer** starts a different run with some prior learning. **Export** hands a
trainable brain to a developer. A [saved demonstration](brains.md#reusing-demonstrations-from-an-earlier-run)
will be able to teach a new student without carrying over any trained weights.

| Capability | Design basis | Enthusiasts | Game developers | Keep open for research |
| --- | --- | --- | --- | --- |
| **TR1** [Resume a run](../architecture/RUNTIME.md#8-custody-and-resume) · q34 revised | **System** · Save at an episode boundary or [after a completed tick](execution-and-training.md#save-the-turn-you-just-finished). Verify the boundary. Restore world, learner, replay, curriculum and random state. Preserve [the exact lesson](compiler.md#a-new-lesson-during-training), selection and intervention timing. [Separate refusal, retry and rewind](brains.md#learning-and-transfer). | Resume a compatible save. A refused launch leaves run data untouched. | Detect changed decision inputs and training seed. Avoid double credit on retry. Protect backups on rewind. | Define conditions for exact continuation. Check pending events, input position and the next update after a tick save. |
| **TR2** [Reuse learning within Hamlet](../architecture/BAC.md#210-transfer) · q36 | **System** · Check compatibility and specify what carries into a new run. [Train independent copies](brains.md#teaching-one-part-of-a-brain) from one saved brain and preserve the original. [Combine compatible components](brains.md#combining-parts-from-separately-trained-brains) and record each source. Report changed trait membership, including effects. Distinguish [feature reuse](brains.md#learning-and-transfer), [initialising a new brain after a reward change](brains.md#what-can-a-new-learner-inherit-when-the-reward-changes) and transferring a compatible policy. | Reuse a trained model in a brain with different decision rules. [Race the original and both copies](schoolyard.md#one-trained-brain-three-workers), then [play all five](schoolyard.md#five-brains-competing-for-one-shift). | Check meanings, units and actions as well as shapes. Show [changed input scales](../config-schemas/brain.md#read-the-plan-before-installation). A changed reward prevents a claim of policy compatibility. | Reuse compatible features across action sets. With actions fixed, [compare fresh and inherited action scores](schoolyard.md#training-a-deliberately-weak-player) under a new reward. |
| **TR3** [Describe the game interface](../architecture/EXPORT.md#the-contract-an-outside-game-must-meet) · q36 | **System** · Reuse transfer checks. Describe observations, [camera inputs](visualisation.md#give-an-agent-eyes), identities, units, normalisation, action order, eligibility, resolution, filters, timing, which memories survive an episode reset and who keeps them after reassignment. | Inspect what a saved brain expects. | Reproduce a decision through the developer’s plugin. Include control units, duration, intensity, custom actions and interaction rules. | Matching widths cannot establish that two interfaces mean the same thing. |
| **TR4** [Continue training outside Hamlet](../architecture/EXPORT.md#scope) | **System** · Provide a trainable model and handoff guidance. Preserve enough meaning to update the learned weights with new experience. | Experiment entirely within Hamlet without a plugin. | Choose whether to continue training in the real game. Inference alone is insufficient. | Export format and treatment of optimiser and replay state remain open. |

## Which capabilities depend on each other?

Follow an author's change from declaration to observable consequence. These
connections help review the design without imposing an implementation order.
Most rows describe [work that is planned](../roadmap.md). A row about several workers or
several brains needs the [shared world](../roadmap.md#two-workers-in-one-world) first.

| Experience | What has to fit together | Where a shortcut fails |
| --- | --- | --- |
| Pause at transaction 62 | WO7 supplies the stream. EX7 keeps the customer’s state live. TR1 captures the pending work. OB3 measures the period. | A [budget cut](execution-and-training.md#save-the-turn-you-just-finished) closes the sample and changes what the learner sees next. |
| Select a studio candidate | EX8 launches the variants. OB6 selects a save. OB4–5 compare it on held-out worlds. TR3–4 carry the model and its interface into the game. | Using the same matches for selection and final scoring hides which cases the selection already favoured. |
| Try a new mechanic | AU1–8 let a person build, inspect and vary WO1–7. EX1–3 run the rules. OB1–3 show what changed. | A working showcase can hide a rule the author cannot recreate. |
| Move a worn tool | WO2–3 and WO6 preserve state as AG4 identifies the selected object. AU2 lets authors reuse the rules. | Generating a separate rule for every slot pair makes the example look easy while scaling badly. |
| Revisit an old decision | BR15 chooses each memory source. AU4 checks compatibility. AU7 shows the consequences at compilation and before training. OB2 traces the model versions and history used. | A recorded memory and one rebuilt after further training can have the same shape and different values. |
| [Choose a burst](space.md#how-hard-to-push) | BR1 proposes duration and intensity. WO2–4 define how health and decay affect each step. WO1 resolves the path. OB2 explains a stop. TR3 preserves the control interface. | A menu of directions cannot carry an arbitrary vector. A full lap can cost energy while leaving the position unchanged. |
| Run a sparse 100D world | WO1 declares 100 axes. WO4 offers 200 movement commands. AU5 reports the work. AG3 governs visible coordinates. TR2–3 preserve feature and action meanings. | A fixed token width could lose the last axis. Listing every possible cell could make a world with just two objects impractical. |
| Add a second worker | AG1 and BR4 put two decision makers in one world. AG2–5 describe shared effects and information. EX1–2 and BR5 determine endings and credit. | More independent worlds cannot produce rivalry. A shared policy need not imply a shared reward. |
| Compare two brains in one world | TR2 supplies one trained model. Vary a filter (BR3) or foresight (BR7) between two brains (BR1). BR4 binds each to a rival. AG2 resolves competing actions and OB2 explains each choice. | A shared brain with different observations can produce different actions. Separate runs cannot show how two rivals change each other’s options. |
| Combine two lessons in one brain | TR2 identifies the saved source of each component. BR2 lets the author train the two parts together in a copy. BR4 puts [all five versions](schoolyard.md#five-brains-competing-for-one-shift) in one world. OB2 and OB5 distinguish forecasts, choices and results. | If the jointly trained copy wins, extra practice or the tie-break may explain the result. |
| Vary what one component sees | AG3 limits access. BR13 selects inputs. AU6 transforms them. AU4 checks the result against the recipient. OB2 shows what arrived. | A worker may still infer a hidden count from a belief or a remembered report. A silent zero can turn missing information into a false fact. |
| Follow a teacher after a swap | BR4 records who controlled whom. BR16 selects teaching sources. BR2 governs updates. AU7 warns when a source may produce no new examples. OB2 identifies the examples used. | Checking for East or B separately admits two different decisions when the student requires B controlling East. |
| Swap two brains | BR4 records the pairings. BR14 resolves each memory’s owner. AG3 governs access. AU7 warns of disclosure. OB2 shows who received what. | Assigning all memories by model identity can give a rival a private report. Clearing them all can erase the only sighting of the bed. |
| Change a memory | BR14 changes earlier evidence. BR13 controls what each component can read. AU6 transforms selected fields. OB2 shows the effect when a mask lifts. | Deleting an observation from one record cannot erase what another component has already learned from it. |
| Race the same rivals again | BR4 identifies the two copies. EX1 ends the episode. BR14 governs each memory. EX3 restores continuing state on resume. TR3 preserves the rule in a game. | Resetting both memories loses one worker’s history. Leaving both untouched gives the other worker knowledge it should have lost. |
| Use earlier evidence to teach a later decision | BR14 controls memory during play. BR2 selects replay context and scored choices. BR15 sets how far back each component learns. EX1 preserves episode endings. OB2 identifies the evidence used. | A shorter history can remove the only observation that explains a decision. A learner can still score that decision and produce a misleading comparison. |
| Estimate now and plan ahead | BR12 estimates the present. BR7 forecasts what could happen next. AG3 governs the evidence. TR2 and BR4 put nine copies of the same trained brain in one world. OB2 lets the author inspect what each used. | A worker can remember the last signal and act on it with both explicit estimation and planning disabled. Check whether action availability reveals hidden state. |
| Train from imagined alternatives | BR11 supplies predicted experience. BR2 weights it per component. BR7 independently controls foresight. TR2 and BR4 put [nine copies of one trained brain](schoolyard.md#nine-workers-using-world-models-for-training-and-play) in one world. OB2 and OB5 separate forecasts from actual results. | An imagined success cannot consume a real shift or count as an observed win. Turning foresight off must preserve what the worker learned. |
| Predict a rival’s actions and goals | BR1, BR4 and TR2 let four or nine brains use the same trained model. BR9 varies the two forecasts and their sources. AG3 controls what each worker can see. OB2 distinguishes a forecast from a choice or an outcome. | A prediction that a rival will request work can be accurate even when the rival loses the tie-break. A brain with both forecasts disabled can still win the job. |
| Exchange signals in one world | BR10 lets each brain choose whom to tell, what to send and how to interpret incoming signals. AG3–4 govern eligibility, visibility and identity. BR4 assigns each brain. OB2 traces choices and delivery. | A worker may be eligible but receive no signal. Counting every such case as an ignored message would misrepresent its behaviour. |
| Send and work in the same tick | WO4 governs whether sending uses the worker’s action. BR10 supplies eight communication setups. BR4 and TR2 let both variants of each share one model. AG2 resolves all requests for the same job. | An incentive to stay silent still lets a worker send and work. Delaying work by one tick can lose the last shift. |
| Vary signal delivery time | BR10 combines three timing rules with all sixteen setups. WO1–4 supply time, state, calculations and effects. AG3 controls what a recipient can see. OB2 records when the signal became readable. Check [capacity](authoring-from-primitives.md#delivery-time-and-capacity). | A report that was true when sent can be stale on arrival. A worker that never saw it in time had no opportunity to act on it. |
| Give a hard veto an exception | WO4 determines which actions the world allows. AG3 limits what the brain may read. BR3 applies the declared conditions. OB2 shows the choices before and after filtering. | An exception can leave work available. A rule that insists on work cannot reintroduce it once vetoed. Closing time can rule it out for everyone. |
| Diagnose a missing choice | AU3 identifies an author's default and AU4 rejects an unknown action before execution. WO4 determines legality. BR3 applies vetoes. OB2 shows why a required action could not fire. | [An unused default can be unavailable](schoolyard.md#when-the-worker-cannot-choose). If needed and blocked, it is a runtime error. A silent substitute could change the results for every worker. |
| Compare two arbiters | BR5 selects a proposer. AG3 and AU6 govern which current proposals each copy of the trained arbiter (TR2) can inspect. OB2 shows the selection and the resulting action. | An arbiter can keep choosing A even when A switches from requesting work to waiting. Resolving competing workers’ requests is a later world decision. |
| Change goals before closing time | BR1 lets a brain use a new goal immediately. BR5 delays a cooperating brain’s read by one tick. EX1 keeps goal completion separate from ending the episode. OB2 tracks who could act on the goal and when. | The job closes at tick 17. A worker already at the job on tick 16 can still miss it while waiting for an instruction. |
| Train a teacher from a student’s loss | BR2 governs learning through a live weight. BR4 identifies both brains. AU3 and AG3 constrain the connection. OB2 records which signal reached the teacher. | A teacher trained by one student can later change the lessons of both. Only the declared student supplied the direct training signal. |
| Challenge the teacher | BR1, BR2 and BR8 let one policy teach two students by different methods. BR4 and AG1–2 let all three act in one world. OB2–5 show their choices and results. | A recording cannot react to either student. In three pairwise matches, a third worker can never take the last job from both rivals. |
| Choose the next lesson | BR8 connects saved examples to a learner and its objectives (BR2). EX4 orders lessons. EX5 records manual interventions during training. OB2 identifies which decisions supplied each target. | A replay showing that the teacher waited may omit the proposal that the student should imitate. A lesson can change while the game stays the same. |
| Compare two students with different observations | BR8 supplies one teacher. AG3 and BR1 give A changing input and B constant input. BR4 and AG1–2 bring the teacher and both students together to compete. OB2 and OB4–5 distinguish choices, preferences and results. | B may win the shift despite missing a cue A can use. An action that becomes unavailable can change B’s choice without changing its learned preferences. |
| Follow the worker’s eyes | AG6 defines the input. AG3 controls disclosure. OB2 ties what arrived to the decision. OB8 controls a spectator’s camera. TR3 carries the sensor contract into another game. | Moving a spectator camera changes what the model sees, or hidden objects remain visible through another input. |
| Share an example | EX9 records a demonstration. OB7 can share selected evidence. BR16 identifies the source. EX5 logs a new lesson. | A clipped view loses the teacher’s proposal, then a learner mistakes the executed action for it. |
| Inspect a brain’s account | BR1 can supply an optional reason. AG3 limits what the actor could know. OB1 and OB2 show the report and recorded facts for the same decision. | A tiredness claim can conflict with the worker’s actual state. The report alone cannot explain why the brain made that claim. |
| Learn from both rivals | BR2 lets A learn from the teacher and B while B learns only from itself. AG3 limits what they see when acting. OB2 identifies whose examples each used. | Losing a job to A affects B’s own experience even if B never trains on A’s decisions. Sharing a world does not mean sharing every training example. |
| Learn two ways from one teacher | BR2 and BR8 let one student weight imitation and experience concurrently for the same teacher. Keep the rewards (EX2) fixed. Inspect contributions (OB2) and compare results (OB5). | Copying a choice and estimating its value ask different questions about the very same attempt. A training weight cannot tell us how often a student will copy the teacher. |
| Imitate two choices from one decision | OB2 distinguishes a teacher’s proposal from the action it took. BR2 and BR8 let a single student weight both imitation targets at once. BR3 still constrains the student’s own actions. | The teacher proposed work and waited. Both choices can teach the student. Waiting is the only one with an observed result. |
| Vary the balance during training | BR2 defines objectives and VFS weight functions for each component. EX4 controls stage changes. OB3 supplies the measure. OB2 and TR1 track what changed and where to resume. | The same plan can trigger at different times for two students. A change to the learning objective can leave the world’s rewards intact. |
| Compare incentives | EX1–2 separate endings and payoffs. OB3–5 define a common score and held-out conditions. EX5 records interventions. | More training reward can coexist with fewer deliveries. |
| Keep training in a game | WO4 and AG3–4 define choices and information. BR1–3 define the policy. TR3–4 carry the meaning and learned parameters across engines. | Matching outputs on a recording leaves the ability to update the weights untested. |

## Design examples to revisit

### Four reference experiments

The [reference decision](../architecture/EXPERIMENTS.md#8-reference-experiments-as-the-yardstick)
calls for compiling three reference packs and a paired comparison in CI (q22). That checks
declarations. It leaves the interaction and learning questions below for separate review.
The sketches preserve intent, even where their configuration syntax has since changed.

| Starting point | Question to follow through the design |
| --- | --- |
| [Schoolyard](../architecture/REFERENCE_EXPERIMENTS.md#1-schoolyard) · AU2, WO1–4, AG1–3, OB2 | Build the job and bed from general rules. [Add a second worker](schoolyard.md#one-worker-then-two) by changing configuration. What, if anything, forces the author to rewrite those rules? |
| [Zyjkl](../architecture/REFERENCE_EXPERIMENTS.md#2-zyjkl) · WO1–2, EX1, OB3 | Can a mapless experiment succeed by bringing a counter to ten? With only one action it can illustrate scoring, but offers no choice from which to infer strategy. |
| [Competing empires](../architecture/REFERENCE_EXPERIMENTS.md#3-stellaris-like) · AG1–5, BR4, OB3, TR3–4 | Can an empire's rival change the value of its next choice? Can the studio preserve that choice when moving the trained brain into the game? The latter question extends the reference sketch. |
| [Dispatch A and B](../architecture/EXPERIMENTS.md#4-comparing-experiments) · EX2, OB3–5 | Keep the parcel problem fixed. Does changing the reward for sorting improve the fraction of episodes ending in shipment? An unchanged or worse result is informative. |

### Ideas from earlier designs

At commit `0d19e431fdc`, `docs/product/prds/0001-corpus-FROZEN.md` collected
earlier ideas. The letters below locate them in that document. These are
prompts for discovering missing design concepts. Their predictions, scoring procedure
and earlier implementation verdicts have no role in this map.

| Ideas | Distinction worth preserving | Where to review it |
| --- | --- | --- |
| A · momentum, B · spreading through a five-dimensional landscape | Moving a point under inertia and growing a region ask more than choosing how many axes a world has. | WO1–3, AG1 |
| C · sleep pressure, I · holding a job, L · cooldowns, M · action chains | Time of day, time since use, prior actions and an obligation that survives the initiating action have different meanings. | WO2–4, EX1 |
| F · tool wear, G · crafting, K · reacting to cold | A world can impose a pressure. An interesting choice also needs alternatives such as equipping an item, sheltering or accepting a cost. | WO2–6, AG4 |
| D · regional barter, E · hidden roles and reputation, J · a notice board | A broadcast has an audience. A belief can be wrong. A posted job can survive its author leaving and be claimed and settled later. | AG1–4, WO2–4 |
| H · queue, O · bidding, P · a faction vote | Sharing a resource, comparing bids and aggregating contributions into a lasting group decision each call for different resolution rules. | AG2, AG5, WO3–4 |

Two earlier records also put the experience of experimenting in focus. The account of
repeated interaction in `816e57852ac:docs/teachable_moments/reward_hacking_interact_spam.md`
makes an unexpected strategy a reason to inspect rewards and try a change (OB1–2).
The showcase idea in `0d19e431fdc:docs/product/roadmap.md` distinguishes sharing a design
from sharing a recording or giving a developer a trainable model (AU2, OB1, TR4).
[Compiler decisions 1 and 3](compiler.md#decisions-from-this-review)
let a recipient run the standalone experiment and inspect its rules.
A remix is a fork. The original remains unchanged. The physical
packaging format remains an implementation choice.

## Questions for the first design review

1. **Can the author make the next change efficiently?** Expand an inventory, change
   the number of slots, then replace the count limit with a weight limit. Which
   unrelated rules must the author touch? The [authoring time target](../architecture/HLD.md#11-three-users)
   is a clue. The repeated work tells us where to look.
2. **What persists between participants?** Follow the same object as it changes
   hands. Follow a posted task after its author leaves. Which operations are
   shared? The [relation representation](../architecture/VFS.md#93-relations-between-instances)
   is a proposal.
3. **What crosses the studio boundary?** If a miniature has one rival and the
   game has ten, can the developer preserve what the brain knows about each
   rival and train on the next outcome? Exact restoration of the original
   optimiser or experience history is a separate commitment.

### Suggested first review

This is a review of the design. A second worker is [not built](../roadmap.md#two-workers-in-one-world).
On paper, follow [Schoolyard](schoolyard.md) from one worker to two. Then write a rule
that lets both work and a rule that limits one resource. If two requests
arrive together, trace each attempt once. Can all consequences refer to
the right result without enumerating worker pairs or repeating the decision?

The [closing-time variation](schoolyard.md#the-job-closes-at-five) follows a
different question through permission (WO4), observation (AG3), choice (BR3)
and interpretation (OB2). An author may want to let a worker anticipate
closing time or deliberately keep the schedule hidden.
