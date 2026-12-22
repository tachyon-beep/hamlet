# Hamlet recovery plan and exit criteria

**Recovery ended on 23 December 2026 · [the exit decision](recovery-exit.md#the-exit-decision)**

This folder records the review and the repairs. The [first milestone after
recovery](#first-milestone-after-recovery) comes next and is not built yet.

## What is current

| Read this for | Pages |
| --- | --- |
| **What applies now** | [What decided exit](recovery-exit.md#the-exit-decision), [what each capability still needs](recovery-scope.md), the [accepted design decisions](design-review.md) and the [capability map](capability-map.md). On this page: [what counts as a capability](#what-counts-as-a-capability), [who Hamlet is for](#who-hamlet-is-for) and the [timing ruling](#where-recovery-ends). |
| **What is agreed but not built** | [Two workers in one world](#first-milestone-after-recovery), designed in [Schoolyard](schoolyard.md). The last column of the [scope table](recovery-scope.md) lists later work and what was deliberately superseded. |
| **Why the design is as it is** | The reviews of [architecture](architecture-review.md), [world](uac-review.md), [brains](bac-review.md), [VFS](vfs-review.md), [space](strata-review.md), [compiler](compiler-review.md), [execution](execution-review.md) and [visualisation](visualisation-review.md), with the matching audience matrices, [authoring examples](uac-examples.md) and [batching design](compiler-directed-batching.md). Decisions they record as accepted still apply. The trials and measurements describe the revision each page names. |
| **How 0.2.1 behaved** | The [gap analysis](GAP_ANALYSIS.md) and the analysis for each area. They describe `9febd1e72c8`, before the repairs. |
| **How it was repaired** | [Repairs 1 to 3](first-three-repairs.md), [repairs 4 to 6](repairs-4-to-6.md), the [exit plan and its results](recovery-exit.md) and the [VFS remediation plan](vfs-remediation.md), which also holds decisions that still apply. [History](#history) keeps the dated notes and earlier plans from this page. |

The [OpenSpec guide](openspec-guide.md) explains how to record gaps and propose changes.

## Read by subject

Start with the [first-pass capability map](capability-map.md), or filter an [offline snapshot of 21 December](capability-map.html)
by audience in a local browser. The map follows 60 capabilities across seven areas. Its examples
describe what people should be able to try. They include ambitions beyond recovery.

- Follow [Schoolyard from one worker to two](schoolyard.md) or read the
  [five subsystem reviews](design-review.md) for questions about primitives and cost.
- The [architecture review](architecture-review.md) traces conflicting instructions
  and lost scope across all 15 design documents.
- Compare [a player adding five burger stores and an ML practitioner
  prototyping a bank widget](uac-examples.md). Use the [design checks](uac-examples.md#design-checks)
  to review what each person can see, change and learn. Try the
  [one-worker pack](../../examples/schoolyard/README.md) and the [aspatial
  transaction stream](../../examples/transaction-alerts/README.md).
- The [Universe as Code review](uac-review.md) separates world state,
  [each brain’s reward](bac-review.md#reward-functions-belong-to-brains),
  [optional measures](uac-review.md#a-question-with-no-preferred-answer)
  and [stopping rules](uac-review.md#3-define-stopping-conditions-through-vfs).
  An experiment needs no winner. Inspect [what ran](uac-gap-analysis.md)
  or compare [the costs for each audience](uac-audience-matrix.md).
- The [VFS review](vfs-review.md) follows a shift from stock to observation.
  See [who benefits](vfs-audience-matrix.md), [when a named calculation
  changes a decision](vfs-gap-analysis.md#which-stock-did-the-rule-read)
  and [how to compare precise and coarse reports](vfs-review.md#what-did-the-worker-learn).
- The [Strata review](strata-review.md) follows a worker’s
  [health-dependent burst](strata-review.md#how-hard-to-push) and a
  [dispatcher with no location](strata-review.md#who-is-in-the-yard).
  Compare [the trade-offs for each audience](strata-audience-matrix.md)
  and [the effect of moving the arena’s origin](strata-gap-analysis.md#five-units-from-work).
- The [Compiler review](compiler-review.md) follows a shared experiment
  from an [inspectable original to a fork](compiler-review.md#what-a-fork-changes).
  See how to [add a new lesson during training](compiler-review.md#a-new-lesson-during-training),
  [who gains and loses](compiler-audience-matrix.md) and
  [why renaming a file changed a worker’s pay](compiler-gap-analysis.md#a-rename-changed-the-experiment).
- The [execution and training review](execution-review.md) follows a learner
  through a [pause at transaction 62](execution-gap-analysis.md#stopping-at-transaction-62)
  and a [comparison across three seeds](execution-gap-analysis.md#three-seeds-two-rewards).
  Compare [the audience trade-offs](execution-audience-matrix.md) and
  [the isolation failure under dropout](execution-gap-analysis.md#one-more-tick-in-another-world).
- The [visualisation review](visualisation-review.md) separates watching
  training, [recording a demonstration](visualisation-review.md#show-a-student-how-to-do-a-shift)
  and sharing a replay. Compare [a spectator camera with an agent’s eyes](visualisation-review.md#give-an-agent-eyes),
  [the three audiences](visualisation-audience-matrix.md) and
  [why four legal choices looked impossible](visualisation-gap-analysis.md#the-action-that-looked-impossible).
- The [Brain as Code review](bac-review.md) records how the same trained model can
  compete against itself with [different foresight](bac-review.md#configurable-foresight)
  or [four ways of anticipating other agents](schoolyard.md#four-brains-one-trained-model).
  Try three nine-worker matches. Vary [predictions of rivals’ actions and goals](schoolyard.md#nine-brains-one-trained-model),
  [world models for training and play](schoolyard.md#nine-workers-using-world-models-for-training-and-play)
  or [belief estimation and foresight](schoolyard.md#nine-workers-estimating-the-present-and-planning-ahead).
  With [four copies of one brain](schoolyard.md#four-decision-models-with-different-inputs),
  vary whether the decision model sees observations, beliefs, both or neither.
  Give [three workers the same new report](schoolyard.md#what-the-workers-remember-after-the-fog)
  and vary what they retain from the previous one. In a [two-worker rematch](schoolyard.md#two-rivals-return-for-another-episode),
  only one copy remembers the previous episode. [Swap the brains](schoolyard.md#two-brains-swap-workers)
  and decide which memories stay with a worker, travel with a brain
  copy or clear. Give [three students in that world](schoolyard.md#three-students-follow-different-teachers-in-one-world)
  different teachers. One follows East, one follows B and one learns
  only from B controlling East. Then [vary the earlier
  history used in training](schoolyard.md#teaching-the-first-move-of-a-new-episode)
  while keeping memory during play the same. With the same history,
  [choose how far back each component learns](schoolyard.md#teaching-a-worker-what-to-remember)
  from one new move. After further training, [compare recorded memory
  with a fresh reconstruction](schoolyard.md#replaying-a-decision-after-the-brain-has-changed).
  [Four workers exchanging signals](schoolyard.md#four-brains-sending-and-interpreting-signals)
  show how sending and interpretation can vary independently. Add
  [recipient selection](schoolyard.md#eight-brains-choosing-whom-to-tell)
  to compare eight brains in one world. Vary whether sending consumes
  an action to [compare sixteen](schoolyard.md#sixteen-brains-one-last-shift).
  Give each setup three delivery rules to [run 48 brains in one world](schoolyard.md#48-brains-one-world)
  with the same trained model, subject to available hardware.
  [Change goals before closing time](schoolyard.md#changing-goals-before-closing-time)
  to see why one brain can act on its own new goal immediately while a
  separate cooperating brain reads the choice one tick later.
  [Run two copies of one trained arbiter](schoolyard.md#two-copies-of-one-trained-arbiter)
  in that world. Let only one inspect the current proposals before
  choosing which brain to follow.
  [Give a veto an exception](schoolyard.md#an-exception-to-a-veto)
  by changing its VFS condition. Once active, a hard veto excludes the
  action even during exploration and from [constrained successor values](bac-review.md#which-choices-can-teach-a-value).
  The author may [name one default action](bac-review.md#an-author-specified-default-action).
  The compiler rejects an unknown action. If the default cannot fire
  when needed, the trainer [reports the defect and the state that caused it](schoolyard.md#when-the-worker-cannot-choose).
  [Teach one student from the proposal and the executed action](schoolyard.md#one-teacher-two-imitation-targets)
  together, choosing how much weight to give each.
  [Build a manual curriculum](schoolyard.md#a-manual-curriculum) by
  saving useful demonstrations and choosing what to teach next.
  [Train just one part of a brain](bac-review.md#teaching-one-part-of-a-brain)
  or [combine parts from several brains](bac-review.md#combining-parts-from-separately-trained-brains)
  and [train them together](bac-review.md#training-the-combined-brain).
  The [audience matrix](bac-audience-matrix.md) tracks gains and costs for each decision.
- The [OpenSpec guide](openspec-guide.md) explains how to use the evidence.
  Compare the [working schedule](GAP_ANALYSIS.md#what-a-worker-can-know-about-closing-time)
  with [the second worker](GAP_ANALYSIS.md#the-second-worker), which the compiler rejects.

## What counts as a capability

**An author must be able to build it efficiently from generic primitives without
code.** Scenario rules belong in declarations. An author must be able to
build an entire inventory from VFS primitives, including ownership,
stacking, transfers and expiry. Any library supplied by Hamlet or another
author must be optional and expand to the same operations available directly.
Only the experiment can [enable a primitive that requires opt-in](design-review.md#advanced-primitives-and-explicit-enablement).
Even Hamlet’s own libraries follow this rule. The compiler names missing
primitives, explains why each is needed and shows how to enable it.

These are design requirements. Today authors can compose a satchel
and a watchlist, while the [item manager](../../docs/architecture/UAC.md#64-inventory-as-an-authored-program)
still controls expiry, cooldown and respawn. That dependency does not belong
in a completed implementation of this design. The viewer and exported video
now take colours [from declarations](../../docs/architecture/VISUALISATION.md#what-the-viewer-shows),
never from particular names.

**[Every experiment state value must be expressible in VFS](design-review.md#experiment-values).**
This extends the [20 December principle](design-review.md#prefer-vfs-for-definitions).
Sharing the same primitives gives authors access to advanced
transformations across subsystems. Let authors declare the rule and
its inputs, combine alternatives and vary them within a world where
appropriate.
Apply the [standing guidance](design-review.md#standing-guidance-for-new-capabilities)
on VFS, interoperability and masking across features. Raise an unusually
high cost or a conflict that would change the experiment. Keep example
settings distinct from engine requirements.

**[Masking is ordinary VFS composition](design-review.md#masking-values-with-ordinary-vfs-expressions).**
An author can test list membership and return one replacement for several
values wherever VFS is used. The [signal example](schoolyard.md#one-signal-in-place-of-three)
illustrates the same operation an inventory or a learner can use.
Check [validity at compile time](design-review.md#a-valid-result-or-a-clear-failure)
wherever possible. Any runtime mismatch halts the run with a stack trace.

**[VFS is deterministic within a seed](design-review.md#determinism-within-a-seed).**
An author can vary a value at random each turn and still reproduce the
same draws when repeating the experiment. This includes training weights.

John clarified the [earlier primitive test](../../docs/architecture/PRIMITIVES.md#2-what-a-primitive-is)
on 20 December 2026. A workaround can reproduce an outcome while concealing an
impractical design. Investigate the effort to author it and the work it forces
on VFS. Fill a gap with the **smallest reusable operation** that addresses it.
The [inventory review](design-review.md#inventory-from-vfs-primitives) shows how
to distinguish a missing operation from an inefficient way of executing one.

**Runtime takes priority over compile time.** Prefer doing more once in the
compiler when it reduces repeated work in simulation and training. Look for
costs that grow with worlds, entities, slots or choices before fixing the
corresponding interfaces. A count of rows or repeated scans can be enough
to expose the decision. The designs are still untested alpha sketches.

**[Show warnings before a run](design-review.md#warnings-before-a-run).**
Surface consequences during compilation when the facts are available.
In the trainer, show relevant warnings for the selected level, checkpoint
and settings before starting or resuming. Identify what will happen and
which declaration the author can change.

**[Warn about expense throughout Hamlet](design-review.md#when-a-valid-experiment-is-expensive).**
An expensive but valid experiment can run as declared. Enforce technical
constraints and explicit resource budgets. Never silently reduce scope.

**[Spatial dimensions have no fixed ceiling](design-review.md#spatial-dimensions-without-a-fixed-ceiling).**
Authors with the resources should be able to run 100D grids and continuous
worlds and go higher. The [eight-axis token design](architecture-review.md#movement-commands-and-the-eight-axis-limit)
needs revision while preserving feature transfer across dimensions.

## Who Hamlet is for

John clarified these three audiences on 20 December 2026. Use them to judge what matters
in the recovery. The pitches describe the intended experience. They make no claim about
what ships in 0.2.1 or what any studio is doing.

### 1. Gaming enthusiasts and ML fans

> Garry's Mod but for ML.

Some people start with a game mechanic and wonder what an agent would learn. Others
start with an ML idea and want a fun setting to try it in. Both should be able to put
an experiment together, watch what happens, change something and try again without
writing code. A surprising failure can be a good reason to keep playing.

[Training from a non-ML policy](bac-review.md#learning-from-a-non-ml-policy) is part of
this journey. An enthusiast can build a complete brain from rules, train a model
from its play and [pit teacher and student against one another](schoolyard.md#teacher-and-student-in-one-world)
in the same world. A [three-way match](schoolyard.md#one-teacher-and-two-students)
adds a second student. One learns to copy the teacher’s choices. The other
learns from the consequences of those choices.

Try another [three-way match with different observations](schoolyard.md#two-students-with-different-observations).
Both students learn from the same teacher. Only one student can see
changes in the world. Can the other still beat both rivals? Give a worker
the option to [report why it waited](schoolyard.md#why-did-the-worker-wait)
and compare its answer with the inputs and choices the viewer recorded.

An author can also [choose lessons from earlier runs](bac-review.md#reusing-demonstrations-from-an-earlier-run).
For example, teach a student when to request work, then show it cases where
a veto intervened or a rival won. Save those examples for another student
or a later experiment. The teacher need only return for the live contest.

What if the worker practised shifts it never worked? Give it an
[optimistic model of the job](bac-review.md#learning-from-imagined-experience)
during training. Turn off foresight when it plays. Does the worker still
take on too much work? Try [four ways to use a forecast’s confidence](schoolyard.md#four-ways-to-use-confidence)
and see whether it matters more during practice or when the job opens.

Or [race three versions of one brain](schoolyard.md#one-trained-brain-three-workers).
Keep the original unchanged. Teach one copy to predict how tiring work
will be and the other to decide when to wait. Combine the two trained
models in a fourth brain. Give a fifth brain a copy of that combination
and let both models practise together. [Which of the five gets the last shift?](schoolyard.md#five-brains-competing-for-one-shift)

During a [training match](schoolyard.md#learning-from-rivals-during-play)
one student can keep learning from both rivals while the other learns
only from its own play. A student can also [learn both ways from the same teacher](schoolyard.md#learning-two-ways-from-one-teacher)
at once. Each [objective weight for each component](schoolyard.md#two-copies-of-c-with-different-teaching-weights)
is a VFS function. Start with a constant float such as `1.0`, then try
[changing it as the lesson progresses](schoolyard.md#a-weight-that-changes-during-a-lesson)
or [giving more weight to examples the student still gets wrong](schoolyard.md#practising-a-mistake-until-it-gets-easier).
What if the student faces a strong opponent and [each turn gets a random weight](schoolyard.md#a-random-weight-each-turn)?

[Run two copies of one trained brain in the same world](schoolyard.md#mixing-a-lesson-down-to-zero-and-freezing-a-component).
Freeze one world model and turn every teaching weight for the other down
to zero. Both can forecast. Earlier momentum can still change the second
model. Conditional freezing requires explicit opt-in.

[Can a worker reduce a penalty by changing its confidence?](schoolyard.md#learning-to-change-a-confidence-score)
Weight a lesson by the worker’s current confidence. Opt in separately to
let that lesson teach the worker how much confidence to report. Compare
the accuracy of its forecasts with the penalties it receives.

[Can a student’s mistake teach its teacher?](schoolyard.md#only-west-can-train-the-teacher)
Let a learned teacher supply the confidence score to two students.
Explicitly allow only one student’s lesson to send a training signal
back to the teacher. Both students can experience the consequences.

**Review question.** Can someone change what a shopkeeper rewards, see how an agent's
choices change, then try the idea in a different setting without needing a programmer?

### 2. Game developers

> Paradox give up trying to tune their AI and make a tiny replica of Stellaris
> inside Hamlet and train a model to play it before taking it back and training
> it on 'the real game'.

The developer needs a small, faithful model of the decision problem. A simplified
world can leave out most of the game while preserving the choices, information and
consequences that make the problem hard. The developer pre-trains a brain in Hamlet
and takes it into the game.

**The developer must be able to continue training the transferred brain in the real
game.** Whether to do so is their choice. An inference-only export falls short. This
sets a minimum for the handoff and leaves open how training state is represented.
The [first profile](execution-review.md#hand-the-model-to-a-developer)
uses a stateless token-set encoder, a Q head and one-step DQN. Follow
an update to inherited parameters using new game experience.

Hamlet's part is a usable trained model, a documented interface for observations,
actions and decision timing, and guidance for the handoff. **The developer writes
and owns the game plugin.** The [export design](../../docs/architecture/EXPORT.md#scope)
describes this boundary. [Transfer between Hamlet levels](../../docs/architecture/BAC.md#210-transfer)
alone cannot demonstrate that the developer can continue training in another engine.

**Review question.** Could the developer load the learned weights through their plugin
and update those weights from experience in the real game without starting from scratch?

### 3. ML researchers

> For but not with.

The long-term ambition is for Hamlet to become an industry-standard compiler that turns
declarative ML experiment specifications into executable experiments. Preserve that
possibility in current design choices. Research adoption, a separate researcher interface
and qualification against a new set of benchmarks are outside the recovery gate.

**Review question.** Would a decision today prevent a future researcher from describing
a different experiment? For example, letting an author declare success supports both
a survival game and a delivery task. Hard-coding survival time as success would rule
out the latter. A default example can be specific while the compiler stays general.

## Where recovery ends

**John’s ruling, 20 December 2026.** Fix current defects and restore
proven losses before exit. Where a replacement will overtake the
work, preserve the outcome through that replacement. Unwired plans
and new capabilities can follow unless a current experiment needs
them. John also requires [automatic progression and retreat](recovery-exit.md#7-restore-lost-training-controls)
for one learner before exit. The [scope review](recovery-scope.md) applies that decision
across all seven reviews. See the [timing decisions and their
audience effects](recovery-scope.md#decisions-and-audiences).

| Scope | Condition for exit |
| --- | --- |
| Recovery obligation | An author can achieve the outcome efficiently through general primitives. The evidence covers the behaviour and any material runtime constraint. |
| Deliberate design change | The owner has accepted the change. The record explains what was lost, retained or replaced and why. |
| Future development | The behaviour is preserved in the design. The scope review explains why the timing ruling places it later. |

A missing feature alone cannot determine which row applies. If a historical capability
has no clear disposition, keep it visible for a decision. Use the owner’s timing ruling where it applies.
Escalate a material exception or an unresolved loss.

### First milestone after recovery

**John's decision, 20 December 2026.** Two workers in one world remain
required. Their delivery comes first after recovery and does not block
exit. The [old bed test](GAP_ANALYSIS.md#who-gets-the-last-unit) resolved
two rows against a single shared resource across the batch. Keep the
correction that gives independent worlds their own resources.

For the milestone, start with [one worker](schoolyard.md#one-worker-then-two)
and a group that has room for two. Keep the brain shared. Change the
active count to two, hold the world count fixed and check that both
workers can act from their own observations. Then let both request
[one remaining unit](schoolyard.md#two-requests-for-one-unit). Apply
the author's declared rule once. Show who succeeded, what changed
and that an independent world was unaffected.

This sets the timing of [A45 and A46](../../planning/release-0.2.1/ACTIVITIES.md#phase-11-step-b-several-agents-per-world-3-tracks-after-the-gate)
for this scenario. It leaves other recovery decisions independent.
Separate trainable brains follow the shared case under q54. Teaching
quality remains a [separate investigation](../../docs/architecture/OPEN_QUESTIONS.md#step-b-and-teaching-quality).

### How much evidence is enough?

John described three successive interventions. The first lost functionality, the rescue
accumulated proofs of limited value, and a later correction removed much of that work.
Trace a deletion to the behaviour it affected before deciding what to recover. A useful
capability and an obsolete test for it can have different outcomes.

For each proposed check, ask which user outcome or important failure it distinguishes
and what decision its result would change. Stop when existing evidence answers that
question. For example, the [old survival check](../../docs/vision.md#what-has-been-demonstrated)
could pass with a policy that always waited. Repeating that check would tell us little
about whether the agent learned to use its observations.

## First review

Start with the [three audience journeys](capability-map.md#three-ways-through-the-map).
Then [add a second worker](schoolyard.md#one-worker-then-two) by changing configuration
in the same world. John chose that progression on 20 December. The author decides
whether the workers share resources, compete or act independently.

Try [two requests for one unit](schoolyard.md#two-requests-for-one-unit). Can
an author select once and reuse the result for all dependent effects? What
work repeats as more workers join? Try the same operations on a request queue.
The design review should identify a missing general capability if one emerges.
The author retains control of how any particular job works.

## History

These notes and plans were written before recovery ended. "Now", "next"
and "before exit" in them refer to that time.

### Progress notes

Start with the [eight repairs](recovery-exit.md#repair-order) and
[what decided exit](recovery-exit.md#the-exit-decision).
The [first three repairs](first-three-repairs.md) passed local integration
checks. The [next three repairs](repairs-4-to-6.md)
connect the worker's actual choice, payment and learning record. Repairs 7
and 8 are built too (below). The [exit check](recovery-exit.md#what-the-exit-check-found)
found further defects, which are corrected. All of it is on `main`.
The gap analyses describe the original baseline.
The [scope review](recovery-scope.md) connects each of the 60 capabilities
to current repairs, recovered losses or further development.

**Design amendment · 21 December 2026.** [Experiment values](design-review.md#experiment-values)
connect [one clock and several schedules](vfs-review.md#one-clock-many-schedules)
to world rules, learning and presentation. The [compiler quality pass](compiler-review.md#compiler-quality)
includes typed constants and the [level override decision](compiler-review.md#level-overrides).
These requirements extend the design. The repair order, exit criteria and
first shared-world milestone remain in place.

**VFS implementation review · 21 December 2026.** The
[remediation plan](vfs-remediation.md) compares the amended design with
`2ce7dbc0e27`. Start with the [six correctness risks](vfs-remediation.md#1-correct-existing-behaviour)
and their [repair of 22 December](../changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/design.md#what-the-evidence-established).
The [retry and placement decisions](vfs-remediation.md#retry-timing-and-candidate-count)
settle the current forms. Authors must ultimately be able to
[change either rule independently in VFS](uac-review.md#authoring-retries-and-placement-candidates).
The plan follows the remaining gaps through compiler inputs, shifts,
inventory, training and reporting. It separates the work needed before
exit from later extensions. No behaviour has been verified by this review.

**Eight decisions · 21 December 2026.** John approved the
[eight recommendations](../../docs/architecture/OPEN_QUESTIONS.md#decisions-from-the-three-audits).
The [authoring examples](design-review.md#authoring-the-eight-decisions)
show what each author can change in VFS and what the engine enforces.
The approvals settle design scope. They leave implementation and the
existing [repair order](recovery-exit.md#repair-order) intact.

**Repairs 7 and 8 · built on 22 December 2026.** [One decision through recovery](execution-review.md#one-decision-through-recovery)
follows the same practice through interruption, promotion, selection and
rewind. See the [evidence, cost and limits](../changes/archive/2026-12-23-connect-training-controls-and-observation/design.md#what-the-evidence-established),
[ordered work](../changes/archive/2026-12-23-connect-training-controls-and-observation/tasks.md)
and [approved replay requirements](../changes/archive/2026-12-23-connect-training-controls-and-observation/specs/practice-progression/spec.md).
Check both repairs again on the exit candidate.

**Movement functions and execution limits · built on 22 December 2026.** Every
command of a spatial pack attaches one [move function](../../docs/config-schemas/movement.md),
and a second can react to where the agent ended up. An author can write falling,
gliding or a stride that shortens with load. See the [design and limits](../changes/archive/2026-12-23-attach-move-functions/design.md#risks--trade-offs).
A pack that runs commands also declares its own [execution limits](../../docs/config-schemas/effects.md#execution-limits),
with no engine fallback. See the [evidence](../changes/archive/2026-12-23-complete-command-isolation-and-allocation/design.md#what-the-evidence-established).

**Hamlet 0.2.1 landed on `main` at `9febd1e72c8`.** Use that
[baseline](#two-streams-of-work) to compare the implementation with the
reviewed design. The [gap analysis](GAP_ANALYSIS.md) covers Schoolyard,
[world authoring](uac-gap-analysis.md), [VFS](vfs-gap-analysis.md),
[Strata](strata-gap-analysis.md), [the compiler](compiler-gap-analysis.md),
[execution and training](execution-gap-analysis.md),
[visualisation](visualisation-gap-analysis.md) and all 16 Brain as Code capabilities.
[Two workers in one world](#first-milestone-after-recovery)
is the first milestone after recovery. Recovery ended on 23 December 2026.

### Why review the design independently?

Hamlet has been recovering from an earlier round of deletions while the design itself has
continued to evolve. Deriving the target from today's code would make lost capabilities
easy to miss. Restoring every old field would also undo deliberate improvements.

The design review can establish what an author should be able to express, what an agent
should be able to observe and what an experiment should demonstrate. Those expectations
give us an independent way to assess the integrated release.

The new Variable & Feature System (VFS) affects the compiler, runtime, inventory,
observations and how packs describe the world. The [A44 implementation plan](../../docs/design/a44-groups-and-capacity.md#72-steps)
staged changes across those areas. Using the merged revision keeps intermediate
work from being mistaken for missing scope.

### What changed in the README

The [project README](../../README.md) now leads with intent. Its predecessor at
`84cee601d48:README.md` explained authoring and reported implementation status.
Under “Intended, not built” it named entry paths for learners, gamers and researchers.
That framing left out the developer who needs to take a brain away. The local README
history did not turn up a single version with all three audiences framed as John
describes them today.

Use `git show 84cee601d48:README.md` to consult the original walkthrough, status tables
and limitations as they appeared then. They predate the release comparison.

| Historical source | What to carry forward |
| --- | --- |
| `816e57852ac`, root README, November 2025 | Students experimented by changing configuration. Learning through play survives in the first audience, which extends beyond the classroom. |
| `be3ebc2e884`, root README, August 2026 | The emphasis shifted to the fun of authoring a world. The survival simulation became an example. |
| `0d19e431fdc`, `docs/product/vision.md`, August 2026 | The modeller leaves with a trained model and an interface contract. Its speculation about future engine bindings is superseded by the developer-owned plugin boundary. |
| `6fb148fdec4` → `db00f7fcef0`, root README, August to October 2026 | The phrase “train here, deploy there” disappeared. Portable model export remained listed as work to do. |
| `99a1b70b1ec` and `16bc0b2b981`, December 2026 | The README lists entry paths. The [high-level design](../../docs/architecture/HLD.md#11-three-users) and [experiment design](../../docs/architecture/EXPERIMENTS.md#1-who-an-experiment-is-for) describe three users, including the studio use case. John's clarification broadens the first audience and sets the longer horizon for the third. |

### Two streams of work

```text
0.2.1 implementation                 Design recovery
         │                                  │
VFS integration                       Historical evidence
         │                                  │
Tests and repairs                     Target behaviour and scenarios
         │                                  │
Landed candidate                      Design review and rulings
         │                                  │
         └─────────────────┬────────────────┘
                           ▼
             Compare at a recorded Git commit
                           │
              Resolve gaps and verify fixes
                           │
                 Recovery exit review
                           │
              Ongoing OpenSpec development
```

| Timing | Recovery work | Reviewable result |
| --- | --- | --- |
| First pass | Recover capabilities from decisions, historical code, removed documentation, packs and tests. | [Capability map](capability-map.md) |
| Design review | Reconcile old intentions with current rulings. | [Decisions and proposals](architecture-review.md) |
| Worked examples | Compare spatial and aspatial experiments. Trace costs from declarations to observations. | [Schoolyard and transaction alerts](uac-examples.md) |
| 0.2.1 comparison | Compare the seven reviews with code, packs, tests and observed results at the merge. | [Findings and evidence limits](GAP_ANALYSIS.md) |
| Now | Apply the owner’s timing decisions. | [Scope by capability](recovery-scope.md) and [repair order](recovery-exit.md#repair-order) |
| Next | Fix confirmed defects and restore lost outcomes. Check the affected scenarios at the final candidate. | [Evidence for the exit decision](recovery-exit.md#the-exit-decision) |

**Comparison baseline.** [PR #216](https://github.com/tachyon-beep/hamlet/pull/216)
merged into `main` on 20 December 2026 at `9febd1e72c823f3d0002718a100244326e6b8ccb`.
The merge and release head `2d9ea7ef429` have identical Git trees.
The release includes VFS references and object operations for authored
groups and collections. Evaluate each capability separately and record
later fixes against their own revisions. Historical document reviews
still refer to the initial checkout at `84cee601d48`.

### Proposed exit checklist

John closed recovery on [the exit check](recovery-exit.md#what-the-exit-check-found)
and its [terms](recovery-exit.md#the-exit-decision). This earlier proposal was not
worked through item by item, so its boxes stay unticked.

- [ ] **Scope completeness.** Every historically significant capability found during discovery has a recorded disposition.
- [ ] **Design completeness.** Every recovery obligation has an agreed requirement and observable acceptance scenarios.
- [ ] **Primitive sufficiency.** Authors can build and vary the behaviour without code, privileged templates or engine exceptions.
- [ ] **Efficiency.** Address any impractical authoring or runtime costs before treating the outcome as recovered.
- [ ] **Design coherence.** The contracts between subsystems agree, including what is declared, compiled, executed and observed.
- [ ] **Implementation conformance.** Every recovery obligation has been checked against the integrated code. Divergences are resolved.
- [ ] **Verification.** Evidence shows the required behaviours, including important failure cases, on the recorded candidate.
- [ ] **No unexplained losses.** Every material loss or change in behaviour has an explanation and an accepted outcome.

The exit review should identify the candidate commit, the evidence for each condition,
any outstanding decisions and the work deliberately left for later. Passing OpenSpec
validation alone cannot establish these conditions.
