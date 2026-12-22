# Architecture review for recovery

**20 December 2026 · [Capability map](capability-map.md) · [Recovery plan](README.md)**

**A partial result can displace a larger promise.** The clearest example is
communication. An early document said authors could reach all nine variable
scopes end to end. A later one explained that a message had no recipient or
reader. The next rewrite removed the sentence describing what delivery would
require. Our first map also missed it.

This review covers all 15 files in [the architecture set](../../docs/architecture/)
at `84cee601d48`. Codes such as AG3 identify the affected rows in the map.
The findings describe what the first map missed. The linked map now carries
the corrections and open questions.

Use the [0.2.1 merge](README.md#two-streams-of-work) for the
[implementation comparison](GAP_ANALYSIS.md).
**An omission from the text leaves the software status unknown.**

- [How the guidance changed](#how-the-guidance-changed) distinguishes
  completion claims, implementation evidence and design decisions.
- [Scope to preserve](#scope-to-preserve) identifies outcomes likely to disappear.
- [Universe as Code](uac-review.md) traces rules, participant results and rewards
  into the [integrated release](uac-gap-analysis.md).
- [VFS](vfs-review.md) traces what the worker knows and [which older mechanisms ran](vfs-gap-analysis.md#what-survived-only-in-older-code).
- [Brain as Code](bac-review.md) distinguishes decisions from historical experiments.
- [Strata](strata-review.md) covers movement, time and participation across different spaces.
- [The compiler](compiler-review.md) connects [authoring and reuse](#what-survives-a-copy-or-a-rename--au25-ex3-tr1)
  to the decisions about sharing an experiment and introducing a lesson.
- [Execution and training](execution-review.md) covers live saves,
  continuing worlds, recorded inputs, multiple trials, validation and
  [VFS events that advance a reward change](execution-review.md#a-reward-change-without-an-episode-ending).
- [Visualisation](visualisation-review.md) separates a spectator’s camera from
  [a model’s eyes](visualisation-review.md#give-an-agent-eyes) and identifies
  [where a frame can misrepresent a decision](visualisation-gap-analysis.md).
- [Conflicting instructions](#conflicting-instructions) shows where two readings
  would produce different experiments.
- [Unresolved design choices](#unresolved-design-choices) keeps proposals visible
  without treating them as owner decisions.

## How the guidance changed

| Record | What it establishes |
| --- | --- |
| 11 August · `a800da6a:internal/docs/product/decisions/0005-lumpiness-is-unfinished-plans-not-decisions.md:3–10, 21–35` | John described partial vision as a step the team had never reached. His amendment warned that the plans themselves were uneven. Reading them can recover accidental omissions and still miss capabilities that nobody ever specified. |
| 15 August · `3191cd90c89:CLAUDE.md:61–81` | The guide distinguished design intent from evidence of delivery and favoured the README. It described both earlier brain documents as approved. At that same commit, `docs/architecture/BRAIN_AS_CODE.md:5` says “Approved for Implementation” and `docs/architecture/hld/02-brain-as-code.md:4` says “Updated Draft”. Neither label establishes that anything ran. |
| 24 August · `88343d3123d:docs/architecture/HLD.md:7–12` and `STRATA.md:13` | These drafts explicitly gave the source the last word. The phrasing predates its appearance in the root agent guide. |
| 31 October · `31940dbed02:CLAUDE.md:96–98` | The rewrite added “where either disagrees with the code, the code is right.” The commit describes authorisation for a rewrite. That does not establish approval for using the sentence to retire design intent. The tracked guide was removed in `6530a73502d`. The later local copy retained the sentence until consolidation into `AGENTS.md`, which separates intent and behaviour. |
| December · [HLD 11–15](../../docs/architecture/HLD.md), [UAC 16–19](../../docs/architecture/UAC.md), [BAC 21–22](../../docs/architecture/BAC.md), [Strata 16–17](../../docs/architecture/STRATA.md) | HLD explicitly discusses what ships. UAC gives source priority without qualification. The other introductions also leave room for a broader reading. At the review commit, `docs/README.md:6–15` gives code priority and then says code is being aligned to the design. |
| 13 December · [decision log 3–6, 195–213](../../docs/architecture/OPEN_QUESTIONS.md) and [contributor rules](../../CONTRIBUTING.md#where-the-docs-live) | Four rulings stood against merged code (q27, q30, q32, q58). In the other direction, John revised q34 to preserve working live random state. He also corrected the item join premise (q53a) and required unmet README intent to remain visible. |

**Use the source to establish what a revision does. Use explicit decisions to
establish what it should do.** A working behaviour ahead of the design deserves
review and protection. Q34 is one documented example. A narrower implementation
leaves the rest of the design in scope unless a decision changes it. Preserve
both sides of an unresolved difference.

The records support this failure pattern. They do not establish who first
overstated completion, how many subsystems were affected, or why a particular
editor removed text. The [December Gemini review](../../docs/architecture/CHANGES.md)
(lines 56–75) is a later cross-reference review. Its counts do not measure the
earlier losses.

## Scope to preserve

### A message needs a recipient · AG3, AG4, BR5

1. `1db597a9de9:docs/architecture/vfs.md:195–216` marks storage, access and
   integration coverage complete for Phase 1. At `88343d3123d`, `VFS.md:442–453`
   calls all nine scopes reachable end to end but also limits the new extents
   to storage. The [archived review](#reading-the-evidence) at lines 129–130
   and 181–185 separates allocation from what a pack could actually express.
2. `c76c1bedb4a` removed pair and message scopes under the independent-world
   decision. [Historical execution](GAP_ANALYSIS.md#what-the-old-message-tests-covered)
   demonstrates storage and a write to the sender’s row.
   `00f971ec:docs/architecture/VFS.md:2691–2695` explicitly preserves addressed
   delivery and a reader as future work. `16bc0b2b981` removed that passage.
   `84cee601d48:README.md:349,481` retains the broader communication goal.
3. [UAC 539–546](../../docs/architecture/UAC.md#7-variable-groups-with-and-without-a-brain)
   anticipates old scopes returning. [VFS 1084–1094](../../docs/architecture/VFS.md#93-relations-between-instances)
   proposes relation groups. [AGENTS 228–232](../../docs/architecture/AGENTS.md#41-cooperating-and-competing-brains)
   discusses brains within **one** agent. None settles delivery between agents.

**Check delivery.** Can A send a value to B while C is nearby?
Can B read it at the intended time? Can the author say when it expires?
Try it without a map. A broadcast, a sender's buffer and shared memory
between cooperating brains each answer a different question. The design
can leave the storage and delivery mechanism open.

[Decision 5](bac-review.md#can-agents-learn-a-convention) establishes what
brains must be able to do at either end of a delivery. In one shared world,
each brain can use a rule or learned behaviour independently to choose and
interpret symbols. [Decision 5a](bac-review.md#choosing-who-receives-a-signal)
adds independent recipient selection by each brain. An experiment can
also specify delivery to an individual, a group or all eligible recipients.
The world determines who is eligible in every case.

[Decision 5b](bac-review.md#when-sending-consumes-an-action) lets some
workers send while acting and makes others spend their action to send.
[BAC 413–415, 444–450](../../docs/architecture/BAC.md) requires compatible
action spaces and describes checking each action head separately.
The [sixteen-brain comparison](schoolyard.md#sixteen-brains-one-last-shift)
needs a way to constrain combinations per participant while keeping one
trained decision model. A separate network for each rule would change
the experiment.

[Decision 5c](bac-review.md#when-a-signal-arrives) adds a separate choice
of when the recipient can first read the signal. The earlier VFS passage
(`00f971ec:docs/architecture/VFS.md:524–526`) mentions addressed delivery
and message age. It leaves the timing rule open. John requires next-tick,
fixed and calculated delays to coexist across [48 brains in one world](schoolyard.md#48-brains-one-world),
subject to hardware. The author can express a calculation with VFS primitives.

### A progress reading can hide an interrupted obligation · WO4, WO5

[Q13](../../docs/architecture/PRIMITIVES.md#3-a-candidate-catalogue-of-primitives)
(line 137) includes commitment and refunds on interruption.
[UAC 41, 334–348](../../docs/architecture/UAC.md#46-affordances) describes the
interaction stages. [Release activity A36](../../planning/release-0.2.1/ACTIVITIES.md)
(line 145) calls readable progress the primitive needed for A48.
[Progress 534–545](../../docs/config-schemas/variables.md#observe-an-unfinished-interaction)
returns to zero on both completion and interruption. The same passage
also describes a separate completion flag.

The subsystem notes retained refunds. WO4 omitted them. Try an author who
charges twice, then refunds one charge on interruption. Can the author tell
completion from interruption, release a reservation if there is one, and
restart without paying twice? The refund policy belongs to the experiment.

The [interrupted shift](uac-gap-analysis.md#an-interrupted-shift) now
demonstrates a deposit, a refund and a successful restart. The worker
needed a day clock even though the job used only elapsed ticks.

### A completed grid change dropped a deferred requirement · WO1

`16bc0b2b981:docs/architecture/STRATA.md:369–375` recorded both parts of
q30. `aa43bb48fcc` replaced the passage. [Strata 34, 113–114, 356–359](../../docs/architecture/STRATA.md#74-walls-and-the-structure-token)
labels grid regions built and says continuous arenas have no walls.
[Q30](../../docs/architecture/OPEN_QUESTIONS.md) (line 136) still defers
continuous walls. Our map flattened both into “obstacles”. Retain that later
capability separately from the grid representation, visibility and q63's
conditional deferral of mixed axes.

### What the list of substrates left out · WO1, WO4, AG1

The [Strata decisions](strata-review.md#what-belongs-in-the-design)
settle three places where the current interface obscured intended scope.

- **A discrete line and a network of places.** A task marked complete
  still called for irregular space. Later plans separated a true line,
  hexagonal neighbours and directed routes. The old hex branch was
  unreachable (`88343d3123d:docs/architecture/STRATA.md:140–144`).
  [The line is core. Networks are extended.](strata-review.md#which-places-connect)
  Neither claim establishes past delivery.
- **A continuous choice.** Fractional coordinates can coexist with a
  fixed list of moves. [The 2025 alternatives](strata-gap-analysis.md#choosing-a-move)
  explicitly separated those capabilities. John retained both control
  forms and clarified how VFS computes movement as effort decays.
  [Rules may respond on the path](strata-review.md#passing-the-job).
  Brains make fresh choices on ticks.
- **A participant without a location.** The early design allowed
  spatial and aspatial components together
  (`495538c035a:docs/TASK-000-CONFIGURABLE-SPATIAL-SUBSTRATES.md:785–792`).
  John confirmed [an explicit declaration](strata-review.md#who-is-in-the-yard)
  for this case. A fixed lookout still occupies a position.

[Strata §2](../../docs/architecture/STRATA.md#2-pack-stratum-and-level-arena)
also advertises continuous box zones. [The release refuses them](strata-gap-analysis.md#where-the-worker-starts).
The opening-hours row in the status table predates [the working level
period](strata-gap-analysis.md#which-tick-opens-the-job).

### Movement commands and the eight-axis limit

**WO1, AU4–5, TR2.** The earlier design described both GridND and
ContinuousND for 4–100 dimensions
(`2f213223d81:docs/tasks/completed/TASK-002A-CONFIGURABLE-SPATIAL-SUBSTRATES.md:690–705`).
Its [movement convention](../../docs/architecture/STRATA.md#5-topology-boundaries-distance)
gives one positive and one negative move per axis. John’s ten-dimensional
example would yield **20 movement commands**. The older total of
`2N + 2` included interaction and waiting
(`2f213223d81:docs/plans/archive/2025-11-06-action-labels-nd-support.md:28–41`).
[Strata 268–295](../../docs/architecture/STRATA.md) now makes waiting
an authored action. Count movement separately.

The [August token design](../../docs/design/2026-08-22-token-observation-representation-design.md)
(175–183, 463–469) explicitly records a reduction to eight axes to
give position tokens a fixed width across experiments. The
[declaration guide](../../docs/config-schemas/declarations.md#level-arenas)
(146–156) retains that limit for both families. Changing the width
affects which trained components can transfer between worlds.

**[Decision 12h](bac-review.md#how-many-dimensions-can-a-world-have)
removes the ceiling for both spatial families.** The declaration guide
and [Strata](../../docs/architecture/STRATA.md#71-canonical-bounded-position-encoding)
(149–157, 317–334) describe the older restriction. Raising the constant
to 100 would impose a new limit and widen inputs for small worlds.

Preserve the earlier owner ruling on feature transfer across dimensions
(token design 44–48). Replay already has a design for carrying actual
coordinates and expanding them at the network boundary (3–9). Check
both positions and variable-element coordinates (178–186). Keep
compatible token features reusable. For a whole policy, check action
meanings too. The index for interaction in a smaller world can refer
to movement in a larger one. [Export 46–55](../../docs/architecture/EXPORT.md)
requires the game to use the compiled layout and vocabulary.

**Look for indirect ceilings.** The [compiler design](../../docs/architecture/COMPILER.md)
(98–99) lists action and grid-cell limits and reachability checks.
[Grid zones](../../docs/config-schemas/declarations.md#level-arenas)
(176–182) describe converting boxes to sets of free cells. Test
[the sparse 100D example](design-review.md#spatial-dimensions-without-a-fixed-ceiling)
before assuming all cells need storage. Apply [decision 12g](design-review.md#when-a-valid-experiment-is-expensive)
to each limit. Identify the actual technical constraint or resource
budget it protects and flag any representation that forces needless work.
The [release comparison](GAP_ANALYSIS.md#changing-the-size-of-the-world)
found a second ceiling on grid cells and a placement path that sorts
the entire grid. The action declaration limit excludes generated moves.

### What continues between ticks · EX3, EX7, TR1

The [episode-boundary design](../../docs/architecture/RUNTIME.md#82-checkpoints-are-taken-only-at-batch-episode-boundaries)
excludes live state from a save. Preserving the random generators in
q34 did not by itself allow a [save within an episode](execution-review.md#save-the-turn-you-just-finished).
The new decision requires both. [Continuing worlds](execution-review.md#learn-without-resetting-the-world)
also need progress and learning windows without forced resets.

The [earlier curriculum](execution-gap-analysis.md#what-the-old-curriculum-did)
computed separate stages, then applied one world’s difficulty to all.
[The held-out evaluator](execution-gap-analysis.md#one-more-tick-in-another-world)
can also transfer a random draw between worlds under dropout. This
matters even with a frozen learner. Keep the scope of each decision,
draw and change of lesson explicit.

### What survives a copy or a rename · AU2–5, EX3, TR1

[Q35](../../docs/architecture/CHANGES.md#open-questions-for-john-grouped-52-here-66-with-the-updates-above-all-66-decided) gives the pack one
content-based cache key and puts level selection at launch.
[Compiler §8.3](../../docs/architecture/COMPILER.md#83-per-level-artifacts-and-issue-19-built-124)
calls both complete. Level selection works. [Moving the pack](compiler-gap-analysis.md#what-changed-between-copies)
or touching an unchanged file still invalidates the cache. This review
treats the local path as information for diagnostics. Check tool and
format compatibility separately before [reusing work](compiler-review.md#what-can-be-reused).

An earlier authoring decision left filenames free of behavioural meaning
(`a800da6a:internal/docs/product/decisions/0117-files-are-transport-declarations-are-the-unit.md:20–36`).
The [documented merge order](../../docs/config-schemas/declarations.md#identity-fragments-and-order)
makes discovery repeatable. [Renaming one file](compiler-gap-analysis.md#a-rename-changed-the-experiment)
can still change a worker’s pay. Preserve authored priority independently
of how someone organises the files.

The earlier [editor plan](compiler-gap-analysis.md#what-the-editor-can-explain)
asked for schema and symbol queries, a view of the execution order
and error locations that identify fields in a form
(`a800da6a:docs/remediation/design-review-compiler.md:394–414`).
The queries now exist. A field can still be ambiguous when several
settings share one line. Keep the [inspectable standalone experiment](compiler-review.md#what-the-recipient-gets)
and [editable forks](compiler-review.md#what-a-fork-changes) in scope
even where the current commands stop at inspection.

### When an advisory reaches the author · AU4, AU7, TR1

[Q25](../../docs/architecture/CHANGES.md) (327) put all advisories in
`check`. The [compiler guide](../../docs/architecture/COMPILER.md#6-diagnostics)
(235–246) repeats that ruling and describes how the authoring interface
can already expose warnings after compilation or a cache hit. The
[earlier brain decision](bac-review.md#show-a-different-brain-before-someone-uses-it--au3-br1-tr2)
required the person using a pack to see a changed brain before launch.

**[Decision 12k](bac-review.md#when-should-the-author-see-a-warning)
amends the placement of advisories.** Keep the distinction between
valid choices and refusals. Show knowable warnings at compilation and
carry relevant ones into trainer pre-run. Someone launching a saved
artifact may never have seen the compiler output. Check the selected
level, save and [effective overrides](../../docs/config-schemas/run.md#launch-overrides)
before starting or changing run data. For example, a shortened launch
can leave the declared training schedule intact (63–67).

### Starter output and settings · AU1, AU3, AU4

[HLD 31–41](../../docs/architecture/HLD.md#11-three-users) and
[Experiments 46–54](../../docs/architecture/EXPERIMENTS.md) lead with students
and designers. Keep the [three audiences](README.md#who-hamlet-is-for) in view.
A person who wants to remix a game and watch an agent surprise them needs
more than a quick way to start a lesson. Studios need a trainable handoff.
Keeping the research path open creates no adoption requirement for recovery.

- **Editable files.** [Q17](../../docs/architecture/EXPERIMENTS.md#53-starters-target-not-built)
  (line 239) requires both visible expansion and a command writing the full
  starter files into the pack. AU1 allowed an editor preview alone to pass.
- **Where values came from.** `16bc0b2b981:docs/architecture/COMPILER.md:449–453`
  required rejection of hidden defaults and inspection of externally supplied
  values by family. `7bcfdbe174a` replaced the paragraph with examples and a
  shorter open item. [Compiler 448–478](../../docs/architecture/COMPILER.md)
  still offers a tentative family table. [Q15–18](../../docs/architecture/CHANGES.md)
  (lines 315–318) put authority at **field** level. Trace a supplied value
  through an override and reject an unaccounted behavioural default.
- **Explicit opt-in.** Q17 covers starter selection and expansion.
  [Decision 15a](design-review.md#advanced-primitives-and-explicit-enablement)
  requires the experiment to enable each opt-in primitive separately.
  Hamlet’s own libraries follow the same rule. The compiler must name
  every missing primitive, trace why it is needed and show the edit.

### Schoolyard starts with one worker · AG1, OB5

[The original exercise and variations](../../docs/architecture/REFERENCE_EXPERIMENTS.md)
(lines 113–121, 415–427) start with one agent and add a second. Both can
share [one learner](../../docs/architecture/AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending)
(lines 303–304). [Activity A20](../../planning/release-0.2.1/ACTIVITIES.md) (line 121) schedules
the pack after multiple agents. In `4a4f3bf939b` and `ee5403981da` that
ordering became a prerequisite in the introduction (lines 22–26) and
[Experiments 297–305](../../docs/architecture/EXPERIMENTS.md).

Keep [John's starting point and edit](schoolyard.md) in the same world.
Similarly, a solitaire economy leaves out the interaction between empires
(lines 747–754). [Q22](../../docs/architecture/CHANGES.md) (line 322)
retains three reference packs and an A/B pair for compilation in CI.
Compiling them, demonstrating each interaction and showing that a learner
improves answer three different questions. The [later decision](../../docs/architecture/OPEN_QUESTIONS.md#step-b-and-teaching-quality)
allows work on multiple agents while tracking teaching quality separately.

### BAC lost more than one kind of detail · BR1–16, OB2, TR1–4

The [Brain as Code review](bac-review.md) traces omissions back through the
August and December rewrites. The old graph included a way to vary foresight.
When the graph was retired, the experiment disappeared from the design.
On 20 December John [restored the experiment](bac-review.md#configurable-foresight).
John also confirmed [both world-model sources](bac-review.md#learned-and-authored-world-models)
and [training from a non-ML policy](bac-review.md#learning-from-a-non-ml-policy).
The fixed pipeline stands. Its [network scoring example](../../docs/architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
is one way to evaluate a choice. [Decision 3](bac-review.md#a-non-ml-policy-is-a-complete-brain)
also admits complete brains made entirely from rules.

One question that restoring foresight alone would miss is whether a
worker can learn from choices it never made. The August draft first
used imagined futures for planning and later proposed training from them
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:159–163, 197–201`).
[Decision 11](bac-review.md#learning-from-imagined-experience) preserves
both uses independently. In [one nine-worker match](schoolyard.md#nine-workers-using-world-models-for-training-and-play),
the author can disable planning while keeping imagined training or do
the reverse.

The earlier social model distinguished a rival’s next action from its
likely goal. [Decision 4](bac-review.md#anticipating-another-agent) preserves
both predictions as separate author choices. Holding one trained model
fixed while four brains compete exposes the difference. [Decision 4a](bac-review.md#choosing-each-prediction-source)
extends the original learned predictions to independently authored or
disabled alternatives. The resulting nine brains can all compete in one
world. The original execution graph remains retired under q9.

The same omission affected the worker’s own goals. The August sketch
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:151–164`) let
one brain select a goal and use it in the same tick. [Decision 6](bac-review.md#choosing-a-goal-and-acting-on-it)
preserves that capability. [Q41](../../docs/architecture/CHANGES.md) (351)
still delays a separate cooperating brain’s read by one tick. The
[closing-time example](schoolyard.md#changing-goals-before-closing-time)
shows how much that distinction can matter.

[Decision 14](bac-review.md#can-a-learned-arbiter-see-the-current-proposals)
settles the timing of arbitration under [q44](../../docs/architecture/CHANGES.md)
(354). A learned arbiter can inspect competing proposals before choosing
a winner in the same tick. This permission gives the proposers no new
observation or opportunity to revise. [Two copies of one trained arbiter](schoolyard.md#two-copies-of-one-trained-arbiter)
can differ in access to those proposals while sharing a world.

The August design also gave a hard veto priority over an emergency
override (`3191cd90c89:docs/architecture/BRAIN_AS_CODE.md:1133–1143, 1162–1170`).
[BAC 344–360](../../docs/architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
explicitly leaves exploration open. [Decision 7](bac-review.md#when-a-rule-insists-on-a-forbidden-choice)
excludes a vetoed action from both forced choices and exploration. An
author can express [exceptions in the veto condition](schoolyard.md#an-exception-to-a-veto).
[Decision 7a](bac-review.md#when-no-choice-survives) settles what happens
when every choice is excluded. The trainer must report the defect and
[the state that triggered it](schoolyard.md#when-the-worker-cannot-choose).
The suggested fallback at line 1141 assumes a permissible alternative
exists. [Decision 7b](bac-review.md#an-author-specified-default-action)
allows one explicit default action. The compiler rejects an unknown
action name. The trainer reports a default it cannot execute when needed.

The old decision trace distinguished an action proposed by the teacher
from the action it took (`3191cd90c89:docs/architecture/BRAIN_AS_CODE.md:733–755`).
[BAC 356–360](../../docs/architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
asks which action should train a learner. [Decision 7c](bac-review.md#learning-from-a-corrected-choice)
allows one learner to imitate both concurrently with separate weights.
Only the executed action produced the observed outcome. Recording only
the final action would lose the ability to imitate the proposal.

The November baseline (`1499ecf4f25:docs/remediation/bac/2026-11-01-design-baseline.md:43`)
protected a constant policy built with a zero-width layer. The December
review (`6530a73502d:docs/remediation/bac/findings.md:132`) called that
width a defect. [Decision 8](bac-review.md#learning-without-observing-the-world)
preserves the ability to learn preferences from constant inputs. Authors
can run [two students with different observations](schoolyard.md#two-students-with-different-observations)
against their teacher in one world. The [positive-width rule](../../docs/config-schemas/brain.md)
(17–21, 184–191) can stand. A [fixed baseline](../../docs/config-schemas/evaluation.md)
(58–65) would bypass the learning the author wants to compare.

The August design distinguished the agent’s stated reason from its
recorded goal (`3191cd90c89:docs/architecture/BRAIN_AS_CODE.md:1215–1238`).
The later proposal still mentions publishing a reason
(`00f971ec92f:docs/architecture/BAC.md:243–250`). The trace at
[BAC 353–354](../../docs/architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
records scores, filters and choices. [Decision 9](bac-review.md#what-a-decision-trace-can-show)
keeps the optional self-report distinct from those facts.

The August sketch distinguished uncertainty about hidden state from
confidence in a forecast (`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:107–139`).
[Decision 11a](bac-review.md#confidence-in-an-imagined-future) lets
authors use a forecast’s confidence independently in training and play.
A report saying “I’m unsure” can differ from the estimate actually used.
[Decision 12](bac-review.md#what-does-the-worker-believe-is-happening-now)
restores an inspectable belief about the present. The sketch supplied
that belief to every predictor (155–163). Making it mandatory would
exclude [two workers who plan without it](schoolyard.md#nine-workers-estimating-the-present-and-planning-ahead).
[Decision 12a](bac-review.md#which-evidence-reaches-each-part-of-the-brain)
lets an author choose what each component receives.

The August VFS design proposed exact, hidden and modified observations
(`3191cd90c89:docs/architecture/vfs.md:673–701`). A separate sketch turned
private values into public cues such as looking tired
(`3191cd90c89:docs/architecture/hld/review/review-06-cues-system.md:67–108, 395–420`).
The [token design](../../docs/design/2026-08-22-token-observation-representation-design.md)
(355–361) retired the old per-level activity mask. [Q29](../../docs/architecture/VFS.md)
(403) fixes exposure per experiment. Both decisions stand. [Decision 12b](bac-review.md#masking-and-transforming-inputs)
lets an author transform already permitted inputs using ordinary VFS
operations. [Decision 12c](bac-review.md#when-a-result-is-invalid) requires
the result to satisfy the receiving component’s contract.

[BAC 334–345](../../docs/architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
lists a choice of no network memory or an LSTM. The earlier teaching
example asked a student to change a memory model and watch the consequences
(`3191cd90c89:docs/architecture/BRAIN_AS_CODE.md:854–863`).
[Decision 12d](bac-review.md#what-happens-to-information-already-remembered)
adds control over stored evidence. A worker can keep the time of a
sighting and forget the count. Disabling the entire recurrent model
would lose unrelated history too.

[Decision 12e](bac-review.md#can-learned-memory-survive-an-episode-reset)
changes a shared assumption. The [brain guide](../../docs/config-schemas/brain.md#memory)
(171) and [export design](../../docs/architecture/EXPORT.md#the-contract-an-outside-game-must-meet)
(52–53) reset recurrent state each episode.
[Runtime 380–390](../../docs/architecture/RUNTIME.md#82-checkpoints-are-taken-only-at-batch-episode-boundaries)
therefore omits it from checkpoints. In the [two-worker match](schoolyard.md#two-rivals-return-for-another-episode),
that rule is correct for A and loses B’s memory. A checkpoint at the
existing boundary must preserve any continuing state and its owner.
The developer needs the same per-copy rule in the game. A separate
[held-out evaluation](../../docs/architecture/RUNTIME.md) (537–552, q56)
starts its own history. Resuming the original run continues its history.

[Q2](../../docs/architecture/AGENTS.md#4-binding-brains-to-agents-target-not-built)
allows a new assignment each episode. [Decision 12l](bac-review.md#who-keeps-a-memory-when-two-brains-swap-workers)
requires each persistent memory to declare whether it stays with the
agent, travels with the brain copy or clears on reassignment.
[One swap](schoolyard.md#two-brains-swap-workers) can exercise all
three rules. Check access for each recipient. Knowing that the model
weights match cannot settle who may receive a private observation.

[Decision 12f](bac-review.md#can-an-earlier-episode-supply-learning-context)
also separates acting memory from the earlier experience available to
a learner. [Replay retention](../../docs/config-schemas/learner.md#replay)
(182–206) determines which steps survive. Check whether the selected
source can actually supply [the sighting the lesson needs](schoolyard.md#teaching-the-first-move-of-a-new-episode).
The earlier design connected the training signal to preceding steps
even when only the final step was scored
(`00f971ec92f:docs/architecture/BAC.md:107–114, 132–137`).
[Decision 12i](bac-review.md#can-todays-lesson-train-how-yesterdays-memory-was-formed)
lets the author vary that span per component while keeping the same history.
[Decision 12j](bac-review.md#which-memory-should-the-learner-start-from)
adds a separate choice. A saved memory from an older model and a fresh
reconstruction from the same evidence can differ. [Show which one each
component will use](schoolyard.md#replaying-a-decision-after-the-brain-has-changed)
before training starts.

[Runtime 689–702](../../docs/architecture/RUNTIME.md) proposes storing each
agent's experience only with its own brain. [BAC 405–406](../../docs/architecture/BAC.md)
also considers learning from rivals. [Decision 3b](bac-review.md#who-learns-from-whom-during-play)
allows each learner to use examples from several selected participants.
Even if the records stay with their original owner, the design needs a way
for other designated learners to use them. A rule-based teacher can supply
examples without having a learner of its own.

[Decision 17](bac-review.md#can-a-students-loss-train-a-separate-teacher)
allows a training signal to travel back to a learned teacher through an
explicitly permitted connection. [Two students](schoolyard.md#only-west-can-train-the-teacher)
can use one live confidence score while only one trains the teacher.
Under [q4](../../docs/architecture/CHANGES.md) (300) the teacher’s
learner still owns its updates.

[BAC §4.2](../../docs/architecture/BAC.md#42-what-a-brain-declaration-must-carry-to-support-binding)
separates replay ownership, teaching sources and bindings. [Decision 12m](bac-review.md#who-teaches-the-student-after-a-swap)
settles what it means to follow a source across reassignment. In the
[three-student match](schoolyard.md#three-students-follow-different-teachers-in-one-world),
one follows East, one follows B and one requires both. Record the agent
and brain copy together when each decision occurs. Looking up the
current pairing later could attribute old decisions to the wrong teacher.

The August plan explicitly proposed imitation from previous runs
(`3191cd90c89:docs/architecture/hld/02-brain-as-code.md:302–304`).
[Runtime 512–518](../../docs/architecture/RUNTIME.md) describes recordings
for viewing. Seeing the final action in a replay alone would leave a
student unable to imitate an earlier proposal. [Decision 10](bac-review.md#reusing-demonstrations-from-an-earlier-run)
makes reusable demonstrations a way for the author to [build a manual
curriculum](design-review.md#manual-curricula). A person can choose what
a student studies without changing the world.

The drafts also paired each learned component with its own objective
(`3191cd90c89:docs/architecture/BRAIN_AS_CODE.md:195–197, 213–215, 233–235, 250–252`).
Choosing what to load at the [start of a new run](../../docs/architecture/BAC.md#210-transfer)
leaves a second question. Which parts may the next lesson change?
[Decision 10a](bac-review.md#teaching-one-part-of-a-brain) lets an author
train different parts of two copies independently and play both against
the saved original. The August plan also proposed assembling trained
components before further training
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:203–207`).
[Decision 10b](bac-review.md#combining-parts-from-separately-trained-brains)
lets those components come from different saves. [Decision 10c](bac-review.md#training-the-combined-brain)
preserves the assembled brain so it can play against a copy whose models
have trained together.

The [August token design](../../docs/design/2026-08-22-token-observation-representation-design.md)
(471–473) separates copying parameters from learning what actions are
worth in another world. [Decision 13](bac-review.md#what-can-a-new-learner-inherit-when-the-reward-changes)
keeps strict policy checks and allows a new brain to start with compatible
parameters under a changed reward. A [deliberately weak opponent](schoolyard.md#training-a-deliberately-weak-player)
can meet the author’s goal by making valid choices that earn little reward.

[Prefer VFS for definitions](design-review.md#prefer-vfs-for-definitions)
across subsystems. The [VFS expression list](../../docs/architecture/VFS.md#7-expressions)
(899–906) covers rules and rewards. [Decisions 10d–10f](bac-review.md#which-objectives-can-change-each-component)
add the learner as a consumer. Every objective weight is a VFS function,
from a constant float to a [calculation for each example](bac-review.md#weighting-an-example-when-it-is-reused).
The [distinction between measures and observations](../../docs/architecture/VFS.md#101-two-different-reductions)
still applies.

[Decision 15](bac-review.md#does-zero-teaching-weight-pause-the-optimiser)
distinguishes setting every teaching weight to zero from freezing the
component’s learning state. [Two copies of the same brain](schoolyard.md#mixing-a-lesson-down-to-zero-and-freezing-a-component)
can show the difference in one match. Conditional freezing requires
[explicit opt-in](design-review.md#advanced-primitives-and-explicit-enablement).

[Decision 16](bac-review.md#can-a-lesson-train-the-model-that-sets-its-weight)
requires a separate opt-in to train through a weight calculation.
In [Schoolyard](schoolyard.md#learning-to-change-a-confidence-score),
the same formula gives two workers the same initial penalty. Only one
receives a direct incentive to reduce its reported confidence.

A separate omission concerns the person loading a pack. A pair of hashes
records that a level replaced its brain without
explaining the change to that person.

## Conflicting instructions

### What needs to be built in? · AU2, WO6, BR3, EX4, EX6

[BAC 15–19, 522–526](../../docs/architecture/BAC.md),
[Experiments 243–249](../../docs/architecture/EXPERIMENTS.md) and
[Runtime 735–746](../../docs/architecture/RUNTIME.md) infer that a no-code
author needs built-in filters or evolution. [CAC 104–113](../../docs/architecture/CAC.md)
makes a similar proposal for curriculum controls. A capability has to be
expressible. That alone cannot settle which parts require a new primitive.

Consider an author who wants to retain two successful brains and replace
the others with slightly altered copies of the winners. Can existing operations
rank by a declared measure, select parents, copy parameters and apply seeded
changes? Which operation, if any, is missing or forces repeated work?
Keep the selection policy editable.

[Primitives 56–79](../../docs/architecture/PRIMITIVES.md#2-what-a-primitive-is)
assumes the compiler can make a composition fast. John's
[20 December clarification](design-review.md#when-a-primitive-is-missing)
adds an efficiency check now. If better compilation can avoid the per-tick
work, spend the effort there. If the representation forces that cost,
investigate the smallest general operation that removes it. This applies
equally to [moving an object](design-review.md#inventory-from-vfs-primitives)
and choosing a brain. A supplied library has no special privileges.

### Changing order changes the experiment · WO3, AG2

Start with A = 1. An action sets A to 0.5. A rule in the same phase sets
B to half of A. Which result does an author get?

| Reading | B | Source |
| --- | ---: | --- |
| Everyone reads the state at the start of the phase. | 0.5 | [VFS 588–591, 644–647](../../docs/architecture/VFS.md) and [Rules 128–154](../../docs/config-schemas/rules.md#writes-that-share-a-target) |
| Rules read again after action writes. | 0.25 | [VFS 627–630](../../docs/architecture/VFS.md) and the worked example in [Variables 494–506](../../docs/config-schemas/variables.md) |

Use the single phase snapshot as the working reading. Priorities order
writes. Put a dependent read in a later phase. Keep explicitly sequential
commands distinct. [VFS 172](../../docs/architecture/VFS.md) also says to
apply bounds after each write. [Variables 464–477](../../docs/config-schemas/variables.md)
applies variable bounds once after combining writes. With an upper bound of
one, +0.8 and −0.8 from one should cancel. Clipping between them gives 0.2.
This affects [Schoolyard](schoolyard.md#two-requests-for-one-unit) whenever
a later consequence depends on who got the resource.

The [integrated comparison](GAP_ANALYSIS.md#who-gets-the-last-unit) found
that action claims still executed after the commit that described removing
them. A later isolation fix changed who could compete. The current runtime
reads one snapshot per phase and applies variable bounds on commit.

### Who owns the result and the reward? · EX1, EX2, BR2, OB3

[UAC §4.8](../../docs/architecture/UAC.md#48-drive-dac-is-a-uac-surface)
places Drive as Code under UAC. John clarified that the name dates to
early use of VFS to author a reward function. [BAC owns that function](bac-review.md#reward-functions-belong-to-brains).
The [old composition step](uac-gap-analysis.md#what-was-removed-from-reward)
altered the delivered total. The replacement learner transform changes
the training target. This is a documented removal with a real cost.

A world can have no concept of winning at all. The [bank example](uac-gap-analysis.md#a-stream-with-no-verdict)
trains from state and reward alone. [UAC §4.7](../../docs/architecture/UAC.md#47-terminals-the-only-ending-fact)
couples a named terminal with episode closure and a verdict. Preserve
the ability to name an event independently. The operator supplies a
[stopping condition in VFS](uac-review.md#3-define-stopping-conditions-through-vfs)
and identifies what ends. A display or a reward carries no such authority.

A game can have a winner under authored rules. That result belongs to
the relevant participants. A world-wide success flag cannot say who won
or whether their brain met its training objective. An author can also
[observe a fact without preferring a value](uac-review.md#a-question-with-no-preferred-answer).

### Changing the denominator changes success · EX1, OB3

Suppose the author counts saving up as success. One saver, one time
cap without an ending and one budget interruption give **one success
in two eligible results**. [Runtime 256–258, 275–276, 342](../../docs/architecture/RUNTIME.md)
calls a cap a cut and later excludes cuts. [Experiments 78–88, 144–149](../../docs/architecture/EXPERIMENTS.md)
and [Measures 57–74, 104–116](../../docs/config-schemas/measures.md) distinguish them.

- A terminal winning on the last step counts. A cap alone scores zero for
  both terminal rates. The learner can still use the successor at a cap.
- Budget and shutdown interruptions contribute no outcome sample.
- Elapsed transitions include the final step and capped episodes.
  Time **among successes** answers a narrower question. The
  [reference sketches 446–453, 609](../../docs/architecture/REFERENCE_EXPERIMENTS.md)
  mix earlier measurement advice with later results.

### Other places where the distinction matters

| Map | Conflict and correction |
| --- | --- |
| AU2, AU4 | [Compiler 585–593](../../docs/architecture/COMPILER.md) wraps settled template properties in a proposal. [Primitives 141–167, 209](../../docs/architecture/PRIMITIVES.md) and q14/60/61 allow versioned, nested, shareable libraries that expand to ordinary declarations. Retain both source locations for errors. Compare equivalent **ordered** expansions. Moving a fragment can change its [merge order](../../docs/config-schemas/declarations.md) (294–312). |
| AU4 | [Compiler 558–560](../../docs/architecture/COMPILER.md) requires a consumer for accepted fields. A diagnostic label, an identity field and an event absent in a short trial are three different cases. [The field review 7–14, 241–246](../../docs/experiments/required-field-consumers-159.md) defers two fields. It authorises no deletion. Preserve q23's editor schema from compiler declarations. |
| WO1, WO6 | [UAC 555–564](../../docs/architecture/UAC.md) treats lack of position writes as an omission. [Strata 433, 514](../../docs/architecture/STRATA.md) assigns movement to space under q31. Test a lift as a [permitted transition](strata-review.md#how-hard-to-push) through Strata. [VFS](../../docs/architecture/VFS.md#earlier-decisions) quotes the old placement question and records q11’s answer. A collection starts as a group member. Authors still define what carrying an object means. |
| AG4 | At `16bc0b2b981:docs/architecture/VFS.md:1014–1044`, two descriptions of the join conflicted. [VFS section 9.2](../../docs/architecture/VFS.md#92-identity-and-state) now separates item identity, state and the projected collection slot. The [later decisions](../../docs/architecture/OPEN_QUESTIONS.md#item-identity) (273–287, 299–318) cover type exposure and the encoder. Swap two tools' wear values. Can a policy associate wear with the right object? An item's slot, its holder's slot, an exposed type and what a learner can use are separate facts. |
| EX3, OB5 | [HLD 159–161](../../docs/architecture/HLD.md) and [Runtime 118–149, 331–346](../../docs/architecture/RUNTIME.md) can suggest independent training samples. [World isolation](../../CONTRIBUTING.md) (122–125) protects other simulations and their draws bit for bit with other actions fixed. [Shared curiosity](bac-review.md#decisions-to-preserve) can affect another world’s bonus. Shared replay can change the next policy. A batch is one training run. |
| EX4, EX5 | [CAC 88–89, 113, 131–155, 172–217](../../docs/architecture/CAC.md) proposes grouping demo levels and both excludes and allows weight changes. Q47/51/55/62 require fixed definitions **and** a stable brain interface within compiled bounds. Vision and day length are definitions. Q55 fixes terms and ramps weights over declared batch episodes. [Execution decision 6](execution-review.md#a-reward-change-without-an-episode-ending) adds ticks and VFS-defined events for continuing worlds. Rescore replay per term and judge progress by a declared measure. Following an [exploration schedule](../../docs/config-schemas/learner.md) (41–42, 206–208) differs from editing it. |
| EX6 | [Primitives 105](../../docs/architecture/PRIMITIVES.md) treats evolution as undecided. [Experiments 243–269, 284](../../docs/architecture/EXPERIMENTS.md) appears to approve too much. [Q21](../../docs/architecture/CHANGES.md) (321) names tournament or truncation selection, elites, weight noise and declared-measure fitness after per-brain learners. Pareto ranking, cadence and which training state resets remain proposals. Test the smallest reusable operations. |

### What the heat map meant

At `a75c5d63c9f`, `frontend/README.md:10–12` named a novelty heat map
and `frontend/src/components/Grid.vue:9` described visits. The removal
in `2002cf30406` left the general design for later.
[Historical execution](visualisation-gap-analysis.md#four-ticks-two-arrivals)
distinguishes occupied ticks, arrivals and synthetic model readings.
[Visualisation decision 5](visualisation-review.md#ask-a-frozen-brain-a-question)
keeps hypothetical tests separate from captured experience. Apply the
distinction in worlds without maps too (OB1–3, OB8–9).

## Unresolved design choices

These questions remain visible in the map or its linked reviews. They carry
no new delivery deadline.

- **How can a local report hide distant structure?** [VFS masking](design-review.md#masking-values-with-ordinary-vfs-expressions)
  allows a light switch to change disclosure at the same distance.
  [UAC 679–684](../../docs/architecture/UAC.md) proposes an observer-specific
  condition. [UAC 585–606](../../docs/architecture/UAC.md) removes automatic
  summaries of target effects. Check how to preserve deliberate disclosure
  while preventing [unintended clues from grouping](strata-gap-analysis.md#two-visible-ends)
  across otherwise identical views (AG3, TR3).
- **How far does a comparison generalise?** [Q20 and q56](../../docs/architecture/OPEN_QUESTIONS.md)
  (40, 108) require one measure on shared held-out worlds.
  [Experiments 175–184](../../docs/architecture/EXPERIMENTS.md) pairs episodes.
  `16bc0b2b981:docs/architecture/EXPERIMENTS.md:180–209`
  proposed reporting variation across training seeds. John approved
  [declared trials](execution-review.md#run-a-set-of-trials) and
  [separate validation](execution-review.md#choose-which-save-to-test).
  The open issue is what changes in the problem those results cover.
  Matching [evaluation inputs](../../docs/config-schemas/evaluation.md)
  (75–97, 115–123) still allows different learned novelty bonuses.
  `00f971ec:docs/architecture/VFS.md:1911–1933` asks about unseen combinations
  of relationships. [VFS on generalisation](../../docs/architecture/VFS.md#36-abstract-variables-and-generalisation)
  only changes the names. Keep [both experiments](vfs-review.md#what-did-the-worker-learn)
  visible (OB4, OB5). John separately approved a labelled comparison when
  [only publication differs](vfs-gap-analysis.md#can-these-results-be-paired).

## Reading the evidence

Links open the checkout. Line numbers refer to `84cee601d48` unless another
revision is given. To inspect the historical message example and the archived
review without changing branches, run these commands from the repository root.

```bash
git show 00f971ec:docs/architecture/VFS.md | sed -n '2691,2695p'
git show a800da6a:internal/docs/architecture-archive/REVIEW-2026-08-24-vfs-implementation-vs-spec.md | sed -n '129,130p;181,185p'
```

The records above are evidence for design review. Keep unresolved choices
visible until the owner decides them. Use the [implementation comparison](GAP_ANALYSIS.md)
to judge each capability against a named integrated revision.
