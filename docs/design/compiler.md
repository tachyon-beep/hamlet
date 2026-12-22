# Designing the compiler

[Capability map](capability-map.md) · [Compiler architecture](../architecture/COMPILER.md)

This page covers what the compiler owes an author, a recipient and an
operator. The [decisions](#decisions-from-this-review) say what is built.

**A player sends you Schoolyard.** Can you see how the job works,
run exactly what they sent and make a copy with five more burger
stores? If you train a worker on your version, can you tell which
lessons it saw and what you changed along the way?

The compiler connects the experiment an author describes to the one
Hamlet runs. It has to explain its decisions in the author’s terms.
A player needs to know why the worker saw an open job. A studio needs
to know what a trained brain expects. A researcher needs to know what
was held fixed between trials.

<a id="decisions-from-this-review"></a>

## Decisions

| John’s decision | Consequence | Map |
| --- | --- | --- |
| [1 · Standalone compiled experiments](#what-the-recipient-gets) | A compatible Hamlet installation can inspect and run a complete compiled experiment without the original pack. Make the expanded declarations available to the recipient. | AU1–3, AU5, EX3 |
| [2 · New lessons during training](#a-new-lesson-during-training) | Declare the teaching input in advance. An operator can then supply compatible demonstrations that did not exist at compilation. Preserve the lesson and record the intervention. | BR2, BR8, EX4–5, TR1 |
| [3 · A fixed original and editable forks](#what-a-fork-changes) | Keep a published experiment inspectable and unchanged. Let the recipient edit a separate copy and identify it as changed. Recipients can always read the declarations in this sharing mode. | AU1–2, AU5, OB1, OB5 |
| [Level overrides · 21 December](#level-overrides) | A level can override a pack constant for level products. Require explicit specialisation for any shared product that would vary. | AU1–3, AU5, WO1–2 |

These are design commitments. **Built today:** one artifact covers every
level, `inspect` can read it without the pack, and source errors and
[static warnings](../compiler-diagnostics.md#inspect-a-successful-compilation)
appear before training. **Not built:** launching from the artifact alone,
saving an editable fork, admitting a new lesson during training,
template expansion and level overrides of a constant.

## What the recipient gets

**Decision 1.** Choose a level in the received experiment. Inspect the
world, brain, learner, measures, evaluation conditions and any planned
curriculum. See the actual values and what supplied them. Start a run
without the author’s directory, editor, installed template library or
private filesystem paths.

A 2025 plan sought offline compilation and reuse across runs
(`2f213223d81:docs/tasks/completed/TASK-004A-COMPILER-IMPLEMENTATION.md:76–90,1873–1882`).
[Q35](../architecture/OPEN_QUESTIONS.md#f-housekeeping-john-accepted-all-six-leans-12-dec-2026) kept one
artifact covering all levels. Decision 1 gives the recipient a
supported way to use that artifact on its own. [Two detached levels
and a bank stream](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/compiler-gap-analysis.md#running-without-the-original-pack)
ran through the engine in the same installation. The
[launcher](../../src/townlet/config/resolved_launch.py) still requires a
pack directory.

| What someone sends | What the recipient should be able to do |
| --- | --- |
| A complete compiled experiment | Inspect, choose a level, start a compatible run and fork the design |
| A recording | Inspect what happened, within the recorded detail and permissions |
| A checkpoint | Continue a particular run at a supported boundary after compatibility checks |
| A trained model and its interface | Bind compatible components in Hamlet or continue training through the studio’s own game plugin |

**A useful completeness check.** If the starting experiment requires a
particular teacher, checkpoint or lesson, name and identify it. A
self-contained delivery must make all required starting inputs available.
Show the publisher exactly what would travel. Do not silently include
private training material, substitute a random teacher or call a package
with a missing dependency self-contained. A future optional intervention
is a separate input. Packaging and storage details remain open.

Check versions, primitive support, opt-ins, interface and actual hardware
limits before starting. Keep executable machine caches local. Source
freshness can be unknown when the author’s folder is absent. That says
nothing about whether the received experiment is internally consistent
or compatible. Running the design on another machine carries no blanket
promise of bitwise continuation of the author’s run.

**Proposed admission examples.** With the author's folder absent, a
complete, compatible publication should still support inspection and
launch. Report the publisher's recorded identity, provenance and any
unverified claims separately from the receiver's compatibility checks.
A missing required teacher blocks that launch. A missing editable
library source limits re-editing if only its expansion travels. Neither
case permits silently resolving a different version. A recipient who
edits the expansion creates a new revision and can compare its effective
declarations with the published copy.

A [standalone interactive replay](visualisation.md#share-the-view-you-intended)
can carry less information than the full experiment. It preserves
a selected perspective for inspection, with no entitlement to hidden
state, teaching material or the trained model.

## What a fork changes

**Decision 3.** The [earlier showcase idea](capability-map.md#ideas-from-earlier-designs)
imagined a downloadable experiment with an authored display
(`0d19e431fdc:docs/product/roadmap.md:466–474`). “Locked” now means
the published original stays fixed. The recipient can inspect its rules
and create a separate editable version. Track its origin and explain
which values changed. A changed copy cannot pass as the original.

Try these edits in a fork of Schoolyard.

| Edit | What the compiler and viewer should explain |
| --- | --- |
| Label money as Savings and show a currency symbol | The presentation changed. The worker still sees the same input and receives the same pay. |
| Hide balances above 50 by clipping the report | A worker can earn 90 and see the same balance as at 50. Check other clues. The reporting change matters to the brain. |
| Add five stores | Show changed placement, starting cells, action and observation contracts and whether the old weights still fit. |
| Change what happens when both workers ask for the last shift | Identify the new rule, who can win and what resolves the contest. Preserve the facts needed to explain each payment. |

A display-only fork can be a changed publication while preserving the
experiment’s physics and resume compatibility. A recording of the old
run still describes the original. [Presentation](../config-schemas/presentation.md)
must never depend on an engine recognising the word `money`.

## A new lesson during training

**Decision 2.** The student missed the last shift. Record a teacher
reaching Job before closing in another run. Offer that example to the
student already training. The compiler can know what evidence is
required before it knows which recording the operator will select.

1. **Declare the input.** Name the learner, objective, accepted
   observations, decision targets, history and capacity. Compile the
   eligible curriculum stages and checks in advance.
2. **Check the offered lesson before changing anything.** Match units,
   action meanings, target identity, permitted observations, prior
   context and limits. A recording of a vetoed worker waiting can
   teach the executed action. Without the proposal it cannot teach
   what that worker first tried to do.
3. **Apply a compatible lesson at a recorded boundary.** Preserve the
   exact material and selection, source, recipient, order and time of
   introduction. Record the manual stage and mark the run hand-steered.
   A failed admission leaves the earlier stage intact.
4. **Resume the actual lesson.** Restore the selection, position within
   it and relevant draws. A file with the same name and different
   content cannot replace it. Distinguish the original experiment
   from the subsequent intervention in a comparison.

[Choosing examples in advance](authoring-from-primitives.md#manual-curricula)
does not mark a run hand-steered. Changing the objective, reader or
brain interface beyond the compiled choices needs a new compilation.
[Curriculum as Code](../architecture/CAC.md#5-the-compiler-checks-every-stage)
keeps its own compilation step and record under q45. Q47–51 preserve
the brain contract, population bounds, world definitions and record of
intervention. Q55 still governs [changes to reward weights](../architecture/CAC.md#scheduled-reward-changes).
A new teaching example cannot change those rules.

**What travels if you share the experiment now?** The original still
starts with its declared inputs. A recipient who runs it from scratch
will never see your improvised lesson unless someone supplies it.
To include that lesson in the starting curriculum, make an editable
fork, add the recording and compile the new plan. To continue the
student you were teaching, resume the run with its intervention record.

## From an edit to a runnable experiment

The [current pipeline](../../src/townlet/universe/stages.py#L8-L24)
already separates discovery, parsing, limits, cross-checks, symbols,
reference resolution, shared work, level compilation and emission.
The requirements below concern what those stages must preserve.

### Let the author organise the files

Find declarations by content and scope. Allow names such as
`weather.yaml` or `shops.yaml`. A duplicate identifier should point
to both declarations. Where a level can replace a pack setting,
show the replacement in full. Preserve the difference between a
replacement and several fragments contributing to a catalogue.

**A filename must not decide who gets paid.** PDR-0117 called for
deterministic discovery and filenames free of behavioural meaning.
Without a declared order, [renaming Job](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/compiler-gap-analysis.md#a-rename-changed-the-experiment)
changed both placement and the first mapless interaction. An ordered
list split across fragments now needs [`fragment_order`](../config-schemas/declarations.md#identity-fragments-and-order),
and the compiler refuses a missing or tied position. For an unordered
operation, bind results to stable identities. Do not sort away an
intentional priority or silently introduce one.

### Resolve every effective value

Keep YAML for now under q52. Generate the editor’s schema and allowed
names from the same declarations and read contexts the compiler uses.
Let a person start from [versioned templates](../architecture/PRIMITIVES.md#4-templates-target-not-built)
or write the primitives directly. Q14, q17 and q60–61 include nested,
pack-local, shared and bundled content. Pin the versions. Expand every
use, show the result and offer to write ordinary editable declarations.

Inspect a single value from end to end. For a worker’s learner, show
which starter supplied the batch size, any permitted override, the final
value, where to edit it and what depends on it. A nested library
must identify [every missing advanced opt-in](authoring-from-primitives.md#what-the-compiler-must-tell-the-author)
and give the reason and repair. The author must enable it explicitly.

[Settings belong to fields](../architecture/COMPILER.md#112-the-three-tiers).
Keep each value’s source separate from who may vary it.

| Example | What follows from the earlier rulings |
| --- | --- |
| Visibility rules, clock definitions, terminal predicates and reward term list | Keep these definitions fixed during a run. An authored rule can still change sight with the light or give workers different hours. The brain owns its reward formula. |
| Declared reward weights, reports and planned lesson changes | User choices subject to the rules for drift. A measure used for progression affects continuation even if reports are otherwise independent. |
| Machine settings supplied at launch | Operator values may come from outside the pack. Record their effective values and check numerical compatibility where needed. |
| A roster derived from a declared count | A visible derivation under q58 is valid. Show the resulting world IDs. Reject an unexplained behavioural default. |

### Level overrides

**21 December 2026 · [owner decision](../architecture/OPEN_QUESTIONS.md#experiment-values-and-level-overrides).**
Consider a pack with a constant of three rooms and four cells in each.
An arena takes its width from the product. An author changes only East
to five rooms. These cases specify the expected behaviour. The names and
values are illustrative.

| Given the author’s edit | What compiling the pack must do |
| --- | --- |
| The arena is level-scoped and inherited from a pack default. | Produce width 20 for East and 12 for West, in either discovery order. Explain the override, inherited factor, derived width and resulting geometry. |
| A shared structure also gets its capacity from a library argument derived from the room count. | Refuse the implicit change of scope. Locate the level edit, definition, argument and affected structure. A pack-wide fallback for that use would conceal two meanings for one constant. |
| The author explicitly declares that structure level-dependent. | Where supported, specialise and check all affected products, including downstream shared dependencies. Otherwise name the unsupported dependency. No other product gains permission to vary silently. |
| A library uses the same override to add a private variable to East’s exposure declarations. | Refuse the new grant, even with explicit specialisation. [Exposure is experiment-wide](../architecture/VFS.md#44-experiment-wide-exposure-and-per-observer-masks) under q29. Show the path through the library. A per-observer mask can still withhold an authorised reading. |
| An observation width changes as a result. | Show the actual layout and identity differences. Explain resume and each kind of transfer against its own contract before launch. Keep the original published experiment intact. |
| The author tries to set width from a live worker count. | Explain why allocation precedes the count. Show the path from the use to the late input. The author could bound the arena and vary occupancy instead. |

The compiler resolves the complete effective values before validating
the receiving fields and allocating anything that depends on them.
Require a valid result at **every** use. A positive integer used for
both a width and a slot count can pass one budget and exceed the other.
A cycle through two files must identify both definitions. Changing a
constant in the pack does not grant permission to override a family
partially or change a definition during training.

Today [strict family parsing](../../src/townlet/universe/declarations.py)
and [substrate construction](../../src/townlet/universe/compiler.py)
precede ordinary expression resolution. The existing clock link and
constant-expression proofs cover narrower cases. The cases above describe
the [target compiler](../architecture/COMPILER.md#constants-and-level-overrides).

### Check the world and every participant together

Compile every level and every proposed curriculum stage. Cross-check
typed VFS reads and writes, movement and observation contracts, brain
bindings, teaching permissions, costs and capacities. A valid component
alone cannot establish a valid combination. For example, the
[continuous burst](space.md#how-hard-to-push) needs a compatible
control output, a permitted VFS calculation and a movement rule.
Choosing a nearby button without an explicit mapping changes the action.
For a [local wall report](space.md#what-the-worker-can-see),
check capacity for all supported combinations of observer position and
cell visibility. Explain which filter can split a region and exhaust
the available rows.

For each participant, inspect the effective model and its inputs.
Two copies of a brain may receive different, explicitly transformed
views. An [aspatial dispatcher](space.md#who-is-in-the-yard)
may control a queue without acquiring a position or global access.
Cross-check the learning target against what was actually recorded.
Compile the reward per authorised BAC scope, including the final VFS
calculation. Do not infer success from an ending or from positive pay.

### Tell the author what is known

| Evidence | What the author should see |
| --- | --- |
| A declared input has the wrong type, a required permission is absent or no update can ever occur for a required learner | Refuse before launch. Identify the affected field, level and any template definition and use. Explain a valid repair. |
| A deliberate choice may surprise the author | Warn as soon as the fact is known. Repeat relevant warnings in trainer pre-run after level, overrides and machine are known. Preserve the choice. |
| A seeded sample never reached a terminal or distinguished two actions | Report the sample and its limits. A clean sample cannot certify a pack. |
| An invalid value or an empty set of legal actions occurs during play | Halt with the source, stack, affected state, tick and participants. Only a declared, currently legal default can resolve an ordinary choice. |

[Decision 12k](brains.md#when-should-the-author-see-a-warning)
places advisories at compile time and in trainer pre-run. The important
distinction is the evidence behind a finding. The compiler reports a
[clipped reading](../compiler-diagnostics.md#observation-clipping) from
the declarations alone. `check` finds two buttons equivalent only within
its sample. An invalid calculation on live values
[stops the run](../config-schemas/run.md#diagnosing-a-failed-decision).
A learner that plays badly by design is still a valid experiment.

## What can be reused

The [original compiler design](../architecture/COMPILER.md#9-identity-and-hashes)
and q35 require one checked product covering the pack. It can contain
several views of the same facts. The following is a proposed reading
of content-based reuse. Today the [local cache](../architecture/COMPILER.md#82-cache)
also checks the pack root and file times, so moving or touching an
unchanged pack forces a rebuild.

| Question | What to compare |
| --- | --- |
| Did I copy the same inputs? | Captured pack content and resolved dependencies. Moving the root or touching an unchanged file should not force new semantic work. |
| Did two descriptions mean the same thing? | Effective typed declarations including meaningful order, identities, units, permissions, phases and draw bindings. Keep both source maps. |
| May this installation reuse the compiled work? | Applicable compiler, format, dependency and execution compatibility. Rebind local diagnostics to the correct sources. |
| Did I change a published copy? | Preserve the original and report the changed contents, including purely presentational edits. |
| Can I resume, compare or transfer? | Check the [specific contract](../architecture/COMPILER.md#9-identity-and-hashes) for that operation. A cache hit cannot answer these questions. |

A 2025 design envisaged a reusable world and separately compiled brains
(`a800da6a:internal/docs/architecture-archive/COMPILER_ARCHITECTURE.md:136–151,221–231`).
Preserve independent reuse of unchanged work within a checked whole.
Editing a brain may reuse the world calculations, yet still requires
checking whether that brain can distinguish the available targets.
The [compiled result](../architecture/COMPILER.md#81-the-artifact)
stays unchanged for every reader. Each request for a level returns an
independent view.

**Spend compile time where it saves repeated work.** Resolve stable
relationships and plan compatible operations once. Preserve the
difference between [a named calculation and a saved reading](authoring-from-primitives.md#reuse-a-named-predicate-or-save-its-answer).
Check the expanded cost of a library, candidate contacts, action counts,
observation width and replay storage. Show expensive settings at compile
and pre-run. Reject real budget or representation failures without
silently discarding axes, participants or inputs.

The [batching study](compiler-directed-batching.md#three-decisions-the-compiler-must-keep-separate)
distinguishes grouping calls, sharing parameters and reusing an answer.
A learner’s gradients, a worker’s private evidence and a world’s seeded
draws must still belong to the right recipient. Execution strategy is a
compiler choice within those constraints. An author needs no Python
and no knowledge of the chosen tensor kernels.

## Compiler quality

**Added 21 December 2026.** The goal is for an author to
extend a pack using ordinary VFS declarations, understand what will
run and locate the cause when an edit fails. The [architecture](../architecture/COMPILER.md#compiler-quality)
describes the compiler work. These scenarios describe what the author
should experience.

**Suggested order.** First expose the existing diagnostic information
consistently and align editor scopes with the compiler. Resolve fixed
inputs early and retain types and dependencies through lowering. Use
those facts to specialise repeated work, explain costs and invalidate
only affected products. The same information supports library navigation,
portable inspection and launch.

### Explain an edit before launch

- **While typing**, an author sees the names, local bindings, allowed
  reads and writes, expected type and evaluation point in an unsaved
  document. A final measure can see its event facts. Reward delivery can
  see only its declared inputs. The editor and compiler must agree.
- **On a bad edit**, show independent errors together when their
  prerequisites are valid. A fractional subject index and a bad assignment
  shape in another level should both point at their expressions. A missing
  definition should not generate an error for every operation beneath it.
  Include stable codes, source ranges, expansion history and a valid repair
  where known. Preserve structured results across the editor and CLI for
  validation, compilation, inspection and sampled checks.
- **On a valid edit**, explain derived values, users, permissions, masks,
  unused definitions, ineffective writes and estimated costs. Distinguish
  a proved conflict from a warning, a sampled observation and an execution
  failure. A runtime-only error identifies the selected expression, state,
  participant and tick. Keep the author’s deliberate choices.

The [authoring API](../../src/townlet/universe/authoring.py) already returns
structured diagnostics. [CLI failures](../../src/townlet/universe/__main__.py)
still render as text. In the [batch validator](../../scripts/validate_compiler_cli.py)
any nonzero exit can satisfy an expected refusal. A compiler crash must
be distinguishable from the intended diagnostic.

**Proposed result for automation.** Carry a result version, operation,
stage, input identity, level, diagnostic codes and ranges. A caller
expecting an invalid declaration must match the refusal and its subject.
A warning leaves the compile successful. A dead end found by `check`
can yield exit 1 after successful compilation and sampling. Report
execution failure and incomplete coverage independently of findings.
Include requested and completed ticks, seed, eligible alternatives and
what was compared. Distinguish changing one actor's choice from varying
a joint action. For a continuous domain record the sampled region and
points. Never claim an exhaustive comparison from that sample.

**Limits to show today.** [Uncached compilation](../architecture/COMPILER.md#2-the-pipeline-built)
describes captured sources. Display the selected brain separately from
the pack baseline and report [identity-only settings](../architecture/BAC.md#22-brain-slots).
For example, changing dropout on a direct Q projection can change
admission while leaving scores alone. Treat a [description difference
in a transfer](../architecture/BAC.md#210-transfer) as wording
in the explanation, separately from changes that alter play. Preserve
the actual admission verdict until its rules change.

### Which head settings apply?

**[Approved for the next head schema](../architecture/OPEN_QUESTIONS.md#later-learning-choices).**
Today [the Q declaration](../../src/townlet/config/brain_config.py#L103)
requires three settings that a direct projection never uses. Preserve
the projection while making the applicable fields depend on the
resolved head.

| Effective `q` head | Author-visible result after the revision |
| --- | --- |
| `hidden: []` without hidden-layer settings | Compile a direct linear projection. Show no invented activation, layer normalisation or dropout. |
| `hidden: []` with any of `activation`, `layer_norm` or `dropout` | Refuse each supplied field at its origin, including `false` and `0`. Explain which fields to remove. |
| At least one hidden layer | Require all three settings independently of the encoder. Identify any missing field. |

Apply the same checks to direct declarations, pinned libraries, VFS
constants and effective level overrides. Trace a change of variant back
to its source. Version the declaration and affected persisted layouts,
update packs together and show the effects on the selected and pack
brain hashes, resume admission and transfer. Refuse stale forms on
reload. Preserve the separate dueling head contract.

### Reuse a library and inspect its work

A pack can declare its own typed [functions](../config-schemas/functions.md).
A call means the same as writing out the body. Importing a versioned
library is not built.

Also try two libraries that both import the same third one. Follow both
version pins, identify incompatible requests at both uses, and expose
the path of a cycle. Bound expansion depth, expanded size and constant
work before materialising large declarations. Preserve distinct local
identities and draws even when a shared definition is checked once.

1. An author imports a pinned VFS library twice to define work and
   maintenance windows. Each instance has its own local names. Passing
   the wrong type shows both the argument and the parameter. A private
   input in one use stays private. Find references, rename a local and
   jump to its definition without changing the other instance.
2. The author writes out the expansion and edits it. The same inputs and
   operations yield the same results, access checks and draws. Namespaces,
   typed pure functions and parameters add no hidden state or permissions.
   Report every missing opt-in even when a nested dependency needs it.
3. The author inspects the plan. An immutable set with three sparse codes
   should require storage proportional to its keys. A live count after a
   transfer sees the commit. A saved count still refers to the earlier
   instant. Show what is evaluated once, per world, per member, per
   decision and per learning update. Identify repeated scans and copies
   after expansion. Keep estimates distinct from measurements.
4. Two consumers can reuse a pure result when subjects, permissions and
   snapshots agree. Preserve branch validity, exact integer deadlines,
   floating-point order and stochastic effects. Folding a draw merely
   because both arguments are literals would change the experiment.
5. Editing a label may reuse checked movement. Editing a dimension must
   recheck every dependent contract. Rebind diagnostics to current sources.
   Explain what changed and what remains reusable inside one complete
   compiled experiment. Preserve [standalone inspection and launch](#what-the-recipient-gets).
