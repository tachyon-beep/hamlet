# Compiler recovery review

**20 December 2026** · [Capability map](capability-map.md) · [Three audiences](compiler-audience-matrix.md)
· [0.2.1 findings](compiler-gap-analysis.md)

**A player sends you Schoolyard.** Can you see how the job works,
run exactly what they sent and make a copy with five more burger
stores? If you train a worker on your version, can you tell which
lessons it saw and what you changed along the way?

The compiler connects the experiment an author describes to the one
Hamlet runs. It has to explain its decisions in the author’s terms.
A player needs to know why the worker saw an open job. A studio needs
to know what a trained brain expects. A researcher needs to know what
was held fixed between trials.

## Decisions from this review

| John’s decision | Consequence | Map |
| --- | --- | --- |
| [1 · Standalone compiled experiments](#what-the-recipient-gets) | A compatible Hamlet installation can inspect and run a complete compiled experiment without the original pack. Make the expanded declarations available to the recipient. | AU1–3, AU5, EX3 |
| [2 · New lessons during training](#a-new-lesson-during-training) | Declare the teaching input in advance. An operator can then supply compatible demonstrations that did not exist at compilation. Preserve the lesson and record the intervention. | BR2, BR8, EX4–5, TR1 |
| [3 · A fixed original and editable forks](#what-a-fork-changes) | Keep a published experiment inspectable and unchanged. Let the recipient edit a separate copy and identify it as changed. Recipients can always read the declarations in this sharing mode. | AU1–2, AU5, OB1, OB5 |

These are design commitments. The [release comparison](compiler-gap-analysis.md)
separates working paths, gaps and earlier plans. The [recovery decision](README.md#where-recovery-ends)
remains separate. No experiment was distributed in this review.

## What the recipient gets

**Decision 1.** Choose a level in the received experiment. Inspect the
world, brain, learner, measures, evaluation conditions and any planned
curriculum. See the actual values and what supplied them. Start a run
without the author’s directory, editor, installed template library or
private filesystem paths.

A 2025 plan sought offline compilation and reuse across runs
(`2f213223d81:docs/tasks/completed/TASK-004A-COMPILER-IMPLEMENTATION.md:76–90,1873–1882`).
[Q35](../../docs/architecture/OPEN_QUESTIONS.md#L133-L140) kept one
artifact covering all levels. The new ruling gives the recipient a
supported way to use that artifact on its own. [Two detached levels
and a bank stream](compiler-gap-analysis.md#running-without-the-original-pack)
already ran through the engine in the same installation.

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

A [standalone interactive replay](visualisation-review.md#share-the-view-you-intended)
can carry less information than the full experiment. It preserves
a selected perspective for inspection, with no entitlement to hidden
state, teaching material or the trained model.

## What a fork changes

**Decision 3.** The [earlier showcase idea](capability-map.md#ideas-recovered-from-earlier-designs)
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
run still describes the original. [Presentation](compiler-gap-analysis.md#a-display-change-without-a-change-of-world)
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

[Choosing examples in advance](design-review.md#manual-curricula)
does not mark a run hand-steered. Changing the objective, reader or
brain interface beyond the compiled choices needs a new compilation.
[Curriculum as Code](../../docs/architecture/CAC.md#5-the-compiler-checks-every-stage-target-not-built)
keeps its own compilation step and record under q45. Q47–51 preserve
the brain contract, population bounds, world definitions and record of
intervention. Q55 still governs [changes to reward weights](GAP_ANALYSIS.md#when-the-reward-changes-during-a-run).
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
The recovered requirements concern what those stages must preserve.

### Let the author organise the files

Find declarations by content and scope. Allow names such as
`weather.yaml` or `shops.yaml`. A duplicate identifier should point
to both declarations. Where a level can replace a pack setting,
show the replacement in full. Preserve the difference between a
replacement and several fragments contributing to a catalogue.

**A filename must not decide who gets paid.** PDR-0117 called for
deterministic discovery and filenames free of behavioural meaning.
[Renaming Job](compiler-gap-analysis.md#a-rename-changed-the-experiment)
changed both placement and the first mapless interaction. For an
ordered operation, preserve the author’s order explicitly across
fragments. For an unordered operation, bind results to stable identities.
Do not sort away an intentional priority or silently introduce one.

### Resolve every effective value

Keep YAML for now under q52. Generate the editor’s schema and allowed
names from the same declarations and read contexts the compiler uses.
Let a person start from [versioned templates](../../docs/architecture/PRIMITIVES.md#4-templates-target-not-built)
or write the primitives directly. Q14, q17 and q60–61 include nested,
pack-local, shared and bundled content. Pin the versions. Expand every
use, show the result and offer to write ordinary editable declarations.

Inspect a single value from end to end. For a worker’s learner, show
which starter supplied the batch size, any permitted override, the final
value, where to edit it and what depends on it. A nested library
must identify [every missing advanced opt-in](design-review.md#what-the-compiler-must-tell-the-author)
and give the reason and repair. The author must enable it explicitly.

[Settings belong to fields](architecture-review.md#starter-output-and-settings--au1-au3-au4).
Keep each value’s source separate from who may vary it.

| Example | What follows from the earlier rulings |
| --- | --- |
| Level visibility, day length, terminal definitions and reward term list | Fixed definitions. The brain can own the reward formula while its term list stays fixed within a run. |
| Declared reward weights, reports and planned lesson changes | User choices subject to the rules for drift. A measure used for progression affects continuation even if reports are otherwise independent. |
| Machine settings supplied at launch | Operator values may come from outside the pack. Record their effective values and check numerical compatibility where needed. |
| A roster derived from a declared count | A visible derivation under q58 is valid. Show the resulting world IDs. Reject an unexplained behavioural default. |

### Check the world and every participant together

Compile every level and every proposed curriculum stage. Cross-check
typed VFS reads and writes, movement and observation contracts, brain
bindings, teaching permissions, costs and capacities. A valid component
alone cannot establish a valid combination. For example, the
[continuous burst](strata-review.md#how-hard-to-push) needs a compatible
control output, a permitted VFS calculation and a movement rule.
Choosing a nearby button without an explicit mapping changes the action.

For each participant, inspect the effective model and its inputs.
Two copies of a brain may receive different, explicitly transformed
views. An [aspatial dispatcher](strata-review.md#who-is-in-the-yard)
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

[Decision 12k](bac-review.md#when-should-the-author-see-a-warning)
updates the earlier placement of advisories in `check`. The important
distinction is the evidence behind a finding. [These three trials](compiler-gap-analysis.md#what-the-compiler-could-have-told-me)
separate an intentional mask, equivalent buttons and an invalid calculation.
A learner that plays badly by design is still a valid experiment.

## What can be reused

The [original compiler design](../../docs/architecture/COMPILER.md#9-identity-and-hashes)
and q35 require one checked product covering the pack. It can contain
several views of the same facts. The following is the review’s reading
of content-based reuse.

| Question | What to compare |
| --- | --- |
| Did I copy the same inputs? | Captured pack content and resolved dependencies. Moving the root or touching an unchanged file should not force new semantic work. |
| Did two descriptions mean the same thing? | Effective typed declarations including meaningful order, identities, units, permissions, phases and draw bindings. Keep both source maps. |
| May this installation reuse the compiled work? | Applicable compiler, format, dependency and execution compatibility. Rebind local diagnostics to the correct sources. |
| Did I change a published copy? | Preserve the original and report the changed contents, including purely presentational edits. |
| Can I resume, compare or transfer? | Check the [specific contract](compiler-gap-analysis.md#which-edits-affect-resume) for that operation. A cache hit cannot answer these questions. |

A 2025 design envisaged a reusable world and separately compiled brains
(`a800da6a:internal/docs/architecture-archive/COMPILER_ARCHITECTURE.md:136–151,221–231`).
Preserve independent reuse of unchanged work within a checked whole.
Editing a brain may reuse the world calculations, yet still requires
checking whether that brain can distinguish the available targets.
The [frozen result](compiler-gap-analysis.md#one-identity-two-views)
must stay unchanged for every reader.

**Spend compile time where it saves repeated work.** Resolve stable
relationships and plan compatible operations once. Preserve the
difference between [a named calculation and a saved reading](design-review.md#reuse-a-named-predicate-or-save-its-answer).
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
