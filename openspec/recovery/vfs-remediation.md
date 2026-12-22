# Moving experiment policy into VFS

**21 December 2026 · proposed remediation order · source at `2ce7dbc0e27`**

A pack can calculate when a worker is on shift, how tired they are and
what the shift pays. Today the interaction executor still determines how
much work a tick achieves, Strata uses a fixed reach, and the trainer
cannot change lessons on the worker’s results. The recurring gap is at
the point where a subsystem needs to **accept, evaluate or retain an
author’s value**.

This plan compares the [amended architecture](../../docs/architecture/OPEN_QUESTIONS.md#experiment-values-and-level-overrides)
and [OpenSpec design](design-review.md#experiment-values) with the Python
source after [repairs 1–3](first-three-repairs.md) and [4–6](repairs-4-to-6.md).
The [original assessment](GAP_ANALYSIS.md) describes `9febd1e72c8`.
Findings here come from static inspection. No scenario below was run for
this review. The linked examples and existing assertions clarify intent
and conflicts. The [five follow-up repairs](#five-approved-repairs)
have a separate source status below. The original assessment describes
the baseline.

## How to sequence the work

| Priority | Deliverable | Dependency and stopping point |
| --- | --- | --- |
| 1 | [Correct six current risks](#1-correct-existing-behaviour) | Start with world isolation. Settle the behaviour of the current paths before using them as comparison evidence. |
| 2 | [Connect consumers to VFS](#2-connect-consumers-to-vfs) | Resolve fixed values first. Add typed initialisers, live reads and captured values as their consumers need them. |
| 3 | [Exercise shifts and inventory](#3-exercise-shifts-and-inventory) | Use the common facilities in two independent examples. Remove a specialised route only when its author-visible capabilities have a replacement. |
| Parallel | [Restore training controls and observation](#4-restore-training-controls-and-observation-in-parallel) | Begin with the existing training evidence and decision records. Integrate R6 before accepting reporting. These obligations need no new library syntax. |

This is engineering priority within the [existing scope](recovery-scope.md).
**Before exit**, resolve current defects, demonstrated losses, the existing
cost questions and [repairs 7 and 8](recovery-exit.md#7-restore-lost-training-controls).
Implement only the portions of the common work needed for those outcomes
before exit. **First after exit**, deliver [two workers in one world](README.md#first-milestone-after-recovery).
The rest of the design remains later work unless a current experiment
requires it. No change to the eight repairs or to the owner’s timing ruling
is proposed.

Read the [two status columns](openspec-guide.md#how-to-record-gaps)
independently. **Approved** describes the required outcome. **Proposed**
marks a particular remedy or extension open for review. **Partial** means
the source has a narrower route. **Missing** means the named capability
has no equivalent in the inspected paths. **Divergent source** identifies
a calculation that contradicts the contract. **Unknown** marks a
consequence that still needs discriminating evidence. No entry claims
verification.

## 1. Correct existing behaviour

**Corrected on 22 December 2026.** All six findings reproduced and were repaired.
See the [evidence and what remains uncertain](../changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/design.md#what-the-evidence-established).
The table keeps the original findings, and its source links describe the
earlier code. The authoring work under I3 stays open, and so does every
separate [exit condition](recovery-exit.md).

Start with [the change proposal](../changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/proposal.md),
[design and migration](../changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/design.md)
and [ordered tasks](../changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/tasks.md).
R1–R6 are finding identifiers, separate from the numbered recovery repairs.
R1–R4 share the [spawn contract](../changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/specs/spawn-attempts/spec.md).
R5 and R6 can proceed independently.

| Risk and evidence | Design | Implementation | Result required to close the finding |
| --- | --- | --- | --- |
| **R1 · A neighbour’s predicate.** [Dispatch](../../src/townlet/items/manager.py#L923) passes the full live mask to [domain checks](../../src/townlet/world/expression/evaluator.py#L223) when one world is due. | Approved isolation | Corrected | A is due and B has an invalid divisor but is live and waiting. A behaves as when alone. B fails only when it uses the expression. Cover both row orders, deferred windows, scripts, probability gates and a newly terminal row. |
| **R2 · Periodic retry.** [Predicate refusal](../../src/townlet/items/manager.py#L982) rearms a timer. [Physical refusal](../../src/townlet/items/manager.py#L1003) leaves a periodic deadline expired. | Approved | Corrected | With period five, refusal at 5 and cooldown ending at 7, the next attempt is due at 10. Check full groups and unavailable fixed or grid positions too. Preserve each other schedule’s timing. |
| **R3 · Initial count controls later requests.** [Replacement](../../src/townlet/items/manager.py#L988) can disappear when the initial count is zero, draw multiple candidates when it is positive or keep exhausted work pending. | Approved | Corrected | An empty start creates no free arrival. One scheduled random replacement requests one candidate. Match refusal counts and next draw across initial counts at equivalent state. No new admission, placement or delay draws after exhausting the limit. Check reachability on compile and reload. |
| **R4 · Probability shortcut.** [The gate](../../src/townlet/items/manager.py#L778) skips a draw at probability 0.9999 or higher. Tiny rates can lose precision too. | Approved declared probability | Corrected | At rate 10, draw 0.99999 refuses and 0.9999 passes the gate. Preserve one admission draw per eligible gate, none for the initial batch, and the next draw in each world. |
| **R5 · Rounded hook time.** [Integer timers](../../src/townlet/effects/manager.py#L74) become [float32 locals](../../src/townlet/effects/executor.py#L844). | Approved exact time | Corrected | Both [hook counters](../changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/specs/effect-time-readings/spec.md) distinguish 16,777,216 from 16,777,217. Verify renewal, overflow diagnostics, expiry and load. |
| **R6 · Invented completion.** [Successful ticks](../../src/townlet/demo/runner.py#L2179) are [divided by duration](../../src/townlet/demo/runner.py#L2487). | Approved reporting | Corrected | Two interrupted two-tick efforts at a three-tick job yield four ticks, two interruptions and zero completions. A restart can complete once. [The summary](../changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/specs/interaction-reporting/spec.md) agrees with the recorded subject even when a different offer completes on the same tick. |

### Retry timing and candidate count

**Owner decision · 21 December 2026.** John approved both repairs and
requires [independent VFS control of both policies](uac-review.md#authoring-retries-and-placement-candidates).

- **R2.** The current periodic form follows the [published interval](../../docs/config-schemas/items.md#spawning).
  An [existing comment](../../tests/test_townlet/unit/items/test_periodic_respawn.py#L174)
  expects a next-tick retry. Its assertion checks only that the timer
  survives. Retain next-tick retry as an explicit author choice in VFS.
- **R3.** The [current assertion](../../tests/test_townlet/unit/items/test_group_capacity.py#L49)
  expects three group refusals for one random replacement after an initial
  batch of three. Count one refusal for the single candidate in the repair.
  VFS must also let the author explicitly request multiple candidates.
  Preserve three refusals for three actual failed candidates.

Record changes to draw order, refusal counts and admission identity.
Keep the authoring work open under I3 after the current repair lands.

## 2. Connect consumers to VFS

Use [the binding instants](../../docs/architecture/VFS.md#experiment-values)
and [compiler requirements](compiler-review.md#compiler-quality) across
all three kinds of gap. When a setting takes only a preset, expose the
operand to its consumer. When Python chooses a policy, make the rule
editable. When the author lacks an efficient operation, inspect the
expanded work and compiler plan first. Accept a new primitive only if
it serves a second setting.

| Work and source | Design | Implementation | Deliverable and acceptance example |
| --- | --- | --- | --- |
| **C1 · Fixed inputs and overrides.** [Family parsing](../../src/townlet/universe/declarations.py#L683) and [geometry construction](../../src/townlet/universe/compiler.py#L187) precede expression resolution. [Constant proofs](../../src/townlet/world/expression/proofs.py#L51) cover narrower uses. | Approved | Partial | Resolve deterministic typed definitions and dependencies before concrete validation and allocation. Preserve whole-family replacement. [East and West](compiler-review.md#level-overrides) get widths 20 and 12 in either order. Refuse an implicit shared split, unsupported specialisation, a live width or a private exposure grant. Trace indirect uses through hashes, budgets, layouts and transfer. |
| **C2 · Editable libraries.** [Template expansion](../../docs/architecture/COMPILER.md#124-template-expansion-target-not-built) is still a target. | Approved | Missing general expansion | Bind versioned parameters with definition and use sites. Show ordinary editable output, check transitive opt-ins and reject cycles. A supplied, user-written or hand-expanded clock has the same meaning, access and recurring cost. Keep provenance separately. |
| **C3 · Creation and owners.** [Initialisers](../../src/townlet/config/variables_config.py#L134) take literals or limited tensor modes. Derived fields are global or agent only. [Affordances](../../src/townlet/config/groups_config.py#L297) share a roster. Item members lack integer storage. | Approved | Partial | Bind typed initial and computed members to the owning instance. Draw a start once before the first decision, permit a later write, preserve it on resume and renew it only at the declared boundary. A machine keeps an exact deadline without every other offer carrying its fields. |
| **C4 · Exact counts and observation.** [Bounds](../../src/townlet/config/variables_config.py#L241) exclude integers. [Direct integer publication](../../src/townlet/vfs/schema.py#L292) is cyclic. [Division](../../src/townlet/world/expression/types.py#L90) produces a float. | Approved precision, proposed integer quotient | Partial | Preserve integer bounds and comparisons. Publish an ordinal day or XP with explicit resolution and a separate cyclic phase. Show loss of precision. Compare a rollover counter with a checked quotient useful for batches and stacks too. |
| **C5 · Read and capture.** [Read contexts](../../src/townlet/vfs/namespace.py#L242) differ across profiles, rules, spawn conditions, rewards and commands. [Delay bodies](../../src/townlet/effects/compiler.py#L636) lose local bindings. | Approved | Partial | Carry type, scope, permission, snapshot, draw ownership and absence into every compatible consumer. Read a collection after transfer, preserve an earlier quote per outstanding request, and diagnose a missing input at its use. Do not replay a random draw or advance history twice. |
| **C6 · Repeated work.** [Sparse constants](first-three-repairs.md#an-editable-set-of-sparse-codes), [counting](../../src/townlet/vfs/collections.py#L316), [purging](../../src/townlet/vfs/collections.py#L350) and [ageing](../../src/townlet/items/manager.py#L663) expose different costs. | Approved efficiency, proposed representation | Partial | A sparse immutable set is [prepared once](../../docs/config-schemas/expressions.md#logic-and-masks) and serves a transaction rule and a visibility filter without allocating through the largest code per world. Keep changing membership live. Compare indexed plans for deadlines, references and reductions against the same authored work and preserve draw order. |

Start C1 with one concrete field and its downstream uses. C2 builds on
the same binding and diagnostics. C3–C5 share typed expression checking.
Apply C6 from the first representation choice. Prioritise storage,
observation, simulation and update cost over one-time compilation. Report
actual work for sparse and dense cases. A shorter template can still
hide a scan of every pair of slots.

Use the [consumer examples](vfs-review.md#what-a-consumer-needs) for
computed tensor writes and reading the affected offer from an effect.
For C6, `one_of` meets the [exact membership contract](vfs-review.md#exact-membership-in-a-sparse-set).
Keep this immutable lookup distinct from a live collection.

### Five approved repairs

John approved the following work after the investigation at
`027b471b57b`. These repairs address the two questions below and are
separate from R1–R6. [Architecture decision](../../docs/architecture/OPEN_QUESTIONS.md#independent-branches-and-bounded-allocation).

1. **P0 · Bound execution.** Count every immediate lifecycle edge,
   including reapplication. Reject provable unconditional cycles.
   A live merge whose interrupt hook schedules itself at delay zero
   can otherwise run forever with one outstanding job. Limit cumulative
   work per world and tick across both drains, including work already
   removed from the pending queue. Diagnose exhaustion with the world,
   tick and chain. Never publish an incomplete step.
2. **P1 · Validate claims.** At compilation and reload require a slot
   axis and a payload that fits it. Require an explicit integral count
   in [0, width]. Report the offending write before execution even for
   an inactive action. Preserve zero as a no-op. Numeric vectors alone
   do not prove holder locality.
3. **P1 · Analyse independent branches.** Bind reachable reads and
   mutations through immediate spawn, interruption, reapplication,
   object removal and resource admission. Diagnose conflicting paths
   together. Read one entry snapshot across siblings. Preserve ordered
   commands within a branch. Resolve contention by authoring one
   VFS decision and committing its result once.
4. **P1 · Separate scheduling and delivery.** Evaluate delay length
   on enqueue. Deliver live work in due-tick and enqueue order. Append
   new zero-delay work behind ready siblings. Skip cancelled owners.
   Preserve the phase order around movement and effects. See the
   [command examples](uac-review.md#follow-a-temporary-effect).
5. **P2 · Compose typed allocation.** Demonstrate a [two-place
   request](vfs-review.md#east-and-west) from a pack through reload,
   world remapping, grant, refusal, selective release and reuse.
   Keep width, live limits and numeric bounds independent. Preserve
   existing numeric payload capabilities until equivalent composition
   exists. No Python policy for repeat admission, payment or ties.

**Built and exercised on 22 December 2026.** Tests compile authored packs
and run them fresh, reloaded, in both branch orders and in two worlds. The
[design](../changes/archive/2026-12-23-complete-command-isolation-and-allocation/design.md#what-the-evidence-established)
records the results, the defects corrected and what remains uncertain.

- The [scheduler](../../src/townlet/effects/scheduler.py) charges command
  dispatch, extra creation attempts and deliveries, cancelled ones included,
  against limits the pack [declares](../../docs/config-schemas/effects.md#execution-limits).
- The [compiler](../../src/townlet/effects/parallel.py) follows immediate
  calls and refuses overlapping branches, naming both paths. The
  [runtime](../../src/townlet/effects/branch_reads.py) saves entry values on
  first mutation. Neither results nor draws depend on branch order.
- The [transition compiler](../../src/townlet/vfs/vtc.py) checks numeric slot
  width and count on compilation and load, at the write's own line.
- The [two-place example](../../docs/config-schemas/enabled_actions.md#selecting-a-place-once)
  runs as documented through reload and a resume with worlds reordered.

### Two investigations before relying on these operations

These are the original questions. The source review established the
gaps above. Execution evidence belongs with each implementation.

1. **Can a pack declare two typed holders?** Follow [`capacity_claim`](../../docs/architecture/VFS.md#64-occupancy-claims)
   from a group through validation, allocation, execution and reload.
   Require world-local owners, two slots and a declared count within
   that width. Try a scalar, a missing count, excessive width demand
   and a numeric vector without reference guarantees. Identify which
   cases the compiler refuses and where. A hand-built tensor only
   demonstrates the operation. If no declaration carries the required
   semantics, preserve the capability in the general replacement.
2. **Which writes conflict?** Follow [parallel commands](uac-review.md#follow-a-temporary-effect)
   with a direct collision, a later branch reading an earlier write,
   an immediate hook touching the same target and a delayed write.
   Record the first observable difference when order changes. Keep
   sequential programs usable. Account for fan-out while draining work.
   Align the [action field description](../../src/townlet/config/actions_config.py#L48)
   with the [phase order](../../docs/architecture/VFS.md#62-the-phase-graph-and-the-order-of-a-step)
   when updating the schema and configuration guide.

## 3. Exercise shifts and inventory

Use ordinary packs and editable VFS libraries. Compare their expansions
with direct declarations. A clock helper or inventory library has no
privileged calls. The following work depends on the corresponding inputs
in §2. Start with an existing single worker. Keep the shared-world case
at the [first milestone after recovery](README.md#first-milestone-after-recovery).

### A clock becomes a shift system

| Work and source | Design | Implementation | Deliverable and acceptance example |
| --- | --- | --- | --- |
| **W1 · Time and permission.** [Clock discovery](../../src/townlet/universe/clocks.py#L37) uses the exposed ambient tick and cyclic normaliser. [The helper](../../src/townlet/world/expression/functions.py#L1433), [runtime hour](../../src/townlet/environment/vectorized_env.py#L852), [viewer](../../src/townlet/demo/live_inference.py#L330) and [transfer](../../src/townlet/training/transfer.py#L136) know a single effective period. [Delay](../../src/townlet/effects/compiler.py#L553) still needs stratum permission. | Approved | Partial | After C1/C3/C4, derive private schedules, dates, windows and reports from exact ticks. Run two periods together. Hiding the phase must leave work and delays unchanged. Preserve scheduling permission independently, existing wrapping and equal endpoints, and the entry reading in records. No replacement calendar flag. |
| **W2 · Selection and commitment.** [Priority](../../src/townlet/environment/action_executor.py#L191) resolves the first eligible offer. [Generated progress](../../src/townlet/vfs/vtc.py#L2606), [execution](../../src/townlet/vfs/vtc.py#L1464) and [interruption](../../src/townlet/environment/vectorized_env.py#L1917) impose continuity, unit increments and literal duration. | Approved | Partial | After R6 and C5, preserve first eligible as a choice. Let a worker select operation and target in one decision. Use one compiled rule for progress and completion. Compare energy-dependent work, a paused handover and work while moving. Record intent, elapsed ticks, work, interruption and exactly one settlement. A second counter alone cannot redefine completion. |
| **W3 · Movement and starts.** [Placement](../../src/townlet/environment/arena_placement.py#L99), [legality](../../src/townlet/universe/compilers/legality.py#L149) and [contact](../../src/townlet/substrate/continuous_geometry.py#L106) restrict an author to selected inputs. | Approved | Partial | Built: the author's [move function](../../docs/config-schemas/movement.md) decides direction and distance from VFS values, and a second sees the asked, decided and travelled vectors. Missing: C1 for dimensions, diagonals and bins, and C3/C5 for start eligibility and weights, movement conditions, reach and duration. Compare a three-tick burst with live and captured health. Preserve contact and crossings along the path. [Direct controls](strata-review.md#how-hard-to-push) also need compatible brains, learners and export. |
| **W4 · Observation.** [One radius](../../src/townlet/config/level_config.py#L90) has a [grid minimum](../../src/townlet/substrate/grid_geometry.py#L23). [Originless objects](../../src/townlet/environment/vectorized_env.py#L1227) lose their rows. [Carried objects](../../src/townlet/environment/token_publishers.py#L442) pass range checks. [Effect disclosure](../../src/townlet/config/effects_config.py#L319) is fixed. | Approved | Partial | After C4/C5, withhold or transform authorised readings per observer. A blindfold and a sealed box must distinguish absence from zero. Inspect self readings, joins, memory and legal masks for clues. Preserve q29 rights. Bound [wall fragments](strata-review.md#what-the-worker-can-see) over all allowed masks. Hiding a middle cell may require two rows. |
| **W5 · Shared work.** [One agent per group](../../src/townlet/config/groups_config.py#L131) and [one agent group](../../src/townlet/config/groups_config.py#L198) constrain the world. | Approved first after exit | Missing shared actor axis | Use the smallest available C3/C5 bindings for two workers sharing a brain. Activate the second by configuration inside the compiled bound. Keep private inputs, history, draws and credit separate. Resolve two requests for the last unit once by the authored rule. Vary sharing or tie-breaking without Python. No dependency on later direct controls or full sensors. |

Reuse W1 and W2 for a machine’s maintenance interval. Extending the
[existing clock example](../../docs/architecture/VFS.md#one-clock-and-two-workers) must leave
the original schedule available. Keep Strata responsible for actual
position and feasible motion. A dispatcher can participate without an
invented position. Carry the chosen sensor and control semantics through
[handoff](../../docs/architecture/EXPORT.md#authored-sensors-and-direct-controls).

### Inventory becomes an ordinary library

| Work and source | Design | Implementation | Deliverable and acceptance example |
| --- | --- | --- | --- |
| **I1 · Creation and admission.** [Catalogue coupling](../../src/townlet/config/groups_config.py#L228), [ground quota](../../src/townlet/items/manager.py#L439) and [existing-object placement](../../src/townlet/items/manager.py#L542) treat creation and relocation differently. [Quantity](../../src/townlet/config/effects_config.py#L167) is literal. [The success body](../../src/townlet/effects/executor.py#L436) lacks a refusal operand. | Approved generality, proposed direct creation | Partial | After R3 and C3/C5, bind requested quantity, actual identities, failures and reasons. Allocate independently of placement. Create into an eligible inbox with the floor full. Preserve pool limits, charged quantities and access checks. Apply the same operation to a work queue. |
| **I2 · Selection and transfer.** [Sources](../../src/townlet/config/groups_config.py#L272), [first match](../../src/townlet/items/action_handlers.py#L237), [slot operands](../../src/townlet/world/expression/functions.py#L2806) and [insertion](../../src/townlet/effects/executor.py#L387) limit selection. Counts and membership exist. | Approved | Partial | After I1 and C6, select source, subject and destination by typed reference. Retain first-match. Reduce arbitrary member fields over eligible members. Split seven into four and three. Preserve seven on an atomic refusal, then change only the author’s policy to allow a partial transfer. Keep attachment, ownership, location and membership independent. |
| **I3 · Lifetime, placement and replacement.** [Type timers](../../src/townlet/items/manager.py#L594), [child detachment](../../src/townlet/items/manager.py#L573) and [hard effect clearing](../../src/townlet/effects/manager.py#L697) choose outcomes. [Three local attempts](../../src/townlet/items/manager.py#L354) and [substrate sampling](../../src/townlet/items/manager.py#L734) implement different random placements. | Approved authorship, proposed pre-removal event | Partial | Preserve R1–R4 as expressible policies. Let authors choose eligible positions, weighting, occupancy, retries, failure response, expiry and shared or per-instance deadlines. Two departures can request one or two replacements. Include unplaced lives. Permit safe disposition of contents before cleanup. Reused rows inherit no work or reference. |
| **I4 · Effects and delayed consequences.** [Duration](../../src/townlet/config/effects_config.py#L312) and delay accept expressions. [Intensity](../../src/townlet/config/effects_config.py#L146) is literal. [Merge](../../src/townlet/effects/manager.py#L485) adds strength, [renew](../../src/townlet/effects/manager.py#L535) refreshes duration and [commands](../../src/townlet/effects/executor.py#L347) discard admission results. | Approved | Partial | After R5 and C5, expose incoming and prior values, typed subjects, reapplication result and refusal reason. Quote two different prices for pending requests, cancel one by identity and read current eligibility at delivery. Explain [ending-hook suppression](../../src/townlet/effects/executor.py#L685). Preserve draw order, authorised writes, lifetime cancellation and exactly-once settlement. |

**I3 completion.** After C3, C5 and I1, bind a VFS candidate limit when
placement begins and a VFS deadline after the request fails. Demonstrate
[all four combinations](uac-review.md#authoring-retries-and-placement-candidates)
of periodic or next-tick retry with one or three candidates by editing
only declarations. Compare the actual attempts, draws, refusal counts
and deadlines. A pair of fixed Python presets cannot close I3.

Retain the [current step order](../../src/townlet/environment/vectorized_env.py#L1662)
unless an explicit change requires otherwise. Item expiry checks precede
decrement. Effect expiry follows decrement. Profile evaluation and event
selection precede replacements. Compare duration one, last-use, removal
and same-row reuse before changing representation. Keep timing semantics
independent of whether the runtime uses an index or a scan.

## 4. Restore training controls and observation in parallel

**Built on 22 December 2026.** See the [evidence and limits](../changes/archive/2026-12-23-connect-training-controls-and-observation/design.md#what-the-evidence-established).
The table keeps the original findings, and its source links describe the
earlier code. The later work below stays open.

### Before exit

The first two rows deliver [repair 7](recovery-exit.md#7-restore-lost-training-controls).
The next two use [repair 8](recovery-exit.md#8-let-a-spectator-see-what-happened).
Keep the [existing outcome contract](recovery-exit.md#5-separate-the-event-the-payment-and-the-result)
intact throughout. A recording is evidence of a transition. It cannot be
a prerequisite for training progress or correct totals.

Develop T1 against existing measures and T2 against the same progress
samples. Integrate them by selecting an earlier candidate, then resuming
the latest higher-stage save. Start V1 with one live training world and
compare its authorised recording over the same decisions. Apply V2 across
both views. The selected recording lane can differ from the console lane.
Check R6 with recording disabled as well. Use the [combined proposal](../changes/archive/2026-12-23-connect-training-controls-and-observation/proposal.md)
and [worked example](execution-review.md#one-decision-through-recovery)
to reconcile the candidate, lesson and spectator after a retry or rewind.
Report [full-vocabulary Q entropy](../../docs/architecture/RUNTIME.md#9-telemetry-metrics-and-recording)
separately from the legal score gap and the probabilities of acting.

**T2 includes [replay across lessons](../changes/archive/2026-12-23-connect-training-controls-and-observation/specs/practice-progression/spec.md).**
Compile a VFS eligibility predicate with the applicable priority and
scaling policy. At promotion, change only the predicate between two
otherwise equivalent packs. One learner may still sample permitted A
examples in B. The other can use them again only on retreat, if
retained and still authorised. Compare the next sample and update
after restoring each run against its own history. Keep original task,
payment and draws in both.

Rows marked built keep the finding that led to the work. Their source lines
have since moved, and the [evidence](../changes/archive/2026-12-23-connect-training-controls-and-observation/design.md#what-the-evidence-established)
says what runs now.

| Work and source | Design | Implementation | Deliverable and acceptance example |
| --- | --- | --- | --- |
| **T1 · Select a useful save.** [Periodic and final publication](../../src/townlet/demo/runner.py#L2549) supplies no independent authored selection criterion. | Approved | Built | Retain an earlier candidate using a declared, recorded training measure. Explain why it won. Resume from the independently protected latest safe point even when its score is worse. Keep held-out evidence separate. |
| **T2 · Change a lesson.** [The factory](../../src/townlet/curriculum/factory.py#L6) installs [stage zero](../../src/townlet/curriculum/static.py#L12). It accumulates readings and episode counts. | Approved | Built | Compile two compatible lessons for one learner. VFS conditions over directed training evidence advance, hold and retreat at a declared boundary. Show the practice task actually changes, retain evidence and resume at the higher stage with identical subsequent learning. A cut lane contributes no sample. Require no live resize. |
| **V1 · Explain the actual decision.** [Recording](../../src/townlet/demo/runner.py#L2254) lacks the full entry observation. [Live bars](../../src/townlet/demo/live_inference.py#L337) and [replay](../../src/townlet/demo/live_inference.py#L1460) select different readings. | Approved | Built | Use R6 and the selected world’s permitted entry inputs, mask, scores, action and outcome. Distinguish successor state, training, checkpoint play and replay. Show zero visits, occupancy, purchases and interruptions separately. Check audience limits in the payload, late joins, independent cursors, bounded lag and unchanged learning. Operator evidence alone establishes no policy leak. |
| **V2 · Describe the experiment faithfully.** [Eight names select colours](../../src/townlet/recording/video_renderer.py#L21). [Live status](../../src/townlet/demo/live_inference.py#L1064) calls steps and cap progress age and lifetime. [Recording metadata](../../src/townlet/recording/data_structures.py#L474) requires a nonempty [stored scalar roster](../../src/townlet/vfs/schema.py#L664). | Approved accurate reporting | Built | Use declared or neutral styles. Label elapsed steps and caps precisely. Use VFS for an actual age. Restore dependency hints, actual payment labels and recorded outcomes. Follow an otherwise legal scalar-free pack through capture and playback. If it fails, repair the format without inventing a dummy meter. |

### Later learning, assessment and presentation

Use the same bindings as C3–C5 with a separate context for each permitted
reader. Keep learner-only evidence out of the acting observation.

| Work and source | Design | Implementation | Deliverable and acceptance example |
| --- | --- | --- | --- |
| **T3 · Controllers and vetoes.** [Q selection](../../src/townlet/exploration/action_selection.py#L103) applies world legality and exploration. [Baselines](../../src/townlet/config/evaluation_config.py#L35) are uniform or constant. | Approved | Partial | Compile a VFS controller as an actor, teacher or baseline. A tired worker can veto overtime even during exploration while it stays world-legal. Preserve proposals, overrides, fallback and actual outcomes. [Exclude vetoed successors](bac-review.md#which-choices-can-teach-a-value) from constrained valuation. Require a separate objective for unrestricted estimates. |
| **T4 · Teaching weights.** [ICM](../../src/townlet/exploration/icm.py#L211) applies [fixed coefficients](../../src/townlet/config/intrinsic_config.py#L38) after reduction. [DQN](../../src/townlet/training/dqn_learner.py#L219) handles replay correction. | Approved | Missing per-example objective weights | Bind [each teaching weight](bac-review.md#calculating-teaching-weights-with-vfs) before reduction using saved evidence, pre-update error and learner progress. Give a night-shift example more influence on one predictor without changing the payment, replay sampling or unrelated gradients. |
| **T5 · Learning controls.** [Epsilon decay](../../src/townlet/exploration/epsilon_greedy.py#L128), [adaptive curiosity](../../src/townlet/exploration/adaptive_intrinsic.py#L50) and [target transforms](../../src/townlet/config/reward_transform_config.py#L15) offer fixed calculations or presets. | Proposed extensions | Partial | Preserve today’s selectable algorithms and authored novelty weight. Evaluate an exploration increase after a plateau and a training-only transform such as hyperbolic tangent. Define the evidence, clock and update point. Neither changes the original payment. |
| **T6 · Reward delivery and rescoring.** [Terms](../../src/townlet/universe/compilers/rewards.py#L323) and [delivery](../../src/townlet/universe/compilers/rewards.py#L399) are authored. Delivery can read [four totals](../../src/townlet/universe/compilers/rewards.py#L52). | Approved scheduled rescoring, proposed extra delivery inputs | Partial | Preserve original eligibility, quotes, draws, novelty and payment. [Rebuild totals](execution-review.md#a-reward-change-without-an-episode-ending) in order under new weights before delivery and apply learner transforms separately. A state-dependent combined cap would require captured evidence from that transition. |
| **T7 · Stops and measures.** [All events and ordered stops](../../src/townlet/universe/compilers/terminals.py#L94) work from authored conditions. [The predicate context](../../src/townlet/vfs/namespace.py#L299) lacks a pending stop request. [Measures](../../src/townlet/config/measures_config.py#L17) use [closing readings](../../src/townlet/measures.py#L179) with limited aggregation. | Approved design | Partial | Expose an authorised request to drain a queue before stopping. Preserve emergency cuts and time-limit semantics. Select population, read instant, denominator and empty result. Compare averaging by worker and by shift. Share committed occurrences across payment, scheduling and reporting, including [first-transition edges](vfs-review.md#one-event-with-several-readers). |
| **V3 · Typed projections.** [Bars](../../src/townlet/universe/compiler.py#L343) require bounded agent scalars. | Approved broader observations, proposed presentation bindings | Partial | Follow V1/V2 with declared readings, units, absence and sampling phase. Compare a private shift, ordinal time and a public countdown across permitted views. Keep richer capture, sensors and standalone restricted replay in their [later scope](recovery-scope.md#training-observation-and-handoff). |

## Migration and completion

- **Preserve what authors can do today.** [Health, energy and money](../../configs/default_curriculum/groups.yaml#L11),
  [their dynamics](../../configs/default_curriculum/rules.yaml#L13), event
  predicates, ordered stops and payment programs already have authored
  paths. Reuse them. Keep exact ticks, geometry, stable identities,
  storage ceilings, access, execution phases, draw isolation, numerical
  kernels and safe continuation in the engine.
- **Change one consumer at a time.** Follow an authored edit through the
  compiled product, actual decision and authorised report. Check a second
  use and representation cost. Move a convenient policy to an editable
  library only after the direct composition is faithful and efficient.
  Document any unresolved loss for the owner before retiring a capability.
- **Keep old runs interpretable.** For each changed meaning, name affected
  families, hashes, observation layouts and save formats. Recheck fresh
  compilation, cache, detached load, resume and transfer where affected.
  Update packs and configuration references with the implementation.
  Reject incompatible inputs clearly. Preserve the matching revision and
  artifacts for rollback. Never silently reinterpret a historical result.
- **Close against evidence.** Revisit each row on the implementation
  revision, recording only the evidence that decides it. Distinguish a
  corrected error from a newly supported experiment. Follow the
  [existing exit decision](recovery-exit.md#the-exit-decision) for
  integration. A complete OpenSpec proposal carries no implementation
  or verification credit.
