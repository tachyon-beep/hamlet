# Tasks

Begin with R1. R2–R4 share the same schedule and draw ordering. Integrate
them in order. R5 and R6 can proceed independently. Each group includes
its own future acceptance work. Follow the [migration plan](design.md#migration-plan)
in each affected change.

## 1. R1 · Isolate predicate checks

- [x] 1.1 Restrict [spawn checks](specs/spawn-attempts/spec.md#requirement-only-attempted-worlds-consult-the-predicate) to actual consumers in the item manager. Compare A alone, A beside a live B with an invalid divisor and both world orders. Require B to fail only when it reaches the predicate.
- [x] 1.2 Cover reset, deferred windows, scripts, probability refusals and ordinary replacements with focused cases. Preserve the final live transition and exclude frozen rows. Confirm a later invalid row survives predicate caching as an error.
- [x] 1.3 Document the read instant and diagnostic in the item reference. Compare sparse and dense due sets to rule out a whole-batch evaluation per requester and confirm unchanged world-local draw order.

## 2. R2 · Honour the periodic interval

- [x] 2.1 Apply the [approved periodic retry rule](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#retry-timing-and-candidate-count) in the item reference and affected examples. Cover predicate, cooldown, capacity and occupied fixed or grid placement refusals. Confirm the expected attempt ticks are 5 and 10.
- [x] 2.2 Resolve one next deadline per refused attempt. Preserve the latest departure per type, time-window closure, normal rearming, Poisson timing and dropped script entries. Check the first due tick and next draw for each.
- [x] 2.3 Identify packs relying on intervening attempts. Keep refusal reason and next deadline distinct so VFS can schedule a next-tick retry. Confirm no intervening attempt for the existing periodic form, record the corrected semantics in identity and verify incompatible continuation is refused.

## 3. R3 · Separate initial and replacement quantities

- [x] 3.1 Separate empty, refused and window-deferred batches in the item manager. Cover zero at reset, a command-created object's departure, a refused three-object batch followed by one replacement, and a deferred batch of three.
- [x] 3.2 Derive replacement eligibility in arena validation and on load. Confirm an inert zero rule remains valid while a possible replacement into an isolated pocket is diagnosed with the relevant declarations.
- [x] 3.3 For a single scheduled random replacement, request one candidate independent of initial count. Update the [three-refusal assertion](../../../../tests/test_townlet/unit/items/test_group_capacity.py#L49) and document the change. Match initial counts one and three at equivalent state and draw positions. Preserve three refusals for three actual candidates and the full eligible search for fixed and grid placement.
- [x] 3.4 Enforce cumulative successes at arming and consumption. Compare three initial candidates with one remaining success against a single candidate. Cover exhaustion before a simultaneous replacement and before later script events. Verify no further predicate, normal delay, admission or placement draw after exhaustion.
- [x] 3.5 Update affected packs, item guidance, compiler identities and admission checks together. Compare fresh, cached and reloaded attempts and the refusal totals visible to the operator.

## 4. R4 · Preserve Poisson admission and draw order

- [x] 4.1 Replace the cutoff with a stable probability calculation. Document draw and threshold precision. Use [controlled draws](specs/spawn-attempts/spec.md#requirement-poisson-admission-follows-the-declared-rate) above and below the rate-10 boundary, at equality, at zero for a small positive rate and with a probability rounded to one.
- [x] 4.2 Check one admission draw per eligible gate, none for the initial batch or exhausted rules, and a fresh draw after refusal. Identify the first changed draw on the same seed, preserve neighbouring streams and version affected semantics.

## 5. R5 · Expose exact effect ticks

- [x] 5.1 Change hook local types, binding and integer comparison together. Exercise both counters at 16,777,216 and 16,777,217 through authored hooks. Confirm an out-of-range result fails with the responsible expression and world.
- [x] 5.2 Preserve [renewal and expiry](specs/effect-time-readings/spec.md), interrupt ordering, replacement safety, real division and float intensity. Check the pre-decrement reading, the single final hook at zero and overflow when advancing a renewed timer even without another read.
- [x] 5.3 Align expression and effect references and affected packs. Check compiler and loader agreement on integer locals, incompatible old artifacts and any resulting VFS and effect identity changes.

## 6. R6 · Report committed completions

- [x] 6.1 Accumulate effort, interruptions and completions from the existing interaction batch in training summaries. Verify [two interrupted attempts and a restart](specs/interaction-reporting/spec.md) give totals of 4/2/0 then 7/2/1 in that order.
- [x] 6.2 Compare matching worlds with recording disabled, a nonzero recording lane and a rewind after failed publication. Cover two offers on one tick, an instant completion, a terminal transition and inactive rows. Confirm unchanged reward and measures. Document what an older record without completion evidence can support.

## 7. Check the integrated result

- [x] 7.1 Compare a run combining scheduled objects, effects and interrupted interactions across fresh compilation, reload, world reordering and supported save boundaries. Match subsequent choices and payments for corresponding retained decisions and confirm unrelated worlds remain bitwise identical at fixed actions.
- [x] 7.2 Reconcile the [six findings](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#1-correct-existing-behaviour) against the resulting revision. Distinguish observed failures, corrected outcomes, intentional identity changes and remaining uncertainties. Preserve separate recovery exit evidence.

## Follow-on VFS work

The [I3 authoring requirement](../../../../docs/design/worlds.md#authoring-retries-and-placement-candidates)
remains open after these repairs. Demonstrate all four timing and sampling
combinations through VFS. Completing R2 and R3 alone establishes only the
current forms.
