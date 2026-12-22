# Design

## Context

The [proposal](proposal.md) follows a static review of `2ce7dbc0e27`. The
[remediation plan](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#1-correct-existing-behaviour)
assigns R1–R6 to the six findings. These are predicted consequences of source
paths. None was reproduced in that review. On 21 December 2026 John
[approved the R2 and R3 outcomes](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#retry-timing-and-candidate-count)
and required both policies to be authorable in VFS. The repairs were built
and run on 22 December. The [results](#what-the-evidence-established) below
replace the predictions. Source links in the decisions show the earlier code.

## Goals / Non-Goals

Keep the existing one-actor-per-world interfaces usable during repair.
Preserve a world's independent effects, placement, admission, draw ordering
and transition phase. Correct observable errors even where prior results
captured them. Keep measured effort distinct from an earned completion.

General scheduling, library syntax, new selection policies and viewer
features belong to later work. This change introduces no calendar,
inventory, shift or reward-specific implementation.

## Decisions

### R1 · Check only the worlds consuming a predicate

[Respawns](../../../../src/townlet/items/manager.py#L923) currently cache a
whole rule result after validating against the entire transition-entry
mask. [Expression errors](../../../../src/townlet/world/expression/evaluator.py#L223)
use that supplied mask. One world's deadline can expose another world's
invalid divisor.

Keep [entry participation](../../../../src/townlet/environment/vectorized_env.py#L1677),
including the last live transition. Narrow it to the rows actually
consulting this rule at this instant. Cover reset, deferred windows,
scripts and timed replacements. Exclude exhausted requests before the
probability gate and check `when` only after a successful gate. Preserve
the current within-world order of simultaneous events.

Batch equivalent reads of the same snapshot. Either retain row-specific
errors until consumption or evaluate just the newly eligible rows with their
original identities. A single mask for the first requester would hide a
later invalid row. Evaluating a full batch afresh for each requester would
repeat work. Never move a later draw ahead of another rule's placement.
A deferred batch can exhaust a limit before a due replacement in that world.

### R2 · Resolve a refused periodic request once

The [guide](../../../../docs/config-schemas/items.md#L629) specifies retry on
the schedule. The [capacity example](../../../../tests/test_townlet/unit/items/test_periodic_respawn.py#L174)
mentions a next-tick retry but asserts only that a timer survives.
[Predicate refusal](../../../../src/townlet/items/manager.py#L982) rearms the
period. [Physical refusal](../../../../src/townlet/items/manager.py#L1003)
leaves the deadline expired.

**Approved for the current periodic form.** Follow the published schedule. Carry the
refusal reason and rearm once after a failed attempt, including a fixed
or grid placement with no free candidate. Keep the shared timer per
world and type and the newest departure's deadline. Preserve the separate
normal, Poisson, window and script rules. Identify packs relying on
intervening attempts. Preserve the ability to express those attempts
through the [VFS replacement policy](#vfs-replacement-policy).

### R3 · Distinguish the initial batch from one replacement

[Initial count](../../../../src/townlet/config/items_config.py#L324) currently
also controls [later candidate generation](../../../../src/townlet/items/manager.py#L992).
The repair keeps three quantities separate.

| Quantity | Meaning |
| --- | --- |
| Initial batch | Zero starts no batch, checks no initial predicate and creates no free arrival. Scripts with zero initial count still process their events. A [deferred window](../../../../src/townlet/items/manager.py#L941) retains the full request while its predicate is false, until admission or closure. Once attempted, a partial placement does not requeue the batch. |
| Scheduled replacement | A qualifying departure can arm one request even after an empty start. A [false predicate at reset](../../../../tests/test_townlet/unit/items/test_wp12_spawn_predicate_reads.py#L201) on a nonempty, immediately due batch can also arm a single replacement under the declared schedule. |
| Successful appearances | Charge the rule for each successful initial, scripted or replacement spawn. A command-created object can later depart but its creation spends no appearance quota. Retire exhausted timers and check the cap before sampling even a [normal delay](../../../../src/townlet/items/manager.py#L631). |

**Approved for the current random placement form.** A [current assertion](../../../../tests/test_townlet/unit/items/test_group_capacity.py#L49)
expects three group refusals for a single random replacement because the
initial count was three. The repair requires one candidate request for
that replacement and one group refusal if the group is full. Preserve
three independent refusals when three real candidates are requested.
Fixed and grid placement still search in order for an eligible cell.
[Random appearance permits overlap](../../../../docs/config-schemas/items.md#L321).
Keep the distinct command placement rules intact. Record changed totals
and random consumption explicitly. Preserve multiple candidates per
request through the VFS design below.

The [initial batch](../../../../src/townlet/items/manager.py#L828) currently
prepares all candidate positions before applying the limit. Bound that
work by remaining successes. If a candidate fails, retain the rest of
the declared attempts while capacity remains. Consume exhausted script
entries without evaluating their predicates or placing anything.

[Reachability validation](../../../../src/townlet/universe/validation/semantics.py#L425)
currently skips random and grid rules with zero initial quantity. Account
for possible later creation and departure before proving a rule inert.
Keep the [inert case](../../../../tests/test_townlet/regressions/test_arena_walls.py#L439)
admissible. Use the same reachability evidence at compile and load.
Identify the placement, triggering declaration and inaccessible cell.

### VFS replacement policy

Keep the attempt outcome, refusal reason, candidate count and next
deadline distinct. The scheduler can index deadlines and the placement
engine can check feasibility. Neither needs a universal retry cadence
or a fixed candidate limit. Avoid adding switches for individual policies.

In [I3](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#inventory-becomes-an-ordinary-library),
bind the deadline after a refusal and the candidate budget when placement
begins. The author can use constants or calculations over authorised
state. A request for one replacement can try several positions without
creating several objects. Stop at success or exhaustion and preserve the
order of actual draws and refusals. A library and its ordinary VFS
expansion must have the same behaviour and recurring cost.

The repair establishes the two current meanings. I3 closes only when
authors can reproduce and independently vary them in [all four combinations](../../../../docs/design/worlds.md#authoring-retries-and-placement-candidates).

### R4 · Make every eligible Poisson gate reproducible

Replace the [near-certainty shortcut](../../../../src/townlet/items/manager.py#L778)
with a stable calculation such as `−expm1(−rate)` for the declared rate.
Document threshold precision and the resolution of the uniform draws.
Use a strict less-than comparison. Check behaviour at the representable
boundary and report the smallest distinguishable probabilities. Preserve exactly
one admission draw per eligible gate even if the result rounds to one.
Keep initial batches free of admission draws. Use controlled draws either
side of the threshold and inspect the next draw. A seeded success at a
high rate alone cannot distinguish the two implementations.

### R5 · Keep effect time integral in every hook

[Locals](../../../../src/townlet/world/expression/references.py#L92) and
[bound values](../../../../src/townlet/effects/executor.py#L844) both specify
floats today. Change the checked type and runtime binding together.
Keep `intensity` floating point. Preserve exact integer operations through
comparison and distinguish a deliberate floating projection. Check range
before narrowing or advancing, including repeated renewals. Keep
[tick order and renewal](../../../../docs/config-schemas/effects.md#duration),
lifetime cancellation and explicit diagnostics. Changing only storage
would leave the compiler and the hook in disagreement.

### R6 · Aggregate the resolved interaction

Use [the interaction batch](../../../../src/townlet/environment/interaction.py#L13)
already supplied to [recording](../../../../src/townlet/demo/runner.py#L2286).
Count a resolved tick, a completed slot and an interrupted slot independently,
keyed by world, participant, episode, entry tick and actual offer. A single
decision can affect two offers. Avoid summing cumulative elapsed readings.
Keep the existing effort history and report the three counts separately.
Aggregate at decision time even with recording disabled. Keep [lane-zero
transitions and per-lane usage](../../../../src/townlet/demo/runner.py#L2412)
labelled by their own meanings. Compare the [console summary](../../../../src/townlet/demo/runner.py#L2487)
and any authorised recording only for matching worlds and intervals.
Discard uncommitted contributions on rewind. No report may change a
reward, ending, learning update or draw.

## What the evidence established

**CPU gate at `c77a8b473e0`, 22 December 2026.** Python 3.14.10 with the dev
and recording extras: 16,800 passed, 326 skipped and none failed. Ruff,
Black, mypy, the function table and pack validation were clean. The
no-defaults lint failed on one conditional expression in the reachability
check. A later commit rewrote it as separate branches with the same meaning
and reran that lint and the tests of the check.

**CUDA checks at the same revision.** One process on one 16 GB card shared
with another program: 2,273 passed, 8 skipped and none failed. The skipped
cases in `test_replay_cuda_activation.py` need two visible cards and were
not run. Performance tests were not run on either device. Apart from that
rewrite, later edits changed only documentation and one docstring.

All six findings reproduced on the earlier source before they were repaired.

| Finding | Observed before | Now |
| --- | --- | --- |
| R1 | A waiting world's zero divisor failed the batch when its neighbour was due. | Only the world making the attempt can fail, with the rule, tick and world. One evaluation still serves every world due on a tick. |
| R2 | A full group, cooldown or occupied cell was retried on every tick. | Attempts fall at 5 and 10 for every kind of refusal. |
| R3 | `spawn_count: 0` never replaced anything and `spawn_count: 3` tried three positions. | One replacement tries one random position. A spent limit makes no check or draw. |
| R4 | Rate 10 admitted every attempt without a draw. A float32 draw also admitted a rate of 1e-8 about six times too often. | One float64 draw per gate against `−expm1(−rate)`. |
| R5 | A hook testing for 16,777,216 also matched 16,777,217. | Both counters are exact, fresh and loaded. Passing the int64 maximum fails before either moves. |
| R6 | Four ticks in two abandoned attempts read as one completion. | The summary reports 4/2/0, then 7/2/1 after a restart that finishes. |

An independent review compared about 55,000 world snapshots from 440 random
packs. Each world matched itself alone and in two batch orders, random
streams included. The review found no scheduling defect. It found that the
new reachability check refused an inert rule when an effect removed some
other item, which was corrected with the test gaps it named.

[One integrated test](../../../../tests/test_townlet/integration/test_lifecycle_outcomes.py)
combines replacements, a timed effect that creates objects and an interrupted
job. A world plays identically alone, reordered and reloaded, beside a
neighbour with an invalid value. A run resumed from its save makes the same
choices, payments and weights as an uninterrupted one.

### What changed on purpose

- `vfs_hash` and `resume_gate_hash` move in all 58 shipped packs through
  expression semantics `consumer-snapshot-v3`. `effects_hash` moves in nine and
  `items_appearance_hash`, now including `spawn-attempts-v1`, in six.
- Compiled format 1.101 refuses older artifacts. Checkpoint format 40 keeps its
  shape. The semantics in the checkpoint refuse an older run.
- Three shipped packs declare a periodic schedule: `reference/model_pack`,
  `test/item_profile_rows` and `test/items_smoke`. None relied on an attempt
  between intervals. The six packs with appearance rules kept their positions,
  timers, refusals and random states over 2,000 ticks in three worlds.
- No shipped pack uses a Poisson schedule. Such a pack diverges on the same seed
  from its first admission, because the draw is now float64.
- A bare counter written to a float variable no longer compiles. The refusal says
  to multiply it by 1.0. `2 ** -elapsed_ticks` compiles but fails on the second
  tick, so use a float base.

### What remains uncertain or limited

- A departure restarts the shared deadline. A type that keeps departing faster
  than its schedule is never replaced. This was so before.
- A time window already open at level start holds nothing back, so a refused batch
  there leaves one replacement. A window that opens later keeps the whole batch.
- Reachability assumes that conditions hold and that a list holds any type it
  admits. An empty rule naming fixed cells in a pocket is still refused.
- When several worlds are invalid on one tick the error names the first.
- Float64 CUDA draws were measured on one RTX 4060 Ti with PyTorch 2.15. In four
  million draws, those below one half were odd multiples of 2⁻⁵⁴ and the rest
  multiples of 2⁻⁵². CPU draws are multiples of 2⁻⁵³. Other devices and versions
  were not checked.
- The cost of the added per-step counting was not measured.
- Next-tick retries and several candidates per replacement remain to be authored
  under [I3](../../../../docs/design/worlds.md#authoring-retries-and-placement-candidates).
  The refusal reason and the next deadline are already separate values.

## Risks / Trade-offs

- **Changed seeds and statistics** → Compare the first changed attempt,
  reason, draws and subsequent positions. Unrelated worlds must remain
  bitwise identical with their actions fixed.
- **Hidden capability loss** → Check positive, zero, deferred, scripted
  and command-created cases. Preserve actual candidate and refusal
  accounting. Escalate an uncovered dependency before removing its only path.
- **Repeated work** → Compare sparse and dense due sets at fixed batch
  size. Inspect predicate work, temporary storage and host synchronisation.
  A faster path must retain per-world evidence.

## Migration Plan

1. Identify affected packs and persisted consumers before changing behaviour.
   Account for `items_appearance_hash`, effect/VFS semantics, compiled cache
   identity and resume admission even when declaration text stays fixed.
2. Change affected identities or versions with the repair. Recompile,
   reject stale incompatible artifacts with a specific reason, and update
   examples and author references together. Check whether any recorded or
   checkpoint fields actually change. Preserve original historical totals
   and label missing evidence when exact reconstruction is impossible.
3. Compare fresh, cached and reloaded execution on the corrected revision.
   Keep previous runs reproducible with their matching revision and artifacts.
   Roll back by restoring that matched pair. Never silently resume an old
   trajectory under changed draw, retry or counter semantics.
