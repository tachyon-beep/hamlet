# Design

## Context

The [proposal](proposal.md) follows the [five approved repairs](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#five-approved-repairs)
and the [architecture decision](../../../../docs/architecture/OPEN_QUESTIONS.md#independent-branches-and-bounded-allocation)
of 21 December 2026. Commit `1e418bd1d2b` contains the source. The
remediation plan then marked it **source status, pending execution checks**.
The [results](#what-the-evidence-established) below replace that status.

On 21 December 2026 the full suite ran on CPU at `1e418bd1d2b` with the
dev and recording extras from `uv.lock`. CUDA was unavailable, so about
320 GPU cases were skipped. The nine failures below all pass at the parent,
`027b471b57b`, with the same environment. Repairs 1–6 passed and were
archived in `69b3ae6e122`.

## Goals / Non-Goals

Establish the approved behaviour with execution evidence, keep earlier
repairs intact and leave the landing branch green on CPU. Correct real
defects in the five repairs where the evidence shows them.

R1–R6, training controls, shared actors, library templates and new
selection syntax stay out of scope. The numeric `capacity_claim` route
remains until typed composition replaces every capability it serves.

## Decisions

### Triage of the nine failing tests

| Test | Cause at `1e418bd1d2b` | Classification |
| --- | --- | --- |
| `test_loop_selection_sees_earlier_compound_sibling_write`, replaced by [two tests](../../../../tests/test_townlet/unit/effects/test_command_preflight_selection.py) | Branch 2 in world 1 reads the entry value 0. The loop takes that number as batch row 0, which is world 0, and the guard refuses it. | **Diagnosed 22 December 2026.** Snapshot and guard are correct. The test expects the retired sequential reading. See [the cross-world loop](#the-cross-world-loop). |
| [`test_delay_under_a_partial_mask_carries_the_mask_to_the_delayed_block`](../../../../tests/test_townlet/unit/effects/test_per_agent_command_semantics.py#L241) | The executor now charges the work budget through `scheduler.charge`. The test's stand-in scheduler has no `charge`. | Stale test. |
| [`test_vtc_affordance_capacity_claim_fills_first_free_slots_without_overallocating`](../../../../tests/test_townlet/unit/vfs/test_vtc_affordance_occupancy.py#L89) | The fixture declares a scalar target and supplies its own two-slot tensor. P1 now refuses a claim on a scalar. | Stale test. |
| [`test_clamp_on_a_bool_or_reference_target_refuses_at_compile`](../../../../tests/test_townlet/unit/vfs/test_write_target_edge_cases.py#L328) (three action cases) | `1e418bd` passes the expression's source line to every type refusal of an action write. A clamp or composition refusal then points at `expression:` although the expression is not at fault. Rule cases are unaffected. | **Regression.** Restore the write's own entry, which sibling refusals still use. |
| [`test_command_transport_excludes_only_rebuilt_expression_trees_and_draw_addresses`](../../../../tests/test_townlet/unit/universe/test_command_codec.py#L12) | The codec now leaves `parallel_reads` off the wire, as the schema intends. The test does not list it among rebuilt fields. | Stale test. |
| [`test_engine_versions_are_the_recorded_ones`](../../../../tests/test_townlet/unit/universe/test_shipped_pack_identities.py#L222) | The compiled format moved from 1.98 to 1.99. | Stale record. |
| [`test_every_shipped_pack_keeps_its_stamped_identities`](../../../../tests/test_townlet/unit/universe/test_shipped_pack_identities.py) | All 58 pack digests moved. Three stamp fields moved: `compiled_schema_version`, `resume_gate_hash` and `vfs_hash`. | Stale record, with a discrepancy to reconcile. |

#### The cross-world loop

Reproduced at `64998eaee07` on CPU. `selector` is a global, one value per
world, and 0 in both on entry. Branch 1 writes 1 in world 1. Branch 2
reads the entry value 0, as the approved snapshot requires.
[`_for_each_contexts`](../../../../src/townlet/effects/executor.py#L626)
casts the number to an integer and uses it as an agent row of the whole
batch. Row 0 is world 0's agent, so [the guard](../../../../src/townlet/effects/context.py#L252)
refuses it. The hypothesis is confirmed.

An authored program can reach the same refusal. These custom actions ran
from compiled packs, with one agent per world.

| `for_each` source | Result |
| --- | --- |
| The literal `0`, or a member holding 0 in every world | Runs in a batch of one. In a batch of two or three it stops when world 1 executes the loop. |
| A member holding each world's own batch row | Runs in both worlds. |
| A member holding the other world's row | Stops the run at world 0. |
| The literal `0.7` | Runs as row 0. The fraction is dropped silently. |
| An `agent_ref` bound with `agent_id` | Runs in both worlds. |
| A null `agent_ref` | Stops the run and names agent -1 in world -1. Testing `is_null` first avoids it. |

No case read or wrote another world's state. The executor selects the row
it is given and the guard holds, so this is not an executor defect. The
gap is in the language. The compiler requires a [provably world-local](../../../../src/townlet/world/expression/proofs.py#L184)
expression when a transition writes a reference, but accepts any number
as a loop's agent row. The same pack can therefore run or stop depending
on how many worlds share the batch. No shipped pack or example uses an
agent row expression as a loop source.

Keep the runtime refusal and replace the stale test with the approved
snapshot. On 22 December 2026 John [ruled](../../../../docs/architecture/OPEN_QUESTIONS.md#agent-rows-in-loops)
that the compiler refuses an agent row it cannot prove local, and that a
loop over a null `agent_ref` visits nobody. The table above records the
behaviour before that ruling. The runtime guard stays.

A tenth test, `test_worked_two_room_pack_records_and_serves`, failed only because the recording extra was missing and passes with it.

**The identity discrepancy.** Resolved on 22 December 2026 by compiling
the same packs at `027b471b57b` and after `1e418bd`. No hash omits the new
semantics.

| Pack | Stamps that move |
| --- | --- |
| `default_curriculum`, and authored `parallel` packs with and without a sibling read | `compiled_schema_version`, `vfs_hash`, `resume_gate_hash` |
| Authored packs with `capacity_claim` or `claim_if_free` | Those three, `actions_hash`, `action_schema_hash` and `transition_graph_hash` |

`expression_schema_hash` does move. It carries the expression semantics
version and is stored inside `vfs_hash`, so it is not a stamp of its own.
The action and transition hashes move only for writes bound to a source
affordance. No shipped pack or example declares a `parallel` group, a claim
or a source affordance, which is why the shipped stamps never showed them.
The `vfs_hash` and resume gate cover the changed `parallel` meaning on
resume. Metadata written by the old tree was refused on `vfs_hash`.

### Evidence for the five repairs

Each repair gets tests that would have failed at `027b471b57b` or that
exercise a path the parent lacked. Use the scenarios in this change's
specs. Prefer packs and compiled programs over hand-built tensors, which
exercise only an operation. Compare fresh compilation, reload and world
order where a scenario names them.

### Declared execution limits

**Ruled by John, 21 December 2026.** The limits that can stop command
execution are experiment settings, not engine constants. A limit that
cannot be removed, because an authored loop may never end, must still be
visible, changeable and recorded with the result. Four values are in
scope: work per world and tick (100,000 at `1e418bd1d2b`), pending entries
per world (10,000), longest delay (1,000 ticks) and cascade depth (10).

**Strict core, values in starters. Ruled by John, 21 December 2026.**
Hamlet declarations carry no implicit defaults, as with
`max_active_effects`. An omitted limit is a compile error and the engine
has no fallback. The values above are the documented starting point.
[Starters](../../../../docs/architecture/PRIMITIVES.md#4-templates-target-not-built),
the complete working configurations authors build from, declare them.
An author who starts from one inherits them as ordinary declarations in
their own pack. The shipped packs, examples and fixtures declare them
too, so existing results are unchanged.

No starter library exists yet. Until `std/starter/*` is built, the
starters are the packs the README and reference guides tell authors to
start from, and the copyable snippet in the effects reference. A starter
in the library must declare the same values.

**Where they live.** `effects.execution_limits` holds
`max_work_per_world_tick`, `max_pending_per_world`, `max_delay_ticks` and
`max_cascade_depth`, beside `max_active_effects`. The `effects`
declaration covers the pack, already governs the shared scheduler and
already gates resume, held-out worlds and comparison, so the limits need
no identity of their own. A pack with commands and no effects declares an
empty catalogue. A pack without any command may omit the limits.

**What the engine cannot honour.** Every limit is at most 2^64 - 1, the
widest integer an artifact stores. An immediate hook runs inside the
command that caused it, so Python's call stack also bounds cascade depth.
The compiler works out that ceiling from the pack's own nesting, 100 for
a direct spawn and 61 inside one block, and refuses a larger value.

**Templates and limits. Ruled by John, 22 December 2026.** A
[template](../../../../docs/architecture/PRIMITIVES.md#4-templates-target-not-built)
may carry defaults for its own settings, such as 24 hours in a day in
`std/time`, because they show in the compiled pack before the run. A
template never sets an execution limit. Only the pack or its starter can.
A limit covers the whole world, so two templates could otherwise bring
different values and importing a library would change the experiment's
own settings. Templates are not built yet, so the check belongs with
template expansion and is not part of this change.

The compiled level, inspection and pre-run report show each effective value
with its declaration site. Each value enters the compiled identity, the
resume gate and the comparison inputs, because a different limit can turn
a completed run into a failed one.

The proposed home is a required `execution_limits` mapping in
`effects.yaml`, beside `max_active_effects`, required whenever the pack has
any command program. Task 4.1 confirms or moves it before implementation.
The declaration schema version moves with this field under the existing
ruling that sound technical schema changes are pre-approved.

Any engine maximum must be stated with its reason in the diagnostic and the
reference. A fixed constant alone does not justify refusing a value, as
the [exit costs](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#costs-that-affect-exit) require.
### What the evidence established

**CPU gate at `ee1a4707273`, 22 December 2026.** Python 3.14.10 with the dev
and recording extras: 16,679 passed, 326 skipped and none failed. Ruff,
Black, mypy, the no-defaults lint, the function table and pack validation
were clean. The baseline had 16,411 passed, 9 failed and the same 326 skipped.

**CUDA checks at the same revision.** One process on one 16 GB card shared
with another program: 2,273 passed, 8 skipped and none failed. The skipped
cases in `test_replay_cuda_activation.py` need two visible cards and were
not run. Performance tests were not run on either device.

**Corrected in `1e418bd1d2b`.**

- Type and claim refusals of an action write pointed at its expression
  instead of the write.
- Loading an artifact with a refused transition write gave no code or line.
- Listing `parallel` branches in another order swapped equal random draws,
  and an item in a reused row could be mistaken for the one that left.
- Work cancelled before its due tick was never charged.
- Resume refusals did not name the changed expression semantics. Checkpoints
  now record them in format 40.
- Spawn-cycle validation did not follow `interrupt_effect`.
- A deep cascade could end in Python's `RecursionError`.
- A failure's command chain named ticks without files or lines.

**The defect suspected in 1.1.** The executor never crossed worlds. The
[loop language](#the-cross-world-loop) let a number name an agent of the whole
batch, and John's two rulings closed that gap.

**What remains uncertain or limited.**

- Checkpoints exist only between episodes, so no save can hold pending work.
  The delivery spec was reworded to say so.
- Two sibling `delay` branches may write one variable. The blocks run in
  enqueue order, so the last one listed wins.
- A constant delay longer than `max_delay_ticks` is refused when it is
  scheduled, not on compilation.
- Cycle analysis ignores capacity refusals, so it can refuse a cycle that a
  full budget would have stopped.
- An artifact refusal names the expected expression semantics but not the
  recorded ones, which the artifact does not store.

## Risks / Trade-offs

- Snapshot semantics can change outcomes in existing packs that relied
  on sibling order. Search shipped packs and examples for `parallel`
  groups whose branches read a sibling's target, and list them. The search
  found one, the exchange in the [effects reference](../../../../docs/config-schemas/effects.md#independent-branches),
  which now runs as a test.
- A broader conflict analysis can refuse packs that previously ran.
  Each refusal must name both paths so the author can resolve it.
- Recording new digests without understanding what moved would hide
  an identity defect.
- Requiring the limits breaks every external pack with command programs
  until it declares them. The diagnostic must name the missing setting and
  the documented starting values.

## Migration Plan

Packs with command programs add the execution limits with the documented
starting values. Compiled format 1.100 refuses older artifacts and
checkpoint format 40 refuses older checkpoints. Expression semantics
`consumer-snapshot-v2` refuses older continuations and comparisons.
Rebuild shipped packs and re-record their identities in one commit with
a message that states what moved and why. Keep the previous revision for
rollback.

## Open Questions

None. Both `for_each` questions were [ruled](../../../../docs/architecture/OPEN_QUESTIONS.md#agent-rows-in-loops) on 22 December 2026.
