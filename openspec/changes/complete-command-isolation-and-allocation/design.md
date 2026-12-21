# Design

## Context

The [proposal](proposal.md) follows the [five approved repairs](../../recovery/vfs-remediation.md#five-approved-repairs)
and the [architecture decision](../../../docs/architecture/OPEN_QUESTIONS.md#independent-branches-and-bounded-allocation)
of 21 December 2026. Commit `1e418bd1d2b` contains the source. The
remediation plan marks it **source status, pending execution checks**.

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
| [`test_loop_selection_sees_earlier_compound_sibling_write`](../../../tests/test_townlet/unit/effects/test_command_preflight_selection.py#L85) | A `for_each` in world 1 is handed agent 0, which lives in world 0, and the executor refuses it. | **Suspected defect.** Diagnose before any test edit. |
| [`test_delay_under_a_partial_mask_carries_the_mask_to_the_delayed_block`](../../../tests/test_townlet/unit/effects/test_per_agent_command_semantics.py#L241) | The executor now charges the work budget through `scheduler.charge`. The test's stand-in scheduler has no `charge`. | Stale test. |
| [`test_vtc_affordance_capacity_claim_fills_first_free_slots_without_overallocating`](../../../tests/test_townlet/unit/vfs/test_vtc_affordance_occupancy.py#L89) | The fixture declares a scalar target and supplies its own two-slot tensor. P1 now refuses a claim on a scalar. | Stale test. |
| [`test_clamp_on_a_bool_or_reference_target_refuses_at_compile`](../../../tests/test_townlet/unit/vfs/test_write_runtime_repair_r2.py#L328) (three action cases) | The refusal now points one line below the target's `variable_id` line. Rule cases are unaffected. | Needs a check. The anchor may have moved deliberately or regressed. |
| [`test_command_transport_excludes_only_rebuilt_expression_trees_and_draw_addresses`](../../../tests/test_townlet/unit/universe/test_command_codec.py#L12) | The codec now leaves `parallel_reads` off the wire, as the schema intends. The test does not list it among rebuilt fields. | Stale test. |
| [`test_engine_versions_are_the_recorded_ones`](../../../tests/test_townlet/unit/universe/test_shipped_pack_identities.py#L222) | The compiled format moved from 1.98 to 1.99. | Stale record. |
| [`test_every_shipped_pack_keeps_its_stamped_identities`](../../../tests/test_townlet/unit/universe/test_shipped_pack_identities.py) | All 58 pack digests moved. Three stamp fields moved: `compiled_schema_version`, `resume_gate_hash` and `vfs_hash`. | Stale record, with a discrepancy to reconcile. |

**The cross-world loop.** The test was written for the old sequential
reading. Branch 1 sets a global `selector` to 1 and branch 2 loops over
`selector`. Under the approved snapshot, branch 2 in world 1 reads the
entry value 0. The leading hypothesis is that the loop then treats 0 as
a global agent row, which is world 0. If so, the snapshot is correct
and the refusal is the world guard working, but a world-local loop
should never be able to name another world's row from its own data.
Confirm which value the loop read, how it became a row and whether any
authored program could reach the guard the same way. Only then decide
between an executor fix and a replacement test.

A tenth test, `test_worked_two_room_pack_records_and_serves`, failed only because the recording extra was missing and passes with it.

**The identity discrepancy.** The commit message says the change affects
`expression_schema_hash`, `action_schema_hash` and `transition_graph_hash`
as well. The shipped packs show no movement in those three. Either no
shipped pack exercises the affected features or the hashes omit the new
semantics. Establish which before re-recording.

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
[Starters](../../../docs/architecture/PRIMITIVES.md#4-templates-target-not-built),
the complete working configurations authors build from, declare them.
An author who starts from one inherits them as ordinary declarations in
their own pack. The shipped packs, examples and fixtures declare them
too, so existing results are unchanged.

No starter library exists yet. Until `std/starter/*` is built, the
starters are the packs the README and reference guides tell authors to
start from, and the copyable snippet in the effects reference. A starter
in the library must declare the same values.

**Templates and limits. Ruled by John, 22 December 2026.** A
[template](../../../docs/architecture/PRIMITIVES.md#4-templates-target-not-built)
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
the [exit costs](../../recovery/recovery-exit.md#costs-that-affect-exit) require.
## Risks / Trade-offs

- Snapshot semantics can change outcomes in existing packs that relied
  on sibling order. Search shipped packs and examples for `parallel`
  groups whose branches read a sibling's target, and list them.
- A broader conflict analysis can refuse packs that previously ran.
  Each refusal must name both paths so the author can resolve it.
- Recording new digests without understanding what moved would hide
  an identity defect.
- Requiring the limits breaks every external pack with command programs
  until it declares them. The diagnostic must name the missing setting and
  the documented starting values.

## Migration Plan

Packs with command programs add the execution limits with the documented
starting values. Compiled format 1.99 refuses older artifacts. Expression semantics
`consumer-snapshot-v2` refuses older continuations and comparisons.
Rebuild shipped packs and re-record their identities in one commit with
a message that states what moved and why. Keep the previous revision for
rollback.

## Open Questions

- Should a `for_each` over a world-local collection be able to produce a
  row outside its world at all, or should that be refused on compilation?
  The diagnosis in task 1.1 decides whether this needs a ruling.
