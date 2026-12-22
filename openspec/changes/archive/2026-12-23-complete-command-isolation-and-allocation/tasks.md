# Tasks

Begin with group 1. Groups 2 and 3 settle the landing branch. Groups 4–8
add the evidence for each repair and can proceed in parallel once group 1
is done. Group 9 closes the change. Run commands from the repository root
with the dev and recording extras installed. Do not edit a test listed in
group 1 until its cause is recorded in [the design](design.md#triage-of-the-nine-failing-tests).

## 1. Diagnose the suspected cross-world defect

- [x] 1.1 Reproduce `uv run pytest --no-cov tests/test_townlet/unit/effects/test_command_preflight_selection.py::test_loop_selection_sees_earlier_compound_sibling_write`. Record the value branch 2 read for `selector` in each world, how [the executor](../../../../src/townlet/effects/executor.py) turned it into an agent row and where [the context](../../../../src/townlet/effects/context.py#L259) refused it. Confirm or reject the hypothesis in the design.
- [x] 1.2 Write a pack-level case in which an authored `for_each` derives its elements from a world-local value. Run it in two worlds with each world's value set so that a global interpretation would cross worlds. Record whether any authored program can reach the refusal.
- [x] 1.3 If 1.1 or 1.2 shows an executor defect, fix it so that each world's loop resolves only its own rows, and keep the refusal as a guard. Otherwise replace the test with one that asserts the [approved snapshot](specs/independent-branches/spec.md#requirement-branches-read-the-groups-entry-values): branch 2 sees the entry value, chooses a valid row in its own world, and the same commands in an ordinary list see the write. Record the outcome in the design's open question.
- [x] 1.4 Apply John's [first ruling](../../../../docs/architecture/OPEN_QUESTIONS.md#agent-rows-in-loops). Refuse an agent row expression in `for_each` unless it provably names the world's own agent or null, at the loop's location, on compilation and load, enabled or not. Keep the runtime guard and its test.
- [x] 1.5 Apply his second ruling. A loop over a null `agent_ref` visits nobody and the program continues. Cover two worlds with only one reference bound. Update the [`for_each` reference](../../../../docs/config-schemas/effects.md#for_each-command).

## 2. Resolve the stale and unclear failures

- [x] 2.1 In `test_per_agent_command_semantics.py`, give the stand-in scheduler a `charge` that records its calls, or use the real scheduler. Keep the mask assertions. Assert that scheduling and delivery each charged work in world 1.
- [x] 2.2 In `test_vtc_affordance_occupancy.py`, declare a slot axis of width 2 for `slot_owner` and keep the expected fill. Add a companion case asserting that the scalar declaration is refused with a located diagnostic.
- [x] 2.3 For the three action cases in `test_write_target_edge_cases.py`, find which line the diagnostic now names and which code produced it. If 1e418bd moved the anchor deliberately to the write's own entry, update the expected needle and note the change in [the actions reference](../../../../docs/config-schemas/enabled_actions.md). Otherwise restore the location to the target line.
- [x] 2.4 In `test_command_codec.py`, add `parallel_reads` to the fields rebuilt on load. Add a case in which a stored command supplies `parallel_reads` and decoding refuses it, as it refuses `draw_sites`.

## 3. Re-record identities and clear the gate

- [x] 3.1 Reconcile the [identity discrepancy](design.md#triage-of-the-nine-failing-tests). Compile one shipped pack that uses `parallel` with a sibling read, if any exists, and one that does not, at `027b471b57b` and at the change's head. Report which stamp fields move for each. If expression, action or transition identities omit the new semantics, fix the hash inputs before 3.2.
- [x] 3.2 Update `test_engine_versions_are_the_recorded_ones` to compiled format 1.99. Re-record again after group 4 lands, since the declared limits change every identity. Regenerate the stamp and pack digests in `test_shipped_pack_identities.py` with the procedure its failure message gives, and list in the commit message which fields and packs moved and why.
- [x] 3.3 Run `uv run black src tests scripts` and confirm only `src/townlet/vfs/vtc.py` changes. Annotate `chain` in [the scheduler](../../../../src/townlet/effects/scheduler.py#L112) as a list of strings. Confirm `uv run mypy src/townlet --show-error-codes` reports no errors.

## 4. Bound same-tick work under declared limits

- [x] 4.1 Add the required execution limits to the declaration schema and config DTOs: work per world and tick, pending entries per world, longest delay and cascade depth. Use an `execution_limits` mapping in `effects.yaml` beside `max_active_effects` unless the existing declaration layout gives a stronger home, and record the choice in the design. Require it whenever the pack has any command program. Refuse missing, zero, negative and fractional values at the declaration. Bump the declaration schema version and update the version test.
- [x] 4.2 Replace `MAX_WORK_PER_WORLD_TICK`, `MAX_SCHEDULED_ITEMS`, `MAX_DELAY_TICKS` and `MAX_CASCADE_DEPTH` in [the scheduler](../../../../src/townlet/effects/scheduler.py) and [the executor](../../../../src/townlet/effects/executor.py) with the compiled values, threaded per level. Keep no engine fallback. Where the engine has a genuine maximum, state it and its reason in the diagnostic and the reference.
- [x] 4.3 Show each effective limit and its declaration site in the compiled level, `python -m townlet.universe validate` inspection and the pre-run report. Include each value in the compiled identity, the resume gate and the comparison inputs. Assert that two packs differing only in one limit have different identities, refuse cross-resume and report the changed limit in a comparison.
- [x] 4.4 Declare the current values (100,000, 10,000, 1,000 and 10) in every shipped pack, example and test fixture with command programs. Assert their simulated outcomes are unchanged. Document the field, the starting values and the diagnostics in [the effects reference](../../../../docs/config-schemas/effects.md#delayed-work) and the [VFS architecture](../../../../docs/architecture/VFS.md).
- [x] 4.5 Declare the starting values in the starters authors build from: the [reference packs](../../../../configs/reference/README.md), the [default curriculum](../../../../configs/default_curriculum/), the [Schoolyard](../../../../examples/schoolyard/README.md) and [transaction alerts](../../../../examples/transaction-alerts/README.md) examples, the [collections example](../../../../examples/collections/README.md) and a copyable `execution_limits` snippet in [the effects reference](../../../../docs/config-schemas/effects.md). Mark each with a comment that names them as starting values the author may change. Add a test that every designated starter compiles and declares all four limits with the documented values, and that the missing-limit diagnostic links to the snippet. Add no fallback in the engine.
- [x] 4.6 Add compiler cases in [spawn-cycle validation](../../../../src/townlet/universe/validation/spawn_cycles.py) tests for a merge effect whose interrupt hook reapplies itself at delay zero, a spawn cycle through a removal hook and a guarded cycle. Require refusal with every hook on the path for the first two, success for the third, and the same results when loading the compiled artifact.
- [x] 4.7 Add a runtime case with one pending job that schedules its successor each time it runs and a declared work limit of 1,000. Assert the step fails at that limit while the pending count never exceeds one, and that the error names the world, tick, scheduling chain and the limit's declaration site. Raise the declared limit to 5,000 and assert the chain runs past the same tick.
- [x] 4.8 In the same case, assert that the replay buffer, recorder and checkpoint store receive nothing from the failed tick. Run the ordinary world alone and beside the exhausting world, and assert its charged work and outcome are identical.
- [x] 4.9 Assert that cancelled deliveries and reapplications are charged against the declared limit.
## 5. Validate slot claims

- [x] 5.1 Add pack-level compiler cases for a scalar target, a reference target, a payload wider than the slots and counts that are missing, fractional, negative or larger than the width. Require each refusal at the authored write's location.
- [x] 5.2 Repeat 5.1 for an action that no level enables. Add a zero-count claim and assert the target is unchanged.
- [x] 5.3 Edit a compiled artifact so that a claim's count exceeds its width and assert that loading refuses it with the compiler's diagnostic. Permute persistent world rows on resume and assert numeric slot values are unchanged while typed references follow their agents.

## 6. Isolate parallel branches

- [x] 6.1 Add the x ← 1, y ← x pair in both branch orders and as an ordinary list. Assert y is 0, 0 and 1.
- [x] 6.2 Repeat the read through an immediate effect hook, a spawn hook, a replacement's interrupt hook and a nested group. Assert each branch reads the group's entry value and the nested group reads its own entry.
- [x] 6.3 Add direct, nested and indirect write collisions, including competing admissions to one allocator. Require refusal naming both paths. Add an explicit resolution after the group and assert it compiles and selects the same result in both orders.
- [x] 6.4 Assert that read sets are rebuilt on load, that an artifact supplying them is refused, and that resuming from a pre-1.99 artifact is refused with the changed semantics named.
- [x] 6.5 Search shipped packs and examples for `parallel` groups whose branches read a sibling's target. List them in the design and confirm each still produces the intended result or record the change in behaviour.

## 7. Order delayed delivery

- [x] 7.1 Add a `parallel` group in which one branch changes a delay's input and another schedules the delay. Assert the due tick uses the entry value in both orders.
- [x] 7.2 Assert a zero-delay assignment follows the immediate one whatever the declaration order, two jobs due together run in enqueue order and new zero-delay children follow ready siblings.
- [x] 7.3 Interrupt an effect with pending work and assert the work is skipped at delivery, charged and never redirected to a new occupant of the same row.
- [x] 7.4 End an episode with three pending jobs, one cancelled. Resume from its checkpoint and assert the next episode matches the uninterrupted run. Copy a running world that holds the same queue and assert both deliver the remaining jobs on the same ticks and in the same order.

## 8. Allocate typed places

- [x] 8.1 Build a pack from [the two-place example](../../../../docs/config-schemas/enabled_actions.md#selecting-a-place-once). Run reserve, reserve, reserve, release A and reserve. Assert selections 0, 1, 2 and 0, `granted` values and that RELEASE_A leaves `holder_b` alone. Repeat after reload.
- [x] 8.2 Edit declarations only to reverse the search order, refuse repeat requests and set `open_places` to 1. Assert each policy's selections and that storage width is unchanged.
- [x] 8.3 Run two worlds whose workers each hold a place. Resume with persistent world rows permuted and assert each place follows its own worker and the next request matches the uninterrupted run.
- [x] 8.4 Assert that writes through `source_affordance` change only the bound row and that binding confers no movement or interaction. Keep the existing numeric `capacity_claim` cases passing with a declared slot axis.

## 9. Close against evidence

- [x] 9.1 Run the [local gate](../../../../CONTRIBUTING.md#the-local-gate) in full on CPU with all extras. Record the revision, device, counts and any skipped CUDA cases. Run the CUDA checks on hardware where available and record the result separately.
- [x] 9.2 Update the [remediation plan's source status](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#five-approved-repairs) and the [design](design.md) with what the evidence established, what was corrected and what remains uncertain. Keep any defect from 1.1 visible in that record.
