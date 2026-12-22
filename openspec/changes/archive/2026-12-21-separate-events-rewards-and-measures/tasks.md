# Tasks

Use the [design](design.md) and [shared boundaries](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#working-on-repairs-4-to-6-in-parallel).
Change each required declaration with its examples, readers, identity checks
and format versions. Keep the examples ordinary packs without engine privileges.

## 1. Separate facts and stopping

- [x] 1.1 Replace compulsory binary outcomes with checked event and stop declarations. Update the terminal guide and packs. Extend `test_terminal_expression_parity.py` for a named ending without a verdict, an empty set of stops, missing references and explicit rejection of old verdict fields.
- [x] 1.2 Resolve all matches and select the ordered stop on the committed successor. Extend `test_terminal_goal.py` for two competing stops, a report-only fact and a shared draw. Verify world, actor, tick and selected identity after fresh compilation and reload.
- [x] 1.3 Carry closure reasons through completion, bootstrapping and records. Extend `test_episode_accounting.py` and `test_terminal_storage_versions.py` for terminal at the cap, cap alone, budget, shutdown and failure. Check final observation and legal mask use.
- [x] 1.4 Update UAC and the [transaction example](../../../../examples/transaction-alerts/README.md). Verify a fact recorded on turn 500 with stops at 500 and 503, and the unscored 32-turn stream with no terminal.

## 2. Calculate what the selected brain receives

- [x] 2.1 Bind BAC’s authored reward to the effective brain and check it on load. Update drive, brain and learner declarations and references. Verify a changed reward alters the appropriate identities while the same play can still record collapse for both −1 and +1.
- [x] 2.2 Compile explicit ordinary, terminal and novelty eligibility. Extend reward program and recipe tests for all live steps, continuing steps, a selected stop, a rising edge and a constant zero. Verify moving the stop alone preserves the configured turn-500 pay.
- [x] 2.3 Bind the final VFS expression to the realised components and combined amount. Use `test_reward_component_flow.py` and `test_reward_transform_resume.py` to check delivered 3/2/3 and target 3/2/2, zero inactive pay and exactly one novelty calculation and draw per eligible site.
- [x] 2.4 Preserve potential arithmetic and issue an attributable warning when a transform risks invalidating it. Extend `test_potential_shaping.py` for terminal and cap, identity and nonlinear delivery. Verify compile, cache hit and trainer pre-run surface the correct finding.
- [x] 2.5 Keep adjustment and rounding separate in the ledger. Test the −1 adjustment, cancellation and non-finite values hidden by a cap, including a valid guard excluding a bad row. Check the fault reaches 6 with its original site and operands.
- [x] 2.6 Update BAC, the drive guide and its worked recipes. Run `test_drive_recipes.py` and `test_drive_refusals.py` and verify the documented identity and capped formulas through the normal launcher.

## 3. Preserve payments across replay and recovery

- [x] 3.1 Extend replay’s term layout and storage estimates. Replace the total-only expectation in `test_dac_reward_defects.py` with work and rest both paying 1, plus a zero-weight term. Demonstrate the retained inputs yield 2 and 1 after reweighting without running the world again.
- [x] 3.2 Carry aligned evidence through flat and recurrent buffers, uniform and prioritised sampling, eviction and sequence masks. Compare sampled terms, eligibility, realised inputs and original pay before and after a checkpoint round trip in all four combinations.
- [x] 3.3 Validate replay and reward identity before installation. Test missing columns, changed term order or IDs, stale versions and mismatched delivery rules. Confirm refusal preserves the last good checkpoint and accepted run data.
- [x] 3.4 Update replay, checkpoint and learner references with retained fields and estimated cost. Compare retained bytes and sampling, save and restore times as term count and sequence length vary, holding actual training work constant.

## 4. Report the requested measure

- [x] 4.1 Add explicit VFS selection and neutral readings. Update measure declarations and examples. Extend `test_measures.py` for unranked health, opposite perspectives, invalid ranking use and a directed progress measure.
- [x] 4.2 Sample each world at its own boundary, including the last step. Use `test_episode_measures.py` and `test_measured_clock.py` to check 1/2 savers, durations 30 and 10, empty selections, early finishers, interrupted worlds and zero synthetic progress.
- [x] 4.3 Publish one result and ledger through training, database, recording, evaluation and existing viewer fields. Remove inferred success, failure and survival rankings. Check [Schoolyard](../../../../examples/schoolyard/README.md), the bank and Dispatch against their declared questions with Python and viewer tests.
- [x] 4.4 Update the experiment, measurement, evaluation and reporting guides. Validate all packs with `uv run python scripts/validate_compiler_cli.py` and verify the two recovery examples separately, including the old-schema refusal.

## 5. Integrate with world and training changes

- [x] 5.1 Run the [shared decisions](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#working-on-repairs-4-to-6-in-parallel) with 4 and 6. Compare the realised target, stop, original contributions, pay, retained work and sample counts through evaluation and resume, including the failed transaction.
- [x] 5.2 Check the integrated formats and run the [local and CUDA checks](../../../../CONTRIBUTING.md#the-local-gate), Vitest and the viewer build. Identify the tested revision, devices and any untested path.
