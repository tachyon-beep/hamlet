# Tasks

Use the [design](design.md) and [shared boundaries](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#working-on-repairs-4-to-6-in-parallel).
Keep retained counters tied to the actual save. Update affected persisted
formats and readers together and test refusal before mutating run data.

## 1. Explain what training can and did achieve

- [x] 1.1 Tighten compiler feasibility using guaranteed ending bounds and replay cadence. Extend compiler diagnostics with the [499 and 500 cases](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/compiler-gap-analysis.md#one-episode-with-no-learning), an uncertain early ending and flat and recurrent controls. Check that a sample alone never justifies rejection.
- [x] 1.2 Extend launch preflight with the remaining opportunity and limiting factors after overrides and resume. Verify a fresh evaluation, intentional zero-episode inspection, a positive request below the first whole tick and a budget already exhausted at the saved boundary.
- [x] 1.3 Derive one stop reason and attempted and retained counters from the runner and accepted clocks. Verify budgets 1, 5 and 128 yield the [specified counts](specs/training-accounting/spec.md#scenario-a-whole-tick-must-fit) in `test_runner_environment_budget.py`, including warm-up diagnosis and no partial vector tick.
- [x] 1.4 Carry the result through the database, demo, headless worker and checkpoint summaries. Run both launch paths and compare statuses, exit handling and receipts. Verify a no-work result cannot appear as successful training and a shorter run with replay remains identifiable.
- [x] 1.5 Update run, learner and compiler diagnostics guides. Check a saved checkpoint against its own counters after further training and verify attempted work is distinguishable from retained work in repeated launches.

## 2. Diagnose failure and protect recovery

- [x] 2.1 Carry checked source, phase, operand and decision context through VFS and reward exceptions. Exercise the [transaction 63 fault](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#a-bad-reward-on-transaction-63) and a sampled operand. Check the original stack, zero denominator, world, actor, episode, tick and safe save without a second draw.
- [x] 2.2 Explain live mask exhaustion at selection and successor checks. Extend `test_learner_legality.py` with active exclusions, a terminal control and a second independent world. Verify no extra sample, fallback or write and no diagnostic data in the worker’s inputs.
- [x] 2.3 Separate failed attempts from accepted records and progress. Test failure before publication, after a completed batch and during a later vector step. Verify checkpoint, replay, database and recording boundaries, repeatable failure after resume and released writer locks.
- [x] 2.4 Compare uninterrupted training, shutdown at transaction 62, exact resume and a deliberate budget cut at 62. Extend `test_shutdown_discards_open_episode.py` and recording shutdown coverage. Verify the retained 32/8 and 62/15 transitions/updates and the resumed 96/24 state.
- [x] 2.5 Document operator diagnostics, recovery and safe output handling. Follow the guide to identify a bad input and the correct save and confirm a refused launch leaves that save unchanged.

## 3. Pair only comparable trials

- [x] 3.1 Extend evaluation and comparison records with each checkpoint’s verified training evidence, effective seeds, cuts and held-out inputs. Run the documented Dispatch pair and `test_run_comparison.py`. Check reward variation, duplicate refusal and a zero-update comparison.
- [x] 3.2 Add explicit information comparison with an allowlist of publication differences. Compile both exact amount and flag in both packs and change only publication. Confirm the [64 inputs](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#same-transactions-two-different-reports) match in order, each checkpoint loads only under its own contract and differing actions remain allowed.
- [x] 3.3 Vary a write right, physical rule, stop, vision setting, external draw, evaluation horizon and measure individually. Verify no invalid pairing, precise reasons and preservation of separate scores. Keep `test_static_epistemic_checkpoint_identity.py` and `test_held_out_evaluation.py` passing.
- [x] 3.4 Carry eligible samples from 5 into per-side and paired summaries. Test an empty side, missing pairs and repeated plays. Update the comparison and evaluation guides and run their examples, checking training seeds remain distinct from evaluation repeats.

## 4. Disclose transfer differences

- [x] 4.1 Compare verified donor and recipient input, timing, action and learning meanings before installation. Use `configs/test/token_transfer_a/` with the unchanged recipient, doubled energy maximum and discount zero. Verify named before-and-after values even when all tensors fit.
- [x] 4.2 Exercise movement replacing interaction at action 8, mismatched metadata and incompatible full transfer. Run the token contract, transfer CLI and partial transfer tests. Check refusal before mutation and exact lists of inherited, excluded and fresh parameters.
- [x] 4.3 Update the [brain guide](../../../../docs/config-schemas/brain.md) and exercise its supported in-Hamlet transfer path. Check a new recipient’s initial online tensors, counters, updates to inherited weights and exact continuation. Compare donor bytes and state before and after.

## 5. Resolve recurring costs

- [x] 5.1 Compare fully active, early-ending and 63-decision workloads on CPU and CUDA. Measure rows, live decisions, time and peak memory. Remove avoidable material work or explain the measured constraint. Verify identical ordered learning, hidden state and draws on each device.
- [x] 5.2 Separate boundary capture from save publication in the five-episode, 20-transition control. Measure replay copies, bytes and time with the retained columns from 5. Address material copying without mutable snapshots and verify shutdown, resume and sampled history.
- [x] 5.3 Update RUNTIME with verified execution costs, limits and recovery behaviour. Check every reported figure against the same declared work and record the tested devices.

## 6. Integrate the three changes

- [x] 6.1 Exercise the [shared shift and transaction runs](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#working-on-repairs-4-to-6-in-parallel) with 4 and 5. Check the new identities through standalone checkpoint evaluation, comparison, recovery and trainable transfer.
- [x] 6.2 Run the coordinated [local and CUDA checks](../../../../CONTRIBUTING.md#the-local-gate) on the reconciled tree, including determinism, failure and resume. Report the revision, devices and any unchecked path.
