# Tasks

## 1. Bind pure reads to the correct state

- [x] 1.1 Add the [restock case](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#which-stock-did-the-rule-read) in the same-tick expression suite. Reproduce the wrong branch on the original revision. Include inline, named and nested forms and a simultaneous-write control.
- [x] 1.2 Admit validated bounds alongside level clock metadata in expression classification. Check 0.8 after an earlier commit, 0.2 on the same phase and 0.8 on the next turn in guards and writes. Verify unbounded inputs still fail at their source.
- [x] 1.3 Exercise a sequential command before and after mutation and a supported spawn predicate. Verify named reads use the consumer’s current state, access and subject. Check two bound item groups with distinct bounds and retain float32 conversion at declared scalar reads.
- [x] 1.4 Split the stale fraction expectation in `test_spatial_expression_variables.py` from stored context-dependent cases. Use `test_wp14_history.py` and `test_random_expressions.py` to preserve saved Booleans, lag, spatial samples, sampled products, shared rates and unavailable tick-sample refusals.
- [x] 1.5 Update the phase guidance in `docs/config-schemas/variables.md` and the VFS design reference. Verify the two-phase examples through fresh compilation and an artifact round trip. Version any affected identity or persisted contract in the implementing commit and test stale-product refusal.

## 2. Bound the cost of expression reuse

- [x] 2.1 Instrument one rule in a test with a live input and four and eight doublings. Verify the original 15 and 255 addition counts are attributable to evaluation of that rule, excluding compilation and profile publication.
- [x] 2.2 Bind shared pure nodes and constants once per plan and scope temporary results to a valid evaluation. Check live inputs of 1 and 2 in separate worlds, an eight-addition upper bound at depth eight and linear growth at the next depth.
- [x] 2.3 Reconstruct equivalent sharing on load. Verify the same results and work bounds fresh, cached and reloaded. Retain logical depth, cycle, missing-product and invalid-binding refusals in the compiled artifact tests.
- [x] 2.4 Keep typed values and invalid-row markers together. Test two uses of a quotient within one rule after one row reaches zero. Vary guard order, active rows and subjects. Check that an independently evaluated invalid live profile still fails.
- [x] 2.5 Preserve eager branches and sampler boundaries. Verify the next draw and count after a discarded branch and a shared condition, with the same inputs and seed before and after reuse.
- [x] 2.6 Document the reuse boundary and run matched evaluations of shared and simple formulas. Check evaluator visits, representative runtime and peak storage separately. Explain a material regression before accepting a plan.

## 3. Check masking and receiving contracts

- [x] 3.1 Exercise clear and foggy reports for 0, 2, 5, 8 and 9. Verify the authorised observations after reload, unchanged source values and refusal of unauthorised reads.
- [x] 3.2 Compare editable sparse membership against comparisons and lookup using widely separated integer codes in two settings. Vary the largest code independently of set size. Record author repetition, storage and work per row in the implementation review. Identify the smallest missing operation if no practical composition survives.
- [x] 3.3 Verify a literal invalid index is rejected at compilation and a dynamic invalid index stops at the selected use with field, source, world, value and stack. Test valid guards and finished rows using the domain and gather/scatter suites. Update the expression reference and verify its examples.
- [x] 3.4 Regenerate the expression function table if its source changes. Check that the generated reference and the executable masking examples agree.

## 4. Check the complete evaluation path

See the [combined review](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/first-three-repairs.md#vfs)
for the work, storage and sparse membership measurements.

- [x] 4.1 Run `uv run pytest tests/test_townlet/unit/vfs tests/test_townlet/unit/world/expression tests/test_townlet/integration/test_determinism.py`. Recheck named reads with saved draws under equivalent declared order after integrating concurrent compiler or RNG edits.
- [x] 4.2 Run the [local gate](../../../../CONTRIBUTING.md#the-local-gate) and relevant CUDA checks on the final implementation tree. Report the tested revision, device, any shared format adjustments and outstanding limitations.
