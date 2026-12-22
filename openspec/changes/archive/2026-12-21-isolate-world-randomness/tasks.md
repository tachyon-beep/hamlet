# Tasks

## 1. Isolate policy draws by world

- [x] 1.1 Add the [extra-tick regression](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#one-more-tick-in-another-world) using the existing terminal goal fixture. Confirm identical opening inputs in the unaffected world and reproduce differing scores with Monte Carlo dropout before the fix.
- [x] 1.2 Carry effective evaluation seed, world ID, accepted sequence and eligible dropout selection count through checkpoint play and evaluation. Verify repeated sampling varies reproducibly, inactive rows consume nothing and read-only inspection leaves counters unchanged.
- [x] 1.3 Generate batched masks for the encoder, head and each recurrent boundary. Extend `test_serving_modes.py` with a shared dropout module used at two boundaries. Compare masks, score tensors, actions and hidden state by world after a row permutation and after the extra tick.
- [x] 1.4 Check disabled dropout, greedy decisions, per-tick epsilon draws, native training dropout and target evaluation. Verify ambient random state and frozen checkpoint bytes stay unchanged by isolated evaluation. Document the seed and sampling semantics in the evaluation guide.

## 2. Separate command sites within each world

- [x] 2.1 Extend `test_command_streams_without_effects.py` with a spare ROLL draw. Reproduce the shift in the next BED draw and confirm the other world is already isolated. Check direct samples and expressions separately.
- [x] 2.2 Bind stable owners, hooks, command sites, operands and local invocation identities during lowering and reconstruction. Verify renamed files and an unrelated inserted command preserve retained draws. Check repeated invocations and distinct bound subjects do not alias.
- [x] 2.3 Route direct samples, parameters and expression calls through the scoped command draws. Run the ROLL control, nested branches, item and affordance commands with and without effects. Compare draw values and counts, including a named sample read twice.
- [x] 2.4 Preserve the right owner and evaluation tick for delayed work, duration expressions and effect lifecycle callbacks. Exercise `test_delayed_commands_without_effects.py`, timing tests and slot reuse with another independent draw active.
- [x] 2.5 Update the command and randomness references with the actual identity inputs, shared-sequence rules and the spare-sample example. Verify the documented control preserves both worlds’ BED results.

## 3. Preserve rollback and continuation

- [x] 3.1 Extend admission snapshots to cover any new state. Refuse a spawn after it draws, then retry. Compare generator membership, state and the next sample against a control that never attempted the refused operation.
- [x] 3.2 Record the revised stochastic versions and effective seed provenance in the affected contracts. Bump any changed persisted formats in the same commits. Verify wrong world binding, stale versions and missing state fail before installation without changing the accepted save.
- [x] 3.3 Preserve live native RNG custody and boundary reconstruction. Compare resumed and uninterrupted activity, subsequent choices, updates and learning state using the native RNG, replay custody and shutdown regression suites. Update the runtime and run references with the tested save boundary.
- [x] 3.4 Exercise private and shared curiosity with a shared learner. Verify changing one lane leaves the other’s simulation and private draws unchanged with shared inputs fixed, while the intended shared update still reaches the policy.

## 4. Check both sampling paths together

See the [combined review](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/first-three-repairs.md#randomness)
for the isolation boundary, device timings and verified formats.

- [x] 4.1 Run the integrated evaluation and command controls on CPU and CUDA separately, including recurrent and flat networks. Compare ordered per-world results within each device and measure batched selection cost at fixed live work.
- [x] 4.2 Run `uv run pytest tests/test_townlet/integration/test_determinism.py tests/test_townlet/regressions/bac/test_serving_modes.py tests/test_townlet/unit/environment/test_command_streams_without_effects.py` and the [local and CUDA gates](../../../../CONTRIBUTING.md#the-local-gate). Record revision, device coverage and any unverified path.
- [x] 4.3 After reconciling shared format changes on the latest base, repeat the checkpoint, rename and saved-rate controls. Verify no source path, row position or rebuilt expression index affects an independent draw.
