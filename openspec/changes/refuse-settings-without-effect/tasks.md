# Tasks

## 1. Sampling

- [ ] 1.1 Put the distribution table in one module and use it in the schema, the compiler and the executor. Verify that `test_sample_command.py` passes unchanged for valid commands.
- [ ] 1.2 Refuse extra names and out-of-domain literals. Verify with a test per distribution, including the eight cases in the gap analysis.
- [ ] 1.3 Stop on a live out-of-domain parameter or a draw that is not finite, and remove the 1e-8 floor on the exponential rate. Keep the floor on the random number itself, or a draw of exactly 0 becomes infinite. Verify that the target and the draw position are unchanged after the error.
- [ ] 1.4 Add the table of distributions, parameters, ranges and targets to `docs/config-schemas/effects.md`. Verify that a test compiles its examples.

## 2. Clock and claims

- [ ] 2.1 Refuse the clock mismatch beside the existing vision check in `universe/validation/semantics.py`. Verify that every shipped pack still compiles.
- [ ] 2.2 Refuse `clamp` on `claim_if_free` and add the empty-slot warning. Verify with slots that start at 0 and at -1.
- [ ] 2.3 Define an empty slot in VFS §6.4 and `enabled_actions.md`. Verify that the documentation tests pass.

## 3. Refusals and names

- [ ] 3.1 Register the fraction code. Verify with a test that every literal diagnostic code in `src` is registered.
- [ ] 3.2 Remove `experiment_name` from the declaration, the packs, the migration tool and the references. Verify that `validate_compiler_cli.py` passes and that an old pack gets a refusal naming the field.
