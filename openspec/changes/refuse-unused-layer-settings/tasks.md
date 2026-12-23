# Tasks

## 1. Schema

- [ ] 1.1 Express an empty and a filled stack as two shapes for the head and the encoder. Verify each scenario, and that authoring queries show both shapes.
- [ ] 1.2 Remove the `identity_only` note for the settings that can no longer appear. Verify `inspect` on a direct head.
- [ ] 1.3 Teach the migration tool to drop the fields. Verify on a 0.2.1 pack with a direct head.
- [ ] 1.4 Drop them from the 47 shipped files that declare a direct head: 44 under `configs/` and 3 under `examples/`. No shipped flat encoder is empty. Update the shared test fixtures. Verify that `validate_compiler_cli.py` passes and that each example validates.
- [ ] 1.5 Record the wider decision under Decision 6, and update `brain.md`, the pack in `first-pack.md`, BAC §2.2 and COMPILER §12.2. Verify that no page still calls the rule a target.
