# Tasks

Land after [command isolation](../complete-command-isolation-and-allocation/tasks.md).
John settled the design's open questions on 22 December 2026, so no task
waits on a ruling. Follow [what he ruled](design.md#what-john-ruled) as
written. Raise it if the code shows a better answer to a proposed choice.
Groups 1, 2 and 4 change no shipped behaviour and can merge on their own.
Groups 5–7 land together. Run commands from the repository root. Write the
failing test first in each task.

## 1. Vector values

- [x] 1.1 Add `vector(...)`, vector `+` and `-`, scaling by a number, unary minus and per-element `floor`, `ceil` and `round` to [the type rules](../../../src/townlet/world/expression/types.py), [the checker](../../../src/townlet/world/expression/type_checker.py), [the evaluator](../../../src/townlet/world/expression/evaluator.py) and [the registry](../../../src/townlet/world/expression/functions.py). Refuse vector × vector and unequal widths with a located error. Assert `v * 1.0` is bitwise equal to `v`.
- [x] 1.2 Assert that per-row domain errors, batch order and world isolation hold for vector results, using the existing [batch invariance test](../../../tests/test_townlet/unit/world/expression/test_batch_invariance.py) as the pattern.
- [x] 1.3 Regenerate the function table with `uv run python scripts/gen_expression_functions_doc.py`, update the type rules and remove vector operators from [Future Extensions](../../../docs/config-schemas/expressions.md#future-extensions). Bump the expression semantics version only if an existing expression changes meaning, and record the finding.

## 2. Authored functions

- [x] 2.1 Add an optional pack-scope `functions` family to [the declaration families](../../../src/townlet/universe/families.py) with a strict DTO: name, parameters, result, `writes` and body. Support `scalar`, `int`, `bool` and `vector` parameters. Refuse `vector` in an aspatial pack, name capture, duplicate names and unknown callees.
- [x] 2.2 Expand calls to pure functions in every expression consumer through the existing [checked expression path](../../../src/townlet/world/expression/checked.py). Apply each consumer's context check after expansion and report both the call and the line inside the function. Assert that a call and its hand-written expansion give equal values and equal identities.
- [x] 2.3 Lower writing functions to an ordered program in [the transition compiler](../../../src/townlet/vfs/vtc.py) that runs over the batch under a mask. Later statements see earlier writes. Commit once at the end with declared bounds. Allow a live vector write to an agent member of equal width.
- [x] 2.4 Compute the full write set through all callees. Refuse a declared list with a missing or an extra name and show the call path. Refuse a writing function inside any expression, a target outside the acting agent's members, a draw, a history call and recursion. Cover each scenario in [the spec](specs/authored-functions/spec.md).
- [x] 2.5 Share repeated pure calls under the [expression reuse contract](../../specs/vfs-expression-evaluation/spec.md) and bound expansion depth before allocation. Assert that eight nested doublings cost eight operations.

## 3. The movement declaration

- [ ] 3.1 Add a `movement` family at level scope with a pack default: `attachments`, each with `commands`, `move` and `after_move`. Accept `commands: all`. Confirm the spelling against the other families and record the choice in [the design](design.md#one-function-per-command).
- [ ] 3.2 Check coverage against the composed vocabulary from [the action compiler](../../../src/townlet/universe/compilers/actions.py), including disabled commands and object actions. Refuse a missing, repeated or unknown command, a wrong signature, an omitted `after_move` and any `movement` in an aspatial pack. Give each refusal a stable code in [the diagnostics list](../../../docs/compiler-diagnostics.md).
- [ ] 3.3 Assert that a level's own declaration replaces the pack default whole, and that two levels of one pack can fall at different rates.

## 4. Resolve longer moves in Strata

- [ ] 4.1 Add a resolver beside `apply_movement` that returns the new position and the travelled vector for a float vector counted in standard moves. Leave `apply_movement` alone for [item placement](../../../src/townlet/items/manager.py#L385) and masks. Assert equality with `apply_movement` for every one-cell move, edge mode and mixed-edge grid in the existing substrate tests, and for every continuous step including long wrapped ones. Cover a zero move from the upper end of a wrapped continuous axis, which `INTERACT` stores as the lower end today and `WAIT` leaves alone.
- [ ] 4.2 Walk multi-cell grid paths as [the design](design.md#strata-resolves-the-result) orders them. Cover the thin wall, the gap, the corner, the wrap seam, a sticky edge, a bounce that meets a wall and a grid too large to index. Assert with random arenas that no path reaches a region [arena validation](../../../src/townlet/universe/validation/grid_routes.py) calls disconnected.
- [ ] 4.3 Refuse a fractional, non-finite or unrepresentable grid vector with the function, world, tick and value. Assert that nothing from the failed step reaches replay, a recording or a checkpoint.
- [ ] 4.4 Bound the walk for wrap and bounce arenas. Assert that a move of a million cells in a small walled wrap arena finishes with work limited by the arena and not by the vector.

## 5. Run the hooks

- [ ] 5.1 Replace the table step in [`ActionExecutor.move`](../../../src/townlet/environment/action_executor.py#L73) with the [ordered hooks](design.md#order-within-a-tick), over all live agents and not only those that chose a substrate action. Group agents by attached function. Keep item and custom command lists after the second commit.
- [ ] 5.2 Provide `stride`, the decision tick, `acted("NAME")` and starting-position functions to move functions, and `asked`, `decided` and `travelled` to after-move functions. Refuse interaction readings.
- [ ] 5.3 Skip evaluation for a function that returns its input. Count evaluations in a test for one and sixty-four worlds with sixteen commands sharing a function. Assert no per-world host loop.
- [ ] 5.4 Keep [the mask](../../../src/townlet/environment/action_mask_builder.py#L142) and `acted_movement()` on the asked vector. Assert that building a mask runs no function, and that hidden wind leaves masks, tokens and row order unchanged until the agent has moved.
- [ ] 5.5 Cover a worker blown out of reach during a three-tick job, a world that ended beside a live one, both world orders, and the direct `execute` path used outside the phase schedule.

## 6. Identity and inspection

- [ ] 6.1 Add the lowered programs to the [transition schedule](../../../src/townlet/vfs/transition_schedule.py) so they enter `transition_graph_hash`, `vfs_hash` and the resume gate. Assert that renaming or relocating a helper moves no hash and that changing its arithmetic does. Bump the declaration and compiled versions.
- [ ] 6.2 Show each command's functions, callees, reads, writes and expansion in `python -m townlet.universe inspect`. Compare fresh, cached and reloaded programs.
- [ ] 6.3 Qualify the `GRID_TRAVEL` and step-over-target advice when an attached function does not return its input. Report the longest decided and travelled moves in `check`.

## 7. Migrate the packs

- [ ] 7.1 Before editing, record positions, velocity readings, masks and rewards for one grid, one walled, one GridND and one continuous pack at the parent revision with fixed actions and seeds.
- [ ] 7.2 Add the standard function and its attachments to every spatial pack and fixture under `configs`, `examples` and `openspec/recovery/examples`. Put a copyable version in the configuration reference and comment it as the function to replace. Leave aspatial packs alone.
- [ ] 7.3 Compare with 7.1 bit for bit. Then regenerate the records in `test_shipped_pack_identities.py` and list in the commit message which fields moved and why.

## 8. Show physics as ordinary declarations

- [ ] 8.1 Add a side-view example pack with a recorder, gravity, drag, lift, a whole-cell carry and a landing function. Declare the tick length once as a global with `writable_by: []`. Assert the rows 1, 3, 6 and 7 from the design and a fall speed of 0 on landing.
- [ ] 8.2 Replace drag with a hand-written function, and separately remove lift, by editing declarations only. Assert that no engine file changes and that each path differs as calculated.
- [ ] 8.3 Reuse one of the pure functions in a rule and in a continuous pack, to show that nothing is specific to falling.

## 9. Document and close

- [ ] 9.1 Add configuration references for `functions` and `movement`. The architecture documents already record the rulings as targets. Bring their status and wording up to what was built in [VFS §7](../../../docs/architecture/VFS.md#7-expressions), [Strata §6](../../../docs/architecture/STRATA.md#6-the-action-seam-substrate-actions--custom-actions), [Compiler quality](../../../docs/architecture/COMPILER.md#compiler-quality), [Runtime §5](../../../docs/architecture/RUNTIME.md#5-one-tick-end-to-end) and the [template list](../../../docs/architecture/PRIMITIVES.md#41-the-standard-library-target-not-built), adding `std/physics`.
- [ ] 9.2 Check the finished behaviour against each [move function ruling](../../../docs/architecture/OPEN_QUESTIONS.md#move-functions), including the amended part of q31. Record any proposed choice that changed during implementation in [the design](design.md) with the reason.
- [ ] 9.3 Measure steps per second at the parent and head for the standard function and for the physics pack, at one world and at the default batch, on CPU and on CUDA where available. Report the device and any change beyond noise.
- [ ] 9.4 Run the [local gate](../../../CONTRIBUTING.md#the-local-gate) in full with all extras. Record the revision, counts and skipped CUDA cases, and update the [W3 row](../../recovery/vfs-remediation.md#a-clock-becomes-a-shift-system) with what is now built and what is still missing.
