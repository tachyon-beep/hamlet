# Tasks

## 1. Declare and store

- [ ] 1.1 Add the active count and `per_agent` to the schema, the migration tool, every pack and the references. Verify that every pack compiles and that `validate_compiler_cli.py` passes.
- [ ] 1.2 Introduce the row-to-world map and use it in the registry, expressions, reductions, commands, effects and item ownership. Verify each silent site with a test that fails before the fix.
- [ ] 1.3 Key saved state, replay, curiosity and recordings by world and place, and move their versions. Verify that old files are refused by name.

## 2. Act

- [ ] 2.1 Place each active agent, with draw keys that name its place. Verify that agent 0 keeps today's positions.
- [ ] 2.2 Give each agent its own legal choices, exploration draws and memory. Verify the draw scenario, and that an empty place consumes nothing.
- [ ] 2.3 Resolve movement and interaction per agent, and refuse an unsettled contest at compile. Verify with a claim, a requirement on a shared count and a plain shared addition, which is allowed.

## 3. Learn and report

- [ ] 3.1 Expose location as a read-only agent value and cover the world's agents in reductions. Verify the toll and average scenarios.
- [ ] 3.2 Pay each agent from its own drive and store one example for each. Verify the two-route and team bonus scenarios by hand arithmetic.
- [ ] 3.3 Count training steps, storage and measures per active agent. Verify the work report against a hand count.
- [ ] 3.4 Show each agent in the viewer, the feed and evaluation results. Verify by following both workers in one world.

## 4. Prove it

- [ ] 4.1 Add the equivalence check between capacity 1 and capacity 2 with one active agent, over every pack. Verify bitwise state and draws.
- [ ] 4.2 Add the isolation check, and an uninterrupted run against a resumed one with two agents. Verify both on CPU.
- [ ] 4.3 Remove the capacity guard, extend `examples/schoolyard` with the two-worker edit, and update AGENTS, RUNTIME §13, UAC and the roadmap. Verify by running the documented commands.
