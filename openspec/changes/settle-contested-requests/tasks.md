# Tasks

## 1. Settle

- [ ] 1.1 Add the settlement, its score and tie-break to the schema, the compiler and the references. Verify that a contested claim or pickup without one is refused.
- [ ] 1.2 Let ordinary writes, commands and rewards read each request's result. Verify the two fee scenarios.
- [ ] 1.3 Gather, settle and then apply. Verify each scenario above by hand arithmetic, and against a plain Python reference over random small worlds.
- [ ] 1.4 Draw from a sequence keyed by world, episode, tick and target. Verify the storage order and resume scenarios.
- [ ] 1.5 Use the settlement for slot claims and object pickup. Verify three workers with two slots, and two workers with one lunchbox.

## 2. Report

- [ ] 2.1 Record requests, draw and results in recordings, inspection and the viewer, under the access rules. Verify what each worker and the operator can see.
- [ ] 2.2 Replace the refusal from change 12 with a check that the settlement is declared. Verify both messages.

## 3. Show it

- [ ] 3.1 Extend `examples/schoolyard` with one unit of stock and both fees. Verify balances of 4 and 14, then 5 and 14.
- [ ] 3.2 Update AGENTS, UAC §7, VFS §6.4 and the roadmap. Verify that the milestone's second step is described as built.
