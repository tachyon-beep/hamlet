# Tasks

## 1. Declare

- [ ] 1.1 Add cell capacity, blocking and separation to the schemas, packs, migration tool and references. Verify that a missing value is refused.
- [ ] 1.2 Let an agent group declare that it has no place. Verify the dispatcher scenario.
- [ ] 1.3 Extend the feasibility check to several spawns and to separation. Verify against an exhaustive search on small grids.

## 2. Move

- [ ] 2.1 Resolve simultaneous moves as described. Verify every scenario, and compare with an exhaustive reference on 3 × 3 grids with up to four agents.
- [ ] 2.2 Report blocked moves in the record and the viewer. Verify that a blocked agent's action and position are both shown.

## 3. Decide the item limit

- [ ] 3.1 State whether `max_items_in_world` becomes part of cell capacity, as the roadmap asks, and record the answer in DECISIONS. Verify that the items page agrees.
- [ ] 3.2 Update STRATA §10, UAC and `stratum.md`. Verify the documented examples by compiling them.
