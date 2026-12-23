# Tasks

## 1. Order

- [ ] 1.1 Record results for every shipped pack with effects before the change. Verify afterwards that they are bitwise equal, and list any that are not.
- [ ] 1.2 Tick each world's effects in a scope by creation number, checking each by identity before it runs. Verify with the scenarios above, including two targets, and the existing liveness tests, rewriting the one that states the old order.
- [ ] 1.3 Add a semantics version to the effects family, as item appearance has. Verify that a save from before the change is refused.
- [ ] 1.4 Measure a tick with many effects on many targets before and after. Verify that ordering adds no work to a world without effects.

## 2. Pages

- [ ] 2.1 Record the decision in DECISIONS. Verify that `effects.md` links to it.
- [ ] 2.2 State both orders in `effects.md`, UAC §5.1 and RUNTIME §11. Verify that a documentation example gives 22.
