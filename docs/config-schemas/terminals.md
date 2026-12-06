# Terminals

A level can end an episode when a declared condition becomes true. Both success and
failure set `done` and prevent a learner from bootstrapping from that step. The
curriculum time limit remains a truncation. A terminal that fires on the cap step
takes precedence over the cap.

```yaml
terminals:
  conditions:
    - {id: goal, when: "progress >= 3.0", outcome: success}
    - {id: out_of_fuel, when: "bar.fuel <= 0.0", outcome: failure}
```

Place the optional singleton declaration under `levels/<level>/`. It is not valid
at pack scope and cannot be split across files. Its list must be nonempty when
present. Each entry requires a unique identifier matching
`[A-Za-z_][A-Za-z0-9_]*`, a boolean expression that reads state, and either
`success` or `failure`. Extra fields are refused.

## Reads and timing

A terminal reads its world's global and agent variables by bare id and raw meters
as `bar.<name>`. It reads stored expression variables after they have been updated
for this tick. It cannot read `item.x` because there is no bound item. To end an
episode on an item fact, write that fact to an agent variable from an item hook.
Temporal, position and draw functions belong in an expression variable that the
terminal then reads by name.

Both `when` and `drive.terminal_rewards[].value` refuse bracket indexing and
vector or tensor subexpressions, including function arguments and results. Declare
the scalar quantity as a global or agent expression variable and read it by name.
That variable must be scalar too: until the expression world-axis repair lands, a vector conditional
in an agent expression variable fails at step.
If you supply a seed to `perlin_noise` or `simplex_noise` here, it cannot read
world state.

Terminal checks run after all transition phases and expression evaluation, before
rewards and observations. They do not run at reset. Checks use the actual float32
meter value. For example, three subtractions of `0.1` from `0.3` can leave about
`1.49e-8`, delaying a `<= 0.0` check by one tick.

## Precedence and payment

Lethal flags in [bars](bars.md) lower to failure terminals named
`<meter>_lethal_min` or `<meter>_lethal_max`, in meter order and with min before
max. They are checked before the authored list. You cannot reuse a lowered id.
Several conditions can hold on the same step. All are reported, but the first
is recorded and paid. An authored condition on a lethal bound is allowed and
loses the tie. To control precedence yourself, clear the lethal flag and put
that bound in the authored list.

A lowered terminal pays zero. When the level authors terminals,
[drive.terminal_rewards](drive_as_code.md#terminal_rewards) must name each
authored terminal exactly once.

Every authored reward expression is evaluated in every world on every step, even
when no terminal fires. Write it so it can be evaluated in all states, not just
winning states. Each world keeps only the winning terminal's value. A non-finite
value from a losing or non-firing terminal is discarded before the reward ledger.
A non-finite winning value raises `NonFiniteRewardError`.
