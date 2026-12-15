# Terminals

A level can end an episode when a declared condition becomes true. Both success and
failure set `done` and prevent a learner from bootstrapping from that step. The
curriculum time limit remains a truncation. A terminal that fires on the cap step
takes precedence over the cap.

```yaml
# doc-guard: in configs/test/terminal_goal
terminals:
  conditions:
    - {id: goal, when: "progress >= 3.0", outcome: success}
    - {id: out_of_fuel, when: "fuel <= 0.0", outcome: failure}
```

The declaration is an optional singleton and cannot be split across files. Declare
it under `levels/<level>/`, or once at pack scope to serve every level that does not
declare its own; a level's own declaration replaces the pack's whole. Its list must
be nonempty when present. Each entry requires a unique identifier matching
`[A-Za-z_][A-Za-z0-9_]*`, a boolean expression that reads state, and either
`success` or `failure`. Extra fields are refused.

## Reads and timing

A terminal reads its world's global and agent variables, raw meters included, by bare id.
It reads stored expression variables after they have been updated
for this tick. It cannot read `item.x` because there is no bound item. To end an
episode on an item fact, write that fact to an agent variable from an item hook.
Temporal, position and draw functions belong in an expression variable that the
terminal then reads by name.

`when` may use vector and tensor subexpressions, such as `gather(weights, 0)`, as
long as the final result is a boolean predicate. Use the expression language's
shared literal and element-axis rules.

Terminal checks run after all transition phases and expression evaluation, before
rewards and observations. They do not run at reset. Checks use the actual float32
meter value. For example, three subtractions of `0.1` from `0.3` can leave about
`1.49e-8`, delaying a `<= 0.0` check by one tick.

The `check` command warns when a sampled scalar ends a step just short of or
just past a literal threshold. Look for the terminal id, variable, value,
action, episode tick and zero-based sample index in the warning. For example,
`fuel <= 0.0` in the drain above
can produce a warning on tick three and fire on tick four.

This is a sampling heuristic. For each changed scalar, `check` accumulates
float32 epsilon times the larger absolute reading before or after each step
since the variable was initialized. Tick variables start each step afresh.
Persistent meters retain their estimate across episodes. A step that ends
without a legal next action can report both a warning and a dead end.
The check flags a nonzero gap within that estimate and within one
observed step of the threshold. Exact float32 hits are quiet. The check
recognizes direct scalar comparisons in either order, including inside a
larger predicate. It does not estimate error in arbitrary arithmetic
expressions. Warnings leave the exit status and the terminal decision unchanged.

## Precedence and payment

A lethal bound is an authored terminal (`when: energy <= 0.0`); nothing is lowered from
another declaration. Several conditions can hold on the same step. All are reported, but
the first in the authored list is recorded and paid, so list order is precedence.

The drive's potential terms (`kind: potential`) pay `−Φ(s)` on the transition any terminal
ends. Potential shaping is policy-invariant only if every ending pays it with `Φ(s′) = 0`;
zeroing it on a lethal step would leave `+γ^{T−1}·Φ(s_{T−1})` in the return, and the shaping
would then reward or punish where the agent dies ([drive](drive.md) §6.6). The drive pays a
terminal through `kind: terminal` terms that name it:

```yaml
# doc-guard: in configs/test/terminal_goal
drive:
  extrinsic:
  - {id: alive, kind: step, when: 'true', value: '(-0.01)'}
  - {id: goal_reward, kind: terminal, terminal: goal, when: 'true', value: '1.0 + 0.25 * fuel'}
  - {id: out_of_fuel_reward, kind: terminal, terminal: out_of_fuel, when: 'true', value: '-1.0'}
  shaping: []
  intrinsic:
    strategy: none
```

Every authored terminal needs at least one such term; author `value: '0.0'` to pay
nothing. Several terms may pay one terminal, and they add. A level without terminals may
not have terminal terms. On the transition a terminal wins, the level's step terms and its intrinsic
term pay nothing; its potential terms pay `−Φ(s)`. A terminal term's value is evaluated only where its terminal
wins: a domain error elsewhere cannot fail the run, and a non-finite winning value
raises `NonFiniteRewardError`.
