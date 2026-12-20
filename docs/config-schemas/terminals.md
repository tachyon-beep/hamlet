# Events and stops

Declare a fact once and let each consumer decide what to do with it. In
[terminal_goal](../../configs/test/terminal_goal/) a world ends at a goal or
when it runs out of fuel. Both can happen on the same step.

```yaml
# doc-guard: in configs/test/terminal_goal
terminals:
  stops: [goal, out_of_fuel]
  conditions:
    - {id: goal, when: "progress >= 3.0"}
    - {id: out_of_fuel, when: "fuel <= 0.0"}
```

A pack can omit this declaration entirely. A level can replace the pack's
whole declaration. The singleton cannot be split across files. If present,
both lists are required, and either may be empty.

* `conditions` names Boolean VFS predicates. Each unique ID matches
  `[A-Za-z_][A-Za-z0-9_]*`.
* `stops` lists condition IDs in priority order. Omit a name from this list
  to record the fact without ending play. Use `stops: []` for a stream of
  report-only events. Unknown and duplicate names fail compilation.

The old `outcome` field is rejected. A named ending carries no verdict.
Declare the meaning of a result in [measures](measures.md).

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
rewards and observations. They do not run at reset. The compiler collects the
variables that the conditions use. Each check reads that shared snapshot once
per transition, even if several conditions name the same variable. Checks use the actual float32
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

Every matching fact is recorded in declaration order. The first matching
name in `stops` wins. Reversing that list in the example changes the winner
of a tie while preserving both facts. Each event record carries the world
ID, world episode sequence, local actor (zero in a single-actor world),
zero-based decision tick, successor tick, matches and selected terminal ID.
Inactive worlds produce no matches. The successor at tick 1 belongs to the
decision at tick 0.

Ordinary [reward](drive.md) terms, final [measure](measures.md) expressions
and selection predicates can reuse those Boolean readings.

| Read | Meaning on this transition |
| --- | --- |
| `event.goal` | The predicate holds, even if another name won. |
| `rose.goal` | It holds now and did not hold on the previous transition. The initial reading is false. |
| `selected.goal` | The named stop won. Only IDs listed in `stops` have this reading. |

For shared randomness, author one sampled VFS variable, then read its
committed value in a condition. Reusing the fact draws nothing new.

```yaml
# doc-guard: in configs/test/terminal_goal
drive:
  id: reward
  novelty: continuing
  delivery: "combined"
  extrinsic:
  - {id: alive, kind: step, eligibility: continuing, weight: "1.0", when: "true", value: "(-0.01)"}
  - {id: goal_reward, kind: terminal, terminal: goal, weight: "1.0", when: "true", value: "1.0 + 0.25 * fuel"}
  - {id: out_of_fuel_reward, kind: terminal, terminal: out_of_fuel, weight: "1.0", when: "true", value: "-1.0"}
  shaping: []
```

Stops require no payment. Several terms can pay the same selected stop.
`eligibility: live` includes the stopping transition and
`eligibility: continuing` excludes it. The same choice for novelty belongs
to `drive.novelty`. Potential shaping pays −Φ(entry) at a true terminal.
A selected stop takes precedence on the cap tick.

| Closure reason | Learner | Measurement |
| --- | --- | --- |
| `authored_terminal` | Terminal, no bootstrap | Eligible |
| `cap` | Bootstrap from the final observation and legal successor mask | Eligible |
| `budget`, `shutdown` | Follow the run's commit rules for unfinished work | Excluded |
| `failure` | Discard failed work | Excluded |
