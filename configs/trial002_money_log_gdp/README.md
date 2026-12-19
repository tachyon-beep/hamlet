# Trial 002 — a periodic variable with log-scaled observations

The agent sees a log-scaled `money` value. Working starts a repeating
business cycle. This pack exercises the distinction between how the world
updates a variable and how the agent observes it.

## What this pack declares

| File | Declaration |
|---|---|
| [groups.yaml](groups.yaml) | The agent member `money` starts at `1000.0` and is bounded to `[1.0, 1000000.0]`. Its exposed normalization uses `log_scaled` with clipping over the same interval. |
| [effects.yaml](effects.yaml) | `business_cycle` writes `1000.0 * (2.0 + phase_sin(elapsed_ticks, 24.0))` using effect-local time. |
| [affordances.yaml](levels/L0_simple/affordances.yaml) | Interacting with `WORK` starts `business_cycle`. |

## Working log-scaled observation

The runtime clamps `money` to its declared bounds and publishes
`log1p(money - 1) / log1p(999999)` in value lane 0. The second value lane stays zero.

| money | observed |
|---:|---:|
| 1 | 0.000000 |
| 10 | 0.166667 |
| 1,000 | 0.500000 |
| 100,000 | 0.833333 |
| 1,000,000 | 1.000000 |

A change in normalization affects the observation contract even when the
token width stays the same. See the [variable reference](../../docs/config-schemas/variables.md).

The original Trial 002 finding was historical: the time-based dynamic was authorable, while an
earlier compiler silently substituted minmax observation. The current pack keeps the same dynamic
and now executes the authored log-scaled observation directly.
