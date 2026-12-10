---
title: bars.yaml — meter dynamics, lethal bounds and cascades
audience: config authors, engine developers
ai_summary: |
  Per-level meter dynamics. A meter is a variable: its storage, bounds, initial value and
  normalization are its declaration in the pack's `variables`. A `bars` meter entry names
  that variable and carries only its rates (depletion, recovery) and which declared bound
  is lethal; `cascades` connect meters. Every field is REQUIRED — there are no defaults.
reading_strategy: |
  Read "A meter is a variable" first, then "Bounds are load-bearing" if you are changing a
  ceiling. The field tables are reference.
---

# `bars.yaml`

Each curriculum level requires a `bars:` declaration defining its meters' dynamics and its
cascades. `configs/<pack>/levels/<level>/bars.yaml` is a filename convention; fragments can
live in other nested `.yaml`/`.yml` documents within the level scope. Authored meter/cascade
list order is preserved; duplicate meter names or ordered cascade pairs refuse with both
source locations. See [declaration discovery](declarations.md).

Every field below is **required**. The no-defaults principle applies in full: a missing
key is a compile error, not an implied zero.

## A meter is a variable

A meter is an ordinary registry variable, declared in the pack's
[`variables`](variables.md) declaration as a stored `agent`-scope `scalar` with `bounds`:

```yaml
# doc-guard: skip
- id: energy
  scope: agent
  type: scalar
  lifetime: episode
  semantic_type: custom
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: [agent]
  initial_value: 1.0                 # the meter's starting value
  bounds: [0.0, 1.0]                 # the meter's floor and ceiling
  normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}
```

It is read and written everywhere by its bare id (`energy`, never `bar.energy`, which is
refused at compile naming `energy`). `bars` adds what makes it a meter: per-tick and
per-action rates, the cascades between meters, and which of its declared bounds ends the
episode. `resolve_meters` (`townlet.config.bars_v2_config`) joins the two. A `bars` meter
whose `name` declares no variable is refused at its `bars` entry (`METER_VOCAB_MISMATCH`).
A meter whose variable is the wrong kind is refused at the variable's declaration
(`METER-VARIABLE`), one diagnostic per problem. The variable must be:

- a stored (no `expression`) `agent`-scope `scalar`;
- bounded (`bounds: [low, high]`, not `null`);
- exposed to the agent (`exposed_to: [agent]`), because the `meter` observation token
  publishes it;
- normalized as a meter token type: `minmax` or `log_scaled` with `clip: true`,
  `cyclical_sin_cos` or `binary`.

Meter order — the meter token slots, the lowered lethal terminals — is the variables'
declaration order, not the order of the `bars` list.

## The declaration

The `bars` declaration of `configs/default_curriculum` at pack scope, which every level but
`L0_0_minimal` uses:

```yaml
bars:
  version: "1.0"

  meters:
    - name: energy
      depletion:
        passive: 0.01      # per tick
        move: 0.02         # per movement action
        interact: 0.05     # per INTERACT action
      recovery:
        natural: 0.0       # per tick
      bounds:
        lethal_min: true   # death on reaching the variable's low bound
        lethal_max: false  # death on reaching its high bound
    - name: health
      depletion: {passive: 0.005, move: 0.0, interact: 0.0}
      recovery: {natural: 0.001}
      bounds: {lethal_min: true, lethal_max: false}
    - name: satiation
      depletion: {passive: 0.008, move: 0.01, interact: 0.0}
      recovery: {natural: 0.0}
      bounds: {lethal_min: false, lethal_max: false}
    - name: hygiene
      depletion: {passive: 0.003, move: 0.0, interact: 0.0}
      recovery: {natural: 0.0}
      bounds: {lethal_min: false, lethal_max: false}
    - name: money
      depletion: {passive: 0.0, move: 0.0, interact: 0.0}
      recovery: {natural: 0.0}
      bounds: {lethal_min: false, lethal_max: false}
    - name: fitness
      depletion: {passive: 0.002, move: 0.0, interact: 0.0}
      recovery: {natural: 0.0}
      bounds: {lethal_min: false, lethal_max: false}
    - name: mood
      depletion: {passive: 0.004, move: 0.0, interact: 0.0}
      recovery: {natural: 0.0}
      bounds: {lethal_min: false, lethal_max: false}
    - name: social
      depletion: {passive: 0.006, move: 0.0, interact: 0.0}
      recovery: {natural: 0.0}
      bounds: {lethal_min: false, lethal_max: false}

  cascades:
    - source: satiation
      target: health
      threshold: 0.3       # fires while source < threshold
      strength: 0.004      # damage rate; 0.0 explicitly disables
    - source: satiation
      target: energy
      threshold: 0.3
      strength: 0.006
    - source: mood
      target: energy
      threshold: 0.2
      strength: 0.001
    - source: hygiene
      target: mood
      threshold: 0.4
      strength: 0.003
    - source: hygiene
      target: social
      threshold: 0.4
      strength: 0.0
```

## Fields

### `meters[]`

| field | type | meaning |
|---|---|---|
| `name` | str | The id of the variable this meter drives, declared in the pack's `variables` as above |
| `depletion.passive` | float | Drain per tick, applied **after** interactions within a step |
| `depletion.move` | float | Drain per movement action |
| `depletion.interact` | float | Drain per INTERACT action |
| `recovery.natural` | float | Recovery per active tick, added to the meter after scaled passive drain and before clamping and cascades |
| `bounds.lethal_min` / `lethal_max` | bool | Reaching the variable's declared low / high bound ends the episode. Lowers to `<meter>_lethal_min` / `<meter>_lethal_max`, failure terminals that pay zero and take precedence over same-step authored terminals |

A meter's starting value and range are not authored here: `initial` and `bounds.min` /
`bounds.max` are refused at parse, naming the replacement (`initial_value` and `bounds` on
the variable). See [terminal ordering and payment](terminals.md#precedence-and-payment) for
the lowered lethal terminals.

### `cascades[]`

| field | type | meaning |
|---|---|---|
| `source` | str | Meter whose level triggers the cascade |
| `target` | str | Meter that takes the damage; the cascade's write is clamped to the target variable's declared `bounds` |
| `threshold` | float, `[0, 1]` | Fires while `source < threshold` |
| `strength` | float | Damage rate. `0.0` is an explicit disable, not a missing value |

Cascades are declared independently for each level. Both endpoints must name meters
declared in that level. Self-edges, cycles, and more than 500 cascades in one level
are compile errors.

## Bounds are load-bearing

A meter's range is its variable's `bounds`, and a bounded variable is clamped to it
wherever it is written: after the movement and interaction debits and an interaction's
effects (in the rows that acted), by the passive-depletion and cascade programs (a
cascade with its *target*'s bounds), at the commit of an action write or transition rule
that targets it, and every step by `clamp_and_validate`, the last transition phase. See
[variables: transition phases](variables.md#transition-phases-and-evaluation-order).

What the network sees is the variable's declared `normalization`: a `minmax` meter is
observed as `(value - min) / (max - min)`. For a meter, a `minmax` or `log_scaled`
normalization's `min`/`max` must equal its `bounds`; a mismatch is refused at compile
(`TOKEN-SPEC`, "normalization bounds ... do not match its declared bounds").

**A high bound above 1.0 is supported and is the intended way to declare a resource that is
not a unit-interval need.** `default_curriculum`'s `money` declares `bounds: [0.0, 999999.0]`
and holds real amounts; a `[0, 1]` ceiling would crush every payout to `1.0` and make most
priced affordances permanently unaffordable.

### Consequences worth knowing before you change a ceiling

- **Passive depletion runs after interactions.** A meter capped at `0.5` with
  `passive: 0.01` reads back `0.49` at the end of the step it was topped up, not `0.5`.
- **`lethal_max` interacts with the ceiling.** Terminal conditions evaluate after passive
  depletion, so a lowered ceiling with `lethal_max: true` can kill the agent at the cap.
- **A very large ceiling makes the meter numerically small in the observation.** At
  `bounds: [0.0, 999999.0]` (and the matching normalization), a value of `22.5` is observed
  as `2.25e-5` beside meters at ~`0.5`. The normalization is behaving as declared; a ceiling
  far above a meter's real operating range is an *authoring* problem, and the fix is to
  declare a truthful one.

## Related

- [variables](variables.md) — the meter's declaration: `bounds`, `initial_value`,
  `normalization`
- [drive](drive.md) — reward terms; `fraction(energy)` reads any bounded variable by its bounds
