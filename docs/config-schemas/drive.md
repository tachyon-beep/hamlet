# Drive and the reward a brain receives

Every [brain](brain.md#bind-a-reward) selects a reward by name. Declare that
name as `drive.id` and set `brain.reward` to the same value. Each level
uses its own effective pair after [declaration discovery](declarations.md).
Replacing a pack drive at level scope replaces it in full.

Write ordinary and ending payments in `extrinsic` or `shaping`. The
[learner](learner.md#curiosity) supplies the novelty provider. Choose which
transitions earn each payment, then write a final `delivery` expression.
[Events and stops](terminals.md) describe the world. [Measures](measures.md)
report the questions you ask about it. Neither needs to assign a value
judgement to a stop.

The [concept index](../concepts-index.md#rewards-drive) maps former strategies,
shaping types and modifiers to recipes below. See
`src/townlet/config/drive_config.py` for the declaration,
`src/townlet/universe/compilers/rewards.py` for lowering and execution and
`src/townlet/environment/reward_calculator.py` for the evaluation point.

## 1. Shape

```yaml
# doc-guard: skip
drive:
  id: reward
  novelty: continuing
  delivery: "combined"
  extrinsic:
  - id: alive
    kind: step
    eligibility: continuing
    weight: "1.0"
    when: 'true'
    value: '0.01 + 0.5 * energy + 0.5 * health'
  - id: arrived
    kind: terminal
    weight: "1.0"
    terminal: goal
    when: 'true'
    value: '1.0 + 0.25 * fuel'
  shaping:
  - id: slept
    kind: step
    eligibility: continuing
    weight: "1.0"
    when: 'completed("SLEEP")'
    value: '0.1'
  - id: toward_eat
    kind: potential
    value: '-distance_to_affordance("EAT")'
```

Supply every field for the chosen kind. Empty lists are valid. A brain
can receive zero throughout an experiment with `extrinsic: []`,
`shaping: []`, `delivery: "combined"` and `learner.intrinsic: {strategy: none}`.
Declare `novelty` even with the provider disabled.

| Field | Meaning |
|---|---|
| `drive.id` | The name selected by `brain.reward`. |
| `novelty` | `live` pays on all transitions including an authored stop. `continuing` excludes the selected stop. |
| `delivery` | Numeric expression over realised `combined`, `extrinsic`, `intrinsic` and `shaping`. |
| `extrinsic`, `shaping` | Ordered term lists. Each term is booked to the ledger column its list names; the lists are summed in authored order. |
| Term `id` | Identifier (`[A-Za-z_][A-Za-z0-9_]*`), unique across both lists. It names the term in diagnostics and in the term's random-draw sites. |
| `kind` | `step`, `terminal`, or `potential` (in `shaping` only). |
| `terminal` | Terminal terms only: the ID of a declared stop on this level ([terminals](terminals.md)). |
| `eligibility` | Step terms only. Choose `live` or `continuing` as for novelty. |
| `weight` | Required numeric multiplier on step and terminal terms. Use `"1.0"` for unit weight. |
| `when` | Step and terminal terms only: a bool expression. `'true'` means unconditional. A potential has none. |
| `value` | A numeric expression: the amount before weighting where `when` holds. For a potential, Φ itself (§6.6). |

Expressions are YAML strings. Quote them: a bare `true` or `0.1` is a YAML bool or number, and
is refused.

## 2. Semantics

A transition takes each live world from tick *k* to *k + 1*. Event
predicates read the committed successor. The first matching ID in
`terminals.stops` selects the ending. The reward program then reads
those same facts.

- A **step** term with `eligibility: live` can pay on every live transition,
  including the final one. With `continuing` it skips a selected stop.
  Both include a step cut only by the time limit.
- A **terminal** term can pay when its named stop wins. Any number of
  terms can pay for one stop, including none.
- On an eligible step or terminal term, `when` gates the product
  `value × weight`. Zero weight retains a fired term and its original
  value. A false guard excludes the term, including domain errors on
  that row.
- A **potential** always contributes `γ × Φ(successor) − Φ(entry)` on a
  live transition. Only an authored stop sets successor Φ to zero.
  See [potential shaping](#66-potential-based-shaping).
- Inactive worlds receive zero even when `delivery` is a constant.

The program adds terms in declaration order within each ledger and
calculates the following once per transition.

```text
intrinsic  = provider novelty × runtime scale × base_weight × weight
combined   = (extrinsic + intrinsic) + shaping
delivered  = delivery(combined, extrinsic, intrinsic, shaping)
adjustment = delivered − combined
rounding   = delivered − extrinsic − intrinsic − shaping − adjustment
```

`delivery` reads only these four realised inputs. It cannot read the
world, draw again or update curiosity. The component sums and payment
are float32. The ledger keeps `adjustment` separate from the rounding
residual named `composition`. A bad live intermediate fails the run with
`NonFiniteRewardError` even when a final cap could hide it. The fault
identifies the site and world, preserving the underlying operands.

[TensorBoard](../manual/TENSORBOARD_INTEGRATION.md) reports episode sums
and fire rates under `Drive/<ledger>/<id>` and `Drive/Fire_Rate/<id>`.
[Evaluation](evaluation.md) includes each world's `reward_terms`. Replay
retains the ordered inputs, including fired flags, weights, pre-weight
values and original contributions. The [learner's transform](learner.md#reward-transforms)
acts only when constructing a training target.

## 3. What a term may read

Step and terminal `when`, `value`, `weight` and `learner.intrinsic.weight`
can read the following successor facts.

- `event.<id>` is true for every matching predicate. `rose.<id>` marks a
  transition from false to true. `selected.<id>` names the winning stop.
  These facts share the evaluation used for reports.

- global and agent registry variables (meters included), by bare id, at the values stored by
  instant *k+1*'s profile evaluation;
- `fraction(x)` of a bounded variable, its position within its declared bounds,
  `(x - low) / (high - low)`;
- the position functions `distance_to_affordance`, `in_range` and `direction_to_affordance`,
  measured with the level substrate's metric and boundary (toroidal on `wrap`);
- `completed("A")`, true where an interaction with A completed on this transition (an instant
  success or the last tick of a multi-tick interaction), and `interacted("A")`, true on every
  successful interaction tick with A, including each progress tick of a multi-tick interaction;
- `interrupted("A")`, true on the tick that ended unfinished work on A,
- `interaction_progress("A")`, the fraction of an unfinished interaction with A. It reads zero at
  completion, after interruption or when A is absent. Use `completed("A")` for the final tick;
- `tick`, which is already *k+1*;
- random draws, one stream per site: `drive:<term id>:when`, `drive:<term id>:value`,
  `drive:<term id>:weight` and
  `learner:intrinsic.weight`.

A potential's `value` reads the same, over the entry state and over the successor, except that
it may not draw (`uniform`, `normal_dist`) or call `completed()`, `interacted()` or
`interaction_progress()`. Interaction, interruption and event facts belong to
a transition. Φ is a function of state. At step entry no interaction of the step
has happened yet. A declared variable's stored value is part of the state.

A term may not read:

- **history operators** (`lag`, `delta`, `ema`, …): a term has no history of its own. Declare the
  quantity as a global or agent expression variable, for example `profit: delta(wealth)`, and
  read it by name;
- `item.<name>`: a term is bound to no item;
- affordance-scope variables.

Every reference follows the one spelling per reference rule
([expressions](expressions.md)); a misspelt one is refused with the spelling to use.

## 4. Intrinsic

Declare `intrinsic` on the [learner](learner.md#curiosity). Its
`weight` expression has the same successor reads as a step term.
The compiler checks it at its own source line. The learner reference
explains provider scaling, the three weights and the [annealing
rule](learner.md#annealing). Set `drive.novelty` to `live` to include an
authored stop, or `continuing` to exclude that step. In either case a cap
alone leaves novelty eligible.

## 5. Compile refusals

Every refusal is collected, located at the authored line of the field that causes it, and names
the term path, for example `levels/L1/drive:shaping[1].value`. A pack-scope drive is checked
separately against every level that inherits it, so a term can be refused for one level only.

| Refusal | Code |
|---|---|
| A field that is not in the schema, a missing field, an unknown `kind`, a `terminal:` on a step term, an unquoted expression | `LEVEL_LOAD_ERROR` |
| A `potential` in `extrinsic` (its kind is not one of that list's tags), or a `when` on a potential | `LEVEL_LOAD_ERROR` |
| A `value` or `weight` that is not numeric, or a `when` that is not bool; a result that is not one row per world | `DRIVE-TERM` |
| A draw, `completed()`, `interacted()` or `interaction_progress()` in a potential | `DRIVE-TERM` |
| A refused reference, with the spelling to use | `DRIVE-TERM` |
| A history operator, `item.<name>` or an affordance-scope variable | `DRIVE-TERM` |
| A term id used twice across both lists | `DRIVE-TERM` |
| A `when` that folds to `false`: the term can never pay | `DRIVE-TERM` |
| A `terminal:` that names an unknown terminal, or anything on a level with no terminals | `TERMINAL-REWARD` |
| A terminal term names an event omitted from `stops` | `TERMINAL-REWARD` |
| `brain.reward` differs from the effective `drive.id` | `DRIVE-TERM` |
| `delivery` reads world state, produces a boolean or requests a draw | `DRIVE-TERM` |
| A position function on an aspatial substrate | `EXPRESSION-POSITION-ASPATIAL` |
| A call to `distance_to_affordance` or `direction_to_affordance` without a [fallback](expressions.md#affordance) where the level omits the affordance. `in_range`, `completed` and `interacted` read false there. | `EXPRESSION-AFFORDANCE-UNDEPLOYED` |
| `fraction()` of an unbounded variable (`bounds: null`) or of anything but a variable id | `EXPRESSION-FRACTION-UNBOUNDED` |

`when: 'true'` and any read-free expression that folds to true become "no gate"; an intrinsic
`weight` of literal `1.0` folds away.

A drive in the old strategy shape (`modifiers`, `extrinsic: {type: …}`, `apply_modifiers`,
`terminal_rewards`, `composition`, `shaping: [{type: …}]`) is refused at its origin. Rewrite it
with the recipes below.

## 6. Recipes

`configs/test/drive_recipes` contains the term recipes. The integration tests
in `test_drive_recipes.py` also use the editable transaction example to
check event payments. Use `eligibility: continuing` and `weight: "1.0"`
for the shorthand ordinary terms in the tables unless you choose otherwise.

Meters are read raw. For a meter bounded to `[0, 1]`, `m` is already a fraction; for any other
bounds, write `fraction(m)` (any bounded variable) where the recipe means "how full". Below, `n(m)` stands for
whichever of the two applies. Literals are plain decimals; nothing is clamped unless the recipe
says so.

### 6.1 Extrinsic formulas

Each is a `kind: step` term with `when: "true"`.

| Recipe | `value` |
|---|---|
| multiplicative | `base * n(b1) * n(b2) ...` |
| constant base with shaped bonuses | `base + s1 * (n(b1) - c1) + ... + w1 * v1 + ...` |
| additive, unweighted | `base + n(b1) + n(b2) ...` |
| weighted sum | `base + s1 * n(b1) + s2 * n(b2) ...` |
| polynomial | `base + s1 * max(n(b1), 0.0) ** c1 + ...` |
| threshold based | `base + where(n(b1) >= c1, s1, 0.0) + ...` |
| aggregation | `base + min_all(n(b1), n(b2), ...)` |
| a variable | `v`, or `where(v, 1.0, 0.0)` for a bool variable |

```yaml
# doc-guard: skip
- id: alive
  kind: step
  eligibility: continuing
  weight: "1.0"
  when: 'true'
  value: '0.01 + 0.5 * energy + 0.5 * health'
```

### 6.2 Modifiers

A modifier is a piecewise multiplier read from a meter or a variable. Ranges `r0 < … < rk` by
their lower bound become nested `where`s, highest first:

```
where(x >= rk.min, rk.m, ... where(x >= r1.min, r1.m, r0.m))
```

Apply it as the term’s `weight` or as the curiosity provider’s `weight`.
Several modifiers multiply. The Delirium fix uses these fields in its learner.

```yaml
# doc-guard: skip
intrinsic:
  strategy: adaptive_rnd
  base_weight: 0.1
  weight: 'where(energy >= 0.2, 1.0, 0.0)'       # no curiosity below 0.2 energy
```

### 6.3 Terminal rewards

```yaml
# doc-guard: skip
- id: arrived
  kind: terminal
  weight: "1.0"
  terminal: goal
  when: 'true'
  value: '1.0 + 0.25 * fuel'
```

Terminal terms sit in `extrinsic` by convention; a terminal term in `shaping` is booked to
shaping. Omit terminal terms to make no additional ending payment.
For a report-only event `tired`, the following two terms can both fire
on the first match. Only the second keeps firing while the event persists.

```yaml
# doc-guard: skip
- {id: onset, kind: step, eligibility: live, when: "rose.tired", value: "3.0", weight: "1.0"}
- {id: current, kind: step, eligibility: live, when: "event.tired", value: "1.0", weight: "1.0"}
```

### 6.4 Shaping

| Recipe | Term |
|---|---|
| approach | `value: 'clamp(w * (1.0 - distance_to_affordance("A") / D), 0.0, w)'` |
| completion | `when: 'completed("A")'`, `value: 'w'` |
| efficiency | `when: 'n(b) >= t'`, `value: 'w'` |
| state achievement | `when: 'n(b1) >= m1 and n(b2) >= m2'`, `value: 'w'` |
| a variable | `value: 'w * v'` |
| economic efficiency | `when: 'n(money) >= min_balance'`, `value: 'w'` |
| balance | `when: 'max_all(n(b1), ...) - min_all(n(b1), ...) <= m'`, `value: 'w'` |
| crisis avoidance | `when: 'n(b) > t'`, `value: 'w'` |
| streak, diversity, timing | §6.5 |

`when: 'c'` with `value: 'w'` pays the same as `when: 'true'` with `value: 'where(c, w, 0.0)'`; the
gated form also skips evaluating `value` where `c` is false.

The approach recipe pays every tick spent near the target, not progress towards it. An agent can
collect it by hovering, which the default curriculum keeps as a teaching example.

### 6.5 Streak, diversity and timing

Declare the state as computed members of the [agent group](groups.md). Each
[variable](variables.md#history-operators) may read its own previous value with `lag`.
The reward term reads the committed value.

**Streak**: consecutive successful interaction ticks with one affordance. A streak extends on a
successful tick with the same affordance and breaks on any other tick: a wait, a move, a failed
interaction or another affordance. Every progress tick of a multi-tick interaction counts.

```yaml
# doc-guard: skip
# Append to the agent group’s members
- id: sleep_streak
  type: scalar
  lifetime: episode
  expression: where(interacted("SLEEP"), lag(sleep_streak, 1) + 1, 0)
  initial_value: 0.0
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
# drive
- id: sleep_streak_bonus
  kind: step
  eligibility: continuing
  weight: "1.0"
  when: 'sleep_streak >= 2'
  value: '0.25'
```

**Diversity**: distinct affordances used this episode. One flag per affordance:

```yaml
- id: used_eat
  expression: max(lag(used_eat, 1), where(interacted("EAT"), 1.0, 0.0))
# ... used_sleep, used_work alike
# drive
- id: diversity
  kind: step
  eligibility: continuing
  weight: "1.0"
  when: 'used_eat + used_sleep + used_work >= 2'
  value: '0.15'
```

**Timing**: an interaction inside an hour window. A term reads the successor, whose `tick` is
one past the tick the action was taken in, so declare the clock and its previous value:

```yaml
- id: hour          # global
  expression: tick % 24
- id: prev_hour     # global
  expression: lag(hour, 1)
# drive: one term per window; a window past midnight uses `or`
- id: timing_work
  kind: step
  eligibility: continuing
  weight: "1.0"
  when: 'interacted("WORK") and (prev_hour >= 23 or prev_hour <= 4)'
  value: '0.2 * 2.0'
```

The day length is whatever the clock variable says; nothing assumes 24.

### 6.6 Potential-based shaping

```yaml
shaping:
- id: toward_eat
  kind: potential
  value: '-distance_to_affordance("EAT")'   # Φ
```

| Kind | Pays on | Value |
|---|---|---|
| `potential` | every transition of a world live on entry, including the one a terminal ends | `γ·Φ(s′)·[no terminal fired] − Φ(s)` |

- **γ is the level learner's `learner.algorithm.gamma`.** The compiler binds it when it lowers the
  level's drive; the drive never names it, and a `gamma:` field is refused. A drive without a
  potential carries no γ.
- **No `when`.** A gate belongs inside Φ, as `where(<condition>, <phi>, 0.0)`, so Φ stays a
  function of state.
- **On any terminal, Φ(s′) is `0`**, so the ending transition pays `−Φ(s)`. That is what makes the shaped return of every episode that ends `original − Φ(s₀)`
  (Ng, Harada and Russell, 1999). Dying far from the goal pays `+distance` on that step, and the
  shaping paid on the way there cancels it.
- **On a time-limit truncation, Φ(s′) is the real successor's**: the episode is cut by the
  caller, the transition is stored live, and the learner's bootstrap from `s′` continues the sum.
- **Refused:** a potential in `extrinsic`, a `when`, a non-numeric value, a draw, `completed()`,
  `interacted()` or `interaction_progress()` (§5).

To preserve the potential argument, use `delivery: "combined"` and an
identity learner transform. A different delivery formula can break the
telescoping sum. Compilation and the trainer’s pre-run report emit a
located `POTENTIAL-DELIVERY` warning and allow the experiment to proceed. The discounted sum of
everything it pays over an episode that ends is `−Φ(s₀)`, the same for every policy from a given
start; an episode cut at the time limit adds `γ^T·Φ(s_T)`, which the learner's bootstrap from
`s_T` cancels.
Use step shaping (§6.4) when you want the shaping to be able to change the optimal policy, for
example to keep reward hacking teachable: the approach recipe there pays for hovering near the
target, and an agent may learn to hover. `configs/test/drive_recipes` level `L1_potential`
authors this recipe on its own level.

### 6.7 Cap delivery or the training target

Keep a work payment of 2, curiosity of 1 and shaping of zero. With no
discounted future term the same play gives these three results.

| `drive.delivery` | `learner.reward_transform` | Delivered | Adjustment | Target |
| --- | --- | ---: | ---: | ---: |
| `"combined"` | `{type: none}` | 3 | 0 | 3 |
| `"clamp(combined, -2.0, 2.0)"` | `{type: none}` | 2 | −1 | 2 |
| `"combined"` | `{type: clip, min: -2.0, max: 2.0}` | 3 | 0 | 2 |

The [launcher test](../../tests/test_townlet/regressions/bac/test_reward_transform_resume.py)
checks the delivered ledger, retained reward and learning target for
all three runs. A cap on the total keeps the per-term evidence available.

## 7. The Delirium pair

`default_curriculum` uses two drives and two learner policies to demonstrate three differences.

| Level | `extrinsic` | `base_weight` | `weight` |
|---|---|---|---|
| L0_0_minimal (the bug) | `1.0 * energy * health` | 0.5 | `'1.0'` |
| L0_5_dual_resource (the fix) | `0.01 + 0.5 * energy + 0.5 * health` | 0.1 | `'where(energy >= 0.2, 1.0, 0.0)'` |

As energy falls, L0_0's extrinsic reward falls with it while curiosity keeps paying, so novelty
can come to dominate. L0_5 switches curiosity off below 0.2 energy. The clean A/B is L0_0's world
with L0_5's drive and learner settings. The reward mechanism is tested; whether trained agents show
the predicted behaviour is unmeasured. The learning check of 13 Dec 2026 (README, "Learning
check") trained both levels, but its agents kept energy above 0.2 for the whole evaluation, so
the contrast had no room to appear: it is untested, not refuted.

## 8. Identity

The binding name contributes to `brain_hash`. The resolved declaration's hash is the level's `drive_hash`, which gates checkpoint resume. The
compiled `reward_program` is re-lowered from the drive and learner when an artifact is loaded and must
match. The learner's intrinsic block feeds the exploration policy identity.

A potential's γ is not in the drive declaration, so `drive_hash` does not cover it. The learner
declaration's own `learner_hash` gates resume too, and the reward program's γ is re-bound from the
stored learner on load: an artifact whose program γ disagrees with its learner is refused.
