# Drive: a level's reward as authored terms

---
## AI-Friendly Frontmatter

**Purpose**: The authoring reference for the `drive:` declaration, the reward a level pays.

**When to Read**: Writing or changing a reward, reading a reward diagnostic, or porting a
reward idea from another framework.

**AI-Friendly Summary**:
A drive is two ordered lists of terms, `extrinsic` and `shaping`, plus an `intrinsic` curiosity
strategy. A term is a checked expression pair: `when` gates it and `value` is what it pays.
`kind: step` pays on every live transition that no terminal ended; `kind: terminal` pays on the
transition its named authored terminal wins; `kind: potential` (shaping only, no `when`) pays
`γ·Φ(s′) − Φ(s)` with γ the level learner's discount, policy-invariant shaping. The compiler
lowers each level's drive to a reward program and checks every term at its authored line. There is no strategy menu: the reward
formulas the engine once offered as types are recipes in this document (§6), written as terms.
`configs/test/drive_recipes` authors every recipe, and a test steps it.

**Reading Strategy**: §1 for the shape, §3 for what a term may read, §5 for the diagnostics,
§6 for the recipe you want, §6.6 for potential-based shaping.

---

**Scope**: Required for every level. A pack-scope `drive:` declaration serves every level that
does not declare its own; a level's own declaration replaces it whole. The file is
conventionally `drive.yaml`; see [declaration discovery](declarations.md).

**Sources**: DTO `src/townlet/config/drive_config.py`; lowering and runtime
`src/townlet/universe/compilers/rewards.py`; evaluation point
`src/townlet/environment/reward_calculator.py`.

**Old names**: the [concept index](../concepts-index.md#rewards-drive) maps each former
strategy, shaping type and modifier to the recipe that replaces it.

## 1. Shape

```yaml
# doc-guard: skip
drive:
  extrinsic:
  - id: alive
    kind: step
    when: 'true'
    value: '0.01 + 0.5 * energy + 0.5 * health'
  - id: arrived
    kind: terminal
    terminal: goal
    when: 'true'
    value: '1.0 + 0.25 * fuel'
  shaping:
  - id: slept
    kind: step
    when: 'completed("SLEEP")'
    value: '0.1'
  - id: toward_eat
    kind: potential
    value: '-distance_to_affordance("EAT")'
  intrinsic:
    strategy: adaptive_rnd
    base_weight: 0.1
    weight: 'where(energy >= 0.2, 1.0, 0.0)'
    scope: shared
    initial_weight: 1.0
    rnd_config: {feature_dim: 128, learning_rate: 0.0001, predictor_batch_size: 32}
    adaptive_config: {threshold: 100.0, decay_rate: 0.995, min_weight: 0.001,
                      min_survival_fraction: 0.4, survival_window: 100}
```

Every field is required; nothing has a default. `extrinsic: []` and `shaping: []` are valid.

| Field | Meaning |
|---|---|
| `extrinsic`, `shaping` | Ordered term lists. Each term is booked to the ledger column its list names; the lists are summed in authored order. |
| `id` | Identifier (`[A-Za-z_][A-Za-z0-9_]*`), unique across both lists. It names the term in diagnostics and in the term's random-draw sites. |
| `kind` | `step`, `terminal`, or `potential` (in `shaping` only). |
| `terminal` | Terminal terms only: the id of an authored terminal of this level ([terminals](terminals.md)). |
| `when` | Step and terminal terms only: a bool expression. `'true'` means unconditional. A potential has none. |
| `value` | A numeric expression: what the term pays where `when` holds. For a potential, Φ itself (§6.6). |
| `intrinsic` | The curiosity strategy and its weight (§4). |

Expressions are YAML strings. Quote them: a bare `true` or `0.1` is a YAML bool or number, and
is refused.

## 2. Semantics

A transition takes world *w* from instant *k* to *k+1*. Terms are evaluated once, at the step's
reward point, over the successor state *k+1*, after the step's terminal winner is decided.

- A **step** term pays `value` in each world that was live on entry, that no terminal ended on
  this transition, and where `when` holds.
- A **terminal** term pays `value` in each world whose transition the named authored terminal
  wins, where `when` holds. Several terminal terms may pay one terminal; they add.
- A **potential** term pays `γ·Φ(s′) − Φ(s)` in each world that was live on entry, on every
  transition, including the one a terminal ends; there `Φ(s′)` is `0`, so it pays `−Φ(s)`. Φ is
  its `value`, evaluated over the entry state *k* and over the successor *k+1*; γ is the level
  learner's `learner.algorithm.gamma` (§6.6).
- A world not live on entry is paid nothing.
- A term that does not pay contributes exactly `0.0`. Its `value` is computed for every world and
  masked, and a domain error in a world it does not pay cannot fail the run.

The delivered reward is the float32 sum

```
delivered = extrinsic + intrinsic + shaping
intrinsic = provider novelty × runtime intrinsic scale × base_weight × weight
```

The intrinsic term is paid only on step transitions. Each step publishes the components
`extrinsic`, `intrinsic`, `shaping` and `composition`. `composition` carries only the float32
rounding of the delivered sum (delivered minus the other three, in float64). A non-finite term
or delivered reward raises `NonFiniteRewardError` naming the term and the world, and fails the run.

Each term's own per-step contribution is also published, by term id. Training publishes each
term's episode sum and fire rate to TensorBoard (`Drive/<ledger>/<id>`, `Drive/Fire_Rate/<id>`,
see [TensorBoard](../manual/TENSORBOARD_INTEGRATION.md)). The evaluation report
(`policy-evaluation-v9`) includes each world's `reward_terms`, with the sum of each extrinsic
and shaping term plus the weighted intrinsic term. Each ledger's terms sum to its reported
component, to float32 rounding. [Declared measures](measures.md) score world outcomes
separately and never contribute to the reward.

## 3. What a term may read

`when`, `value` and `intrinsic.weight` read the successor state:

- global and agent registry variables (meters included), by bare id, at the values stored by
  instant *k+1*'s profile evaluation;
- `fraction(x)` of a bounded variable, its position within its declared bounds,
  `(x - low) / (high - low)`;
- the position functions `distance_to_affordance`, `in_range` and `direction_to_affordance`,
  measured with the level substrate's metric and boundary (toroidal on `wrap`);
- `completed("A")`, true where an interaction with A completed on this transition (an instant
  success or the last tick of a multi-tick interaction), and `interacted("A")`, true on every
  successful interaction tick with A, including each progress tick of a multi-tick interaction;
- `tick`, which is already *k+1*;
- random draws, one stream per site: `drive:<term id>:when`, `drive:<term id>:value` and
  `drive:intrinsic.weight`.

A potential's `value` reads the same, over the entry state and over the successor, except that
it may not draw (`uniform`, `normal_dist`) or call `completed()` or `interacted()`: Φ is a
function of state, and at step entry no interaction of the step has happened yet. Read a
declared variable instead; its stored value is state.

A term may not read:

- **history operators** (`lag`, `delta`, `ema`, …): a term has no history of its own. Declare the
  quantity as a global or agent expression variable, for example `profit: delta(wealth)`, and
  read it by name;
- `item.<name>`: a term is bound to no item;
- affordance-scope variables.

Every reference follows the one spelling per reference rule
([expressions](expressions.md)); a misspelt one is refused with the spelling to use.

## 4. Intrinsic

`strategy` is one of `none`, `rnd`, `adaptive_rnd`, `icm` or `count_based`. `none` takes no
other field. Every curiosity strategy requires:

| Field | Meaning |
|---|---|
| `base_weight` | In `[0, 1]`: the novelty's fixed scale. |
| `weight` | A numeric expression over the successor, evaluated on step transitions. `'1.0'` for none. This is where a crisis suppression or any other modifier goes (§6.2). |
| `scope` | `shared` (one predictor for every world) or `per_world`. |
| `initial_weight` | The runtime intrinsic scale at the start of training, `>= 0`. `adaptive_rnd` anneals it. |

| Strategy | Required blocks |
|---|---|
| `rnd` | `rnd_config: {feature_dim, learning_rate, predictor_batch_size}` |
| `adaptive_rnd` | `rnd_config`, and `adaptive_config: {threshold, decay_rate, min_weight, min_survival_fraction, survival_window}` |
| `icm` | `icm_config: {feature_dim, hidden_dim, learning_rate, inverse_weight, forward_weight, predictor_batch_size}` |
| `count_based` | `count_config: {quantization_width, max_entries}` |

RND novelty is divided by the running root mean square of every novelty the provider has scored
(`sqrt(var + mean²)`). Adaptive RND anneals at each episode end: once the last `survival_window`
episodes have a survival variance below `threshold` and a mean survival above
`min_survival_fraction × level.episode.time_limit`, the runtime scale is multiplied by
`decay_rate`, never below `min_weight`.

> **Planned changes (q19, q59).** Training and evaluation record [declared measures](measures.md).
> Annealing and the curriculum's completion clock still read survival time. Both are due
> to read a declared measure, with the compiler refusing annealing that names none.
> Curiosity is due to move from the drive's `intrinsic` block to the learner.

## 5. Compile refusals

Every refusal is collected, located at the authored line of the field that causes it, and names
the term path, for example `levels/L1/drive:shaping[1].value`. A pack-scope drive is checked
separately against every level that inherits it, so a term can be refused for one level only.

| Refusal | Code |
|---|---|
| A field that is not in the schema, a missing field, an unknown `kind`, a `terminal:` on a step term, an unquoted expression | `LEVEL_LOAD_ERROR` |
| A `potential` in `extrinsic` (its kind is not one of that list's tags), or a `when` on a potential | `LEVEL_LOAD_ERROR` |
| A `value` or `weight` that is not numeric, or a `when` that is not bool; a result that is not one row per world | `DRIVE-TERM` |
| A draw, `completed()` or `interacted()` in a potential | `DRIVE-TERM` |
| A refused reference, with the spelling to use | `DRIVE-TERM` |
| A history operator, `item.<name>` or an affordance-scope variable | `DRIVE-TERM` |
| A term id used twice across both lists | `DRIVE-TERM` |
| A `when` that folds to `false`: the term can never pay | `DRIVE-TERM` |
| A `terminal:` that names an unknown terminal, or anything on a level with no terminals | `TERMINAL-REWARD` |
| An authored terminal that no `kind: terminal` term pays. Paying at an episode end is an authored choice: author `value: '0.0'` to pay nothing | `TERMINAL-REWARD` |
| A position function on an aspatial substrate | `EXPRESSION-POSITION-ASPATIAL` |
| An affordance the level does not deploy, in `distance_to_affordance` or `direction_to_affordance` (there `in_range`, `completed` and `interacted` compile and read false) | `EXPRESSION-AFFORDANCE-UNDEPLOYED` |
| `fraction()` of an unbounded variable (`bounds: null`) or of anything but a variable id | `EXPRESSION-FRACTION-UNBOUNDED` |

`when: 'true'` and any read-free expression that folds to true become "no gate"; an intrinsic
`weight` of literal `1.0` folds away.

A drive in the old strategy shape (`modifiers`, `extrinsic: {type: …}`, `apply_modifiers`,
`terminal_rewards`, `composition`, `shaping: [{type: …}]`) is refused at its origin. Rewrite it
with the recipes below.

## 6. Recipes

Each recipe is one term, or one term plus declared variables. `configs/test/drive_recipes` authors
every one of them, and `tests/test_townlet/integration/test_drive_recipes.py` steps that pack and
checks that each term pays exactly when its condition holds.

Meters are read raw. For a meter bounded to `[0, 1]`, `m` is already a fraction; for any other
bounds, write `fraction(m)` (any bounded variable) where the recipe means "how full". Below, `n(m)` stands for
whichever of the two applies. Literals are plain decimals; nothing is clamped unless the recipe
says so.

### 6.1 Extrinsic formulas

Each is a `kind: step` term with `when: 'true'`.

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
  when: 'true'
  value: '0.01 + 0.5 * energy + 0.5 * health'
```

### 6.2 Modifiers

A modifier is a piecewise multiplier read from a meter or a variable. Ranges `r0 < … < rk` by
their lower bound become nested `where`s, highest first:

```
where(x >= rk.min, rk.m, ... where(x >= r1.min, r1.m, r0.m))
```

Apply it to a term by multiplying it in, or to curiosity by making it the intrinsic `weight`.
Several modifiers multiply. The Delirium fix side's crisis suppression is one:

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
  terminal: goal
  when: 'true'
  value: '1.0 + 0.25 * fuel'
```

Terminal terms sit in `extrinsic` by convention; a terminal term in `shaping` is booked to
shaping. Every authored terminal needs at least one.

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

These need state across ticks. Declare it as agent expression variables
([variables](variables.md)), which may read their own previous value with `lag`, and read the
variables from the term.

**Streak**: consecutive successful interaction ticks with one affordance. A streak extends on a
successful tick with the same affordance and breaks on any other tick: a wait, a move, a failed
interaction or another affordance. Every progress tick of a multi-tick interaction counts.

```yaml
# doc-guard: skip
# variables
- id: sleep_streak
  scope: agent
  type: scalar
  lifetime: episode
  expression: where(interacted("SLEEP"), lag(sleep_streak, 1) + 1, 0)
  initial_value: 0.0
  bounds: null
  # (plus readable_by, writable_by, exposed_to, semantic_type)
# drive
- id: sleep_streak_bonus
  kind: step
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
- **Refused:** a potential in `extrinsic`, a `when`, a non-numeric value, a draw, `completed()` or
  `interacted()` (§5).

Use a potential when the shaping must not change which policy is optimal. The discounted sum of
everything it pays over an episode that ends is `−Φ(s₀)`, the same for every policy from a given
start; an episode cut at the time limit adds `γ^T·Φ(s_T)`, which the learner's bootstrap from
`s_T` cancels.
Use step shaping (§6.4) when you want the shaping to be able to change the optimal policy, for
example to keep reward hacking teachable: the approach recipe there pays for hovering near the
target, and an agent will learn to hover. `configs/test/drive_recipes` level `L1_potential`
authors this recipe on its own level.

### 6.7 What is not a recipe

- **Normalizing or clipping the total.** Clip a term with `clamp(...)`. Clipping the summed reward
  is gone: it broke potential-based shaping, and no pack used it.

## 7. The Delirium pair

`default_curriculum` keeps two authored drives that differ in three knobs, as a teaching example:

| Level | `extrinsic` | `base_weight` | `weight` |
|---|---|---|---|
| L0_0_minimal (the bug) | `1.0 * energy * health` | 0.5 | `'1.0'` |
| L0_5_dual_resource (the fix) | `0.01 + 0.5 * energy + 0.5 * health` | 0.1 | `'where(energy >= 0.2, 1.0, 0.0)'` |

As energy falls, L0_0's extrinsic reward falls with it while curiosity keeps paying, so novelty
can come to dominate. L0_5 switches curiosity off below 0.2 energy. The clean A/B is L0_0's world
with L0_5's drive, a one-file swap. The reward mechanism is tested; whether trained agents show
the predicted behaviour is unmeasured. The learning check of 13 Dec 2026 (README, "Learning
check") trained both levels, but its agents kept energy above 0.2 for the whole evaluation, so
the contrast had no room to appear: it is untested, not refuted.

## 8. Identity

The resolved declaration's hash is the level's `drive_hash`, which gates checkpoint resume. The
compiled `reward_program` is re-lowered from the declaration when an artifact is loaded and must
match. The intrinsic block also feeds the exploration policy identity.

A potential's γ is not in the drive declaration, so `drive_hash` does not cover it. The learner
declaration's own `learner_hash` gates resume too, and the reward program's γ is re-bound from the
stored learner on load: an artifact whose program γ disagrees with its learner is refused.
