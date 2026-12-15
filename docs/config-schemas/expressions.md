# Expression Language Reference

> **Function inventory is generated.** The table under [Function Reference](#function-reference)
> is rendered from the registry `FUNCTION_SPECS` (`src/townlet/world/expression/functions.py`)
> by `scripts/gen_expression_functions_doc.py`; a test fails when the two disagree, so the table
> is the registry. The registry is also what the type checker and the evaluator run from, and
> `tests/test_townlet/unit/world/expression/test_function_registry_agreement.py` holds every
> function's declared return type to its evaluated dtype and batch shape.
>
> One spelling per reference (2026-10-31). Every consumer (a variable
> expression, an action write, a transition rule, an effect or interaction pipeline, a spawn
> predicate) resolves references through one resolver (`townlet.vfs.namespace`): a variable is
> its bare id (a meter is a variable, so `energy`), and the bound item's state is `item.<name>`;
> the engine step counter is the bare `tick`. `bar.*`, `temporal.*`, `self.*`, `target.*`, `vfs.*`
> and `env.*` do not resolve: an old spelling refuses at compile with the one to write. The YAML examples in this
> file are illustrative, not test-pinned.

## Overview

The HAMLET Expression Language is a declarative, type-safe scripting language for specifying dynamic behaviors in configuration files. Expressions enable data-driven gameplay mechanics without Python code changes.

**Where expressions are used:**
- **VFS (Variable & Feature System)**: Computed variables (`expression: "energy < 0.2"`)
- **Action writes and transition rules**: each write's `expression` and `condition`
- **Effects System**: Dynamic effect values (`value: "health + (0.2 * intensity)"`)
- **Item spawn predicates**: an appearance rule's `when:`

**What each consumer's runtime carries**, which is what decides whether a context-bound
function (the **Needs** column of the [Function Reference](#function-reference)) is admitted
there; a call a consumer cannot serve refuses at compile, naming the consumer and the
expression-variable route:

| consumer | temporal history (`lag`, `delta`, ...) | positions and substrate (`distance_to_affordance`, `in_range`, `direction_to_affordance`) | random stream (`uniform`, `normal_dist`) | this step's interactions (`completed`, `interacted`, `interaction_progress`) | declared variable bounds (`fraction`) |
|---|---|---|---|---|---|
| global / agent variable expression | yes | yes (agent expressions and reductions in global expressions) | yes, counter-based, one draw per element | agent variable expression only | yes |
| action write | no | no | yes, counter-based, one draw per element of the target's rows | no | no |
| transition rule | no | no | yes, counter-based, one draw per element of the target's rows | yes, at `resolve_affordance_access_and_occupancy` or later (an earlier phase refuses) | no |
| effect or interaction pipeline | no | yes | yes, the world's stream | no | yes |
| item spawn predicate | no | no | no | no | no |

Vector functions that return a scalar or bool (`distance`, `within_radius`, `gather`, ...)
need nothing from the context and run everywhere a declared vector variable is readable.
The route around a refusal is always the same: declare the quantity as a global or agent
expression variable and read it by name (a random or position expression variable is
stored, so a write reads the value the observation showed, never a fresh draw).
- **Drive terms**: a drive term's `when` and `value`, and the intrinsic `weight`, are
  expressions read over the transition's successor. They may read global and agent variables
  (raw meters included), `fraction` of a bounded variable, the affordance position functions, `completed`, `interacted`, `interaction_progress` and draws.
  History operators, `item.x` and affordance-scope variables are refused there: declare the
  quantity as a global or agent expression variable and read it by name. See
  `docs/config-schemas/drive.md`.

**Key characteristics:**
- **GPU-native**: Evaluates on batched tensors for vectorized environments
- **Type-safe**: Compile-time type checking prevents runtime errors
- **Declarative**: Pure expressions, no side effects or assignments
- **Pedagogical**: Simple syntax accessible to students learning RL

**Architecture:**
```
YAML Config → Parser → AST → Type Checker → Evaluator → GPU Tensors
```

## Syntax

### Literals

Expression Language supports four literal types:

**Integers** (type: `int`):
```
42
-10
0
```

**Floats** (type: `float`):
```
0.05
-10.3
1.0
1e-3      # Scientific notation
1.5e-5    # Scientific notation
```

**Note**: `42` is an integer, `42.0` is a float. This distinction matters for type checking.

Declare a [changing index](variables.md#integer-indices) with `type: int` and an integer
`initial_value`. Both `gather(cells, cursor)` and `scatter(cells, cursor, 7)` accept an
integer variable named `cursor`. A `type: scalar` variable always reads as float32,
even when its formula returns a whole number.

**Booleans** (type: `bool`):
```
true
false
```

**Strings** (type: `str`):
```
"energy"
'Fridge'
"Escaped \"quotes\""
```

### Variables

Simple identifiers reference values from the execution context. Besides declared variables
and the engine names `tick` and `agent_id`, an active effect's pipeline binds three locals:

```
intensity           # the effect's intensity (effects only)
elapsed_ticks       # ticks the effect has been active (effects only)
duration_remaining  # ticks left before it expires (effects only)
```

**Note**: Variables must be declared (VFS variables) or be one of these engine names and
effect locals; the names are reserved, so no variable may take them. Undefined variables fail
type checking.

### References

One spelling per reference, the same in every consumer:

```
energy                      # the agent's energy meter, a bounded agent variable (this world's agent: per-world isolation)
is_night                    # a global variable: this world's value
motivation                  # an agent variable: this world's agent's row
tick                        # the engine step counter
item.durability             # the bound item's state (item interactions, item effects, inventory loops)
intensity                   # an active effect's intensity (effects only)
agent_id                    # the acting agent's row (transition writes and rules only)
```

**Reference kinds:**
- bare `x` - a registry variable (a meter included), read in this world by its declared scope; an engine or pipeline-local name
- `item.<name>` - the state of the item the context is bound to; refused where none is bound

Every other spelling (`vfs.x`, `self.vfs.x`, `target.vfs.x`, `global.vfs.x`, `agent.vfs.x`,
`bar.m`, `self.bar.m`, `target.bar.m`, `temporal.*`, `env.*`) refuses at compile,
naming the one spelling to write: `bar.energy`, `env.energy` and `vfs.energy` all name
`energy`. `temporal.*` has no replacement root; the engine's one clock is `tick`, and a time
of day is a declared variable derived from it.

**Type checking**: Paths must exist in the schema. Invalid paths fail at compile time.

For a nullable reference, write `is_null(owner)` or, in an item interaction, `is_null(item.owner)`.
Both return a boolean. A cleared reference holds `-1`, and an assigned reference can hold row zero.
Use `not is_null(owner)` to test for an assignment. The compiler rejects `owner == -1` and
`is_null(-1)` because integers and references have different types.

An `if` or `where` may select an `agent_ref` or `item_ref` alongside its null,
as in `where(done, -1, owner)`. The compiler checks both branches, including
nested choices. It accepts a constant integer expression equal to −1. For an
`agent_ref` in action writes and transition rules it also accepts `agent_id`.
An arbitrary integer variable cannot supply a row, even when it currently
holds −1. The two reference operands of `masked_set` must have the same type.

### Operators

Expression Language supports arithmetic, comparison, and logical operators with C-style precedence.

#### Arithmetic Operators

```
a + b           # Addition
a - b           # Subtraction
a * b           # Multiplication
a / b           # Division (always returns float)
a % b           # Modulo (remainder)
a ** b          # Exponentiation (right-associative)
-a              # Unary negation
```

**Type rules:**
- Operands must be numeric (`int` or `float`)
- `int op int → int` (except division)
- `int op float → float` (type promotion)
- `float op float → float`
- Division always returns `float`

**Float exponentiation.** A float `a ** b` is a float32 that depends only on its own row's
operands, never on how many worlds share the batch or where the row sits (S1; tested by
`tests/test_townlet/unit/world/expression/test_batch_invariance.py`). Whole exponents up to 64
use repeated multiplication in float64, exact while the product fits 53 bits, so `x ** 2.0` is
the correctly rounded square, ties to even included. Other exponents use `exp(b · log|a|)` in
float64. Either way the float64 value is rounded once to float32: the correctly rounded power,
except within about 1e-13 relative of a float32 rounding midpoint. A negative
base with a whole exponent takes the exponent's parity as its sign. The special values are
`pow`'s: a negative base with a fractional exponent is NaN; `0 ** b` is `0` for `b > 0`, `1` for
`b == 0` and `inf` for `b < 0`, signed by an odd exponent on `-0.0`; `a ** 0` and `1 ** b` are
`1`, even for NaN; infinite operands follow IEEE `pow`; a NaN operand otherwise gives NaN.
A NaN or infinite result marks its row as outside the domain (see
[World axis](#world-axis)). For an exponential, write `exp(x)`, not `2.718281828 ** x`.

**Integer arithmetic.** An integer literal must fit in int64, including a literal in a
branch that a filter excludes. Integer arithmetic is exact and never wraps. A result outside
int64 (−2⁶³ to 2⁶³ − 1) marks its row as outside the domain, like integer remainder by zero
(see [World axis](#world-axis)): `+`, `-`, `*`, `**`, unary `-` (`-i` where `i` is −2⁶³), and
the int forms of `abs`, `masked_add` and `delta`. `int ** int` also needs a non-negative
exponent: `2 ** -1` is outside the domain, `0 ** 0` is `1`. For a fractional result, make
either operand a float: `2 ** -1.0` is `0.5`. `sum` and `product` return float32 for int
arguments too, so they follow the float rule. A composed write into integer storage follows
the same rule (see [World axis](#world-axis)).

**Examples:**
```
energy + 0.05               # Add to energy
health * 2                  # Double health
tick % 24          # Hour of day (0-23)
2 ** 3                      # Power: 8
```

#### Comparison Operators

```
a == b          # Equal
a != b          # Not equal
a < b           # Less than
a > b           # Greater than
a <= b          # Less than or equal
a >= b          # Greater than or equal
```

**Type rules:**
- Operands must be numeric
- Returns `bool`

**Examples:**
```
energy < 0.2                # Crisis detection
health > 50                 # Health threshold
tick >= 18         # Night time check
```

#### Logical Operators

```
a and b         # Logical AND
a or b          # Logical OR
not a           # Logical NOT
```

**Type rules:**
- Operands must be `bool`
- Returns `bool`

**Examples:**
```
energy < 0.2 or health < 0.2                # Any crisis
energy > 0.5 and is_night               # Energy and night
not (health > 50)                           # Health not above 50
```

## Integration Examples

### VFS Variables

```yaml
# doc-guard: skip
variables:
  version: '1.0'
  traits: {}
  item_profiles: []
  declarations:
  - id: is_critical
    scope: agent
    type: bool
    lifetime: episode
    readable_by: [engine, agent]
    writable_by: [engine]
    initial_value: false
    bounds: null
    exposed_to: []
    expression: "energy < 0.2 or health < 0.3"
```

### Effect Conditions

A pack's `effects` declaration (`effects.md`). A `modify` command's `value` is the new value,
so an increment reads its target:

```yaml
effects:
  version: "1.0"
  traits: {}
  max_active_effects:
    global: 0
    agent: 1
    item: 0
    affordance: 0
  effect_definitions:
    - id: "regeneration"
      scope: agent
      duration: 10
      reapply_policy: renew
      observable: true
      on_spawn: []
      on_tick:
        - if: "health < 0.5"
          then:
            - modify: health
              value: "health + 0.1"
          else: []
      on_despawn: []
      on_interrupt: []
```

### Spawn Conditions (Items)

A level's `items_appearance` declaration (`items.md`); `is_winter` is a declared global
`bool`, and the predicate reads it and the world's agent's meter:

```yaml
# doc-guard: skip
items_appearance:
  version: "1.0"
  items:
    - item_type: "apple"
      spawn_count: 2
      placement:
        mode: random
      schedule:
        type: periodic
        period: 50
      when: "not is_winter and energy < 0.8"
```

## Type System Reference

- **int**: Integer values (1, 42, -10)
- **float**: Floating-point values (0.5, 3.14, -2.7)
- **bool**: Boolean values (true, false)
- **str**: String values ("energy")
- **list**: Homogeneous lists (Phase 1 limited support)

**Implicit conversions**

✅ Allowed: int → float (e.g., `energy * 10` promotes 10 to 10.0)

❌ Forbidden: bool ↔ numeric. Use explicit comparisons:
- Wrong: `energy and health`
- Right: `energy > 0 and health > 0`

## Troubleshooting

- **Undefined variable**: `Path 'foo' not found in schema` → Ensure the variable is declared in the relevant profile.
- **Type mismatch**: `Logical operator and requires bool operands` → Wrap numeric expressions in comparisons.
- **Old spelling**: `'bar.energy' is not a spelling an effect pipeline accepts: write 'energy'` → write the spelling the refusal names.
- **No item bound**: `'item.durability' ... is bound to no item` → item state is readable only in an item interaction, an item-scoped effect or an inventory loop.

## Functions That Do Not Exist

These spellings appear in older notes and fail at type check with `Unknown function '<name>'`:
`tan`, `asin`, `acos`, `atan`, `count`, `random`, `bernoulli`, `normal`, `mix`,
`has_item`, `length`. Use `sin(x) / cos(x)` for a tangent, `lerp` to interpolate,
`count_where` to count true conditions, `uniform` / `normal_dist` for random draws, and
`distance(v, v)` with a zero vector for a vector's length. The authority on what you can call is
the [Function Reference](#function-reference).


#### Operator Precedence

Operators are evaluated in the following order (highest to lowest):

| Precedence | Operators          | Associativity | Example                    |
|------------|-------------------|---------------|----------------------------|
| 1          | `()`, `.`         | Left          | `(a + b)`, `item.durability` |
| 2          | `-` (unary), `not` | Right        | `-x`, `not active`         |
| 3          | `**`              | Right         | `2 ** 3 ** 4` → `2 ** (3 ** 4)` |
| 4          | `*`, `/`, `%`     | Left          | `a + b * c` → `a + (b * c)` |
| 5          | `+`, `-`          | Left          | `a - b + c` → `(a - b) + c` |
| 6          | `==`, `!=`, `<`, `>`, `<=`, `>=` | Left | `a < b == c < d` |
| 7          | `and`             | Left          | `a and b and c`            |
| 8          | `or`              | Left          | `a or b or c`              |

**Use parentheses for clarity:**
```
a + b * c               # Parses as: a + (b * c)
(a + b) * c             # Override precedence
energy < 0.2 or health < 0.2            # Clear intent
```

### Conditional Expressions (If-Then-Else)

Ternary conditional operator for branching logic:

```
if condition then true_branch else false_branch
```

**Type rules:**
- `condition` must be `bool`
- `true_branch` and `false_branch` must have same type
- Returns type of branches

**Examples:**
```
if energy < 0.2 then 1.0 else 0.0                           # Crisis bonus
if is_night then 0.5 else 1.0                           # Time multiplier
if a then (if b then 1.0 else 2.0) else 3.0                 # Nested conditionals
```

### World axis

Each expression runs inside one world, or independently in a batch of worlds.
A vector or tensor's element axes are separate from the world axis. Bracket
indexing is not part of the language. Read a vector element with `gather(x, i)`.

For tensor values, `if`, `where` and `masked_set` broadcast a singleton element
axis to its matching axis in the other branch. Selecting between two `tensor2d`
values with shapes `[2, 1]` and `[2, 2]` gives shape `[2, 2]`. Vector choices
and pairwise geometry require equal widths.

The compiler checks literal indices in each authored expression. Reading a
declared `int` as an index keeps the runtime range check, even when the compiler
inlines a formula that currently produces a constant. A guard such as
`where(cursor < 2, gather(pair, cursor), -1)` skips the out-of-range result
when `cursor` is 2.

Evaluation is eager. Both branches of `if` and `where` compute, but an invalid
index, integer remainder by zero, an integer result beyond int64, an integer power with a
negative exponent, non-positive phase period, negative `in_range` radius, `log` of a number that is not positive, `sqrt` of a negative
number, or a float result that is not finite marks only its own lane. A site raises an
expression domain error only when a marked value is selected and used in a live world (one
whose agent is not done). A done world's frozen state may mark its row and never raises; an
expression variable's marked row in a done world keeps its current value, so the mark is
never stored or published.
For example, `if slot < 3 then gather(weights, slot) else 0.0` discards the invalid read in
worlds whose non-negative index is 3 or more, and `where(x > 0.0, log(x), 0.0)` never
raises.

`and` and `or` select the same way, in either operand order. On a row where either operand
is an unmarked false, `a and b` is false and unmarked; on a row where either operand is an
unmarked true, `a or b` is true and unmarked. On any other row a mark on either operand
propagates. So `x > 0.0 and 1.0 / x > 0.5` and `1.0 / x > 0.5 and x > 0.0` are both guards
and never raise where `x` is 0, while `true and P` and `false or P` carry `P`'s mark.

**Overflow is a domain error.** Floating-point values use float32. An operator (`+ - * / % **`) or a
function whose float result is infinite or NaN (`1e30 * 1e30`, `1.0 / 0.0`, `x - x` on
infinities, `exp(100.0)`, a `sum` past about 3.4e38) marks its row, like an invalid index,
whatever its operands were: the check is on the result, not on how it arose. A function's
own stated domain (`log` of a number that is not positive, `sqrt` of a negative number)
marks its row even where the result would be finite. In a live world a marked value raises
at its site, naming the site and the world; in a drive term that is a
`NonFiniteRewardError` naming the term; `where`, `if`, `and` and `or` can select it away. A
float literal beyond the float32 range (`1e39`) is refused at compile. Integer arithmetic is
exact within 64 bits and never wraps: an integer `+ - * **` whose result leaves int64 marks its
row, the same domain error. So every function is total on finite
input (`sin`, `cos`, `floor`, `ceil`, `round`, `sign`, `lerp`, `step`, `xor` mark nothing
else): an expression never hands it an unmarked infinity or NaN, and a marked argument stays
marked through it.

A write that composes into current state follows the same rule. An action write or
transition rule with `additive_delta` (`current + value`), `multiplicative_modifier`
(`current * value`), `min` or `max` computes outside its expression; where that result is
infinite or NaN, or (on integer storage such as `int` or `vec2i`) beyond int64, on a row the write
commits, the write raises before any `clamp`, naming the rule (or action), its composition
and its target, and nothing is stored. A row the write does not commit, such as a done
world's, keeps its value and never raises. `overwrite` and `priority_write` store
the expression's own value, which is checked at the expression site.
Use the independent `clamp` field to limit the result.

### Function Calls

Most functions take positional arguments.

```
max(energy, 0.0)                            # Ensure non-negative
clamp(health + 0.2, 0.0, 1.0)               # Add health, clamp to [0,1]
mean(energy, health)                        # Each agent's mean of two meters
distance(position, home)                    # Per-agent distance between two vec2f variables
time_in_window(tick, 8, 2)                  # Wrap across the level's day boundary
```

Only [agent reductions](#agent-reductions) take named clauses. Give the per-agent
value first, followed by `where:` and `empty:` in that order. The current world
supplies the agents. There is no group argument. Quote the expression in YAML so
the colons stay inside the string.

```yaml
# doc-guard: skip
expression: "mean_over(health, where: health > 0.0, empty: 0.0)"
```

**Type checking**: every call is checked against the registry: an unknown name, a wrong
argument count or a wrong argument type is a compile-time `TypeCheckError`. The return type is
the declared one in the [Function Reference](#function-reference); the evaluator produces that
dtype, and a scalar-typed result keeps the `[batch]` axis of its per-agent inputs.

## Function Reference

<!-- BEGIN GENERATED: expression-functions (scripts/gen_expression_functions_doc.py) -->
72 functions are registered. A scalar-typed result (`int`, `float`, `bool`) keeps the batch axis of its
per-agent inputs; a vector-typed result (`vec2f`, `vec3f`, `vecNf`) keeps it in front of the vector axis. No function
collapses the batch axis. A literal has no batch axis, so a result built only from literals is unbatched:
`one_hot(2, 3)` is `[3]`, `one_hot(slot, 3)` is `[batch, 3]` — except a random draw, which is one per row of
its context even with literal arguments. The **Needs** column is the context a call needs; a consumer admits a
call by it alone (every function whose needs the consumer's runtime does not carry refuses at compile, naming
the consumer), and the VFS shape proof derives a call's row axis from the registry's shape rule, never from a
hand-kept list: a position function is one row per agent, a draw is one per row of its context, an agent
reduction is one row per world from a per-agent argument, every other function joins its arguments' axes.

### Math

Element-wise over numeric scalars (`xor` over two bools). `fraction(x)` scales one variable by its declared bounds; it runs in global and agent variable expressions, drive terms, and effect, interaction and affordance pipelines (with an affordance's `available_when` and `requires`). Its argument is a variable that declares `bounds`, of any scope, or `item.<name>` where every profile the bound item can have bounds `<name>`.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `abs(x)` | int when every argument is int, else float | Absolute value. | — |
| `ceil(x)` | int for an int argument (returned unchanged), else float | The smallest whole number `>= x`. | — |
| `clamp(x, low, high)` | int when every argument is int, else float | Clamp `x` into `[low, high]`. | — |
| `clamp01(x)` | float | Clamp `x` into `[0.0, 1.0]`. | — |
| `cos(x)` | float | Cosine of `x` radians, in float32. | — |
| `exp(x)` | float | `e ** x` in float32. Outside its domain where the result is not finite (overflow or a NaN argument). | — |
| `floor(x)` | int for an int argument (returned unchanged), else float | The largest whole number `<= x`. | — |
| `fraction(VARIABLE)` | float | The variable's position within its declared bounds, `(VARIABLE - low) / (high - low)` in float32. The argument must be the id of a variable that declares bounds. | the declared variable bounds on the context |
| `lerp(a, b, t)` | float | `a + (b - a) * t` in float32; `t` is not clamped, so `t` outside `[0, 1]` extrapolates. `t = 0` yields `a` exactly; `t = 1` yields `a + (b - a)`, which may differ from `b` by rounding (by at most two float32 ulps of the larger of `\|a\|` and `\|b\|`). | — |
| `log(x)` | float | Natural logarithm in float32. Outside its domain where `x <= 0` (or NaN). | — |
| `max(a, b)` | int when every argument is int, else float | Element-wise maximum of two numbers. | — |
| `min(a, b)` | int when every argument is int, else float | Element-wise minimum of two numbers. | — |
| `round(x)` | int for an int argument (returned unchanged), else float | The nearest whole number; a half rounds to the even neighbour (`round(0.5)` is 0, `round(1.5)` is 2). | — |
| `sigmoid(x)` | float | Logistic sigmoid, computed as `1 / (1 + exp(-x))` in float32; a row's result depends only on that row. | — |
| `sign(x)` | int for an int argument, else float | -1, 0 or 1 by the sign of `x`; both zeros give 0. | — |
| `sin(x)` | float | Sine of `x` radians, in float32. | — |
| `smoothstep(edge0, edge1, x)` | float | Hermite interpolation of `x` from 0 at `edge0` to 1 at `edge1`. | — |
| `sqrt(x)` | float | Square root in float32. Outside its domain where `x < 0` (or NaN). | — |
| `step(edge, x)` | float | 1.0 where `x >= edge`, else 0.0: `where(x >= edge, 1.0, 0.0)`. | — |
| `tanh(x)` | float | Hyperbolic tangent. | — |
| `threshold(x, low, high)` | bool | `x > low`, forced true once `x >= high` (a two-level trigger). | — |
| `xor(c1, c2)` | bool | True when exactly one of the two bool arguments is true. Numbers are refused, as by `and` and `or`. | — |

### Statistics

Reduced across the *arguments*, never across agents: `mean(energy, health)` is each agent's own mean.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `argmax(a, b, ...)` | int | Zero-based position of the largest argument. | — |
| `argmin(a, b, ...)` | int | Zero-based position of the smallest argument. | — |
| `count_where(c1, c2, ...)` | int | How many of the bool arguments are true. | — |
| `max_all(a, b, ...)` | int when every argument is int, else float | Largest of the arguments. | — |
| `mean(a, b, ...)` | float | Arithmetic mean of the arguments. | — |
| `min_all(a, b, ...)` | int when every argument is int, else float | Smallest of the arguments. | — |
| `product(a, b, ...)` | float | Product of the arguments. | — |
| `sum(a, b, ...)` | float | Sum of the arguments. | — |
| `variance(a, b, ...)` | float | Population variance of the arguments. | — |

### Agent reductions

Each call selects agents in the current world and returns one scalar for that world. `mean_over(health, where: health > 0.0, empty: 0.0)` returns the mean health of agents with positive health or `0.0` if none qualify. The value must vary per agent. Both clauses are required. `where:` takes a boolean expression and `empty:` takes a world scalar of the result type. Use `where: true` to include every agent. Each world currently contains one agent. Write a reduction in a global expression variable or a transition rule with a global or affordance target. Other consumers can read a stored global by name. See [variables.md](variables.md#agent-reductions).

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `all_over(value, where: predicate, empty: fallback)` | bool | True when every selected agent satisfies the condition. | this world's agent roster on the context |
| `any_over(value, where: predicate, empty: fallback)` | bool | True when at least one selected agent satisfies the condition. | this world's agent roster on the context |
| `max_over(value, where: predicate, empty: fallback)` | the value's type | Largest of the selected agents’ numbers. | this world's agent roster on the context |
| `mean_over(value, where: predicate, empty: fallback)` | float | Mean of the selected agents’ numbers. | this world's agent roster on the context |
| `min_over(value, where: predicate, empty: fallback)` | the value's type | Smallest of the selected agents’ numbers. | this world's agent roster on the context |
| `sum_over(value, where: predicate, empty: fallback)` | the value's type | Sum of the selected agents’ numbers. | this world's agent roster on the context |

### Logic and masks

Use `is_null(owner)` to test whether a reference is empty and `not is_null(owner)` to test whether it is assigned. `gather` and `scatter` index elements inside each row. A literal index for either function or `one_hot` must lie between zero and the known width minus one. For example, `gather(one_hot(0, 3), 3)` fails at compile time because the last index is 2. Use [`type: int`](variables.md#integer-indices) for a changing index. The evaluator checks dynamic indices in the rows that use their results.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `all(c1, c2, ...)` | bool | True when every bool argument is true. | — |
| `any(c1, c2, ...)` | bool | True when at least one bool argument is true. | — |
| `gather(values, index)` | the element type of `values` (int for vec2i/vec3i/vecNi, else float) | Select one element of a vector (or tensor1d) inside the reading world's value. | — |
| `is_null(ref)` | bool | True when an `agent_ref`, `item_ref`, `affordance_ref` or `effect_ref` holds null (`-1`). Row zero is assigned. | — |
| `masked_add(value, delta, mask)` | the numeric type of `value` and `delta` (promoted) | `value + delta` where `mask` holds, `value` elsewhere. | — |
| `masked_set(value, replacement, mask)` | the type of `value` (numeric pairs promote) | `replacement` where `mask` holds, `value` elsewhere. | — |
| `one_hot(index, classes)` | vecNf of width `classes` | One-hot vector of width `classes` (an integer literal >= 2) with a 1.0 at `index`. | — |
| `scatter(base, index, update)` | the type of `base` | A copy of the vector (or tensor1d) `base` with element `index` set to `update`, inside each world's value. | — |
| `where(condition, if_true, if_false)` | the common branch type, promoted numeric type or world-local reference | Select `if_true` where `condition` holds and `if_false` elsewhere. | — |

### Sampling

`uniform` and `normal_dist` draw once per element of the context they run in, every element its own world's (S1): per world in a global expression or on a global rule target, per agent in an agent expression, an action write or on an agent target, per `[world, affordance]` row on an affordance target (the arguments are numbers). A literal-only call still draws once per element, never once for the batch. In VFS contexts each value is a pure function of the run seed, the episode, the tick, the draw site and its world and element, so a world's draws never depend on the batch size, on other worlds, or on the order of declarations. They run wherever the runtime carries randomness: global and agent variable expressions, action writes, transition rules (whose rule-level condition draws once for all its writes), effect and interaction pipelines; an item spawn predicate carries none and refuses. A draw is never a compile-time constant. A random expression variable is stored, never inlined into a write (the write reads the draw the observation showed); see [variables.md](variables.md#random-draws). Noise fields are deterministic in their inputs.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `normal_dist([mean[, std]])` | float | Gaussian draw, one per element of the context, each its own world's. | a random stream on the context |
| `perlin_noise(x[, y[, seed]])` | float | Deterministic 2-D Perlin gradient noise at `(x, y)`. An explicit seed must be an integer literal. | — |
| `uniform([low[, high]])` | float | Uniform draw in `[low, high)` (`[0, 1)` with one or no arguments), one per element of the context, each its own world's. | a random stream on the context |

### Temporal

History operators (`lag`, `delta`, `moving_average`, `ema`, `rate_of_change`, `rising_edge`, `falling_edge`) run only in global and agent variable expressions. Their first argument names a variable (a meter is one) or `tick`; window, depth and alpha are literals. Each reads the history of committed values, one per tick, which is episode-scoped and seeded with the value the argument held when the episode began. See [variables.md](variables.md#history-operators). `time_in_window(time, start, end)` uses the running level's resolved `day_length`. Every level using the expression must have an active clock.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `delta(x)` | int when every argument is int, else float | `x - lag(x, 1)`. | temporal history on the context |
| `ema(x, alpha)` | float | `alpha · x + (1 − alpha) · ema` of the previous tick, `alpha` a literal in `(0, 1]`; the episode-start value seeds it. | temporal history on the context |
| `falling_edge(flag)` | bool | `not flag and lag(flag, 1)`: true on the tick `flag` turns from true to false. | temporal history on the context |
| `lag(x, n)` | int when every argument is int, else float | The value `x` held `n` ticks ago (`n` a literal, 1 to 256); before `n` ticks of the episode exist, the value `x` held when the episode began. | temporal history on the context |
| `moving_average(x, window)` | float | Mean of `x, lag(x, 1), …, lag(x, window - 1)` (`window` a literal, 1 to 256). | temporal history on the context |
| `phase_cos(time, period)` | float | `cos(2π · time / period)`. | — |
| `phase_sin(time, period)` | float | `sin(2π · time / period)`. | — |
| `rate_of_change(x, window)` | float | `(x - lag(x, window)) / window` (`window` a literal, 1 to 256). | temporal history on the context |
| `rising_edge(flag)` | bool | `flag and not lag(flag, 1)`: true on the tick `flag` turns from false to true. | temporal history on the context |
| `time_in_window(time, start, end)` | bool | True when the time is in `[start, end)` on the level's clock. The window can wrap across midnight. Equal endpoints modulo the day length cover the whole day. Decimal literals a whole number of days apart also cover the day. Computed bounds use their stored values. | the level's resolved day_length |

### Spatial

Vector inputs can be variables or expressions. Both points in a distance calculation must have the same width, as must the point and each candidate in `nearest`. The compiler reads widths from fixed vector types, `dims` and the last axis of `shape`. `one_hot` supplies its class count, `normalize` and `scatter` preserve the input width, and `direction_to_affordance` uses the substrate's position width. `if`, `where` and `masked_set` preserve a shared branch width. A `modify` value must have the width of its destination. The compiler reports known mismatches at the expression. The evaluator checks any remaining unknown widths. Integer and float vectors mix freely and distances are measured in float. For two scalars use `abs(a - b)`. To compare vectors, compare an element or a distance. Use `distance`, `manhattan_distance`, `within_radius`, `nearest` or `gather` to read a vector in an expression variable of type `scalar`, `int` or `bool`.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `distance(a, b[, "manhattan" \| "euclidean"])` | float | Distance between two vectors of one width. The optional metric is a string literal (default euclidean). | — |
| `manhattan_distance(a, b)` | float | L1 distance between two vectors of one width, measured in float. | — |
| `nearest(point, candidates[, "manhattan" \| "euclidean"])` | int | Row index of the candidate nearest to `point` in its world's tensor2d. The optional metric is a string literal. | — |
| `normalize(v)` | the float vector type of `v`'s width (vec2f, vec3f or vecNf) | `v` scaled to unit euclidean length (the zero vector stays zero). | — |
| `within_radius(a, b, radius[, "manhattan" \| "euclidean"])` | bool | True when `distance(a, b)` is at most `radius`. The optional metric is a string literal. | — |

### Affordance

`distance_to_affordance`, `direction_to_affordance` and `in_range` return one value per agent. They use the substrate's declared distance metric and boundary, taking the shortest path around a `wrap` axis and measuring in world units on a continuous substrate. A metric argument fails at compile time. Each agent reads its own world's layout from the first observation at `reset()`. Effect ticks read positions after movement.

Use these functions in agent variables, agent reductions in global variables, drive terms, effect durations and hooks, item and custom action commands, and an affordance's commands, `available_when` and `requires`. Transition writes and rules, action `when` conditions, terminals and spawn predicates have no direct access to positions. Where their scope permits, read a stored agent expression variable by name.

**Sharing a read across levels.** Suppose only the second level deploys `EAT` in `level.enabled_affordances`. The shared expression `distance_to_affordance("EAT", -1.0)` returns `-1.0` on the first level and the measured distance on the second. For a two-axis substrate, declare a `vec2f` variable `idle_heading` and write `gather(direction_to_affordance("EAT", idle_heading), 0)` to read its first component on the first level and the measured direction's first component on the second. The fallback vector keeps its values without normalization. Integer fallbacks convert to float32. When the agent stands on the target, both measurements are zero. `in_range("EAT", 2.0)` reads false without a deployment.

Without a fallback, the compiler reports every level missing the position at the authored expression. It checks shared variables, effects, item commands and custom action commands against every level, even if a level cannot run the command. It checks a level's own expressions against that level. An outer `if` or `where` cannot supply a missing position. The fallback is checked and evaluated even when the target exists, so draws still run. Only a selected fallback propagates its domain errors. An unknown name or an aspatial substrate always fails a geometry read at compile time.

`completed` and `interacted` read this step's interactions, one deployed-affordance slot per world that the action executor writes each step and clears at reset, so both read false at instant 0. `interaction_progress` reads the [unfinished fraction](variables.md#observe-an-unfinished-interaction) for the selected slot. All three work in an agent expression, a transition rule and a drive term (not a potential). An agent variable expression is evaluated after the step's interactions, so a self-`lag` counts consecutive interaction ticks: `streak: where(interacted("SLEEP"), lag(streak, 1) + 1, 0)`. A transition rule reads them at `resolve_affordance_access_and_occupancy` or a later phase, once this step's interactions have resolved; at an earlier phase they are unavailable, so the rule refuses at compile, naming the first phase where they can be read. `acted` reads this step's actions and is served only in a transition rule, at any phase; an action the level lacks refuses at compile, and one it declares but does not enable is never legal, so the call reads false there. Use a literal name declared by the pack. When a level omits the affordance, both interaction predicates read false and progress reads zero. The three interaction functions also work on an aspatial substrate.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `acted("NAME")` | bool | True in a world that acted with the named action this step: the action was chosen, the world was live on entry, and the action was legal at entry. False at reset. | this step's actions on the context |
| `acted_movement()` | bool | True in a world that acted with one of the substrate's movement actions this step (as `acted`: chosen, live on entry and legal at entry), even where the move changed nothing. False at reset, and on a substrate with no movement. | this step's actions on the context |
| `completed("NAME")` | bool | True in a world whose interaction with the named affordance completed this step: an instant success, or the final tick of a multi-tick interaction. False at reset, and in a level that does not deploy the affordance. | this step's interactions on the context |
| `direction_to_affordance("NAME"[, fallback])` | vecNf of the substrate's position width | Each agent's shortest displacement to the named affordance (around a `wrap` axis), divided by `distance_to_affordance(NAME)`: unit length in the declared metric, zero at the affordance. An undeployed affordance requires a fallback vector of the substrate's position width. | agent and affordance positions on the context |
| `distance_to_affordance("NAME"[, fallback])` | float | Each agent's distance to the named affordance, measured with the substrate's declared distance metric and boundary (the shortest path around a `wrap` axis; world units on a continuous substrate). An undeployed affordance requires a numeric scalar fallback. | agent and affordance positions on the context |
| `in_range("NAME", radius)` | bool | True for each agent whose `distance_to_affordance(NAME)` is at most `radius`; false in a level that does not deploy the affordance. | agent and affordance positions on the context |
| `interacted("NAME")` | bool | True in a world that interacted successfully with the named affordance this step: an instant success or any tick of a multi-tick interaction. False at reset, and in a level that does not deploy the affordance. | this step's interactions on the context |
| `interaction_progress("NAME")` | float | Fraction of an unfinished interaction with this affordance after the current step. A three-tick interaction reads 1/3, 2/3, then zero on completion. Also zero at reset, after interruption, on instant actions and when undeployed. Use completed() for the final tick. | this step's interactions on the context |
<!-- END GENERATED: expression-functions -->

## Type System

Expression Language uses static type checking to catch errors at compile time (UAC stage) before runtime evaluation.

### Primitive Types

**Numeric types:**
- `int` - Integer values (42, -10, 0)
- `float` - Floating-point values (0.05, -10.3, 1e-3)

**Other primitives:**
- `bool` - Boolean values (true, false)
- `str` - String literals ("energy", 'Fridge')

### Type Inference

Types are inferred bottom-up from leaves to root:

1. **Constants**: Inferred from Python type (`42` → `int`, `0.5` → `float`, `true` → `bool`)
2. **Variables/Paths**: Looked up in schema (`energy` → schema["energy"] → `float`)
3. **Operators**: Type-specific rules (see below)
4. **Functions**: Signature lookup in the registry `FUNCTION_SPECS` (see [Function Reference](#function-reference))

### Type Promotion

Numeric operations follow automatic type promotion:

```
int + int → int
int + float → float
float + float → float
```

**Example:**
```
42 + 10        # Type: int (result: 52)
42 + 10.0      # Type: float (result: 52.0)
energy + 1 # Type: float (energy is float, promotes 1 to 1.0)
```

### Type Checking Rules

**Arithmetic operators** (`+`, `-`, `*`, `/`, `%`, `**`):
- Both operands must be numeric (`int` or `float`)
- Type promotes to `float` if either operand is `float`
- Division always returns `float`

**Comparison operators** (`==`, `!=`, `<`, `>`, `<=`, `>=`):
- Both operands must be numeric
- Returns `bool`

**Logical operators** (`and`, `or`, `not`):
- Operands must be `bool`
- Returns `bool`
- Both operands are evaluated (evaluation is eager), but an unmarked false operand decides
  `and` and an unmarked true operand decides `or`, on either side, discarding the other
  operand's domain mark (see [World axis](#world-axis))

**Conditional expressions** (`if-then-else`):
- Condition must be `bool`
- True and false branches must have same type
- Returns branch type

### Type Errors

Type checker raises `TypeCheckError` with descriptive messages:

**Unknown variable:**
```
Expression: unknown_var + 10
Error: Path 'unknown_var' not found in schema. Available paths: ['energy', 'health']
```

**Type mismatch (arithmetic):**
```
Expression: "hello" + 5
Error: Arithmetic operator + requires numeric operands, got incompatible types str and int
```

**Type mismatch (logical):**
```
Expression: energy and health
Error: Logical operator and requires bool operands, got incompatible types float and float
```

**Conditional branch mismatch:**
```
Expression: if condition then 1 else "two"
Error: If branches must have same type. Got int (true) and str (false)
```

## Examples

### Simple Expressions

**Constant values:**
```yaml
expression: "0.05"              # Float literal
expression: "42"                # Integer literal
expression: "true"              # Boolean literal
```

**Variable access:**
```yaml
expression: "intensity"           # Effect local
expression: "duration_remaining"  # Effect local (elapsed_ticks is the third)
```

**Path access:**
```yaml
# doc-guard: skip
expression: "energy"            # Agent's energy meter
expression: "is_night"      # Global VFS variable
```

### Arithmetic Expressions

**Meter modifications:**
```yaml
# doc-guard: skip
# Energy regeneration
value: "energy + 0.05"

# Health boost with intensity scaling
value: "health + (0.2 * intensity)"

# Damage over time
value: "health - (0.02 * intensity)"
```

**Computed values:**
```yaml
# doc-guard: skip
# Average of two meters
expression: "(energy + health) / 2.0"

# Hour of day (0-23)
expression: "tick % 24"

# Energy deficit
expression: "1.0 - energy"
```

**Curves:**
```yaml
# doc-guard: skip
# Exponential decay: a rule write that keeps e^-0.05 of the value each tick
expression: "heat * exp(-0.05)"

# A ramp from 0.5 to 1.0 as energy rises from 0 to 0.3, flat above
expression: "lerp(0.5, 1.0, clamp01(energy / 0.3))"

# Log of wealth, guarded: log is outside its domain at 0, so a world with no money reads 0
expression: "where(money > 0.0, log(money), 0.0)"

# 1.0 once energy reaches 0.2, else 0.0
expression: "step(0.2, energy)"
```

### Boolean Expressions

**Crisis detection:**
```yaml
# doc-guard: skip
# Single resource crisis
expression: "energy < 0.2"

# Any resource crisis
expression: "energy < 0.2 or health < 0.2"

# Critical crisis (multiple resources)
expression: "energy < 0.1 and health < 0.1"
```

**Time-based conditions:**
```yaml
# Night time (ticks 18-23, 0-5 in 24-tick day)
expression: "tick % 24 >= 18 or tick % 24 < 6"

# Simplified night check (using modulo wrap)
expression: "tick % 24 >= 18"

# Day time
expression: "tick % 24 >= 6 and tick % 24 < 18"
```

**Item state:**
```yaml
# Weapon durability check (in an item interaction or an item-scoped effect)
condition: "item.durability > 0"
```

### Conditional Expressions

**Context-aware bonuses:**
```yaml
# doc-guard: skip
# Crisis bonus (1.0 in crisis, 0.0 otherwise)
expression: "if energy < 0.2 then 1.0 else 0.0"

# Time-of-day multiplier
expression: "if is_night then 0.5 else 1.0"

# Status-based reward
expression: "if health > 0.8 then 10.0 else 5.0"
```

**Nested conditionals:**
```yaml
# doc-guard: skip
# Tiered bonuses
expression: "if energy < 0.2 then 2.0 else (if energy < 0.5 then 1.0 else 0.0)"

# Complex logic
expression: "if is_night and energy < 0.3 then 3.0 else 1.0"
```

### Complex Expressions

**VFS computed variables:**
```yaml
# doc-guard: skip
# Global derived state - night detection
- id: is_night
  scope: global
  type: bool
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  initial_value: false
  bounds: null
  exposed_to: []
  expression: "tick % 24 >= 18"

# Agent derived state - crisis state
- id: is_crisis
  scope: agent
  type: bool
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  initial_value: false
  bounds: null
  exposed_to: []
  expression: "energy < 0.2 or health < 0.2"

# Global derived state - shared motivation decay
- id: motivation
  scope: global
  type: scalar
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  initial_value: 1.0
  bounds: null
  exposed_to: []
  expression: "max(0.1, 1.0 - (tick / 10000.0))"
```

**Effect modifications:**
```yaml
# doc-guard: skip
# Energy regeneration with time-of-day scaling
value: "energy + (0.05 * intensity * (if is_night then 1.5 else 1.0))"

# Health decay with crisis acceleration
value: "health - (0.02 * (if health < 0.2 then 2.0 else 1.0))"

# Conditional resource transfer
value: "if energy < 0.5 then energy + 0.1 else energy"
```

**Drive terms** are expressions. A drive term cannot read history, so to reward a quantity built
from history, or one shared with other consumers, declare it as an expression variable and read
it by name:

```yaml
# doc-guard: skip
# variables.yaml (in variables.declarations): the derived quantity
- id: in_crisis
  scope: agent
  type: bool
  lifetime: episode
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
  initial_value: false
  bounds: null
  expression: "energy < 0.2 or health < 0.2"
```

```yaml
# drive.yaml (inside drive:): a shaping term reads it
shaping:
  - id: crisis_penalty
    kind: step
    when: 'in_crisis'
    value: '-0.1'
```

### Function Call Examples

**Range clamping:**
```yaml
# doc-guard: skip
# Add energy, clamp to [0,1]
value: "clamp(energy + 0.2, 0.0, 1.0)"

# Ensure non-negative
value: "max(health - 0.05, 0.0)"
```

**Math operations:**
```yaml
# doc-guard: skip
# Absolute value
expression: "abs(energy - 0.5)"

# Nested function calls
expression: "max(abs(energy - 0.5), abs(health - 0.5))"
```

## Type Checking

### Compile-Time Validation

Type checking occurs during UAC (Universe Compiler) parsing, before any expressions execute. This catches errors early in the development cycle.

**Validation process:**
1. Parser converts expression string to AST
2. Type checker traverses AST bottom-up
3. Each node's type is inferred from children
4. Type rules enforce compatibility (numeric ops, bool ops, etc.)
5. Type errors abort compilation with descriptive messages

**Benefits:**
- **Fail fast**: Catch errors before training starts
- **Clear errors**: Descriptive messages with available variables
- **Safe refactoring**: Renaming variables fails if expressions break
- **Documentation**: Schema serves as expression API documentation

### Error Messages

Type checker provides actionable error messages with context:

**Unknown variable:**
```
Expression: motivation + 0.1
Error: Variable 'motivation' not found in schema.
       Available variables: ['duration_remaining', 'elapsed_ticks', 'intensity']
```

**Unknown path:**
```
Expression: stamina < 0.5
Error: Path 'stamina' not found in schema.
       Available paths: ['energy', 'health', 'mood']
```

**Type mismatch:**
```
Expression: energy and health
Error: Logical operator and requires bool operands, got incompatible types float and float

Fix: Use comparison first: (energy > 0.5) and (health > 0.5)
```

**Branch type mismatch:**
```
Expression: if energy < 0.2 then 1 else 0.5
Error: If branches must have same type. Got int (true) and float (false)

Fix: Make both branches same type: if energy < 0.2 then 1.0 else 0.5
```

### Schema Requirements

Expressions require a schema defining available variables and their types:

**VFS expressions:**
```python
schema = {
    "energy": "float",
    "health": "float",
    "tick": "float",
    "is_night": "bool",
}
```

**Effect expressions:**
```python
schema = {
    "energy": "float",
    "health": "float",
    "intensity": "float",
    "elapsed_ticks": "float",
    "duration_remaining": "float",
}
```

**Item expressions:**
```python
schema = {
    "item.durability": "float",
    "energy": "float",  # the world's agent's meters
}
```

## Performance

### Parsing Overhead

**Compilation phase** (once per config load):
- Expression strings → AST via pyparsing (~100μs per expression)
- Type checking via AST traversal (~50μs per expression)
- AST cached in compiled UAC artifacts

**Optimization**: Packrat parsing enabled for ~2x speedup on complex expressions.

**Impact**: Negligible. Parsing happens once during config load, not per-step.

### Evaluation Speed

**Runtime execution** (per environment step):
- AST traversal with GPU tensor operations
- Vectorized across all agents (batch_size)
- Dominated by tensor ops, not AST traversal

**Benchmarks** (from `tests/test_townlet/performance/test_expression_benchmarks.py`):
- Simple arithmetic (`energy + 0.05`): ~10μs per 1024-agent batch
- Complex expression (`(a + b) * (c - d) / e`): ~25μs per 1024-agent batch
- Conditional (`if x > 0 then y else z`): ~15μs per 1024-agent batch

**Bottleneck**: Tensor operations (addition, comparison, where), not expression structure.

**Scaling**: Linear with batch size, O(1) with expression complexity (GPU parallelism).

### Caching

**AST caching**:
- Parsed ASTs stored in UAC compiled artifacts
- No re-parsing during training
- Loaded once at environment initialization

**Execution context caching**:
- ExecutionContext reused across steps
- Tensors updated in-place (variables, temporal)
- No garbage collection overhead

**Impact**: Training performance unaffected by expression complexity. 10M steps with complex expressions has same performance as simple expressions.

## Best Practices

### 1. Always Use Parentheses for Clarity

Precedence rules are correct but not always intuitive. Use parentheses to make intent explicit:

```yaml
# doc-guard: skip
# Ambiguous
expression: "energy * 2 + health / 5"

# Clear
expression: "(energy * 2.0) + (health / 5.0)"
```

### 2. Know Where the Engine Clamps

A write to a bounded variable (a meter included) is held to its declared `bounds`: an action
write or rule in the cells it wrote, when its phase commits; an affordance's interacting rows at
once; every world at the `clamp_and_validate` phase each step (this is where an effect's writes
meet their bounds); and item state just after `clamp_and_validate`. An unbounded variable is
never clamped.
Write `clamp` yourself for a range narrower than the bounds, for an unbounded variable, or
where a later command in the same pipeline reads the value before the engine clamps it:

```yaml
# doc-guard: skip
# energy is bounded [0, 1]: the engine holds the write to its bounds
value: "energy + 0.2"

# A narrower cap than the declared bounds
value: "clamp(energy + 0.2, 0.0, 0.8)"
```

### 3. Use Consistent Types in Conditionals

Both branches must have the same type:

```yaml
# doc-guard: skip
# Bad - type mismatch (int vs float)
expression: "if energy < 0.2 then 1 else 0.0"

# Good - both float
expression: "if energy < 0.2 then 1.0 else 0.0"
```

### 4. Avoid Complex Nesting

Break complex expressions into VFS computed variables:

```yaml
# doc-guard: skip
# Bad - hard to read (an effect command's value)
value: "if (energy < 0.2 or health < 0.2) and (tick % 24 >= 18) then 2.0 else (if energy < 0.5 then 1.0 else 0.0)"
```

Good - name the parts as VFS variables:

```yaml
# doc-guard: skip
# In variables.declarations (complete required fields shown in variables.md):
- id: is_crisis
  type: bool
  expression: "energy < 0.2 or health < 0.2"

- id: is_night
  type: bool
  expression: "tick % 24 >= 18"
```

```yaml
# doc-guard: skip
# In effects.yaml, the command's value reads them by name:
value: "if is_crisis and is_night then 2.0 else (if energy < 0.5 then 1.0 else 0.0)"
```

### 5. Use Meaningful Variable Names

VFS computed variables should have descriptive names:

```yaml
# doc-guard: skip
# Bad
- id: x
  scope: agent
  type: bool
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: []
  initial_value: false
  bounds: null
  expression: "energy < 0.2"

# Good
- id: energy_crisis
  scope: agent
  type: bool
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: []
  initial_value: false
  bounds: null
  expression: "energy < 0.2"
```

### 6. Comment Complex Logic

Add YAML comments explaining non-obvious expressions:

```yaml
# Night time: ticks 18-23 in 24-tick day cycle
- id: is_night
  type: bool
  expression: "tick % 24 >= 18"
```

```yaml
# doc-guard: skip
# Tiered crisis bonuses: 2x for severe (<0.1), 1.5x for moderate (<0.2)
value: "if energy < 0.1 then 2.0 else (if energy < 0.2 then 1.5 else 1.0)"
```

### 7. Test Expressions Where They Run

In a scratch copy of the pack, `python -m townlet.universe validate <pack>` compiles every level and
refuses a type or reference error at the expression's line. `python -m townlet.universe check`
then steps the level and reports, among other things, a rule whose condition never held and a
`requires` that never held or never failed.

### 8. Avoid Division by Zero

Use `max()` to ensure non-zero denominators:

```yaml
# doc-guard: skip
# Bad - can divide by zero
expression: "energy / health"

# Good - ensure denominator >= 0.001
expression: "energy / max(health, 0.001)"
```

### 9. Prefer `max()/min()` Over Conditionals

For simple clamping, use functions instead of if-then-else:

```yaml
# doc-guard: skip
# Verbose
expression: "if energy < 0.0 then 0.0 else energy"

# Concise
expression: "max(energy, 0.0)"
```

### 10. Profile Expression Performance

If expressions are bottlenecks (rare), use benchmarks to identify culprits:

```bash
uv run pytest tests/test_townlet/performance/test_expression_benchmarks.py -v
```

**Note**: Expression evaluation is almost never the bottleneck. GPU tensor operations (environment step, neural network forward pass) dominate training time.

---

## Future Extensions

Not in the registry today (they fail at type check with `Unknown function`):

- Inventory queries: `has_item()`, `count_items()`
- Nearest-agent queries: `nearest_agent()`
- Vector arithmetic with operators (`position + velocity`); vectors are consumed by the
  spatial functions only
- Array types (`list[int]`, `list[float]`), `len()`, `slice()`
- Lambda expressions and higher-order functions

---


## See Also

- **VFS Configuration**: `docs/config-schemas/variables.md` - Variable definitions and computed variables
- **Effects System**: `docs/config-schemas/effects.md` - Effect value expressions
- **Drive**: `docs/config-schemas/drive.md` - Reward terms, the drive read context and the reward recipes
- **Implementation**: `src/townlet/world/expression/` - Parser, evaluator, type checker source code
- **Tests**: `tests/test_townlet/unit/world/expression/` - Expression system test suite
