# Expression Language Reference

> The [function reference](#function-reference) comes from the same registry
> as the type checker and evaluator, `FUNCTION_SPECS` in
> `src/townlet/world/expression/functions.py`. Regenerate it with
> `uv run python scripts/gen_expression_functions_doc.py`.
>
> Write `energy` for a variable, `tick` for the step counter and
> `item.durability` for state on a bound item. A [collection path](#named-collections)
> names a list of live objects. For example, `count(self.links)` reads a
> collection on the original item even inside a loop over other items.

## Overview

Place world variables in `variables.declarations`.
Place agent, item and affordance members in their [groups](groups.md). The
container supplies their scope. In expressions, continue to use bare variable
ids and `item.<name>` for the item in context.

Hamlet checks expressions when it compiles a pack. The context supplies
the names and functions that an expression can use. For example, an agent
variable can count the apples in a collection, an action can test whether
another apple fits, and a command can inspect the selected apple.

### What each expression can read

A live collection read uses the state of the current world at the point
of evaluation. The last column lists the sites that can call `count`,
`capacity` and `occupied`. The functions `contains`, `placed` and `located`
also need a [bound item](#item-bindings).

| Expression site | History | Affordance positions | Random draws | This step's interactions | Live collections |
|---|---|---|---|---|---|
| Global variable | Yes | In an agent reduction | Yes | No | No |
| Agent variable | Yes | Yes | Yes | Yes | Yes |
| Custom action `when` | No | No | No | No | Yes |
| Item action `where` | No | Yes | No | No | Yes |
| Affordance `available_when` or `requires` | No | Yes | Yes | No | Yes |
| Item, affordance or custom action command | No | Yes | Yes | No | Yes |
| Effect duration or hook | No | Yes | Yes | No | Yes |
| Action write | No | No | Yes | No | No |
| [Move function](movement.md) | No | Yes | No | No | No |
| Transition rule | No | No | Yes | From `resolve_affordance_access_and_occupancy` onward | No |
| Appearance rule `when` | No | No | No | No | No |
| Terminal predicate or reward | No | No | No | No | No |
| [Measure](measures.md) | No | No | No | No | No |
| Drive term or intrinsic weight | No | Yes | Yes | Yes | No |
| Drive potential | No | Yes | No | No | No |

A [practice](practice.md) condition, a replay or reward scale rule and a
[candidate](candidate.md) rule read only the named facts that their pages list.
They cannot read a variable or the clock. A [function](functions.md) can read
what the expression that calls it can read.

Position functions such as `in_range` also need a spatial substrate.
Vector functions such as `distance` and `gather` only need their arguments.
Use `fraction(x)` where `x` is a readable numeric variable with declared
bounds. The [function reference](#function-reference) lists each call's
requirements.

Where the scope permits, read a stored expression variable by name.
For example, an appearance rule's `when` can read an agent variable
that stores `count(kit)`. The rule sees the latest committed value.
Direct `count(kit)` in that predicate fails at compile time.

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
intensity           # float: the effect's intensity (effects only)
elapsed_ticks       # int: ticks the effect has been active (effects only)
duration_remaining  # int: ticks left before it expires (effects only)
```

The two counters are exact integers, so they follow the [integer rules](#arithmetic-operators).
See [effect counters](effects.md#effect-counters) for when each moves and how to mix one with
floats.

An effect's `duration` expression can use the incoming `intensity`.
The hook counters become available when the effect runs. A [`let`
command](effects.md#let-command) binds a local for later commands in
its list and nested lists. A delayed list starts a new local scope.
Engine and effect-local names are reserved.

### References

One spelling per reference, the same in every consumer:

```
energy                      # the agent's energy meter, a bounded agent variable (this world's agent: per-world isolation)
is_night                    # a global variable: this world's value
motivation                  # an agent variable: this world's agent's row
tick                        # the engine step counter
item.durability             # the current item's state, wherever an item is bound
intensity                   # an active effect's intensity (effects only)
agent_id                    # the acting agent, an agent_ref and not a number (transition writes and rules only)
```

A bare name resolves to a variable, engine name or command local.
`item.<name>` reads state on the [bound item](#item-bindings).
Other variable prefixes such as `bar.`, `vfs.`, `env.`, `global.`,
`agent.`, `self.` and `target.` fail at compile time. For example, use
`energy` for the meter and `tick` for the clock. A path such as
`self.links` is valid as a collection operand only.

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
- Operands must be numeric (`int` or `float`), or follow the rules for [vectors](#vector-arithmetic)
- `int op int → int` (except division)
- `int op float → float` (type promotion)
- `float op float → float`
- Division always returns `float`

**Float exponentiation.** A float `a ** b` is a float32 that depends only on its own row's
operands, never on how many worlds share the batch or where the row sits (tested by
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

#### Vector Arithmetic

`vector(a, b, ...)` makes a float vector from numbers. Its type is `vec2f` for
two numbers, `vec3f` for three and otherwise a `vecNf` of that width. An `int`
argument is stored as a float32.

| Expression | Result |
|---|---|
| `v + w`, `v - w` | Elements added or subtracted in pairs |
| `v * x`, `x * v` | Every element multiplied by the number |
| `v / x` | Every element divided by the number, always as floats |
| `-v` | Every element negated |
| `floor(v)`, `ceil(v)`, `round(v)` | Every element rounded |

Each element follows the rule for numbers. Two integer vectors, or an integer
vector and an `int`, give an integer vector with exact int64 elements. Division
or any float operand gives a float vector. `v * 1.0` returns a float vector
unchanged, bit for bit.

`+` and `-` need two vectors of one known width. A `vec2f` and a `vecNf` with
`dims: 2` match, and the result is a `vec2f`. The compiler refuses other widths
with `EXPRESSION-VECTOR-WIDTH`. The branches of an `if` or `where` match in the same
way, if both hold floats or both hold integers. The value and target of an effect or interaction `modify`
still need the same type name as well as the same width.

It refuses every other combination of vectors and numbers with
`EXPRESSION-VECTOR-OPERATOR`. A product of two vectors could mean one result
per element or a single number. A number added to a vector has to be written
out, as in `v + vector(x, x)`. A `tensor1d` has no arithmetic.

One element outside its domain marks the whole row, and no other row (see
[World axis](#world-axis)). For example, `where(x != 0.0, v / x, v)` keeps `v`
in the worlds where `x` is zero and divides in the others.

```
position + direction * 0.5       # Half a step along a direction
round(move * 1.5)                # A longer move in whole cells
-vector(0.0, fall_speed)         # The opposite of a fall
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

Add this entry to the agent group's `members` list in a pack with `energy`
and `health`. For a world expression, put its declaration in
`variables.declarations` instead.

```yaml
- id: is_critical
  type: bool
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  initial_value: false
  bounds: null
  exposed_to: []
  expression: "energy < 0.2 or health < 0.3"
```

### Named collections

Declare a `collection` member on a [group](groups.md). Each owner has
its own ordered slots. Each slot is empty or refers to one live item in
the same world. An item can belong to several collections and can also
stand on the ground. Removing the item clears all its references.

| Owner | Example | Meaning |
|---|---|---|
| Agent | `count(kit)` | Number of occupied slots in this agent's `kit` |
| Affordance | `occupied(Workshop.inbox, 0)` | Whether the first slot of the Workshop's `inbox` is occupied |
| Current item | `capacity(item.contents)` | Number of slots declared on the bound item's `contents` |
| Original item | `contains(self.links, item)` | Whether the original item's `links` includes the current item |

Use unquoted names inside the expression. YAML may quote the whole
expression. A group filter in `count(kit, apple)` must appear in
`kit.holds`. A slot in `occupied(kit, 0)` must be an integer literal
from zero to `capacity(kit) - 1`. An agent collection cannot share its
name with a bare variable or a `let` local. The function names `count`,
`capacity`, `contains`, `occupied`, `located` and `placed` are reserved.

#### Bag counts

A bag is one possible collection. This example adds a bag and its
computed apple count to the agent group's `members` in a pack with an
`apple` item group. Use a single declaration for each member.

```yaml
- {id: bag, type: collection, holds: [apple], capacity: 3}
- id: apple_count
  type: int
  lifetime: episode
  expression: "count(bag, apple)"
  initial_value: 0
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
```

A [custom action](enabled_actions.md) can use `when: "count(bag, apple) > 0"`.
Inside a command list, a fresh call sees earlier insertions and removals.
`apple_count` retains the last committed value until the next profile
evaluation. The successor observation and next action mask then reflect
the new membership, including any expirations during the step.

An [item action](items.md) can test a candidate before invoking its
program. For example, add this action to `items.actions` if `apple` is the
only item group with a `pack_apple` program.

```yaml
- name: PACK_APPLE
  description: null
  source: {type: ground, at: here}
  where: "count(bag) < capacity(bag) and not contains(bag, item)"
  run: pack_apple
```

Under the apple's `programs`, give the action its effects. Inserting the
reference makes the apple a member. Attaching the apple to the acting
agent makes it travel with the agent.

```yaml
pack_apple:
  - {insert: item, into: bag, slot: null}
  - {attach: item, to: target}
```

#### Item bindings

An item action's `where` reads a candidate from its source. Its program
runs with the selected item as `item` and `self` and the acting agent as
`target`. An item-scoped effect binds its item for its duration and hooks.

A [`for_each` command](effects.md#for_each-command) over a collection
binds `item` and `target` to each occupied slot in order. The `do` list of
`spawn_item` binds them to each successfully created item. The enclosing
item binding resumes after the list. A nested agent loop changes
`target` to the agent and keeps the current `item`. For collection paths,
`self` remains the original item. A list that started on an agent or
affordance has no original item.

If a loop iteration removes the original item, the next command that
needs a collection on `self` ends its current command list. Earlier
writes still take effect. The loop continues with other live items.

For example, a binder's program can store the items from a workshop
queue in its own `links`. The collection must accept every group in
`Workshop.inbox.holds`. The test prevents duplicate references and stops
adding entries when the binder fills up.

```yaml
- for_each: Workshop.inbox
  do:
    - if: "count(self.links) < capacity(self.links) and not contains(self.links, item)"
      then:
        - {insert: item, into: self.links, slot: null}
      else: []
```

Every possible item group at the read site must declare the referenced
state with the same type. A relative collection path needs the same
capacity and allowed item groups on every possible owner. For example,
an unrestricted item effect checks every item group, while a loop over
a collection checks its `holds` list.

#### Spatial state

Use `placed(item)` to test whether an item stands on the ground.
Use `located(item)` before an operation that needs the item's position,
including when a chain of attachments supplies that position.

| State | `placed(item)` | `located(item)` |
|---|---|---|
| On the ground | `true` | `true` |
| Attached to an agent or a located item | `false` | `true` |
| Unplaced, or attached to an item without a position | `false` | `false` |

An explicit `unplace` disconnects an item from its spatial origin.
Neither membership nor the observation projection changes spatial state.

### Effect Conditions

A pack's [`effects` declaration](effects.md). A pack with commands declares its
[`execution_limits`](effects.md#execution-limits). A `modify` command's `value` is the new value,
so an increment reads its target:

```yaml
effects:
  version: "1.0"
  traits: {}
  execution_limits:
    max_work_per_world_tick: 100000
    max_pending_per_world: 10000
    max_delay_ticks: 1000
    max_cascade_depth: 10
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
      subject_disclosure: null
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
items_appearance:
  version: "1.0"
  items:
    - item_type: "apple"
      spawn_count: 2
      max_total: null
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
- **list**: Homogeneous lists (limited support)

**Implicit conversions**

✅ Allowed: int → float (e.g., `energy * 10` promotes 10 to 10.0)

❌ Forbidden: bool ↔ numeric. Use explicit comparisons:
- Wrong: `energy and health`
- Right: `energy > 0 and health > 0`

## Troubleshooting

- **Undefined variable**: `Path 'foo' not found in schema` → Check the variable's world declaration or owning group.
- **Type mismatch**: `Logical operator and requires bool operands` → Wrap numeric expressions in comparisons.
- **Old spelling**: `'bar.energy' is not a spelling an effect pipeline accepts: write 'energy'` → write the spelling the refusal names.
- **No item bound** — Move the read into an item predicate or program, an item-scoped effect, a collection loop, or the body of a successful `spawn_item`. See [item bindings](#item-bindings).

## Functions That Do Not Exist

These spellings appear in older notes and fail at type check with `Unknown function '<name>'`:
`tan`, `asin`, `acos`, `atan`, `random`, `bernoulli`, `normal`, `mix`,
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
- `true_branch` and `false_branch` must have the same type. Two vectors match by [width and element type](#vector-arithmetic).
- Returns type of branches

**Examples:**
```
if energy < 0.2 then 1.0 else 0.0                           # Crisis bonus
if is_night then 0.5 else 1.0                           # Time multiplier
if a then (if b then 1.0 else 2.0) else 3.0                 # Nested conditionals
```

### Show a coarser report

Suppose `code` is a private integer from 0 to 9, and `obscured` is
a private Boolean. Publish an agent-readable scalar `shown` with
`minmax` normalisation from 0 to 9. Either formula below maps 2, 5
and 8 to 9 in fog and leaves all inputs unchanged in clear weather.
The original `code` stays private and unchanged in both cases.

```text
if obscured and any(code == 2, code == 5, code == 8) then 9 else code
if obscured then gather(code_map, code) else code
```

For the second formula declare `code_map` as a read-only `vecNi` with
`dims: 10` and `initial_value: [0, 1, 9, 3, 4, 9, 6, 7, 9, 9]`.
The map needs one entry per possible input. For widely separated codes,
compare the values directly or store just the selected IDs in a short
vector. For example, with `ids` equal to `[2, 5, 1000003]`, a transaction
alert can read the same three slots after an edit to the IDs.

```text
amount >= 100 and any(category == gather(ids, 0), category == gather(ids, 1), category == gather(ids, 2))
```

This costs three lookups and three comparisons per row. Adding a fourth
category requires a fourth comparison. `contains` tests item membership
in a collection. It cannot search an integer vector.

### World axis

Each expression runs inside one world, or independently in a batch of worlds.
A vector or tensor's element axes are separate from the world axis. Bracket
indexing is not part of the language. Read a vector element with `gather(x, i)`.

For tensor values, `if`, `where` and `masked_set` broadcast a singleton element
axis to its matching axis in the other branch. Selecting between two `tensor2d`
values with shapes `[2, 1]` and `[2, 2]` gives shape `[2, 2]`. Vector choices
and pairwise geometry require equal widths.

The compiler checks literal indices in each authored expression. It also
rejects a constant calculation that must select an invalid index. For
example, `gather(cells, 4 + 5)` needs at least ten entries. The same check
applies if a global `int` formula named `bad` computes 9 and a rule reads
`gather(cells, bad)`. An initial value alone does not make a variable constant.
A guard such as `where(cursor < 2, gather(pair, cursor), -1)` discards
the out-of-range result when `cursor` is 2.

Clipping a displayed scalar changes only the observation. If an integer
`report` can be 9, scaling its display to the interval 0 through 8
still passes 9 to `gather(cells, report)`. A vector with nine entries
accepts indices 0 through 8. The literal `gather(cells, 9)` fails at
compilation. A selected invalid read at runtime stops with the affected
world, index, width, source field and expression stack. For nested reads
such as `gather(cells, gather(source, cursor))`, an invalid `cursor` identifies
the read of `source` that failed. If the experiment
calls for an alternative value, declare it in the expression.

```text
if report >= 0 and report < 9 then gather(cells, report) else -1
```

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
expression: "mean_over(health, where: health > 0.0, empty: 0.0)"
```

**Type checking**: every call is checked against the registry: an unknown name, a wrong
argument count or a wrong argument type is a compile-time `TypeCheckError`. The return type is
the declared one in the [Function Reference](#function-reference); the evaluator produces that
dtype, and a scalar-typed result keeps the `[batch]` axis of its per-agent inputs.

## Function Reference

<!-- BEGIN GENERATED: expression-functions (scripts/gen_expression_functions_doc.py) -->
81 functions are registered. A scalar-typed result (`int`, `float`, `bool`) keeps the batch axis of its
per-agent inputs; a vector-typed result (`vec2f`, `vec3f`, `vecNf`) keeps it in front of the vector axis. No function
collapses the batch axis. A literal has no batch axis. For example, `one_hot(2, 3)` is `[3]` and
`one_hot(slot, 3)` is `[batch, 3]`. The **Needs** column lists the context each call needs.
The compiler rejects calls where the runtime lacks that context. The registry's shape rule determines
each call's row axis. Position and collection reads have one row per agent. A draw has one row per row of
its context even with literal arguments. An agent reduction takes a per-agent argument and returns
one row per world. Every other function joins its arguments' axes.

### Math

Over numbers (`xor` over two bools). `floor`, `ceil` and `round` also take a vector. `fraction(x)` scales one variable by its declared bounds. For `fraction(item.<name>)`, declare `bounds` on that member in every item group the expression can reach. An item action predicate checks its candidate groups. A program checks its own group, a collection loop checks the groups the collection holds, and an item-scoped effect checks all item groups.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `abs(x)` | int when every argument is int, else float | Absolute value. | — |
| `ceil(x)` | the type of `x` (an int or an integer vector returns unchanged) | The smallest whole number `>= x`, for each element of a vector. | — |
| `clamp(x, low, high)` | int when every argument is int, else float | Clamp `x` into `[low, high]`. | — |
| `clamp01(x)` | float | Clamp `x` into `[0.0, 1.0]`. | — |
| `cos(x)` | float | Cosine of `x` radians, in float32. | — |
| `exp(x)` | float | `e ** x` in float32. Outside its domain where the result is not finite (overflow or a NaN argument). | — |
| `floor(x)` | the type of `x` (an int or an integer vector returns unchanged) | The largest whole number `<= x`, for each element of a vector. | — |
| `fraction(VARIABLE)` | float | The variable's position within its declared bounds, `(VARIABLE - low) / (high - low)` in float32. The argument must be the id of a variable that declares bounds. | the declared variable bounds on the context |
| `lerp(a, b, t)` | float | `a + (b - a) * t` in float32; `t` is not clamped, so `t` outside `[0, 1]` extrapolates. `t = 0` yields `a` exactly; `t = 1` yields `a + (b - a)`, which may differ from `b` by rounding (by at most two float32 ulps of the larger of `\|a\|` and `\|b\|`). | — |
| `log(x)` | float | Natural logarithm in float32. Outside its domain where `x <= 0` (or NaN). | — |
| `max(a, b)` | int when every argument is int, else float | Element-wise maximum of two numbers. | — |
| `min(a, b)` | int when every argument is int, else float | Element-wise minimum of two numbers. | — |
| `round(x)` | the type of `x` (an int or an integer vector returns unchanged) | The nearest whole number, for each element of a vector. A half rounds to the even neighbour (`round(0.5)` is 0, `round(1.5)` is 2). | — |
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

### Collections

Use unquoted collection paths. For example, `count(kit)` counts all items in the agent's `kit`, and `count(Workshop.inbox, reed)` counts reeds in the Workshop's `inbox`. The requested item group must appear in that collection's `holds` list. `occupied(kit, 0)` tests the first slot. Supply an integer literal between zero and the capacity minus one.

See [named collections](#named-collections) for examples and [expression sites](#what-each-expression-can-read) for the available context. Each read uses the collection in its own world. A predicate or command with a bound item can test `contains(kit, item)` or read a collection on the item itself, for example `count(item.contents) < capacity(item.contents)`. Every possible owner must declare that member with the same capacity and allowed item groups.

Inside a collection loop, `item` names the current element. Inside `spawn_item.do` it names the new item. An item pipeline keeps its original item as `self` for collection paths. For example, `contains(self.contents, item)` tests whether the original item's `contents` includes the current element. A loop started without an item owner cannot use `self.contents`.

Use `placed(item)` to test for a free-standing item on the ground. `located(item)` also accepts an item attached to an agent or to another item with a spatial origin. Both return false for an item with no spatial origin. Collection membership alone leaves both predicates unchanged.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `capacity(path)` | int | Number of slots in the collection. | live collections in this world |
| `contains(path, item)` | bool | Whether the collection contains this bound item. | live collections in this world |
| `count(path[, group])` | int | Number of members, optionally limited to one item group. | live collections in this world |
| `located(item)` | bool | Whether the bound item has a spatial origin. | live collections in this world |
| `occupied(path, slot)` | bool | Whether the given zero-based slot holds an item. | live collections in this world |
| `placed(item)` | bool | Whether the bound item stands on the ground. | live collections in this world |

### Logic and masks

Use `is_null(owner)` to test whether a reference is empty and `not is_null(owner)` to test whether it is assigned. `gather` and `scatter` index elements inside each row. A literal index for either function or `one_hot` must lie between zero and the known width minus one. For example, `gather(one_hot(0, 3), 3)` fails at compile time because the last index is 2. See [constant indices and guards](#world-axis) for computed indices. Use [`type: int`](variables.md#integer-indices) for a changing index. The evaluator checks dynamic indices in the rows that use their results.

**Test a code against a fixed list** with `one_of(code, 2, 5, 1000003)`. The code and every member are integers. Members are literals and none may repeat. The members are sorted once at launch, so a check costs one short search and a large code takes no extra storage. To use one list in several places, name it in a [function](functions.md) and edit it there.

```yaml
- name: flagged
  parameters: {seen: int}
  returns: bool
  writes: []
  body:
    - {return: "one_of(seen, 2, 5, 1000003)"}
```

`if flagged(code) then 9 else code` hides those codes in a report. `flagged(code)` in a rule's condition acts on the same ones. For a list that changes while the experiment runs, use a [collection](#named-collections).

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `all(c1, c2, ...)` | bool | True when every bool argument is true. | — |
| `any(c1, c2, ...)` | bool | True when at least one bool argument is true. | — |
| `gather(values, index)` | the element type of `values` (int for vec2i/vec3i/vecNi, else float) | Select one element of a vector (or tensor1d) inside the reading world's value. | — |
| `is_null(ref)` | bool | True when an `agent_ref`, `item_ref`, `affordance_ref` or `effect_ref` holds null (`-1`). Row zero is assigned. | — |
| `masked_add(value, delta, mask)` | the numeric type of `value` and `delta` (promoted) | `value + delta` where `mask` holds, `value` elsewhere. | — |
| `masked_set(value, replacement, mask)` | the type of `value` (numeric pairs promote) | `replacement` where `mask` holds, `value` elsewhere. | — |
| `one_hot(index, classes)` | vecNf of width `classes` | One-hot vector of width `classes` (an integer literal >= 2) with a 1.0 at `index`. | — |
| `one_of(code, 2, 5, ...)` | bool | True when the integer `code` equals one of the integer literals after it. The order means nothing. With no literals the set is empty and the result is false. | — |
| `scatter(base, index, update)` | the type of `base` | A copy of the vector (or tensor1d) `base` with element `index` set to `update`, inside each world's value. | — |
| `where(condition, if_true, if_false)` | the common branch type, promoted numeric type or world-local reference | Select `if_true` where `condition` holds and `if_false` elsewhere. | — |

### Sampling

`uniform` and `normal_dist` take numeric arguments and draw once per element, even when all arguments are literals. A global expression or global rule target gets one draw per world. An agent expression, action write or agent target gets one draw per agent. An affordance target gets one draw per `[world, affordance]` row. In VFS expressions the run seed, episode, tick, draw site, world and element determine each draw. Changing the batch size, other worlds or declaration order leaves that draw unchanged. The [context table](#what-each-expression-can-read) lists where draws are available. A transition rule's condition draws once for all its writes. Item selection and spawn predicates reject direct draws. A random expression variable stores the draw that the observation showed. A write reading that variable uses the stored value. See [random draws](variables.md#random-draws). Noise fields are deterministic in their inputs.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `normal_dist([mean[, std]])` | float | Gaussian draw, one per element of the context, each its own world's. | a random stream on the context |
| `perlin_noise(x[, y[, seed]])` | float | Deterministic 2-D Perlin gradient noise at `(x, y)`. An explicit seed must be an integer literal. | — |
| `uniform([low[, high]])` | float | Uniform draw in `[low, high)` (`[0, 1)` with one or no arguments), one per element of the context, each its own world's. | a random stream on the context |

### Temporal

History operators (`lag`, `delta`, `moving_average`, `ema`, `rate_of_change`, `rising_edge`, `falling_edge`) run only in global and agent variable expressions. Their first argument names a variable (a meter is one) or `tick`; window, depth and alpha are literals. Each reads the history of committed values, one per tick, which is episode-scoped and seeded with the value the argument held when the episode began. See [variables.md](variables.md#history-operators). `time_in_window(time, start, end)` uses the running level's resolved `day_length`. Every level using the expression must have an active clock. Use the signed 64-bit engine `tick` or an integer variable to keep adjacent ticks distinct. The window includes its start and excludes its end. A wrap can cross midnight.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `delta(x)` | int when every argument is int, else float | `x - lag(x, 1)`. | temporal history on the context |
| `ema(x, alpha)` | float | `alpha · x + (1 − alpha) · ema` of the previous tick, `alpha` a literal in `(0, 1]`; the episode-start value seeds it. | temporal history on the context |
| `falling_edge(flag)` | bool | `not flag and lag(flag, 1)`: true on the tick `flag` turns from true to false. | temporal history on the context |
| `lag(x, n)` | int when every argument is int, else float | The value `x` held `n` ticks ago (`n` a positive integer literal); before `n` ticks of the episode exist, the value `x` held when the episode began. | temporal history on the context |
| `moving_average(x, window)` | float | Mean of `x, lag(x, 1), …, lag(x, window - 1)` (`window` a positive integer literal). | temporal history on the context |
| `phase_cos(time, period)` | float | `cos(2π · time / period)`. | — |
| `phase_sin(time, period)` | float | `sin(2π · time / period)`. | — |
| `rate_of_change(x, window)` | float | `(x - lag(x, window)) / window` (`window` a positive integer literal). | temporal history on the context |
| `rising_edge(flag)` | bool | `flag and not lag(flag, 1)`: true on the tick `flag` turns from false to true. | temporal history on the context |
| `time_in_window(time, start, end)` | bool | True when the time is in `[start, end)` on the level's clock. The window can wrap across midnight. Equal endpoints modulo the day length cover the whole day. Decimal literals a whole number of days apart also cover the day. Computed bounds use their stored values. | the level's resolved day_length |

### Spatial

Vector inputs can be variables or expressions. Both points in a distance calculation must have the same width, as must the point and each candidate in `nearest`. The compiler reads widths from fixed vector types, `dims` and the last axis of `shape`. `vector` has one element per argument and `one_hot` supplies its class count. `normalize`, `scatter` and the rounding functions preserve the input width, and `direction_to_affordance` uses the substrate's position width. `if`, `where` and `masked_set` preserve a shared branch width. A `modify` value must have the width of its destination. The compiler reports known mismatches at the expression. The evaluator checks any remaining unknown widths, except that [`+` and `-`](#vector-arithmetic) refuse one. Integer and float vectors mix freely and distances are measured in float. For two scalars use `abs(a - b)`. To compare vectors, compare an element or a distance. Use `distance`, `manhattan_distance`, `within_radius`, `nearest` or `gather` to read a vector in an expression variable of type `scalar`, `int` or `bool`.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `distance(a, b[, "manhattan" \| "euclidean"])` | float | Distance between two vectors of one width. The optional metric is a string literal (default euclidean). | — |
| `manhattan_distance(a, b)` | float | L1 distance between two vectors of one width, measured in float. | — |
| `nearest(point, candidates[, "manhattan" \| "euclidean"])` | int | Row index of the candidate nearest to `point` in its world's tensor2d. The optional metric is a string literal. | — |
| `normalize(v)` | the float vector type of `v`'s width (vec2f, vec3f or vecNf) | `v` scaled to unit euclidean length (the zero vector stays zero). | — |
| `vector(a, b, ...)` | vec2f for two numbers, vec3f for three, else vecNf of that width | A vector with one element per number, in order. Each is stored as a float32. | — |
| `within_radius(a, b, radius[, "manhattan" \| "euclidean"])` | bool | True when `distance(a, b)` is at most `radius`. The optional metric is a string literal. | — |

### Affordance

`distance_to_affordance`, `direction_to_affordance` and `in_range` return one value per agent. They use the substrate's declared distance metric and boundary, taking the shortest path around a `wrap` axis and measuring in world units on a continuous substrate. Each agent reads its own world's layout from the first observation at `reset()`. Effect ticks read positions after movement.

**Two distance readings.** Pass a literal `"manhattan"`, `"euclidean"` or `"chebyshev"` to `distance_to_affordance` to select the metric for one reading. For displacement (3, 4), `distance_to_affordance("SLEEP", "manhattan")` reads 7 and `distance_to_affordance("SLEEP", "euclidean")` reads 5. Both measure the same boundary-adjusted displacement directly. `in_range`, direction, reach and visibility keep the metric declared by the substrate. When a target can be undeployed, supply a fallback after the metric, as in `distance_to_affordance("EAT", "euclidean", -1.0)`.

Use these functions in agent variables, agent reductions in global variables, drive terms, effect durations and hooks, item action `where` predicates, item and custom action commands, and an affordance's commands, `available_when` and `requires`. Transition writes and rules, custom action `when` conditions, terminals and spawn predicates have no direct access to positions. Where their scope permits, read a stored agent expression variable by name.

**Sharing a read across levels.** Suppose only the second level deploys `EAT` in `level.enabled_affordances`. The shared expression `distance_to_affordance("EAT", -1.0)` returns `-1.0` on the first level and the measured distance on the second. For a two-axis substrate, declare a `vec2f` variable `idle_heading` and write `gather(direction_to_affordance("EAT", idle_heading), 0)` to read its first component on the first level and the measured direction's first component on the second. The fallback vector keeps its values without normalization. Integer fallbacks convert to float32. When the agent stands on the target, both measurements are zero. `in_range("EAT", 2.0)` reads false without a deployment.

Without a fallback, the compiler reports every level missing the position at the authored expression. It checks shared variables, effects, item commands and custom action commands against every level, even if a level cannot run the command. It checks a level's own expressions against that level. An outer `if` or `where` cannot supply a missing position. The fallback is checked and evaluated even when the target exists, so draws still run. Only a selected fallback propagates its domain errors. An unknown name or an aspatial substrate always fails a geometry read at compile time.

`completed` and `interacted` identify this step's resolved offer, one per world. `interrupted` identifies the unfinished offer that lost progress, even if a different offer ran this step. All three read false at reset. `interaction_progress` reads the [unfinished fraction](variables.md#observe-an-unfinished-interaction) for the selected slot. All four work in an agent expression, a transition rule and a drive term (not a potential). An agent variable expression is evaluated after the step's interactions, so a self-`lag` counts consecutive interaction ticks: `streak: where(interacted("SLEEP"), lag(streak, 1) + 1, 0)`. A transition rule reads them at `resolve_affordance_access_and_occupancy` or a later phase, once this step's interactions have resolved; at an earlier phase they are unavailable, so the rule refuses at compile, naming the first phase where they can be read. `acted` reads this step's actions and is served only in a transition rule, at any phase; an action the level lacks refuses at compile, and one it declares but does not enable is never legal, so the call reads false there. Use a literal name declared by the pack. When a level omits the affordance, the interaction predicates read false and progress reads zero. These functions also work on an aspatial substrate.

| Function | Returns | What it computes | Needs |
|---|---|---|---|
| `acted("NAME")` | bool | True in a world that acted with the named action this step: the action was chosen, the world was live on entry, and the action was legal at entry. False at reset. | this step's actions on the context |
| `acted_movement()` | bool | True in a world that acted with one of the substrate's movement actions this step (as `acted`: chosen, live on entry and legal at entry), even where the move changed nothing. False at reset, and on a substrate with no movement. | this step's actions on the context |
| `completed("NAME")` | bool | True in a world whose interaction with the named affordance completed this step: an instant success, or the final tick of a multi-tick interaction. False at reset, and in a level that does not deploy the affordance. | this step's interactions on the context |
| `direction_to_affordance("NAME"[, fallback])` | vecNf of the substrate's position width | Each agent's shortest displacement to the named affordance (around a `wrap` axis), divided by `distance_to_affordance(NAME)`: unit length in the declared metric, zero at the affordance. An undeployed affordance requires a fallback vector of the substrate's position width. | agent and affordance positions on the context |
| `distance_to_affordance("NAME"[, "metric"][, fallback])` | float | Distance in world units along the shortest displacement around each `wrap` axis. The metric is the stratum's unless the reading specifies `manhattan`, `euclidean` or `chebyshev`. Selecting a metric leaves reach and visibility unchanged. An undeployed affordance requires a numeric scalar fallback. | agent and affordance positions on the context |
| `in_range("NAME", radius)` | bool | True for each agent whose `distance_to_affordance(NAME)` is at most `radius`; false in a level that does not deploy the affordance. | agent and affordance positions on the context |
| `interacted("NAME")` | bool | True in a world that interacted successfully with the named affordance this step: an instant success or any tick of a multi-tick interaction. False at reset, and in a level that does not deploy the affordance. | this step's interactions on the context |
| `interaction_progress("NAME")` | float | Fraction of an unfinished interaction with this affordance after the current step. A three-tick interaction reads 1/3, 2/3, then zero on completion. Also zero at reset, after interruption, on instant actions and when undeployed. Use completed() for the final tick. | this step's interactions on the context |
| `interrupted("NAME")` | bool | True when unfinished work at this affordance ended without completion on this step. The same step can start another offer. False at reset or without an unfinished commitment. | this step's interactions on the context |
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
- `+`, `-`, `*`, `/` and unary `-` also take vectors, under the [vector rules](#vector-arithmetic)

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

An expression whose types do not fit is refused when the pack compiles:

| Expression | Message |
| --- | --- |
| `"hello" + 5` | `Arithmetic operator + requires numeric operands, got incompatible types str and int` |
| `energy and health` | `Logical operator and requires bool operands, got incompatible types float and float` |
| `if energy > 0.5 then 1 else "two"` | `If branches must have same type. Got int (true) and str (false)` |

The compiler puts the file, line and field in front. See [error messages](#error-messages).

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
expression: "energy"            # Agent's energy meter
expression: "is_night"      # Global VFS variable
```

### Arithmetic Expressions

**Meter modifications:**
```yaml
# Energy regeneration
value: "energy + 0.05"

# Health boost with intensity scaling
value: "health + (0.2 * intensity)"

# Damage over time
value: "health - (0.02 * intensity)"
```

**Computed values:**
```yaml
# Average of two meters
expression: "(energy + health) / 2.0"

# Hour of day (0-23)
expression: "tick % 24"

# Energy deficit
expression: "1.0 - energy"
```

**Curves:**
```yaml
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
# Selection predicate for an item action with a durability member
where: "item.durability > 0"
```

### Conditional Expressions

**Context-aware bonuses:**
```yaml
# Crisis bonus (1.0 in crisis, 0.0 otherwise)
expression: "if energy < 0.2 then 1.0 else 0.0"

# Time-of-day multiplier
expression: "if is_night then 0.5 else 1.0"

# Status-based reward
expression: "if health > 0.8 then 10.0 else 5.0"
```

**Nested conditionals:**
```yaml
# Tiered bonuses
expression: "if energy < 0.2 then 2.0 else (if energy < 0.5 then 1.0 else 0.0)"

# Complex logic
expression: "if is_night and energy < 0.3 then 3.0 else 1.0"
```

### Complex Expressions

**World expression variables** belong in `variables.declarations`.

```yaml
- id: is_night
  type: bool
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  initial_value: false
  bounds: null
  exposed_to: []
  expression: "tick % 24 >= 18"

- id: motivation
  type: scalar
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  initial_value: 1.0
  bounds: null
  exposed_to: []
  expression: "max(0.1, 1.0 - (tick / 10000.0))"
```

**Agent expression variables** belong in the agent group's `members`.

```yaml
- id: is_crisis
  type: bool
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  initial_value: false
  bounds: null
  exposed_to: []
  expression: "energy < 0.2 or health < 0.2"
```

**Effect modifications:**
```yaml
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
# In the agent group's members
- id: in_crisis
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
    eligibility: continuing
    when: 'in_crisis'
    value: '-0.1'
    weight: '1.0'
```

### Function Call Examples

**Range clamping:**
```yaml
# Add energy, clamp to [0,1]
value: "clamp(energy + 0.2, 0.0, 1.0)"

# Ensure non-negative
value: "max(health - 0.05, 0.0)"
```

**Math operations:**
```yaml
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

Each message starts with a code, the file and the line, and names the field. The code
depends on the declaration that holds the expression. The examples below are
wrapped to fit.

**Unknown name** in an effect command, `motivation + 0.1`:
```
[EFFECT-COMPILE] effects.yaml:19 - Effect 'probe': effect_definitions[0].on_tick[0].value:
expression 'motivation + 0.1' is refused: 'motivation' names no variable or item state an effect
pipeline can read. A variable is its bare id, read in this world by its declared scope; the state
of the item a context is bound to is 'item.<name>'.
```

A reward term that reads an undeclared `stamina` gets the same text under `DRIVE-TERM`, with
`a drive term can read`.

**Type mismatch** in a reward term's `when`, `energy and health`:
```
[DRIVE-TERM] drive.yaml:10 - levels/L1_full_observability/drive:extrinsic[0].when: expression
'energy and health' does not type-check: Logical operator and requires bool operands, got
incompatible types float and float
```

Compare first: `(energy > 0.5) and (health > 0.5)`.

**Branch type mismatch** in a reward term's `value`, `if energy < 0.2 then 1 else 0.5`:
```
[DRIVE-TERM] drive.yaml:11 - levels/L1_full_observability/drive:extrinsic[0].value: expression
'if energy < 0.2 then 1 else 0.5' does not type-check: If branches must have same type. Got int
(true) and float (false). Multiply the int by 1.0 to make it a float
```

Give both branches one type: `if energy < 0.2 then 1.0 else 0.5`.

### Schema Requirements

Expressions require a schema defining available variables and their types:

**VFS expressions:**
```python
schema = {
    "energy": "float",
    "health": "float",
    "tick": "int",
    "is_night": "bool",
}
```

**Effect expressions:**
```python
schema = {
    "energy": "float",
    "health": "float",
    "intensity": "float",
    "elapsed_ticks": "int",
    "duration_remaining": "int",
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

The compiler checks expressions and binds references before execution.
The runtime processes batches of worlds. Cost depends on the operations,
batch size, element widths and device. Eager branches can both incur work.

Name a repeated pure calculation to share its result within a single
evaluation. For example, define `x1 = x0 + x0`, then `x2 = x1 + x1`
and continue up to `x8`. One rule reading `x8` from a live input needs
eight additions. A later command, another rule or a scheduled profile
evaluation checks its own inputs and performs its own work. See
[evaluation order](variables.md#transition-phases-and-evaluation-order).

## Best Practices

### 1. Always Use Parentheses for Clarity

Precedence rules are correct but not always intuitive. Use parentheses to make intent explicit:

```yaml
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
# energy is bounded [0, 1]: the engine holds the write to its bounds
value: "energy + 0.2"

# A narrower cap than the declared bounds
value: "clamp(energy + 0.2, 0.0, 0.8)"
```

### 3. Use Consistent Types in Conditionals

Both branches must have the same type:

```yaml
# Bad - type mismatch (int vs float)
expression: "if energy < 0.2 then 1 else 0.0"

# Good - both float
expression: "if energy < 0.2 then 1.0 else 0.0"
```

### 4. Avoid Complex Nesting

Break complex expressions into VFS computed variables:

```yaml
# Bad - hard to read (an effect command's value)
value: "if (energy < 0.2 or health < 0.2) and (tick % 24 >= 18) then 2.0 else (if energy < 0.5 then 1.0 else 0.0)"
```

Good - name the parts as VFS variables:

```yaml
# Excerpts from the complete declarations under Complex Expressions.
# In the agent group's members
- id: is_crisis
  type: bool
  expression: "energy < 0.2 or health < 0.2"

# In variables.declarations
- id: is_night
  type: bool
  expression: "tick % 24 >= 18"
```

```yaml
# In effects.yaml, the command's value reads them by name:
value: "if is_crisis and is_night then 2.0 else (if energy < 0.5 then 1.0 else 0.0)"
```

### 5. Use Meaningful Variable Names

Choose descriptive names for expression variables in the agent group's `members`.

```yaml
# Bad
- id: x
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
# Tiered crisis bonuses: 2x for severe (<0.1), 1.5x for moderate (<0.2)
value: "if energy < 0.1 then 2.0 else (if energy < 0.2 then 1.5 else 1.0)"
```

### 7. Test Expressions Where They Run

In a scratch copy of the pack, `uv run python -m townlet.universe validate <pack>` compiles every level and
refuses a type or reference error at the expression's line. `uv run python -m townlet.universe check`
then steps the level and reports, among other things, a rule whose condition never held and a
`requires` that never held or never failed.

### 8. Avoid Division by Zero

Use `max()` to ensure non-zero denominators:

```yaml
# Bad - can divide by zero
expression: "energy / health"

# Good - ensure denominator >= 0.001
expression: "energy / max(health, 0.001)"
```

### 9. Prefer `max()/min()` Over Conditionals

For simple clamping, use functions instead of if-then-else:

```yaml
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

- `has_item()` and `count_items()`. Use [`contains` and `count`](#named-collections) for declared collections.
- Nearest-agent queries: `nearest_agent()`
- Array types (`list[int]`, `list[float]`), `len()`, `slice()`
- Lambda expressions and higher-order functions

---


## See Also

- [Your own functions](functions.md)
- [Groups and members](groups.md)
- [Item state, actions and spatial placement](items.md)
- **VFS Configuration**: `docs/config-schemas/variables.md` - Variable definitions and computed variables
- **Effects System**: `docs/config-schemas/effects.md` - Effect value expressions
- **Drive**: `docs/config-schemas/drive.md` - Reward terms, the drive read context and the reward recipes
- **Implementation**: `src/townlet/world/expression/` - Parser, evaluator, type checker source code
- **Tests**: `tests/test_townlet/unit/world/expression/` - Expression system test suite
