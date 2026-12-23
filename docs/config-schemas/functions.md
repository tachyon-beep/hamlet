# Functions

A `functions` declaration names a calculation so that several places can use it. It is
optional, belongs to the whole pack and has no privileges: a call means exactly what you
would get by writing its body out at that place.

There are two kinds. A **pure** function gives a value and changes nothing. Call it in any
[expression](expressions.md). A **writing** function changes variables of the acting agent.
It never appears in an expression.

```yaml
functions:
  version: "1.0"
  functions:
    - name: in_window
      parameters: {phase: scalar, start: scalar, length: scalar, period: scalar}
      returns: bool
      writes: []
      body:
        - {let: since, value: "(phase - start + period) % period"}
        - {return: "since < length"}
    - name: fall
      parameters: {move: vector}
      returns: vector
      writes: [fall_speed]
      body:
        - {modify: fall_speed, value: "fall_speed + 1.0"}
        - {return: "move + vector(0.0, fall_speed)"}
```

With `in_window` declared, an affordance can say
`available_when: "in_window(day_phase, 22, 8, 24)"` and a reward term can use the same call.

## Fields

Every field is required.

| Field | Meaning |
| --- | --- |
| `name` | The name to call. It cannot be the name of a [built-in function](expressions.md#function-reference). |
| `parameters` | Each parameter's name and type, in call order. `{}` for none. |
| `returns` | `scalar`, `int`, `bool`, `vector`, or `null` for a writing function that gives no value |
| `writes` | Every variable that a call can change, including through the functions it calls. `[]` makes it pure. |
| `body` | Statements, run in order |

| Statement | Effect |
| --- | --- |
| `{let: NAME, value: EXPRESSION}` | Name a value for the statements below. A name is given once. |
| `{modify: VARIABLE, value: EXPRESSION}` | Set a variable of the acting agent |
| `{call: "f(x)"}` | Run a writing function and drop its result |
| `{return: EXPRESSION}` | Give the result. Last statement, present exactly when `returns` is not `null`. |

A body has no loop, draw, delay, item command or effect command, and no function can reach itself.

## Types

| Type | Accepts |
| --- | --- |
| `scalar` | A `scalar`, or an `int` stored as a `scalar` first |
| `int` | An `int` |
| `bool` | A `bool` |
| `vector` | A vector of floats with one element for each axis of the [stratum](declarations.md) |

Vectors match by width and element type. On a grid with two axes, a `vector` accepts a
`vec2f` and a `vecNf` with `dims: 2` alike. It refuses a `vec3f`, and a `vec2i`
until you multiply it by `1.0`. An aspatial pack has no axes, so it cannot declare a `vector`.

A wrong argument is refused at the call, with the function, the parameter and both types.

## Names

A body can read variables, the reserved names of the place that calls it, its parameters
and the locals above the current statement. A parameter or local cannot share a name with a variable, a
collection, an item member, a function, a reserved name or another name in the same
function. The refusal shows both declarations. Two functions can each have a local `start`.

## Pure functions

A pure function can read whatever its caller can read. If the body needs something the
caller lacks, such as a history call in a rule, that call is refused. The message
names the call and the line inside the function. A function that nothing calls is checked too.

Each argument and each `let` is worked out once, however often the body uses it. An argument that draws is drawn
once: both reads of `x` in `x + x` see the same number. Eight nested calls that each double their
argument cost eight additions. A `let` whose value is invalid in some worlds, for example a
division by zero, does harm only where the result uses it.

An argument that the body never uses must still be valid. It is not worked out.

## Writing functions

Each statement sees the writes above it. After `{modify: fall_speed, value: "fall_speed + 1.0"}`
the next line reads the new speed, and so does a computed variable that depends on it.
Arguments and locals keep the value they had when they were set.

A target must be a member of an agent [group](groups.md) that the engine may write and that has no
`expression` of its own. The value is stored under the same rules as any other `modify`, with
one addition: a vector can be calculated, if its width and element type match the
target's. Declared bounds apply once, to the final value.

`writes` must list exactly the variables that a call can change. If a helper starts to write
another one, every function that reaches it is refused until its own list agrees.
The message shows the path, for example `my_move → fall → bruises`.

Call a writing function as a whole statement: `{call: "fall(move)"}`, or
`{let: moved, value: "fall(move)"}` to keep its result. A call inside a longer expression, a
rule, a condition or a reward is refused and the write is named.

A writing function runs when a declaration attaches it. The [`movement` declaration](movement.md) attaches
functions to each action, to decide its move and to react to the result. A writing function that nothing
attaches or calls is still checked in full.

## Identity and inspection

Hashes cover what a call means and not how it is spelled. Naming a calculation, renaming a function, moving it to
another file or adding one that nobody calls changes no hash. Changing its arithmetic changes the
hash of every declaration that calls or attaches it.

`uv run python -m townlet.universe inspect PACK --level LEVEL` lists each function with its
expansion, reads, writes and line, and shows what every calling expression became.

One expression can hold up to 128 levels of nesting after expansion, and one writing
function can take up to 4,096 steps with everything it calls. [Resource estimates](declarations.md#resource-estimates)
gives the reason for each limit. See the
[diagnostics](../compiler-diagnostics.md#functions) for each refusal.
