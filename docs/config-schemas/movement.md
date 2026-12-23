# Movement

A `movement` declaration says which [function](functions.md) decides each action's move, and which
one, if any, sees the result. Every pack with space needs it. Every action is covered, including
actions that do not move, because gravity or wind acts on an agent that waits.

This pack moves agents exactly as they ask. Copy both declarations, then edit the function.

```yaml
functions:
  version: "1.0"
  functions:
    - name: standard_move
      parameters: {move: vector}
      returns: vector
      writes: []
      body:
        - {return: "move"}

movement:
  version: "1.0"
  attachments:
    - commands: all
      move: standard_move
      after_move: null
```

The name `standard_move` has no special meaning. A function that returns its input and writes nothing
is never run, whatever you call it.

## Fields

Every field is required.

| Field | Meaning |
| --- | --- |
| `commands` | `all`, or a list of action names. The names include `INTERACT`, custom actions, object actions and actions that a level disables. |
| `move` | A function with one `vector` parameter that returns a `vector` |
| `after_move` | A function with three `vector` parameters that returns nothing. Write `null` for none. |

Each action belongs to exactly one attachment. `all` therefore stands alone. A pack default can be
replaced by a declaration in `levels/<level>/`. The replacement is whole, so it covers every action
again. Two levels of one pack can fall at different rates this way.

An aspatial pack has nowhere to move and cannot declare `movement`.

## What the functions receive

A vector counts **standard moves** along each axis: cells on a grid, or multiples of `movement_delta` in
continuous space. `DOWN` is `(0, 1)` on a square grid and `WAIT` is `(0, 0)`.

| Argument | Meaning |
| --- | --- |
| The `move` function's parameter | The action's own vector |
| First `after_move` parameter | The same vector, as asked |
| Second | What the `move` function returned |
| Third | What the space allowed, after edges and walls. On a wrapped axis whole laps count. On a bouncing axis it is the net change. |

Both functions can also read world and agent variables, `tick`, `agent_id`, `acted("NAME")`,
`acted_movement()` and the position functions. `stride` is the length of one standard move in world units, 1.0 on
every grid. Neither can draw, read a history or ask about this tick's interaction. To use a random gust, declare a
[variable that draws](variables.md#random-draws) and read it by name.

**A position function reads where the agent stands when the function runs.** A `move` function reads the
starting position. An `after_move` function reads the new one. The third vector already says how the agent
got there, so the starting position would add little, and a landing rule such as
`in_range("Net", 1.0)` needs the place where the agent landed.

## Order in a tick

1. The `before_movement` rules and action writes commit.
2. Each live agent's `move` function runs. It reads what step 1 committed.
3. The space resolves the vector against edges and walls. What the function wrote is held to its declared bounds and
   stored, and the agent's position and velocity change.
4. The `after_move` function runs. It reads what step 3 stored. Its writes are held to their bounds and stored.
5. Object and custom command lists run, then `after_movement`, then interactions.

Interactions judge reach where the agent ended up. A worker blown away from a three-tick job is
[interrupted](affordances.md#restarting-a-three-tick-interaction).

## Legal actions and costs

Legal actions depend on the action's own vector and never on the function. A legal move can come to
nothing, and hidden wind stays hidden.

`acted_movement()` says that the agent chose a movement action. Being pushed costs nothing and a longer move costs the same
as a short one, unless you charge for the third vector in `after_move`.

## Example: falling

```yaml
functions:
  version: "1.0"
  functions:
    - name: fall
      parameters: {move: vector}
      returns: vector
      writes: [fall_speed]
      body:
        - {modify: fall_speed, value: "fall_speed + 1.0"}
        - {return: "move + vector(0.0, fall_speed)"}
    - name: land
      parameters: {asked: vector, decided: vector, travelled: vector}
      returns: null
      writes: [fall_speed]
      body:
        - {modify: fall_speed, value: "where(gather(travelled, 1) < gather(decided, 1), 0.0, fall_speed)"}

movement:
  version: "1.0"
  attachments:
    - commands: all
      move: fall
      after_move: land
```

`fall_speed` is an ordinary agent member that you declare in [groups](groups.md).

## Moves a space refuses

A grid needs whole cells. Round the vector yourself, and keep the remainder in a variable if it should
add up over several ticks. A fraction, a value that is not finite or a move of 16,777,216 cells or more (moves are float32,
which cannot tell larger whole numbers apart) stops the run with
the function, world, tick and vector. Nothing of that tick is kept, including what the function wrote.

## Cost, identity and inspection

Actions whose functions do the same work share one run for each tick, for all worlds together. `after_move: null` costs nothing.

Hashes cover what the functions do and not their names, files or grouping. Changing the arithmetic changes
the level's `movement` hash, so an old checkpoint cannot resume.

`uv run python -m townlet.universe inspect PACK --level LEVEL` shows what each action runs, with the functions it calls,
their lines, reads, writes and expansion. When a function can change a move, `check` also reports the longest move it
decided and the longest an agent travelled. See the [diagnostics](../compiler-diagnostics.md#movement) for each refusal.
