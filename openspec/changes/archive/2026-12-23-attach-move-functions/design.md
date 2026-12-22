# Design

## Context

The [proposal](proposal.md) follows John's design of 22 December 2026.
This review read the source and documents at `a0ebc000fff`. Nothing was
run, so statements about current behaviour are readings of the source.

What exists at that revision:

- [The movement step](../../../../src/townlet/environment/action_executor.py#L73)
  looks up a step by action ID and passes it to the substrate. Item and
  custom command lists run afterwards. Nothing else changes a position.
- [Vector arithmetic is refused](../../../../src/townlet/world/expression/types.py#L84).
  `move * 1.0` does not type-check on a vector, and the reference lists
  operators on vectors as a [future extension](../../../../docs/config-schemas/expressions.md#future-extensions).
- [Transition writes](../../../../src/townlet/vfs/vtc.py#L639) fill a vector
  with a constant only. Recording a live move needs more.
- Author-defined functions are [a target](../../../../docs/architecture/VFS.md#7-expressions)
  and are not built.
- [Command lists](../../../../src/townlet/environment/action_executor.py#L115)
  run one world at a time on the host. Transition programs run over the
  whole batch.

## Goals / Non-Goals

**Goals.** Give every command one replaceable move function. Keep Strata in
charge of position. Make every write a function can cause visible. Leave
current packs moving exactly as they do today once they attach the
standard function.

**Non-Goals.** The proposal lists the work left out. Two exclusions follow
from this design. Ground items have a position and take no command, so
nothing here makes a dropped item fall. Bounce reflects position, and an
author who stores a velocity has to reverse it.

## What John ruled

| Ruling, 22 December 2026 | Where it applies |
| --- | --- |
| Strata provides command hooks, and the operator has to attach move functions to them. | [One function per command](#one-function-per-command) |
| The command sets the move vector. The function modulates it to give the real movement, if any. The standard move is times 1.0. | [Units](#a-vector-counts-standard-moves) |
| "the compiler takes exactly one for each command" | [One function per command](#one-function-per-command) |
| The functions are "just C functions". Good style keeps them small and uses other functions to call helpers. He withdrew the word "chain". | [Functions](#functions-in-the-c-sense) |
| A helper can record "the exact unmodified path I took" in VFS for later use. | [Writes](#a-function-names-what-it-writes) |
| Templates calculate gravity, drag and lift, or at least make them available as VFS functions. The author uses a generic one or writes their own. | [Physics](#physics-from-ordinary-functions) |

| A move function may send an agent further than the command asked, with no automatic charge. This amends q31. | [Legality and cost](#legality-and-cost-of-moving) |
| The mask judges the move the agent asks for, not the one it will get. | [Legality and cost](#legality-and-cost-of-moving) |
| A function lists its helpers' writes, checked by the compiler. | [Writes](#a-function-names-what-it-writes) |
| The length of a tick is declared once in the pack, and templates are required to take it from there. | [Physics](#physics-from-ordinary-functions) |

The last four rows were [OBVIOUS] questions in the first version of this
design. John took the default on each. The [decision list](../../../../docs/architecture/OPEN_QUESTIONS.md#move-functions)
records the policy each one settles.

Everything else below is proposed. That includes running the function for
commands that do not move, the unit of a vector, the
declaration layout, the order of statements, the ban on draws, the path a
long move follows and the shape of the second hook.

## Decisions

### One function per command

Add a `movement` declaration at level scope with a pack default, like
`rules` and `arena`. A level's own declaration replaces the pack's whole,
so one level can be on the moon. The spelling below is settled and built.
It matches the other families: a wrapper key, a quoted `version`, one list
of entries, names for references and an explicit `null` where nothing runs.
See the [reference](../../../../docs/config-schemas/movement.md).

```yaml
movement:
  version: "1.0"
  attachments:
    - commands: [UP, DOWN, LEFT, RIGHT]
      move: my_move
      after_move: land
    - commands: [WAIT, INTERACT]
      move: my_move
      after_move: land
```

The attachments must cover the pack's whole composed vocabulary once:
substrate moves, `INTERACT`, custom actions and object actions, whether or
not a level enables them, because all levels share the action IDs.
`commands: all` is allowed because the author writes it. A missing command
and a command listed twice are both compile errors that name the command.

**Every command attaches one, including those that do not move.** This
closes the mid-air gap. A waiting agent's vector is zero, so the function
has to be able to add a move as well as scale one. The function runs once
per tick for each live agent.

**No engine fallback.** This follows John's rulings on [declared limits](../2026-12-23-complete-command-isolation-and-allocation/design.md#declared-execution-limits)
and [template defaults](../../../../docs/architecture/OPEN_QUESTIONS.md#template-defaults-and-execution-limits).
The standard function is one line in the pack that returns its input.
Starters carry it. The engine has no built-in one.

**One entry never overlaps another.** `commands: all` covers everything, so
it stands alone. There is no "all except", because a later action would
join a group its author never looked at.

An aspatial pack has no vector. It declares no `movement`, pays nothing
for it and gets a compile error if it tries.

### Functions in the C sense

```yaml
functions:
  version: "1.0"
  functions:
    - name: record_asked
      parameters: {move: vector}
      returns: null
      writes: [asked_move]
      body:
        - {modify: asked_move, value: "move"}
    - name: fall
      parameters: {move: vector}
      returns: vector
      writes: [fall_speed]
      body:
        - {modify: fall_speed, value: "fall_speed + gravity"}
        - {return: "move + vector(0.0, fall_speed)"}
    - name: my_move
      parameters: {move: vector}
      returns: vector
      writes: [asked_move, fall_speed]
      body:
        - {call: "record_asked(move)"}
        - {let: falling, value: "fall(move)"}
        - {return: "with_drag(falling)"}
```

A body is a list of statements that run in order: `let`, `modify`, `call`
and one final `return`. The first two keep the meaning they have in
[command lists](../../../../docs/config-schemas/effects.md#command-pipeline-language).
A statement sees the writes of the statements before it, as in C.
Parameters and locals belong to the function and cannot shadow a variable.
There are no loops and no recursion, so a function always finishes and
needs no execution limit. Calling cycles are refused with the path.

**Why these are not command lists.** A command list runs per world on the
host. A move function runs for every agent on every tick, so it lowers to
a transition program that runs over the batch. Item, effect and delay
commands are therefore unavailable in a function body.

**Reads.** A move function reads committed VFS state after the
`before_movement` phase, the decision tick, `acted("NAME")` and the
position functions at the starting position. It cannot read this tick's
interaction, which has not happened yet, or history directly.

**Draws.** A move function cannot draw. For a gust of wind, declare the
draw as an expression variable and read it by name. A custom action's
[`when`](../../../../docs/config-schemas/enabled_actions.md) already works
that way. The draw keeps one identity however many functions read it.

### A function names what it writes

[VFS §7](../../../../docs/architecture/VFS.md#7-expressions) and [Compiler
quality](../../../../docs/architecture/COMPILER.md#compiler-quality) plan
typed pure functions and say a call cannot hide a write inside a pure
predicate. John's recorder has to write. Both hold with two kinds of
function and one rule about where each can be called.

| | Pure function | Writing function |
| --- | --- | --- |
| Signature | `writes: []` | `writes:` names each variable |
| Body | `let` and `return` | Adds `modify` and `call` |
| Callable from | Any expression that could contain its body | Only as a whole statement in another writing function, or as an attached hook |

A writing function can never appear inside a condition, a mask, a reward
or a larger expression. The existing rule survives as written and gains a
second kind of function beside it.

**A caller's list includes its helpers' writes (ruled).** `my_move` calls `fall`,
so it lists `fall_speed`. The compiler works out the full set and refuses
a list that is missing a name or carries an extra one, showing the call
path. C has no such list. The reason for it is libraries. If a later
version of a template's helper starts writing another variable, the
author's own file stops compiling until they agree to it.

A move function writes the acting agent's own members only. World state
stays with rules, where several writers already have a declared order.
This also keeps two agents in one world from racing once they exist.

Each hook commits once when it finishes, with declared bounds applied.
Exactly one function runs per agent per hook, so no priority is needed.

### A vector counts standard moves

The command's vector is the one the action table holds today. `(1, 0)` is
one standard move along the first axis: one cell on a grid, or one
`movement_delta` in continuous space. The function returns the same unit
and Strata applies the distance.

This differs from passing world units, which would suit gravity better.
World units would first round `movement_delta` into float32, and the
[continuous substrate](../../../../src/townlet/substrate/base.py#L30) takes
care to avoid exactly that so a long wrapped move keeps its last partial
lap. Counting standard moves makes John's times 1.0 exact, bit for bit.
A physics function converts once through the read-only name `stride`, the
length of one standard move in world units. It is 1.0 on every grid.

A `vector` has the rank of the pack's stratum and float32 elements, so one
function can serve a grid and a continuous pack of the same rank. Axes keep
their existing signs. `DOWN` is positive on the second axis of a square
grid, and a physics function takes the direction of down from the author.

### Vector values

Add to the closed expression language: `vector(x, y, ...)`, `+` and `-`
between vectors of one width, `*` and `/` by a number, unary minus, and
`floor`, `ceil` and `round` per element. Refuse vector times vector,
because authors disagree on what it means. `gather`, `where` and
`distance` already work. Every consumer gains these. A writing function
can store a live vector in an agent member of the same width. Action
writes and rules keep their constant-only rule for now.

### Strata resolves the result

Position stays with Strata under [q31](../../../../docs/architecture/STRATA.md#8-position-is-substrate-state-not-an-agent-variable).
A function returns a request. It never receives a way to set a coordinate.
Longer and fractional requests expose two gaps in the grid code.

**Walls.** [The wall check](../../../../src/townlet/substrate/grid_geometry.py#L162)
looks at the destination alone, which is enough for one-cell moves.
Resolve a longer move in this order.

1. Apply the edge rule to the whole vector on each axis, as today. Clamp
   shortens it, sticky drops an axis that would cross, and wrap and
   bounce carry on.
2. Walk the remaining path one step at a time through connections the
   topology has. With `diagonals: true` a step can move both square axes
   at once. Otherwise each step moves one axis. Spread the steps along the
   line and give ties to the lower axis.
3. Stop in the last free cell before a wall.

A one-cell move gives the same answer as today. A path cannot reach a
region that [arena validation](../../../../src/townlet/universe/validation/grid_routes.py)
calls disconnected. The agent stops at a wall and does not slide along it.
Keep `apply_movement` unchanged for [item placement](../../../../src/townlet/items/manager.py#L385)
and masks, and add the path walk beside it.

**Fractions.** Today a grid would cut 0.7 cells to zero without saying so,
because the substrate converts the step to an integer. The review requires
[an explicit mapping to legal steps](../../../recovery/strata-review.md#what-belongs-in-the-design).
Accept a float vector whose elements are whole, so `move * 1.0` works.
Raise a located error for any other element. The author chooses the rounding
and can keep the remainder in VFS until it adds up to a cell.

```yaml
- name: whole_cells
  parameters: {move: vector}
  returns: vector
  writes: [carry]
  body:
    - {let: total, value: "move + carry"}
    - {let: cells, value: "round(total)"}
    - {modify: carry, value: "total - cells"}
    - {return: "cells"}
```

A vector that is not finite raises the same kind of error. So does a grid
move of 2^24 cells or more, because float32 rounds 2^24 + 1 to 2^24 and the
request may no longer be the one the author computed.

### The second hook

Only Strata knows where the agent stopped. `after_move` names one function
per attachment, or an explicit `null`. It takes three vectors and returns
nothing.

| Argument | Meaning |
| --- | --- |
| `asked` | The command's own vector |
| `decided` | What the move function returned |
| `travelled` | What Strata applied, in the same unit |

`travelled` counts the distance along each axis, so a full lap on a wrap
axis reads as a lap. The [velocity reading](../../../../docs/architecture/STRATA.md#73-partial-observability)
keeps its meaning and still reads zero there. On a bounce it is the net
change in position.

A position function in this hook reads the new position. The travelled
vector already gives the way there, and nothing else would tell the function
where the agent landed. In the move function it reads the starting position.

Physics needs this hook. A falling agent has to lose its fall speed on
landing, and `decided` alone cannot say that it landed.

### Order within a tick

1. Commit the `before_movement` phase.
2. Run each live agent's attached function on its command's vector.
3. Strata resolves the result. Commit what the function wrote, then update
   position and velocity.
4. Run the attached `after_move` function. Commit.
5. Run item and custom command lists, then `after_movement`, as today.

The function's writes wait for Strata to accept the move. The first draft
committed them before that, so a refused move would have left its writes
behind.

Interactions resolve after all of this, so reach is judged where the agent
ended up. A worker blown away from a job mid-shift is interrupted under the
[existing rule](../../../../docs/config-schemas/affordances.md#restarting-a-three-tick-interaction).
`INTERACT` can be legal at entry and find nothing in reach.

### Legality and cost of moving

**The mask judges the move the agent asks for (ruled).** It keeps using the
command's own vector and never runs a move function. Running one would
need a speculative call for every action, including functions that write.
It would also tell the brain about hidden wind through its list of legal
choices, which [VFS §4.2](../../../../docs/architecture/VFS.md#42-what-it-means-today)
warns about. The price is that a legal move can come to nothing, and a
masked one might have worked.

**A longer move carries no automatic charge (ruled).** Being pushed costs
nothing, and a longer stride costs the same as a short one, unless the
author charges for `travelled`. `acted_movement()` keeps meaning that the
agent chose to move. This amends q31, whose accepted wording said rules
"can't teleport around movement costs". Strata still blocks the teleport
half. Movement costs have been ordinary authored rules since q24, and the
cost half now rests on the author.

### Physics from ordinary functions

The worked pack is a side view on a grid with eight rows. Its functions
supply gravity, drag and lift, each with its own visible settings. With
gravity 1, an agent that starts at row 0 and only waits is at rows 1, 3
and 6 after three ticks. On the fourth tick it asks for 4, travels 1 and
lands on row 7. `land` sees the difference and sets its fall speed to zero.

The author swaps `with_drag` for their own function by editing one line.
Later, `std/physics` can package the same declarations with no engine
change.

Gravity in metres per second needs to know how long a tick is, and a time
template needs the same number. **The pack declares it once, and a template
takes it from there (ruled).** A template never supplies its own, so time
and physics cannot disagree. A pack can already declare the number as a
global with `writable_by: []`. The worked pack does, and its functions take
it as an argument. Template import has to enforce the rule once it exists.

### Identity, inspection and saved runs

The lowered programs join the transition schedule, so they enter
`transition_graph_hash`, `vfs_hash` and the resume gate. Renaming a helper
or moving a function between files changes no identity, because the hash
covers the expanded program. Changing gravity does.

Inspection lists, for each command, its attached functions, every function
they call with its file and line, the full set of variables they read and
write, and the expanded program.

Recordings store positions, so replay reads them and never re-runs a
function. Function state is ordinary VFS state and follows its declared
lifetime through saves. A pack that wants the asked move in a recording
declares it as a variable.

### Cost

Work grows with the number of distinct attached functions, not with
commands or worlds. Each distinct function runs once per tick over the
batch, masked to the agents whose command attaches it. A function that
returns its input unchanged lowers to today's lookup. Walled grids add one
check per step of the longest move in the batch, and one-cell moves keep
today's single check.

## Risks / Trade-offs

- **Every spatial pack breaks at once.** The edit is mechanical: one
  function and one attachment. The error names the missing part and shows
  both. This is allowed under the standing policy of [no backward
  compatibility](../../../../docs/architecture/OPEN_QUESTIONS.md) before
  release.
- **Large moves in walled wrap or bounce arenas.** The walk could repeat
  the same laps, so a path that retraces itself is walked once. That alone
  does not bound the work: a vector such as (1000001, 1000000) drifts for
  about a million steps before it repeats. Let T be the sum of the axis
  lengths, counting a bounce axis there and back. If more than T(2T + 1)
  steps are new, drop whole laps in proportion. The end point stays and the
  direction stays close. On an 8 × 8 wrap grid that begins above 528 steps.
  Past it, a move that meets a wall can stop in another cell than the full
  line would. Report the longest move in `check`.
- **Reachability advice can be wrong.** `GRID_TRAVEL` assumes the
  command's vector. Say so in the advice when an attached function does
  not return its input.
- **A wrapped seam has two spellings.** An agent placed exactly on the
  upper end of a wrapped continuous axis is stored there until a move
  passes through the substrate. Today `INTERACT` does that with a zero step
  and `WAIT` does not. Once both run the hook, both store the lower end.
- **An agent pressed against a ledge can hang.** With diagonals enabled, a
  blocked diagonal step stops the whole move, as today. Sliding is a
  separate Strata choice.
- **The function language could grow.** It has no loops, recursion, draws
  or scheduling. A request for one is evidence of a missing primitive.

## Migration Plan

1. Land after `complete-command-isolation-and-allocation`, and re-record
   the pack identities once with this change.
2. Add functions and vectors first. They change no pack's behaviour.
3. Add path resolution, which leaves one-cell moves alone.
4. Add the hooks and migrate every spatial pack in the same commit.
   Compare positions with the parent revision on fixed actions.
5. Refuse older artifacts and checkpoints with the version named. Roll back
   by restoring the previous revision and its artifacts together.

The [lifecycle repairs](../2026-12-23-correct-vfs-lifecycle-outcomes/proposal.md) and
[training controls](../2026-12-23-connect-training-controls-and-observation/proposal.md)
touch no movement code. They share only the identity records, so whichever
lands later re-records them.

## Open Questions

None. John settled the four questions this design raised on 22 December
2026. They are the last four rows of [what John ruled](#what-john-ruled).
