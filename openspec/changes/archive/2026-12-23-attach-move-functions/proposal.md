# Proposal

## Why

An author cannot make anything push an agent today. Each movement action
looks up a fixed step in [a table](../../../../src/townlet/environment/action_executor.py#L90)
and only those actions change a position. Wind, gravity, drag, a heavy bag
or a slippery floor cannot alter the step, so an agent that waits in
mid-air stays there. The [Strata review](../../../../docs/design/space.md#how-hard-to-push)
already calls for VFS to define how a choice becomes movement and for
Strata to resolve the result.

John settled the shape on 22 December 2026. Strata provides a hook for
each command and the operator has to attach a move function to it. The
command sets the move vector. The function decides "what is the real
movement if anything", and the standard move is times 1.0. The compiler
takes exactly one function per command. That function is an ordinary
function in the C sense, usually a small wrapper that calls helpers,
including one that records the unmodified move in VFS for later use.
Templates such as basic physics supply gravity, lift and drag as VFS
functions the author can call or replace. He then settled the design's
[four policy questions](design.md#what-john-ruled), and the
[decision list](../../../../docs/architecture/OPEN_QUESTIONS.md#move-functions)
records them.

## What Changes

- Add authored functions to VFS. A function has typed parameters, local
  names, a result and a body that calls other functions. A function that
  writes names every variable it can write, including through its helpers.
- Add vectors to the expression language: construct one, add and subtract
  two of the same width, scale one by a number and round one.
- Add a `movement` declaration. Every command in the pack, including
  waiting, interacting and object actions, attaches exactly one move
  function. A missing or repeated attachment is a compile error with no
  engine fallback. Starters carry the standard function.
- Run the attached function every tick for every live agent. The command's
  own vector is the input, and it is zero for a command that does not move.
- Let Strata resolve the returned vector. A move longer than one cell
  stops before the first wall. Today only the destination is checked, so
  a two-cell move would pass through a one-cell wall. A fractional grid
  move is an error instead of being cut to a whole cell silently.
- Add a second hook that runs after Strata, so a function can record how
  far the agent really travelled.
- **BREAKING** Every pack with space must declare its functions and
  attachments. Shipped packs attach the standard function and keep the
  same positions. The declaration, compiled and identity versions move.

## Capabilities

### New Capabilities

- `authored-functions` — Named VFS functions with typed parameters, visible writes and vector values.
- `move-functions` — One attached function per command decides the real move, every tick.
- `movement-resolution` — Strata resolves any returned vector against walls, edges and the lattice, and reports the move it made.

### Modified Capabilities

None. The change relies on the [spatial observations](../../../specs/spatial-observations/spec.md),
[interaction resolution](../../../specs/interaction-resolution/spec.md) and
[expression evaluation](../../../specs/vfs-expression-evaluation/spec.md)
baselines and leaves their requirements as they are.

## Impact

This change covers the expression checker and evaluator, the transition
compiler, the declaration families, the movement step, the grid
substrates, shipped packs and their identities, and the configuration and
architecture references. The policy network, action IDs, action masks,
observation layout, replay and recording formats keep their contracts.

It delivers part of [W3 and C2](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#2-connect-consumers-to-vfs)
in the remediation plan: authored direction and magnitude, and typed
functions. Land it after [command isolation](../2026-12-23-complete-command-isolation-and-allocation/proposal.md),
which changes the same transition compiler and pack identities.

It ships no physics template, because templates have no import mechanism
yet. A worked pack shows gravity, drag and lift as ordinary functions,
which `std/physics` can later package unchanged. Direct vector control by
a brain, falling items, continuous walls, crossing events, several agents
in one world, condition-triggered ticks and cross-world references stay
in their own work.
