# Strata: the space subsystem

[Decisions](DECISIONS.md#later-amendments)
· [Declaration contract](../config-schemas/declarations.md#level-arenas)

Strata defines space, resolves movement and supplies the geometry used by
masks, expressions and observations. [UAC](UAC.md) defines what an action
does, [VFS](VFS.md) controls publication and [BAC](BAC.md) chooses through
the compiled interface. [Visualisation](VISUALISATION.md) uses the reported
geometry. Moving a label in the viewer cannot change a distance or a legal move.

The [four Strata decisions](../design/space.md#what-belongs-in-the-design)
distinguish the core design from extensions. The table separates both from
the current implementation.

---

## Status

| Capability | Status | Evidence |
| --- | --- | --- |
| Pack `stratum` (kind of space) and per-level `arena` (extent, edges, walls, zones, placement, spawn) | Built | [`SubstrateConfig`](../../src/townlet/config/stratum_config.py), [`GridArena`, `ContinuousArena`](../../src/townlet/config/arena_config.py) |
| Five substrate families: `grid`, `gridnd`, `continuous`, `continuousnd`, `aspatial` | Built | [`SubstrateConfig.type`](../../src/townlet/config/stratum_config.py), [`SubstrateFactory.build`](../../src/townlet/substrate/factory.py) |
| Boundary modes `clamp`, `wrap`, `bounce`, `sticky`, per axis on grids | Built | [`Boundary`](../../src/townlet/config/arena_config.py), per-substrate [`resolve_move`](../../src/townlet/substrate/base.py) |
| Blocked cells and character maps (grids only) | Built | [`GridMap`, `GridArena.blocked`](../../src/townlet/config/arena_config.py), [`resolve_move`, `mask_blocked_moves`](../../src/townlet/substrate/grid_geometry.py) |
| Zones for placement and spawn | Built | [Current arena](../../src/townlet/config/arena_config.py). Expressions cannot yet read a zone. |
| Spatial queries, weighted starts and per-actor reach and sensing rules in VFS | Target | [Experiment values](VFS.md#experiment-values), §§2, 6 and 7.3 |
| Partial visibility on every spatial family | Built | [`SpatialSubstrate.visible`](../../src/townlet/substrate/base.py) |
| 0-D (`aspatial`) stratum | Built | `substrate/aspatial.py`; runnable pack `configs/aspatial_test` |
| `temporal_support` | Current switch | Separately permits delayed commands and participates in the legacy clock wiring (§9). |
| Time of day and dates | Authored with VFS | Current window and display consumers still depend on the level period (§9). |
| Walls in the observation (`structure` token) | Built | Whole regions or local fragments (§7.4) |
| Discrete line | Core design, pending | Grids start at two axes today (§3). |
| One author-written [move function](#61-move-functions) per command, and a second that sees the result | Built | [`movement`](../config-schemas/movement.md), `SpatialSubstrate.resolve_move`, runnable pack `examples/side_view` (§6.1) |
| Direct continuous control and authored responses along a path | Core design, pending | The current policy selects from a finite menu (§6). |
| Location per instance, exposed read-only (q31) | Accepted design, pending | Strata retains movement authority (§8). |
| Several agents per world and participants without a location in a spatial world | Accepted design, pending | One agent per world today (§10). |
| Authored networks as space | Extended design, pending | Directed and two-way connections (§5) |
| Continuous walls and mixed discrete/continuous axes | Deferred | q30 and q63 (§11) |

---

## 1. Strata's place among the pillars

| pillar | question | authored in | doc |
| --- | --- | --- | --- |
| **Strata** | *Where can things be?* Geometry, movement and reach | `stratum` (pack) + `arena` (level) + [`movement`](../config-schemas/movement.md) (level or pack) | this document |
| **UAC**, Universe as Code | *What exists, and how does it change?* | the rest of the world declarations | `UAC.md` |
| **VFS** | *What is the typed state and what does the agent see?* | Compiled from `variables`, `groups` and other declarations | `VFS.md` |
| **BAC**, Brain as Code | *How does a brain decide and learn?* | `brain`, `drive`, `learner` | `BAC.md` |
| **CAC**, Curriculum as Code | *What changes as practice progresses?* | `practice`, `candidate` | [CAC](CAC.md) |
| **Compiler** | *Is the pack coherent, and what is its identity?* | (all of the above) | `COMPILER.md` |

The action and observation compilers both query the level's substrate.
Moving from a square grid to seven axes changes the movement vocabulary
and spatial bindings. Check enabled actions, labels, coordinates, vector
expressions and the brain interface when changing rank. Even resizing the
same grid can change reach, travel time and how many wall fragments fit in
sight. Read the compiled level before transferring a policy.

**Settings tier.** In the three-tier model (define / operator config / user settings, see
`EXPERIMENTS.md`), `stratum` and `arena` are defines. A
[lesson](CAC.md) can select a declared task without changing the
geometry. A [move function](#61-move-functions) can change a requested
movement within that geometry from live VFS readings.

**Built (q46, q62).** The four space-and-time facts in
[`level.yaml`](../config-schemas/declarations.md#level-settings) are defines too.
`active_vision` and `vision_range` determine visibility. `active_temporal` and `day_length`
control the level period used by `time_in_window` (§9). The authored settings
contribute to `level_hash`, which gates resume.

---

## 2. Pack stratum and level arena

`stratum` is a required pack declaration. Its `substrate` block fixes the family, rank, metric and
movement scheme. Today `temporal_support` also gates delayed commands
and participates in the clock settings (§9).

Each spatial level needs an `arena`. A pack can supply a default that a
level replaces in full. Aspatial packs cannot declare one. An arena must
match the pack's stratum. See [declarations](../config-schemas/declarations.md#level-arenas).

**Accepted design for fixed inputs.** [VFS constants](COMPILER.md#constants-and-level-overrides)
can supply rank, dimensions, direction and magnitude counts, sizes,
limits and coordinates where the field admits them. For example,
`ROOMS * CELLS_PER_ROOM` can size a grid axis. Resolve and check it
before placement and allocation. The arena is a level product, so
one level can vary the room count. Changing the rank of the shared
stratum requires explicit level specialisation and a fresh check of
the affected action and observation layouts. A live reading can change
which cells are eligible within that geometry.

A square grid declares the kind in `stratum.yaml` and its axes, walls, zones, placement and spawn
in `arena.yaml`. Every field below is required (there are no defaults; `zone: null` means "the
whole arena"):

```yaml
stratum:
  substrate:
    type: grid
    grid:
      topology: square
      distance_metric: manhattan
      diagonals: true
  temporal_support: disabled
---
arena:
  structure_disclosure: local
  max_structure_regions: 0
  axes: [{size: 8, boundary: wrap}, {size: 6, boundary: clamp}]
  blocked: []
  zones: {}
  placement:
    resample: every_episode
    affordances: {}
  spawn: {type: random, zone: null, avoid_affordances: false}
```

- **Grid arenas** declare one positive cell count and boundary mode per axis, the `blocked`
  cells (walls) and named `zones` (a `box` or a list of `cells`). A 2-D grid may instead declare
  a character `map` with a `legend` (`blocked`, `free`, or `{zone: name}`) and a pair of boundary
  modes. Both spellings require `structure_disclosure` and `max_structure_regions` (§7.4). The parser lowers maps to
  axes, walls and zones before counting regions.
- **Continuous arenas** declare `bounds` (one `[low, high]` pair per axis, in coordinate order),
  a single `boundary` mode and `zones: {}`. They have no walls.
- **Placement** puts each deployed affordance at a `fixed` position or `random` in a zone, and
  `resample` says whether that happens every episode or once. **Spawn** is `fixed` or `random`
  in a zone, optionally avoiding affordance cells.
- **Walls** are enforced by movement and the action mask: a one-cell move into a blocked cell leaves
  the agent where it was, and a longer one stops in the last free cell before the wall
  ([`resolve_move`](../../src/townlet/substrate/grid_geometry.py), §6.1). An action whose own move ends in a
  blocked cell is masked (`mask_blocked_moves` in the same file, called from
  [`ActionMaskBuilder`](../../src/townlet/environment/action_mask_builder.py)). A `structure` row describes the whole
  region or a visible fragment as declared in §7.4.
- **Zones** currently serve placement and spawn only. A rule cannot
  directly query whether the actor is inside a named region.

Shipped examples: `configs/default_curriculum/arena.yaml` (pack scope),
`configs/test/gridnd_4d_pack/`, `configs/test/action_space/`, `configs/test/two_zones/`,
`configs/test/two_rooms/`.

`stratum_hash` gates pack identity and `arena_hash` gates the selected level's resume identity.
Resizing an empty grid with the same rank and entities can leave its
observation width unchanged. In [two layouts](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#four-steps-or-49)
the targets occupied matching normalised positions despite journeys of
four and 49 steps. Expose a permitted distance if the distinction matters.

---

### Drawing a layout

Within a world, the ordered random placements consult the same random
ranking. They skip walls, fixed offers and cells already used. For two
offers drawing from {A, B} then {B, C}, the six rankings yield (A, B)
once, (A, C) twice and (B, C) three times. Drawing each offer uniformly
from its remaining candidates would change this experiment.

The [grid capacity check](../../src/townlet/universe/validation/semantics.py) (`_validate_grid_capacity`)
rejects an order that can leave a required draw with no free cell.
For example, drawing first from {A, B} then from {B} can strand the
second participant. The existence of the assignment (A, B) alone
does not make that order safe. The compiler preserves the ranking
law without rerolling a bad start.

Small grids retain the dense ordering. Above 256 cells, random offers
and constrained spawns use [sparse placement](../../src/townlet/substrate/grid_sampling.py).
Partition overlapping boxes by zone membership and take explicit cells
and walls out of the boxes. A region of `n` free cells has a first
exponential arrival with rate `n`. Choose the earliest eligible region,
draw one free cell uniformly and advance only that region. This generates
the required prefix of a common ranking. The sampler uses integer cell
counts and log priorities even for volumes above the floating-point range.
A plain unrestricted spawn can still draw once per axis.

The sparse draw domain is part of `arena_hash`. World identity, seed and
layout lifetime determine the stream. A permanent layout keeps its draw
across resets. A fresh spawn uses the new episode's stream. An avoiding
spawn shares the ordering of a resampled layout. In the
[allocation measurements](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md#space-and-placement)
the CPU peak stayed near 12 KB from a 32 × 32 grid to 1,048,576 × 1,048,576.

**Target.** Strata supplies typed membership, crossing,
occupancy and obstruction queries. VFS defines eligible starts and their
relative weights from facts available at placement. For example, a pack
can give each free cell near an exit twice the weight of another free
cell when placing a worker.
Check statically impossible starts before launch. Preserve the declared
distribution, avoidance, resampling lifetime and draw identity when
selecting feasible positions. If a live predicate removes every
candidate or all remaining weights are zero, [make the outcome
explicit](../design/space.md#what-the-compiler-can-settle-before-movement).
Later, a rule can distinguish starting
inside the yard from crossing into it during a move.

## 3. Substrate families

[`SubstrateConfig.type`](../../src/townlet/config/stratum_config.py) is a closed literal, with exactly one matching
sub-block required and more than one refused (`SubstrateConfig.validate_substrate`).

| type | sub-block | implementation | position |
| --- | --- | --- | --- |
| `grid` | `GridConfig` | `Grid2DSubstrate` (`topology: square`) / `Grid3DSubstrate` (`topology: cubic`) | discrete, `torch.long` |
| `gridnd` | `GridNDConfig` | `GridNDSubstrate` | discrete, `torch.long` |
| `continuous` | `ContinuousConfig` | `Continuous1D/2D/3DSubstrate` by `dimensions` | float, `torch.float64` |
| `continuousnd` | `ContinuousConfig` | `ContinuousNDSubstrate` | float, `torch.float64` |
| `aspatial` | `AspatialConfig` (empty marker, written `aspatial: {}`) | `AspatialSubstrate` | none, `position_dim == 0` |

**Rank and bound rules.** Square and cubic grids have two and three axes.
Use `gridnd` from four axes up. Continuous worlds use `continuous` for
one to three axes and `continuousnd` from four up. Feasibility depends on
the [actual expansions](../config-schemas/declarations.md#resource-estimates).
A 100-axis grid with two cells per axis has 2¹⁰⁰ positions, 200 axis
moves and a manageable movement table. The simulation stores occupied
coordinates, without flattening this space to an integer cell ID.

- Each `arena.bounds` pair gives finite endpoints `low < high`. Binary64
  coordinates preserve the origin through placement, movement and recording.
  Subtract the origin and apply the boundary rule before producing float32
  observations and VFS readings. The absolute bounds and span must fit the
  float32 range, and the span must remain positive at that precision.
- `continuous.interaction_radius` fits within every axis span. It and
  `continuous.movement_delta` stay positive and finite as float32 distances.
  Preflight rejects integer bounds and fixed points lost on conversion to
  binary64. It also checks that movement and reach survive subtraction on a
  translated interval. For example, at `2**53` a five-unit step toward
  `2**53 + 8` would travel four units. Move the origin closer to zero.
- `continuous.action_discretization` is required for 2-D continuous space and refused for every
  other rank ([`ContinuousConfig.validate_movement`](../../src/townlet/config/stratum_config.py)).

**There is no `grid3d` type.** Use `type: grid` with `topology: cubic` and three arena axes.
Square grids require exactly two axes.

[`SubstrateFactory.build`](../../src/townlet/substrate/factory.py) builds one device-independent instance per
level from the stratum and arena. Compilation and runtime share that level's instance; loading an
artifact reconstitutes it from the stored declarations. [`SpatialSubstrate`](../../src/townlet/substrate/base.py)
exposes position shape and dtype, movement and masks, distance and
co-location, sampling and capacity, visibility and normalisation.

---

## 4. The 0-D stratum (`aspatial`) is a first-class case

A world does not need space. On an aspatial stratum:

- Position and offsets have width zero. Every deployed offer is in reach.
  The compiler refuses spatial expressions such as `distance_to_affordance`.
- The substrate contributes only `INTERACT`. Packs can add custom and
  object actions (§6).
- There is no arena, movement, spatial filtering or partial vision.
  [Access and exposure](VFS.md#4-access-control-and-exposure) still apply.
- The [viewer](VISUALISATION.md) can show facts and choices without a map.

The minimal stratum is exact and complete:

```yaml
stratum:
  substrate:
    type: aspatial
    aspatial: {}
  temporal_support: disabled
```

The [transaction stream](../../examples/transaction-alerts/)
needs no map, named event or stop. A worker in
[aspatial_test](../../configs/aspatial_test/) can use a deployed offer.
The same [interaction order](../config-schemas/affordances.md#interaction-selection)
applies when several offers qualify.
With Job first and Bed second, a worker cannot choose Bed through
`INTERACT` while Job also qualifies. [Target selection](UAC.md#46-affordances)
must preserve first-eligible resolution as an option and allow a
single decision to name Bed. This requires no invented position.

The 0-D case is the yardstick for the rest of this document: anything Strata adds must cost a
0-D pack nothing, and nothing outside Strata may assume a position exists.

---

## 5. Topology, boundaries, distance

**Topology** is the connectivity pattern, how a cell reaches its neighbours.

| topology | connectivity | declared by |
| --- | --- | --- |
| `square` | 4-connected 2-D Cartesian grid (±X, ±Y), plus diagonals when `diagonals: true` | `GridConfig.topology` |
| `cubic` | 6-connected 3-D Cartesian grid (±X, ±Y, ±Z) | `GridConfig.topology` |
| `hypercube` | 2N-connected N-dimensional grid | `GridNDConfig.topology` (its only legal value, stated explicitly so there is no hidden default) |

Continuous and aspatial substrates omit discrete topology. The core
design includes a discrete line, which the current grid declarations
cannot express directly. A two-axis grid with a singleton axis still
has a second coordinate and a different movement vocabulary.

**Extended design.** In an [authored network](../design/space.md#which-places-connect),
VFS defines places, connections and conditions. Strata interprets links
as possible travel. In A → B ↔ C → D, a drawing can put A beside D while
travel still takes three jumps and the return is impossible. Keep the
selected edge and destination through masking, learning and replay.
Distinguish no route from zero distance, and travel cost from visibility.
Evaluate sparse local exits without requiring every pair of places.
Route algorithms, graph syntax and particular topologies remain open.

**Boundary modes**, on every spatial family (`Literal["clamp", "wrap", "bounce", "sticky"]`,
[`Boundary`](../../src/townlet/config/arena_config.py)): hard walls, toroidal wrap, elastic bounce, sticky edges. Each
substrate applies them to an agent's move in `resolve_move`. Grids can combine modes on different axes; continuous
arenas declare one mode.

- **Clamp.** The action mask blocks any move with a component pointing outward on that axis,
  including diagonals. Tangential and inward moves remain eligible. A move from inside may
  overshoot and the substrate clips its endpoint to the bound, on each axis's own bounds.
- **Wrap.** Each axis has its own period: the cell count on a grid, or the declared interval
  length in continuous space. A move can cross either seam any number of times; a whole number
  of laps returns the agent to its start and stays legal. The two continuous endpoints are the
  same location, and movement stores the lower endpoint at the seam.
- **Bounce.** Each axis reflects independently and spends the full movement distance, including
  repeated wall crossings in one step. Grid walls are the first and last cells; continuous walls
  are the interval endpoints. An enabled move stays eligible at either wall.
- **Sticky.** Each axis keeps its previous coordinate if the proposed step would cross that
  axis's bound. An axis landing exactly on its bound can advance.
  On an all-sticky arena a move must change at least one coordinate.
  A diagonal can slide along a wall. A step from 9.75 toward 10.25 on
  a sticky interval ending at 10 stays at 9.75 and is masked.

**Mixed grid example.** An outward clamp component vetoes the whole
move. Otherwise a [nonzero wrap or bounce component](../../src/townlet/substrate/grid_geometry.py) (`mask_blocked_moves`)
counts as movement for the sticky check even if it returns to its
origin. A diagonal crossing a one-cell wrap axis and overshooting a
sticky edge can therefore be legal with zero displacement. Blocked
targets still fail. For [signed grid offsets](../../src/townlet/substrate/grid_geometry.py) (`cell_displacement`),
half-period ties go negative. On a four-cell wrap axis, 0 to 2 and
2 to 0 both give −2.

**Distance metrics** (`Literal["manhattan", "euclidean", "chebyshev"]`): L1, L2, L∞. The field is
required on every spatial family; there is no default. On grids, `manhattan` matches
4-/6-/2N-connected movement. (The continuous literal happens to list `euclidean` first,
[`ContinuousConfig.distance_metric`](../../src/townlet/config/stratum_config.py); order means nothing.)

Grid approach rewards use the same distance as grid visibility: on a wrapped five-cell axis a
target at cell 0 rewards cells 1 and 4 equally. Continuous interaction reach uses the same
world-space distance as visibility: under `wrap`, take the shortest displacement per axis, then
apply the declared metric. An affordance or ground item is within reach when that distance is at
most `interaction_radius`, inclusive. Vision has its own cutoff.

An authored `distance_to_affordance("SLEEP", "euclidean")` can read 5
where the configured Manhattan metric reads 7 for displacement (3, 4).
Both use the same boundary-adjusted vector. Its length is computed directly
for each metric, preserving inclusive thresholds. Visibility, `in_range`,
unit direction and interaction reach use the declared metric.
Aspatial worlds have no position readings or movement requirement.

A level may enable one-way or stationary play. The compiler checks that
walls leave required cells physically connected under the substrate's full
directions and that the level has a possible live choice at spawn.
`GRID_TRAVEL` flags possible travel restrictions from enabled directions.
See [arena validation](../config-schemas/declarations.md#grid-travel).

On cubic grids and 3-D continuous substrates, `UP_Z` decreases Z and `DOWN_Z` increases Z.
Label presets (`environment/action_labels.py`) name substrate movement; an authored label can
override any compiled action by ID, and each override must resolve in every level of the pack.

---

## 6. The action seam: substrate actions + custom actions

The action space is composed, not a per-substrate constant. The substrate contributes movement
and `INTERACT`; `actions` contributes custom actions; the compiled action metadata is the only
authority on the result.

The durable part is the **canonical ordering contract**
([`SpatialSubstrate.get_default_actions`](../../src/townlet/substrate/base.py)): every substrate emits its movement
actions first and `INTERACT` last. The composed space
([`ActionCompiler.build_action_space_metadata`](../../src/townlet/universe/compilers/actions.py)) is, in order:

1. substrate actions: movement, then `INTERACT`;
2. custom actions from the pack's `actions` declaration, in authored order;
3. object actions in the order declared by [`items.actions`](../config-schemas/items.md#actions).

`WAIT` is a custom action when the pack declares it. Aspatial has no movement actions.

**The movement set is a function of substrate type plus declared parameters.** `GridConfig`
requires `diagonals: bool`; [`Grid2DSubstrate.get_default_actions`](../../src/townlet/substrate/grid2d.py)
emits `UP_LEFT`/`UP_RIGHT`/`DOWN_LEFT`/`DOWN_RIGHT` only when it is true.
Continuous 2-D emits `num_directions × (num_magnitudes − 1)` moves. The
zero magnitude adds no action. Other continuous ranks use paired axis moves. The runtime
applies `movement_delta` once to the direction at the selected magnitude. GridND emits
`DIM0_NEG`/`DIM0_POS` … per dimension.

> **No action-count literals.** A grid's movement set depends on `diagonals`, `WAIT` exists only
> when authored, and item actions join only with an item arena. Ask the compiled artifact.
> Schema: `docs/config-schemas/enabled_actions.md`.

A world that can wait or interact can be valid even with no enabled
movement. [Legality](../config-schemas/enabled_actions.md) checks for a
possible choice at compile time and a real choice in each live state.

**Current limits.** The stratum fixes reach and the length of one standard
move. A [move function](#61-move-functions) can already change how far and
which way an actor goes from its VFS state. An `in_range` condition can
narrow eligibility once a target is reachable. It cannot make the actor
reach past a prior geometric rejection. [Movement masks](../../src/townlet/environment/action_mask_builder.py)
lack a general per-choice condition like a custom action's `when`.

A function that reads the load in a worker's bag can shorten their stride on
the next decision. A vehicle can instead keep the magnitude stored at departure.

**Target.** Bind duration, reach and movement eligibility to the actor's
[VFS values](VFS.md#experiment-values). Vary
legality within the compiled vocabulary. Evaluate reach with the bound
value when Strata tests contact. Strata resolves boundaries, obstruction
and movement, including any declared mapping to lattice steps. Preserve
the request, actual motion, path events and reasons for rejection.

[Direct control](../design/space.md#how-hard-to-push)
also lets a compatible brain request a vector or select duration and
intensity. UAC defines commitment, interruption and costs. A learner
with only discrete outputs needs a diagnostic for incompatible control.
No algorithm is chosen. Direct controls and the discrete line belong
to the intended design. Neither has a scheduled delivery here.

[Path responses](../design/space.md#passing-the-job)
can stop a move or apply an authored consequence between decisions. A
move from 0 to 4 can cross a job at 2 without either endpoint in reach.
A new choice waits for a decision tick. A wrap can return to its origin
and a bounce can cross the same point twice. Keep the order and distance
needed by the declared readers. Avoid sampling every intermediate point
when no reader asks about the path.

### 6.1 Move functions

**One move function per command** ([22 December 2026](DECISIONS.md#move-functions)). The author
attaches exactly one move function to every command. The command sets the
vector, the function returns the real movement, and the standard move is
times 1.0. The mask judges the move the agent asks for. A longer move
carries no automatic charge.

A function returns a request. Strata resolves it against edges, walls and
the lattice and owns the resulting position. Gravity, wind or a heavy load
can therefore act on an agent, and no function can assign a coordinate.

A pack attaches the functions with [`movement`](../config-schemas/movement.md).
A command that does not move sends a zero vector through the same hook, so
an agent that waits in mid-air keeps falling. A pack with no physics
attaches a function that returns its input.

The vector counts standard moves, one cell or one `movement_delta`. On a
grid Strata applies the edge rule to the whole vector, then walks it one
connection at a time and stops in the last free cell before a wall. A grid
accepts whole cells only. The author chooses the rounding. A second
function can see the asked, decided and travelled vectors. It can write VFS
state and cannot change the move.

`acted_movement()` still reports that the agent chose to move. An author
who wants distance to cost something records it and charges for it with an
ordinary rule. Reach is judged where the agent ended up.

---

## 7. The observation seam

Spatial observation is a token-publisher concern, not an observation-width API. The compiler
builds one `TokenSpec`; at runtime the publishers ask the substrate two questions:

- [`visible(self_pos, entity_pos, vision_range)`](../../src/townlet/substrate/base.py) returns the
  `[observer, entity]` presence mask;
- [`egocentric_delta(self_pos, entity_pos)`](../../src/townlet/substrate/base.py) returns normalised
  entity-minus-observer offsets.

No substrate emits a grid raster or local window, and no network derives an input width from a
substrate.

### 7.1 Canonical bounded position encoding

There is one position contract across every spatial family. Absolute coordinates are normalised
to `[0, 1]` per axis; egocentric deltas use the same denominator and land in `[-1, 1]`. Grid axes
divide by `max(size - 1, 1)`; continuous axes divide by their declared extent. Positions are
padded to `max(BASE_POSITION_WIDTH, rank)` with a rank marker. The base
width of eight lets ordinary 2-D and 8-D worlds share a coordinate schema.
A wider world expands the spatial payloads and changes
`token_type_schema_hash`. Array indices inside VFS variables have their
own fixed shape contract. Matching rank alone cannot establish that two
brains assign the same meaning to each input or action.

### 7.2 Width and visibility

`TokenSpec.total_dims` is the compact serialisation width.
`fixed_total_dims` uses the full payload widths. At a fixed layout,
visibility clears presence and payload without changing row capacity.
A change in disclosure mode or local capacity can change the layout.

The [transfer command](../config-schemas/brain.md) requires a `token_set`
encoder. Check token compatibility, identity, interpretation and the
selected transfer policy. A `flat_mlp` reads positions and depends on
`layout_hash` for exact resume. Equal widths alone establish neither.

> **No dimension literals.** Ask the compiled artifact for `token_spec.total_dims`,
> `token_spec.census` and `token_spec.row_layout()`.

### 7.3 Partial observability

The level chooses `active_vision`. Every spatial substrate implements both modes; aspatial
refuses `partial` (§4).

| substrate | `visible()` radius | `egocentric_delta()` |
| --- | --- | --- |
| Grid2D, Grid3D, GridND | `max(1, ceil(vision_range * longest_axis / 2))` cells | divide by `max(axis_size - 1, 1)` |
| Continuous, ContinuousND | `vision_range * longest_extent / 2` world units | divide by axis extent |
| Aspatial | all entities visible | width-zero deltas |

The self token's velocity is the normalised, shortest signed displacement from the previous
position. The declared metric combines per-axis deltas; `wrap` uses the toroidal shortest path,
and `clamp`, `bounce` and `sticky` use ordinary in-bounds deltas. A global level declares
`vision_range: null`; a partial level declares a normalised `vision_range`; other combinations
are refused at load.

**What else can the worker infer?** An exposed distance or an action
condition can reveal a distant target. On a continuous line the reach
radius can exceed sight, so even the `INTERACT` mask can reveal a nearby
offer absent from its token row. [Compiler advisories](../../src/townlet/universe/advisories.py)
identify spatial readings, whole-region clues and reach beyond sight
during compilation and trainer preflight. Follow the [locality check](../../openspec/specs/spatial-observations/spec.md)
across every row, order, identifier and mask. When permitted facts and
legal choices stay fixed, a hidden change outside a local view must leave
the policy inputs unchanged.

Today a grid range of zero still covers at least one cell of distance.

**Target for per-observer visibility.** A blindfold can withhold a
reading entirely while another actor in the same world keeps a working
sensor. Strata supplies distance, direction and obstruction. VFS combines
these with each observer's range, orientation, light and sensor rules
within the [experiment’s permissions](VFS.md#44-experiment-wide-exposure-and-per-observer-masks).
A report of zero remains present. Withholding it clears presence and
payload and preserves the compiled width.

Follow [indirect clues](UAC.md#111-declared-observation-gates-target-not-built)
through joined subjects, derived readings and action masks. A pack may
deliberately let an actor try a hidden door and discover the lock only
at resolution. The [sensor design](../design/space.md#what-the-worker-can-see)
also covers moving viewpoints and structured or image readings.
The spectator's camera grants no policy access.

### 7.4 Walls and the `structure` token

Every grid declares `arena.structure_disclosure` and `arena.max_structure_regions`.
Continuous arenas have no walls. Contact means sharing a face along any axis,
including across a `wrap` seam. Diagonal contact alone never joins cells.

- **Whole regions.** Use `whole_region` for the q30 report. Group all blocked
  cells before filtering. The compiler orders regions by their first cell
  lexicographically. A slot binding records that cell and a SHA-256 digest
  of all member coordinates. A learned identity transfers to the same
  complete region. A cap of ten on a grid with two regions gives two slots.
- **Local fragments.** Use `local` to filter cells before grouping. Each observer
  gets exactly the declared number of slots. At publication the device joins
  adjacent visible cells within each world and orders components by their first
  visible cell. A binding such as `local:0` identifies that order alone.
  The compiler and artifact loader check the cap over free observer positions.
  A single connected wall may require several rows. Distant walls that can
  never be seen together may share a row.

For example, on a 7 × 7 Manhattan grid block columns 2 and 4 in rows 1–3
and join them at (3, 1). With `vision_range: 0.25`, the worker at (3, 3)
sees two ends. Local reporting gives two visible rows whether or not the
bridge exists. At (3, 2) the bridge cell is also visible, with no visible
path joining it to either side. Set the local capacity to at least three.
Whole-region reporting deliberately identifies all three as one wall.

In both modes, the fixed context holds only the normalised position rank.
`StructureTokenPublisher` uses the substrate's `visible` rule (§7.3)
before computing the following features. If no cell is visible or the slot
is unused, the whole row is zero. Otherwise presence is one.

| Feature | Meaning |
| --- | --- |
| `position_*` | Normalised coordinates of the lexicographically first visible cell, the anchor. |
| `egocentric_*` | Normalised displacement from the observer to the anchor. |
| `extent_min_*`, `extent_max_*` | Per-axis minimum and maximum normalised offsets of visible cells from the anchor. |
| `log_visible_cells` | For `n` visible cells, `x / (1 + x)` where `x = log(1 + n)`. |

Offsets use the shortest signed path on wrap axes. A single visible cell has zero extents.
The extrema describe the visible cells' bounds. Concave walls can leave free cells inside
those bounds. The action mask still checks the exact blocked cells, and walls do not
occlude other entities. Global vision reuses a precomputed summary, updating the observer
offset each tick. Partial vision reduces each world's visible cells on the observation device.

**Target for dynamic masks.** Distinguish filtering cells before local
grouping from withholding a whole report afterwards. Hiding the middle
cell of a three-cell wall before grouping can turn one fragment into
two. Withholding a finished row cannot increase the row count. For cell
filters, bound the number of fragments across supported masks as well as
observer positions. Diagnose insufficient capacity. Never drop a fragment
to fit or reveal a hidden connection through grouping or row order.
The [proposed bound](../design/space.md#what-the-worker-can-see)
uses the number of potentially visible cells when a tighter proof is
unavailable. A wall's effect on sight remains an authored choice.

---

## 8. Position is substrate state, not an agent variable

The environment holds one position per world in
[`VectorizedHamletEnv.positions`](../../src/townlet/environment/vectorized_env.py).
Affordances have separate positions. Expressions can use
`distance_to_affordance`, `in_range` and `direction_to_affordance`
in a spatial context. Vector arithmetic on a declared variable gives
no authority to set an agent's coordinates.

### 8.1 Should location become an instanced variable? (target, not built)

**Settled by q31.** Strata owns location, keyed by instance. The target
exposes it as a read-only agent variable to permitted rules and observations.
Only the stratum's movement rules change it. This rules out the earlier
proposal for direct registry writes. An authored lift can request a move
subject to the same capacity and timing rules as any other journey.
A [move function](#61-move-functions) requests a move in
the same way. The 22 December amendment to q31 leaves this authority alone
and gives the author the job of charging for distance.
The read-only variable and instance axis remain pending.

---

## 9. Time

**Design.** The runtime supplies the integer decision tick. Authors
compose a time of day or date from [VFS primitives](PRIMITIVES.md#clocks-and-dates).
A reusable clock can be an ordinary VFS library. Its expanded expressions
should meet the [performance goal for compiled VFS](DECISIONS.md#clocks-and-dates).
Strata has no calendar to implement. The author chooses how to count,
reset, publish and use the values. Elapsed work such as a
[three-tick interaction](../config-schemas/affordances.md#restarting-a-three-tick-interaction)
needs no day.

**Current coupling.** The [window function](../../src/townlet/world/expression/functions.py)
and [live display](../../src/townlet/demo/live_inference.py) still use
`temporal_support: enabled`, `active_temporal: true` and the
[level period](../config-schemas/declarations.md#clock-period-reference).
Use a period reference for a coupled ambient clock. A literal works
where there is no such declaration. An inactive level sets
`day_length: null`. The compiler refuses `active_temporal: true` with
`temporal_support: disabled` (`CLOCK_INCOMPATIBLE`), because that level
would have no clock. These switches do not gate ordinary VFS arithmetic.
The target replaces the specialised clock dependency with compiled VFS
definitions and declared display bindings. Preserve the window semantics
and the ability to show the author’s clock.

**Separate permission.** The [scheduler](../../src/townlet/environment/vectorized_env.py)
also uses `stratum.temporal_support` for `delay`, independently of
`active_temporal` and `day_length`. Removing calendar coupling must
preserve delayed work and its validation.

In the current q32 interface, `time_in_window(tick, 5, 1)` on a seven-tick day includes
ticks 5, 6 and 0 modulo seven. The start is inclusive and the end
exclusive. The old explicit argument and `opening_hours` field are
retired. [Exact decision time](../../openspec/specs/interaction-resolution/spec.md)
keeps tick 16,777,217 distinct from 16,777,216 even though a float32
counter could merge them. Availability and the entry mask concern the
decision tick. The next mask uses the committed successor tick.

---

## 10. Several agents per world on one stratum (target, not built)

S1 has one agent per world and zero other-agent token rows.
The [next milestone](../roadmap.md#two-workers-in-one-world)
keeps worlds independent and adds multiple actors inside each one.
Use the same world and instance identity for positions, movement,
visibility and [state joins](VFS.md#92-identity-and-state).

Under q33 the stratum declares occupancy and blocking physics. Each
group declares whether it blocks, how it spawns and any separation.
A stationary lookout still has a position. A [dispatcher](../design/space.md#who-is-in-the-yard)
can explicitly participate without one. Give it no invented origin,
distance, occupied cell or extra access. Diagnose missing placement
when the author has supplied neither placement nor an explicit opt-out.
The keyword and diagnostic severity remain open.

Two workers can share a cell and still contest the last shift. They
can also contest entry to the cell before either can work. Resolve each
declared contest once under q38 and record any seeded draw. A mapless
world removes the movement contest but can still require a
[resource decision](UAC.md#7-variable-groups-with-and-without-a-brain).
The author supplies any priority and tie rules over eligible requests.
The representation of simultaneous movement conflicts and the action
encoding for selecting another actor remain open.

---

## 11. Mixed discrete and continuous axes (target, not built)

> **Proposal (not decided):** a per-dimension declaration model. The motivating example is a
> building: continuous `x, y` within a floor and a discrete floor index. Each dimension declares
> its kind (`discrete` or `continuous`), extent and boundary mode; today's families become
> special cases (a grid is all-discrete, a continuous space all-continuous, aspatial has zero
> dimensions). Authors would describe the shape of space directly instead of choosing a family.

Today all axes of a substrate have the same kind. An elevator can be
modelled as a movement request under q31 in the proposed design.

**Mixed axes are refused until a reference experiment needs one** ([q63](DECISIONS.md#q63),
12 December 2026). Three points stay open until then: how metrics compose (for example L2 across a
continuous plane plus a discrete floor count), what the movement vocabulary is, and how partial
visibility treats a discrete axis next to continuous ones.

---

## 12. Where to read next

- `docs/config-schemas/declarations.md`: declaration scopes and arena authoring.
- `docs/config-schemas/enabled_actions.md`: the compiled action surface.
- `AGENTS.md`: the agent model, instancing and the path from S1 to several agents per world.
- `REFERENCE_EXPERIMENTS.md`: the examples that run today. The [audit of 11 December 2026](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/experiments/reference-experiments-audit-2026-12-11.md)
  sketches the zyjkl, high-school and Stellaris-like worlds.
- `HLD.md`, `UAC.md`, `VFS.md`, `COMPILER.md`.
- `SpatialSubstrate.describe()` (`substrate/description.py`): the geometry contract shared by
  the viewer and recordings. Grid descriptions carry `boundaries` in coordinate order and
  `blocked` cells; continuous descriptions carry one `boundary` mode. See the
  [viewer protocol](../manual/REPLAY_USAGE.md#decisions).
