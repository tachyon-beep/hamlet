# Strata: the space subsystem

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since*
notes mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree,
the note is current.

Strata declares **space**: what kind of it exists, how it connects, what happens at its edges,
how far apart two things are, and how position enters the observation. It is the smallest of the
five pillars (VFS, UAC, BAC, Strata, compiler) and the one with the sharpest boundary: everything
here is a property of *where things can be*, never of what they are or what they do.

Use the [README](../../README.md) for release scope and the
[owner rulings](OPEN_QUESTIONS.md) and [recovery decisions](../../openspec/recovery/README.md)
for intent. Check the source and run a case to establish current behaviour.
Investigate a discrepancy before changing the design.

---

## Status

| Capability | Status | Evidence |
| --- | --- | --- |
| Pack `stratum` (kind of space) and per-level `arena` (extent, edges, walls, zones, placement, spawn) | Built | `config/stratum_config.py:114-176`, `config/arena_config.py:115-186` |
| Five substrate families: `grid`, `gridnd`, `continuous`, `continuousnd`, `aspatial` | Built | `stratum_config.py:121`, `substrate/factory.py:16` |
| Boundary modes `clamp`, `wrap`, `bounce`, `sticky`, per axis on grids | Built | `arena_config.py:9`, per-substrate `apply_movement` |
| Blocked cells and character maps (grids only) | Built | `arena_config.py:78-105, 115-118`; `substrate/grid_geometry.py:89-93, 117-127` |
| Zones (placement and spawn regions only) | Built | `arena_config.py:55-75`; no expression reads a zone |
| Partial visibility on every spatial family | Built | `SpatialSubstrate.visible` (`substrate/base.py:419`) |
| 0-D (`aspatial`) stratum | Built | `substrate/aspatial.py`; runnable pack `configs/aspatial_test` |
| Time support flag (`temporal_support`) | Built | `stratum_config.py:181`, `environment/vectorized_env.py:418-431` |
| Opening hours on a day of any length | Built (#121), not as ruled: `opening_hours` is removed; hours are an `available_when` conjunct, and `time_in_window` takes an explicit period. q32 rules the period comes from `day_length` (not built yet) | At 00f971ec: `config/affordances_v2_config.py:35-39`; `world/expression/functions.py:2408-2420`; §9 |
| Walls in the observation (`structure` token) | Whole regions (q30) and local fragments | Choose `arena.structure_disclosure` and `arena.max_structure_regions` (§7.4) |
| Mixed discrete/continuous axes | Target (not built) | README "Mixed discrete and continuous axes: Intended" |
| Authored position writes (lift, teleport) | Not a target: q31 rules that only the stratum's movement rules change location | No rule, write or effect sets a position; §8 |
| Position as a read-only agent variable, keyed by instance (q31) | Target (not built) | Position is environment state (`environment/vectorized_env.py:586` at 00f971ec), see §8 |
| Several agents per world on one stratum | Target (not built) | Blocked by the S1 ruling; `agent` token capacity is 0 (`environment/token_publishers.py:597-605`) |

---

## 1. Strata's place among the pillars

| pillar | question | authored in | doc |
| --- | --- | --- | --- |
| **Strata** | *Where can things be?* Space (and the clock's switch) | `stratum` (pack) + `arena` (level) | this document |
| **UAC**, Universe as Code | *What exists, and how does it change?* | the rest of the world declarations | `UAC.md` |
| **VFS** | *What is the typed state and what does the agent see?* | `variables` | `VFS.md` |
| **BAC**, Brain as Code | *How does a brain decide and learn?* | `brain`, `learner` | `BAC.md` |
| **Compiler** | *Is the pack coherent, and what is its identity?* | (all of the above) | `COMPILER.md` |

Space is a separate pillar because it is a different kind of declaration from world rules,
compiled against its own DTOs, and consumed before any world rule is resolved: the action
compiler and the observation compiler both ask the substrate directly.

Strata is also the clearest demonstration of the product thesis. Moving a universe from an 8×8
grid to a seven-dimensional hypercube changes the pack's `stratum` and its levels' arenas, and
nothing else. Resizing a level of the same topology changes only its arena.

**Settings tier.** In the three-tier model (define / operator config / user settings, see
`EXPERIMENTS.md`), `stratum` and `arena` are both "the physics of the world": defines.

**Built in 0.2.1 (q46, q62).** The four space-and-time facts in
[`level.yaml`](../config-schemas/declarations.md#level-settings) are defines too.
`active_vision` and `vision_range` determine visibility. `active_temporal` and `day_length`
determine whether the clock runs and how many ticks make a day. The authored settings
contribute to `level_hash`, which gates resume.

---

## 2. Pack stratum and level arena

`stratum` is a required pack declaration. Its `substrate` block fixes the family, rank, metric and
movement scheme. It also carries `temporal_support`, which permits a clock: a level's clock runs
only when the stratum says `enabled` **and** the level sets `active_temporal: true`,
and then `day_length` is required (`vectorized_env.py:418-431`).

`arena` is required at each spatial level (or once at pack scope and shared by every level) and
refused on aspatial packs. The two declare different facts, with no override. The compiler
locates a missing or invalid arena at its level and a misplaced declaration at its source. See
[declarations](../config-schemas/declarations.md#level-arenas).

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
- **Walls** are enforced by movement and the action mask: a move into a blocked cell leaves the
  agent where it was (`grid_geometry.py:89-93`) and is masked (`grid_geometry.py:117-127`, called
  from `environment/action_mask_builder.py:137`). A `structure` row describes the whole
  region or a visible fragment as declared in §7.4.
- **Zones** are placement and spawn regions only. No expression reads "this agent is in zone
  Z"; a rule that depends on a region has to be written another way today.

Shipped examples: `configs/default_curriculum/arena.yaml` (pack scope),
`configs/test/gridnd_4d_pack/`, `configs/test/action_space/`, `configs/test/two_zones/`,
`configs/test/two_rooms/`.

`stratum_hash` gates pack identity and `arena_hash` gates the selected level's resume identity.
Arena size does not change the token layout or position rank, although it changes the scale of
normalised positions.

---

### Drawing a layout

Within a world, the ordered random placements consult the same random
ranking. They skip walls, fixed offers and cells already used. For two
offers drawing from {A, B} then {B, C}, the six rankings yield (A, B)
once, (A, C) twice and (B, C) three times. Drawing each offer uniformly
from its remaining candidates would change this experiment.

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
spawn shares the ordering of a resampled layout. See the
[allocation measurements](../../openspec/recovery/repairs-4-to-6.md#space-and-placement).

## 3. Substrate families

`SubstrateConfig.type` is a closed literal (`stratum_config.py:121`), with exactly one matching
sub-block required and more than one refused (`stratum_config.py:129-169`).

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
  other rank (`stratum_config.py:101-104`).

**There is no `grid3d` type.** Use `type: grid` with `topology: cubic` and three arena axes.
Square grids require exactly two axes.

`SubstrateFactory.build` (`substrate/factory.py:16`) builds one device-independent instance per
level from the stratum and arena. Compilation and runtime share that level's instance; loading an
artifact reconstitutes it from the stored declarations. `SpatialSubstrate`
(`substrate/base.py:170`) exposes position shape and dtype, movement and masks, distance and
co-location, sampling and capacity, visibility and normalisation.

---

## 4. The 0-D stratum (`aspatial`) is a first-class case

A world does not need space. On an aspatial stratum:

- position has width zero (`aspatial.py:40-42`), so every distance is zero and every entity is
  "here": `is_on_position` is always true, so every deployed affordance can be reached on every
  tick (`aspatial.py:98-109`);
- the only substrate action is `INTERACT` (`aspatial.py:119`); anything else, including `WAIT`,
  is a custom action the pack declares;
- every entity is visible; `active_vision: partial` is refused at compile because there is
  nothing to filter (`semantics.py:721-731`);
- there is no arena (an `arena` declaration is refused), no walls, zones, placement or spawn;
- the viewer draws it (README "Live viewer").

The minimal stratum is exact and complete:

```yaml
stratum:
  substrate:
    type: aspatial
    aspatial: {}
  temporal_support: disabled
```

Everything else in such a world is UAC: variables, actions, affordances, terminals and drive.
John's limiting case, "a 0-dimensional stratum with one single meter called `zyjkl`", is this
stratum plus one bounded variable, one or more actions that change it, a declared terminal and a
drive. The engine has no notion of survival to fall back on: the experiment is only "what are you
measuring and what are you calling done". `configs/aspatial_test` is the runnable aspatial pack
today (energy, health and money with one `Bed` affordance, which is close to the high-school
example). The zyjkl and high-school worlds are sketched in today's syntax in
`REFERENCE_EXPERIMENTS.md`.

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

Continuous substrates have no discrete topology (positions are floats, not cells), and aspatial
substrates have no spatial structure at all. In both cases the topology field is absent from
runtime metadata rather than set to a placeholder. Hexagonal grids do not exist; adding a
topology means a config literal, a factory branch, a substrate class and a viewer renderer.

**Boundary modes**, on every spatial family (`Literal["clamp", "wrap", "bounce", "sticky"]`,
`arena_config.py:9`): hard walls, toroidal wrap, elastic bounce, sticky edges. Handling is
per-substrate inside `apply_movement`. Grids can combine modes on different axes; continuous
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
  axis's bound; an axis landing exactly on its bound can advance. A move is selectable whenever
  at least one coordinate changes: a diagonal can slide along a wall, while a step from 9.75
  toward 10.25 on a sticky interval ending at 10 stays at 9.75 and is masked.

**Distance metrics** (`Literal["manhattan", "euclidean", "chebyshev"]`): L1, L2, L∞. The field is
required on every spatial family; there is no default. On grids, `manhattan` matches
4-/6-/2N-connected movement. (The continuous literal happens to list `euclidean` first,
`stratum_config.py:95`; order means nothing.)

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

The durable part is the **canonical ordering contract** (`SpatialSubstrate.get_default_actions`,
`substrate/base.py:248`): every substrate emits its movement actions first and `INTERACT` last.
The composed space (`ActionCompiler.build_action_space_metadata`,
`universe/compilers/actions.py:22`) is, in order:

1. substrate actions: movement, then `INTERACT` (`actions.py:81`);
2. custom actions from the pack's `actions` declaration, in authored order;
3. object actions in the order declared by [`items.actions`](../config-schemas/items.md#actions).

`WAIT` is a custom action when the pack declares it. Aspatial has no movement actions.

**The movement set is a function of substrate type plus declared parameters.** `GridConfig`
requires `diagonals: bool`; `Grid2DSubstrate.get_default_actions` (`substrate/grid2d.py:94`)
emits `UP_LEFT`/`UP_RIGHT`/`DOWN_LEFT`/`DOWN_RIGHT` only when it is true (`grid2d.py:154`).
Continuous 2-D emits `num_directions × (num_magnitudes − 1)` moves. The
zero magnitude adds no action. Other continuous ranks use paired axis moves. The runtime
applies `movement_delta` once to the direction at the selected magnitude. GridND emits
`DIM0_NEG`/`DIM0_POS` … per dimension.

> **No action-count literals.** A grid's movement set depends on `diagonals`, `WAIT` exists only
> when authored, and item actions join only with an item arena. Ask the compiled artifact.
> Schema: `docs/config-schemas/enabled_actions.md`.

On a grid with `clamp` or `sticky` edges, the compiler refuses a level in which no enabled action
is legal anywhere in its arena (`actions.py:175-180`, `NO_LEGAL_ACTION`). A smaller arena can
restrict where an action is legal without changing its ID.

---

## 7. The observation seam

Spatial observation is a token-publisher concern, not an observation-width API. The compiler
builds one `TokenSpec`; at runtime the publishers ask the substrate two questions:

- `visible(self_pos, entity_pos, vision_range)` (`substrate/base.py:419`) returns the
  `[observer, entity]` presence mask;
- `egocentric_delta(self_pos, entity_pos)` (`substrate/base.py:456`) returns normalised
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

`TokenSpec.total_dims` is the flat serialisation width: the sum over token types of compiled
capacity times compact row width. Full and partial visibility use the same spec and width:
partial visibility clears presence and payload for out-of-range spatial tokens.

Cross-universe transfer is governed by `token_type_schema_hash`, not equal flat widths. Flat
`feedforward` and `dueling` readers remain positional and therefore use `layout_hash`.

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

---

## 8. Position is substrate state, not an agent variable

Today an agent's location is **not one of its variables**. It is environment state:

- agent positions are `VectorizedHamletEnv.positions`, shape `[num_worlds, position_dim]`
  (`environment/vectorized_env.py:578`), and affordance positions are `affordance_positions`
  (`vectorized_env.py:537`); neither is in the variable store (#114);
- expressions reach position only through three built-in functions that read it from the
  context: `distance_to_affordance`, `in_range` and `direction_to_affordance`
  (`world/expression/functions.py:2450-2515`). The general `distance(a, b)` functions take
  *vector variables*, not the substrate position;
- no action write or effect can set a position, so movement is the substrate's alone (q31 keeps
  it that way: only the stratum's movement rules change location);
- `VariableDef` docstring examples still show a `position` variable (`vfs/schema.py:419`,
  `vfs/registry.py:152`); those are illustrations, not how the engine stores position.

This matters for the agent model John confirmed (**agent = an instanced variable group + a bound
brain + an action set**; see `AGENTS.md`). If position is outside the group, an agent's location
is bolted on by the substrate rather than declared, and "instance this group N times in one
world" needs a second, substrate-side instancing mechanism. It is also why a 0-D agent and a
gridded agent differ in more than their stratum.

### 8.1 Should location become an instanced variable? (target, not built)

> **Proposal (not decided):** make location a variable the substrate *declares* into the agent
> group: a reserved, typed, bounded variable (for example `location`, of the substrate's dtype
> and rank, width zero on an aspatial stratum) whose writer is `engine` and whose transition is
> the substrate's movement. Consequences:
> - instancing an agent group instances its location with everything else; there is one
>   instancing mechanism, not two;
> - authored position writes (lift, teleport) become ordinary writes to `location`, still
>   validated by the substrate (in bounds, not blocked), instead of a new action kind;
> - `distance(location, …)` and region predicates become ordinary expressions, so zones could
>   be readable without new built-ins;
> - affordances and items, being variable groups without a brain, could carry `location` the
>   same way.
>
> The cost: movement, wrap, bounce and sticky edges would have to run as the transition of a
> variable rather than inside `apply_movement`, and the substrate still has to own the legality
> check. The alternative is to keep location substrate-owned and keyed by the agent instance,
> exposing it read-only.

> **Open question for John:** should an agent's location be one of its declared variables
> (instanced with the group), or stay substrate state keyed by the instance? Either way, can an
> author write it, and who validates the write?

> **John's ruling (12 Dec 2026, CHANGES.md q31):** Location stays substrate state keyed by instance, exposed to rules and observations as a read-only variable of the agent. Only the stratum's movement rules change it, so rules cannot move an agent around movement costs.

*Not built yet (q31), at 00f971ec:* position is still `VectorizedHamletEnv.positions`, shape
`[num_agents, position_dim]` with one agent per world (`environment/vectorized_env.py:586`), and no
read-only location variable is exposed. Keying by instance within a world waits on step B (§10).

---

## 9. Time

The stratum's `temporal_support` is a permission, not a clock. A clock runs when the stratum says
`enabled` and the level sets `active_temporal: true` with a `day_length`
(`vectorized_env.py:418-431`).

**Opening hours follow the level clock.** In 0.2.1 an affordance can use
`time_in_window(tick, 9, 17)` in [`available_when`](../config-schemas/affordances.md).
Every level that uses the expression must have an active clock. If the level's
`day_length` is 30, the window repeats every 30 ticks. The end is exclusive and a window
can wrap across the end of the day. The old `opening_hours` field and `open_hour_*` token
lanes were removed in #121.

> **Open question for John:** once opening hours are `available_when` expressions, should
> `time_in_window` take the period from the level's `day_length` (so a 10-tick or 1,000-tick day
> works), or take the period as an explicit argument? Should the clock stay a Strata fact
> (`temporal_support`) or move wholly into the level declaration or UAC?

> **John's ruling (12 Dec 2026, CHANGES.md q32):** `time_in_window` takes its period from the level's `day_length`.

The [migration tool](../../scripts/README.md#migrate-020-packs-to-the-021-integration-schema)
checks the former explicit period against each affected clock before removing it.

---

## 10. Several agents per world on one stratum (target, not built)

The S1 ruling (2026-10-25, recorded in the remediation STATUS §3; that file was deleted by #125,
and the rule now reads "A training batch is N independent single-agent worlds" in
`CONTRIBUTING.md:120-123`) makes a batch N independent single-agent worlds. On the Strata side
this shows as:

- one position row per world (`vectorized_env.py:578`; `:586` at 00f971ec);
- an `agent` token (other agents in the world) that is fully built but has capacity 0 on every
  pack, with no declaration surface to raise it (`token_publishers.py:597-605`);
- spawn, placement, co-location and interaction reach written for one agent per world.

What Strata has to answer before several agents can share a world:

1. **Shape.** Positions become `[worlds, agents, rank]`; affordance and item positions stay
   per world. Where the agent count comes from is an agent-model question (`AGENTS.md`).
2. **Occupancy.** Can two agents occupy one cell? `get_capacity` (`substrate/base.py:396`)
   is the cell count, not an occupancy limit; nothing enforces exclusivity today.
3. **Simultaneous moves.** When two agents move into one cell on the same tick, who wins? This
   needs a declared, deterministic rule (order by instance, random with a seeded per-world
   stream, or "both bounce").
4. **Spawn.** `random` spawn for k agents: may they share a cell? Do they avoid each other as
   they can avoid affordances?
5. **Agents as obstacles and as targets.** Is another agent a wall for movement and masking? Can
   an interaction target an agent (the agent-to-agent analogue of `distance_to_affordance`)?
6. **Visibility.** The `agent` token already uses `visible` and `egocentric_delta`; partial
   observability between agents works as for items once capacity is non-zero.

> **Open question for John:** for questions 2 to 5, which belong in the stratum (physics of the
> world, defines) and which in the agent group's declaration?

> **John's ruling (12 Dec 2026, CHANGES.md q33):** Split by owner: the stratum declares what space allows (whether a cell may hold more than one thing, movement and blocking physics); each agent group declares whether its instances block, and how they spawn, including spawn separation.

The aspatial case is the cheap first step: with zero-width positions, questions 2 to 5 vanish,
so several agents per aspatial world exercises the agent model (binding, competing brains, group
reductions) without any spatial design.

---

## 11. Mixed discrete and continuous axes (target, not built)

> **Proposal (not decided):** a per-dimension declaration model. The motivating example is a
> building: continuous `x, y` within a floor and a discrete floor index. Each dimension declares
> its kind (`discrete` or `continuous`), extent and boundary mode; today's families become
> special cases (a grid is all-discrete, a continuous space all-continuous, aspatial has zero
> dimensions). Authors would describe the shape of space directly instead of choosing a family.

Today `SubstrateConfig.type` is a closed literal in which every dimension of a substrate is the
same kind. An elevator would also need authored position writes (§8.1).

> **Open question for John:** for mixed axes, how do metrics compose (L2 across a continuous
> plane plus a discrete floor count?), what is the movement vocabulary, and how does partial
> visibility treat a discrete axis next to continuous ones?

> **John's ruling (12 Dec 2026, CHANGES.md q63; he accepted the lean):** Mixed axes are refused until a reference experiment needs one.

---

## 12. Where to read next

- `docs/config-schemas/declarations.md`: declaration scopes and arena authoring.
- `docs/config-schemas/enabled_actions.md`: the compiled action surface.
- `AGENTS.md`: the agent model, instancing and the path from S1 to several agents per world.
- `REFERENCE_EXPERIMENTS.md`: the zyjkl, high-school and Stellaris-like worlds.
- `HLD.md`, `UAC.md`, `VFS.md`, `COMPILER.md`.
- `SpatialSubstrate.describe()` (`substrate/description.py`): the geometry contract shared by
  the viewer and recordings. Grid descriptions carry `boundaries` in coordinate order and
  `blocked` cells; continuous descriptions carry one `boundary` mode. See the
  [viewer protocol](../manual/REPLAY_USAGE.md#state-updates).
