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

`README.md` is the status authority for what ships. Where this document and README disagree,
README wins; where either disagrees with `src/townlet/`, the source wins.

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
| Walls in the observation (`structure` token) | Built (#121, 12 Dec) against q30: one token per blocked cell, no cap. Ruled: one per blocked region, capped (not built yet) | At 00f971ec: `universe/dto/token_spec.py:122`; `environment/token_publishers.py:528-545`; §7.4 |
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

> **Open question for John:** the level `curriculum` family also carries space-and-time facts
> (`active_vision`, `vision_range`, `active_temporal`, `day_length`). Are those defines (part of
> the world's physics, like the arena) or user-level settings (knobs on an experiment over a
> fixed world)?

> **John's ruling (12 Dec 2026, CHANGES.md q62; he accepted the lean):** The space-and-time facts (`active_vision`, `vision_range`, `active_temporal`, `day_length`) are defines, like stratum and arena, and move into `level.yaml` with the fold (q46).

*Not built yet (q46, q62):* at 00f971ec these facts are still `curriculum` fields; the 80
`curriculum.yaml` files under `configs/` have not been folded, and there is no `level.yaml`.

---

## 2. Pack stratum and level arena

`stratum` is a required pack declaration. Its `substrate` block fixes the family, rank, metric and
movement scheme. It also carries `temporal_support`, which permits a clock: a level's clock runs
only when the stratum says `enabled` **and** the level's curriculum sets `active_temporal: true`,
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
  modes; the map is lowered to axes, walls and zones at parse (`arena_config.py:78-105, 158-180`).
- **Continuous arenas** declare `bounds` (one `[low, high]` pair per axis, in coordinate order),
  a single `boundary` mode and box `zones`. They have no walls.
- **Placement** puts each deployed affordance at a `fixed` position or `random` in a zone, and
  `resample` says whether that happens every episode or once. **Spawn** is `fixed` or `random`
  in a zone, optionally avoiding affordance cells.
- **Walls** are enforced by movement and the action mask: a move into a blocked cell leaves the
  agent where it was (`grid_geometry.py:89-93`) and is masked (`grid_geometry.py:117-127`, called
  from `environment/action_mask_builder.py:137`). Walls are not observed (§7.4). *Landed since
  (#121):* each blocked cell now publishes a `structure` token (§7.4).
- **Zones** are placement and spawn regions only. No expression reads "this agent is in zone
  Z"; a rule that depends on a region has to be written another way today.

Shipped examples: `configs/default_curriculum/arena.yaml` (pack scope),
`configs/test/gridnd_4d_pack/`, `configs/test/action_space/`, `configs/test/two_zones/`,
`configs/test/two_rooms/`.

`stratum_hash` gates pack identity and `arena_hash` gates the selected level's resume identity.
Arena size does not change the token layout or position rank, although it changes the scale of
normalised positions.

---

## 3. Substrate families

`SubstrateConfig.type` is a closed literal (`stratum_config.py:121`), with exactly one matching
sub-block required and more than one refused (`stratum_config.py:129-169`).

| type | sub-block | implementation | position |
| --- | --- | --- | --- |
| `grid` | `GridConfig` | `Grid2DSubstrate` (`topology: square`) / `Grid3DSubstrate` (`topology: cubic`) | discrete, `torch.long` |
| `gridnd` | `GridNDConfig` | `GridNDSubstrate` | discrete, `torch.long` |
| `continuous` | `ContinuousConfig` | `Continuous1D/2D/3DSubstrate` by `dimensions` | float, `torch.float32` |
| `continuousnd` | `ContinuousConfig` | `ContinuousNDSubstrate` | float, `torch.float32` |
| `aspatial` | `AspatialConfig` (empty marker, written `aspatial: {}`) | `AspatialSubstrate` | none, `position_dim == 0` |

**Rank and bound rules.** Refusals are located at the kind or arena declaration. The constants
live at the top of `stratum_config.py` (`MAX_POSITION_RANK`, `GRIDND_MIN_RANK`,
`CONTINUOUS_MAX_RANK`, `CONTINUOUSND_MIN_RANK`, `FLOAT32_MAX`):

- `MAX_POSITION_RANK` is the widest position a token carries. The transfer contract
  `token_type_schema_hash` covers that width, so no substrate's rank may exceed it.
- `gridnd.rank` runs from `GRIDND_MIN_RANK` to `MAX_POSITION_RANK`; a 2-D or 3-D grid is
  `type: grid`.
- `continuous.dimensions` runs up to `CONTINUOUS_MAX_RANK` under `type: continuous` and from
  `CONTINUOUSND_MIN_RANK` under `type: continuousnd`; each type refuses the other's range and
  names the type to use (`stratum_config.py:140-156`).
- Every `arena.bounds` pair is `[low, high]` with `low < high`, finite, and both the bound and
  the span `high - low` at most `FLOAT32_MAX`: positions are `float32`, and the span is the
  normalisation denominator. The endpoints must remain distinct and the span positive in float32.
- `continuous.interaction_radius` is finite, `> 0`, and at most the span of every axis.
  Both the radius and `continuous.movement_delta` must stay positive and finite in float32.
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
3. item actions (`GET`, `USE_SLOT_n`, `DROP_SLOT_n`, then each item's verbs) when the pack
   declares an item arena (`actions.py:150-159`).

`WAIT` is a custom action when the pack declares it. Aspatial has no movement actions.

**The movement set is a function of substrate type plus declared parameters.** `GridConfig`
requires `diagonals: bool`; `Grid2DSubstrate.get_default_actions` (`substrate/grid2d.py:94`)
emits `UP_LEFT`/`UP_RIGHT`/`DOWN_LEFT`/`DOWN_RIGHT` only when it is true (`grid2d.py:154`).
Continuous 2-D synthesises its movement set from `action_discretization` (`num_directions` ×
`num_magnitudes`, both required); other continuous ranks use paired axis moves. The runtime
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
padded to `MAX_POSITION_RANK` with a rank marker, so a 2-D and an 8-D world share one token
schema.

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

### 7.4 Walls and the `structure` token (built against ruling q30)

Today an agent learns where walls are only by being masked: no token carries a blocked cell. The
roster is closed: `TokenType` is `self`, `meter`, `affordance`, `agent`, `item`, `effect`,
`variable_element` (`token_spec.py:136`), with `relation`, `message` and `group` reserved
(`token_spec.py:143`). README lists the wall token as intended.

The pending token-schema change ("the hash move") adds a `structure` token for walls, alongside
folding the `meter` token into `variable_element`, deleting the meter token's lethal lanes,
folding opening hours into `available_when` and cutting the affordance token's command summary.
None of this landed in #120 (the token roster above is current main). It moves
`token_type_schema_hash` once, so every saved transfer source is invalidated once.

> **Open question for John:** what does a `structure` token carry: one token per blocked cell
> (capacity grows with the map), one per wall run, or a fixed local window around the agent? The
> first is simplest and fits the existing visibility filter; the last reintroduces a raster,
> which §7 rules out. Should continuous arenas get walls (segments or boxes) in the same move, or
> stay wall-free?

> **John's ruling (12 Dec 2026, CHANGES.md q30):** The `structure` token carries one token per blocked region (a wall run), up to a declared cap; walls for continuous arenas come later.

*Landed since (#121, 12 Dec; 00f971ec), against q30:* the hash move landed. `TokenType` is `self`,
`affordance`, `agent`, `item`, `effect`, `variable_element`, `structure`
(`universe/dto/token_spec.py:122`); the `meter` token is gone (a meter is a `variable_element`),
the affordance token's `open_hour_*` lanes are gone, and `relation`, `message` and `group` stay
reserved (`token_spec.py:131`). `structure` publishes **one static slot per blocked cell, with
no cap**: presence and the egocentric delta, filtered by vision like any spatial token
(`environment/token_publishers.py:528-545`, `universe/compilers/observation.py:816-830`), so
capacity grows with the map. *Not built yet:* the ruled design, one token per blocked region up
to a declared cap. The per-cell token is to be replaced in the second schema move (lane 2).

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
`enabled` and the level curriculum sets `active_temporal: true` with a `day_length`
(`vectorized_env.py:418-431`).

**Opening hours require a 24-tick day.** An affordance's `opening_hours` is refused at compile
when the level's day is not 24 ticks (`AFFORDANCE_OPENING_HOURS_DAY_PERIOD`,
`universe/validation/semantics.py:497-505`), and refused outright without an active clock. The
reason is that the machinery hardcodes 24: opening hours lower to `time_in_window(time_of_day,
start, end)` gates (`vfs/vtc.py:3422-3428`); `time_in_window` reduces time modulo a fixed 24
(`world/expression/functions.py:1290`); and the affordance token carries 24 `open_hour_*` lanes
(`token_spec.py:393`, filled by `effects/affordance_identity.py:168`). The pending hash move folds
opening hours into `available_when` and drops those lanes.

> **Open question for John:** once opening hours are `available_when` expressions, should
> `time_in_window` take the period from the level's `day_length` (so a 10-tick or 1,000-tick day
> works), or take the period as an explicit argument? Should the clock stay a Strata fact
> (`temporal_support`) or move wholly into the level's curriculum or UAC?

> **John's ruling (12 Dec 2026, CHANGES.md q32):** `time_in_window` takes its period from the level's `day_length`.

*Landed since (#121, 12 Dec; 00f971ec), against q32:* `opening_hours` is removed, and an authored
`opening_hours` key is refused with the replacement named: "hours are an `available_when`
conjunct: `time_in_window(<clock>, start, end, <period>)`" (`config/affordances_v2_config.py:35-39`).
The 24-tick refusal and the `open_hour_*` token lanes are gone, so a day of any length works.
But `time_in_window(time, start, end, period)` takes the period as an **explicit argument**
(`world/expression/functions.py:1326-1341, 2408-2420`). *Not built yet:* the ruled form, which
reads the period from the level's `day_length`; the explicit argument is to be replaced (lane 3).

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
