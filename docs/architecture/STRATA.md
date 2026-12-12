# Strata — the space subsystem

Document date: 2026-08-24
Status: **Current** (reviewed 2026-08-24) — part of the six-document HLD set.

Strata declares **space**: what kind of it exists, how it connects, what happens at its edges,
how far apart two things are, and how position enters the observation tensor. It is the smallest
of the three compiled subsystems and the one with the sharpest boundary — everything here is a
property of *where things can be*, never of what they are or what they do.

Where this document and an archived one disagree, this one wins; where it and `README.md`
disagree, README wins; where either disagrees with `src/townlet/`, the source wins.

---

## 1. Strata's place in the trio

| subsystem | question | authored in | doc |
| --- | --- | --- | --- |
| **Strata** | *Where can things be?* — space itself | `stratum.yaml` + level `arena.yaml` | this document |
| **UAC** — Universe as Code | *What exists, and how does it change?* | the rest of the pack | `UAC.md` |
| **BAC** — Brain as Code | *How do agents think?* | `brain.yaml` | `BAC.md` |

Historically (UAC v2.5, 2025-11) "Universe as Code" meant *strata + world config* as one blob.
Strata is promoted out because space is a different kind of declaration from world rules,
compiled against a different DTO, and consumed by different compiler stages — the action
compiler and the observation compiler both ask the substrate directly, before any world rule is
resolved.

Strata is also the subsystem that most cleanly demonstrates the product thesis. Changing a
universe from an 8×8 grid to a 7-dimensional hypercube changes the pack's
`stratum` and its levels' arenas. Resizing a level of the same topology changes
only its arena.

## 2. Pack stratum and level arena

`stratum` is a required pack declaration. Its `substrate` block fixes the family,
rank, metric and movement scheme. It also carries `temporal_support`, which
gates multi-tick mechanics. `arena` is required at each spatial level and
refused on aspatial packs. The two declare different facts, with no override.
The compiler locates a missing or invalid arena at its level and a misplaced
declaration at its source.

A square grid, for example, declares the kind in `stratum.yaml` and orders its
axes as X then Y in `levels/<level>/arena.yaml`:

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
  placement:
    resample: every_episode
    affordances: {}
  spawn: {type: random, avoid_affordances: false}
```

Grid arenas declare one positive cell count and boundary mode per axis.
Continuous arenas use `bounds` (a list of `[low, high]` pairs in coordinate
order) and a single `boundary` mode. Both declare [placement and spawn](../config-schemas/declarations.md#level-arenas).
The example deploys no affordances. Shipped examples are under
`configs/default_curriculum/`, `configs/test/gridnd_4d_pack/`, and
`configs/test/action_space/`.

`stratum_hash` gates pack identity and `arena_hash` gates the selected level's
resume identity. Arena size does not change the token layout or position rank,
although it changes the scale of normalized positions.

## 3. Substrate families

`SubstrateConfig.type` is a closed literal — `grid` | `gridnd` | `continuous` | `continuousnd` |
`aspatial` — with exactly one matching sub-block required and more than one refused
(`config/stratum_config.py`).

| type | sub-block | implementation | position |
| --- | --- | --- | --- |
| `grid` | `GridConfig` | `Grid2DSubstrate` (`topology: square`) / `Grid3DSubstrate` (`topology: cubic`) | discrete, `torch.long` |
| `gridnd` | `GridNDConfig` | `GridNDSubstrate` | discrete, `torch.long` |
| `continuous` | `ContinuousConfig` | `Continuous1D/2D/3DSubstrate` by `dimensions` | float, `torch.float32` |
| `continuousnd` | `ContinuousConfig` | `ContinuousNDSubstrate` | float, `torch.float32` |
| `aspatial` | `AspatialConfig` (empty marker) | `AspatialSubstrate` | none, `position_dim == 0` |

**Rank and bound rules** (refusals are located at the kind or arena declaration; the constants are `MAX_POSITION_RANK = 8`, `GRIDND_MIN_RANK = 4`,
`CONTINUOUS_MAX_RANK = 3`, `CONTINUOUSND_MIN_RANK = 4`, `FLOAT32_MAX`):

- `MAX_POSITION_RANK` (8) is the widest position a token carries, and the transfer contract
  `token_type_schema_hash` covers that width; no substrate's rank may exceed it.
- `gridnd.rank` declares 4 to 8 dimensions; a 2-D or 3-D grid is `type: grid`.
- `continuous.dimensions` is 1 to 3 under `type: continuous` and 4 to 8 under
  `type: continuousnd` (`substrate/factory.py` dispatches on it); each type refuses the other's
  range and names the type to use.
- Every `arena.bounds` pair is `[low, high]` with `low < high`, finite, and both the bound
  and the span `high - low` at most `FLOAT32_MAX`: positions are `float32`, and the span is the
  normalization denominator. The endpoints must remain distinct and the span positive in float32.
- `continuous.interaction_radius` is finite, `> 0`, and at most the span of every axis: a radius
  wider than the space cannot gate an interaction. Both the radius and `continuous.movement_delta` must stay positive and finite in float32.

**There is no `grid3d` type.** Use `type: grid` with `topology: cubic` and
three arena axes. Square grids require exactly two axes.

`SubstrateFactory.build` builds one device-independent instance per level
from the stratum and arena. Compilation and runtime share that level's instance.
Loading an artifact reconstitutes the instance from the stored declarations.
`SpatialSubstrate` exposes position shape and dtype, movement and masks,
distance and co-location, sampling and capacity, visibility and normalization.

---

## 4. Topology, boundaries, distance

**Topology** is the connectivity pattern — how a cell reaches its neighbours.

| topology | connectivity | declared by |
| --- | --- | --- |
| `square` | 4-connected 2D Cartesian grid (±X, ±Y) | `GridConfig.topology` |
| `cubic` | 6-connected 3D Cartesian grid (±X, ±Y, ±Z) | `GridConfig.topology` |
| `hypercube` | 2N-connected N-dimensional grid, dimension-agnostic | `GridNDConfig.topology` (only legal value, stated explicitly to avoid a hidden default) |

Continuous substrates have **no** discrete topology — positions are floats, not cells — and
aspatial substrates have no spatial structure at all. In both cases the topology field is absent
from runtime metadata rather than set to a placeholder.

**Boundary modes**, on every spatial family (`Literal["clamp", "wrap", "bounce", "sticky"]`):
hard walls, toroidal wrap, elastic bounce, sticky edges. Handling is per-substrate inside
`apply_movement`.

Grids can combine boundary modes on different axes. On a clamp wall, the action mask blocks any move with a component pointing outward on
that axis, including diagonals. Tangential and inward moves remain eligible. From inside the
world, a move may overshoot the wall and the substrate clips its endpoint to the bound.
This rule uses each axis's own bounds on discrete and continuous substrates of every rank.

Wrap movement uses a separate period on each axis: the cell count on a grid, or the
declared interval length in continuous space. An enabled move can cross either seam any number
of times. A whole number of laps returns the agent to its starting location and stays legal.
The two continuous endpoints represent the same location; movement stores the lower endpoint
at the seam.

A bounce reflects each axis independently and spends the full movement distance, including
repeated wall crossings in the same step. Grid walls are the first and last cells. Continuous
walls are the endpoints of the declared interval. An enabled move stays eligible at either wall,
including on a one-cell grid axis or when a whole round trip returns to the starting position.

On a sticky boundary, each axis keeps its previous coordinate if the proposed step would
cross that axis's bound. An axis that lands exactly on its bound can advance. The policy
can select a move whenever at least one coordinate changes. For example, a diagonal can
slide along a wall, while a step from 9.75 toward 10.25 on a sticky interval ending at 10
stays at 9.75 and is masked. The next inward step is eligible. This applies to all spatial
families and uses the authored step size and action magnitude.

**Distance metrics** (`Literal["manhattan", "euclidean", "chebyshev"]`): L1, L2, L∞. For grid
substrates `manhattan` is the metric that matches 4-/6-/2N-connected movement. All three are
legal on continuous substrates too, and the field is required there as everywhere — the literal
merely happens to list `euclidean` first (`stratum_config.py:130`). There is no default.

Grid approach rewards use the same distance as grid visibility. On a wrapped five-cell axis,
a target at cell 0 rewards cells 1 and 4 equally. Each axis uses its own cell count.

Continuous interaction reach uses the same world-space distance as visibility. Under `wrap`,
take the shortest displacement on each axis before applying the declared metric. An affordance
or ground item is within reach when that distance is at most `interaction_radius`, including
exactly at the radius. Vision has its own cutoff. For example, on a wrapped interval from 0
to 10, positions 9.75 and 0.25 are 0.5 units apart; a radius of 0.5 reaches across the seam.

On cubic grids and 3-D continuous substrates, `UP_Z` decreases Z and `DOWN_Z` increases Z.
In that order the gaming preset displays FORWARD/BACKWARD, cardinal displays ASCEND/DESCEND,
6dof displays SURGE_FORWARD/SURGE_BACKWARD, and math displays Z_NEG/Z_POS. Presets label
substrate movement. An authored label can override any compiled action by ID. Each override
must resolve in every level that uses the pack.

Extending the topology vocabulary is a four-step change (config literal → factory branch →
substrate class → frontend renderer); `archive/substrate-system.md` §Future Extensions sketches
it. One artefact of an abandoned attempt: `substrate_action_validator.py:51` branches on
`topology == "hex"`, which `GridConfig`'s `Literal["square", "cubic"]` makes unreachable. That is
why older documents mention hex grids.

---

## 5. The action seam: substrate actions + custom actions

**The action space is composed, not per-substrate-constant.** The substrate contributes the
movement half; `actions.yaml` contributes custom actions; the pack's compiled action metadata is
the only authority on the result.

The durable part is the **canonical ordering contract** (`SpatialSubstrate.get_default_actions`
in `src/townlet/substrate/base.py`): every substrate emits its movement actions first and
`INTERACT` last. The composed space (`ActionCompiler.build_action_space_metadata`,
`src/townlet/universe/compilers/actions.py`) is then, in order:

1. substrate actions — movement, then `INTERACT`;
2. custom actions from the pack's `actions` declaration, in authored order;
3. item actions (`GET`, `USE_SLOT_n`, `DROP_SLOT_n`, then each item's verbs), when the pack
   declares an item arena.

`INTERACT` is the last substrate action. `WAIT` is always a custom action
when the pack declares it. Aspatial has no movement actions.

**The movement set is a function of substrate type *plus declared parameters*.** `GridConfig`
requires `diagonals: bool`, threaded through the factory to `Grid2DSubstrate(enable_diagonals=)`
/ `Grid3DSubstrate(...)`, and `get_default_actions` emits `UP_LEFT` / `UP_RIGHT` / `DOWN_LEFT` /
`DOWN_RIGHT` only when it is true (`grid2d.py:160`, the diagonal block gated at `grid2d.py:224`).
Continuous2D synthesizes its movement set from `action_discretization`
(`num_directions` 8–32 × `num_magnitudes` 3–7, both required). Other continuous ranks use paired axis moves and omit this block. The runtime applies
`movement_delta` once to the direction at the selected magnitude. GridND emits `DIM0_NEG`/`DIM0_POS`
… per dimension.

⚠ **No action-count literals in this document**, for the same reason as dimension literals.
Any per-substrate count table (an old CLAUDE.md carried "Grid2D 8, Grid3D 10, GridND(7D) 16,
Aspatial 4") **disagrees with the source**: a grid's movement set is conditional on
`diagonals`, `WAIT` is a custom action when authored, and item actions join the space only
when the pack declares an item arena. Ask the compiled artifact. Schema:
`docs/config-schemas/enabled_actions.md`.

The compiler refuses a grid level with restrictive boundaries if no enabled
action is legal anywhere in its arena. Having a smaller arena can restrict where
an action is legal without changing its ID.

---

## 6. The observation seam

Spatial observation is a token-publisher concern, not an observation-width API. The compiler
builds one `TokenSpec`; at runtime publishers ask the substrate two questions:

- `visible(self_pos, entity_pos, vision_range)` returns the `[observer, entity]` presence mask.
- `egocentric_delta(self_pos, entity_pos)` returns normalized entity-minus-observer offsets.

No substrate emits a grid raster or local window, and no network derives an input width from a
substrate. The compiled token roster, capacities and payload schemas determine the serialization.

### 6.2 Canonical bounded position encoding

There is one position contract across every spatial family. Absolute coordinates are normalized
to `[0, 1]` per axis; egocentric deltas use the same denominator and land in `[-1, 1]`. Grid axes
divide by `max(size - 1, 1)` and continuous axes divide by their declared extent. The deleted
`observation_encoding` selector is rejected as an extra config field; raw-coordinate and
extent-appending alternatives do not exist.

### 6.3 Width and visibility

`TokenSpec.total_dims` is the flat serialization width. It is the sum of each token type's
compiled capacity times its compact row width. Full and partial visibility use the same spec and
the same width: partial visibility clears presence and payload for out-of-range spatial tokens.

Cross-universe token transfer is governed by `token_type_schema_hash`, not equal flat widths.
A `flat_mlp` encoder reads slots by position and gates on `layout_hash`; a `token_set` encoder
gates on `token_type_schema_hash`, whatever its head.

> **No dimension literals.** Ask the compiled artifact for `token_spec.total_dims`,
> `token_spec.census`, and `token_spec.row_layout()`.

---

## 7. POMDP support

The level chooses `active_vision`. Every substrate implements both visibility modes.
For aspatial there are no spatial positions to filter.

| substrate | `visible()` radius | `egocentric_delta()` |
| --- | --- | --- |
| Grid2D, Grid3D, GridND | `max(1, ceil(vision_range * longest_axis / 2))` cells | divide by `max(axis_size - 1, 1)` |
| Continuous, ContinuousND | `vision_range * longest_extent / 2` world units | divide by axis extent |
| Aspatial | all entities visible | width-zero deltas |

The self token uses the normalized, shortest signed displacement from the previous position for velocity.
The declared distance metric combines per-axis deltas. `wrap` uses the toroidal shortest path;
clamp, bounce and sticky use ordinary in-bounds deltas. A global level declares
`vision_range: null`, which reaches the runtime seam as global visibility. A partial level declares
and passes its required normalized `vision_range` instead; the other combinations are refused
at load.

---

## 8. Future direction: hybrid / dimension-declarative substrates (proposed 2026-08-24 — not designed, not built)

**Everything in this section is proposal. Nothing here is implemented, scheduled, or designed
beyond the sketch below.** Tracker: `hamlet-157deba962` (status: proposed).

The owner proposes a **hybrid substrate**: N-dimensional space that is continuous in some
dimensions and discrete in others. Motivating example — a building: continuous `x, y` within a
floor, a discrete floor index as the third dimension.

Today's taxonomy cannot express that: `SubstrateConfig.type` is a closed enum (`grid` / `gridnd`
/ `continuous` / `continuousnd` / `aspatial`) in which every spatial dimension of a substrate is
the same kind. The generalization the proposal implies is a **per-dimension declaration model**
— each dimension declares its kind (`discrete` | `continuous`), extent or range, and boundary
mode — under which the current types become special cases (a grid is all-discrete, a continuous
space all-continuous, aspatial zero dimensions). The proposal would let authors describe the
shape of space directly instead of selecting a predefined substrate family.

An elevator would also require support for authored position writes, which
the current action and effect schemas do not provide.

Open questions for hybrid spaces include metric composition, the movement
vocabulary, and partial-visibility semantics across mixed axis kinds.

---

## 9. Where to read next

- `docs/config-schemas/declarations.md` — declaration scopes and arena authoring.
- `docs/config-schemas/enabled_actions.md` — the compiled action surface.
- `HLD.md` — the trio, the compiler-and-provenance contract, honest status.
- `UAC.md` — everything Strata is *not*: variables, items, effects, affordances, rewards.
- `COMPILER.md` — the compiler pipeline.
- `SpatialSubstrate.describe()` — the geometry contract shared by the viewer
  and recordings. Grid descriptions carry `boundaries` in coordinate order
  and `blocked` cells. Continuous descriptions retain a single `boundary`
  mode. See the [viewer protocol](../manual/REPLAY_USAGE.md#state-updates).
- `archive/substrate-system.md` — the historical substrate-system design.
