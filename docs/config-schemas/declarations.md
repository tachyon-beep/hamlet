# Declaration discovery and authoring transport

This is the reference for where declarations go and how the compiler combines them.
To write your first pack, start with [write a pack](README.md).

`townlet.universe.families.FAMILIES` owns the closed vocabulary. Every declaration uses
one explicit wrapper key. Declaration contract 9.0.0 checks
[fragment order](#identity-fragments-and-order) before validating each combined declaration
against its registered schema. Unknown fields fail validation. The path locates a declaration
and its scope. A filename carries no behavioural priority.

## Checking pack behavior

First run `uv run python -m townlet.universe validate <pack>`. Compilation already
reports predictable clipping, item ambiguity, token warnings and
[estimated resource costs](../compiler-diagnostics.md#resource-estimates).
These findings require no sampled play. They also appear at trainer preflight.

After a pack compiles, sample one world with random legal actions to check its authored behavior.
All three options are required.

```bash
uv run python -m townlet.universe check configs/default_curriculum --level L1_full_observability --ticks 32 --seed 7
```

`check` branches every legal action at each sampled state. It reports groups whose actions
are pairwise indistinguishable wherever they were legal together. An indistinguishable group
makes the command exit 1. Actions not seen legal and declared terminals not seen firing
are reported as “not observed” for that sample and do not affect the exit code.
The heading identifies the level, seed and sampled tick count. A sample
finding alone never makes the pack invalid.

Two actions can leave the same live effects but trigger different [effect spawn refusals](effects.md).
`check` compares each step's refusals when grouping actions and verifying the seeded replay.
It discards those records after verification so later steps only compare new refusals.

For [declared measures](measures.md), `check` validates each source against the level.
It reports the last completed episode on the seeded path. A short sample with no complete
episode reports validation only. Branches taken to compare actions never add samples.

The other reports are advisory too. From every sampled step, branches included, `check` reports:

- a scalar near a [terminal threshold susceptible to float32 rounding](terminals.md#reads-and-timing),
- a rule whose condition never held (rules without a condition are not listed);
- a stored variable whose value never changed, and a bounded variable that sat on one bound
  throughout (the comparison is by value: a write of the same value is not a change);
- an affordance `requires` that was never evaluated (no interaction reached it), never held, or
  never failed.

From the compiled level it reports:

- an exposed bounded variable whose clipped `minmax` or `log_scaled` range is narrower than its
  bounds ("observation saturates inside declared bounds");
- a custom action that targets one variable through both `commands` and `writes`;
- the number of `structure` tokens;
- on a `token_set` brain, what it cannot bind: a linear row encoder under `mean` reads sums only;
  under `slot_identity: none`, declarations closer than 0.5 in every lane of their token (or
  three or more that differ in one lane only) are near-twins a binding brain may not learn to
  tell apart, and randomly placed affordances with equal declared lanes are anonymous;
- on any brain, pairs of item types whose programs, `duration` or `cooldown` differ
  while their observations look the same to the level's brain.
  The check compares [group selectors](groups.md#choose-what-the-brain-can-distinguish)
  and exposed member rows for every catalogued pair, including types absent from this level.
  A flat brain or a learned slot embedding can distinguish different catalog entries.
  With `slot_identity: none` the check compares published signatures, including traits.
  Action predicates, program availability or spawn order can still reveal a difference. See
  [what the brain sees of an item type](items.md#what-the-brain-sees-of-an-item-type).

See the [compiler CLI](../architecture/COMPILER.md#10-usage).

## Scope and discovery

The compiler reads every `.yaml` and `.yml` document recursively within the pack. A file can
contain multiple documents separated by `---`, or a document can contain several existing
wrapped sections. Unknown, ambiguous, malformed or misplaced content is a compile error;
arbitrary stray YAML is not silently ignored. Directory symlinks, escaping transports and
broken YAML symlinks are refused; recursive YAML aliases are also refused.

Transport has one spelling: the suffix is lowercase `.yaml` or `.yml`. A file whose suffix
differs only in case (`extra.YAML`, `Bars.Yml`) is refused rather than ignored, because an
ignored file is one whose edits can never be seen. Dotfiles and anything under a dot directory
(`.compiled/`, `.git/`, an editor lock such as `.#bars.yaml`) are never transport: discovery,
the config hash and the symlink walk all skip them, and a dot directory under `levels/` is not a
level.

Files outside `levels/` belong to pack scope. Files under `levels/<id>/` belong to that level;
extra subfolders within either scope are transport. For example,
`levels/L0/mechanics/rewards.yml` can carry the same `drive:` declaration as the conventional
`levels/L0/drive.yaml`. A file directly under `levels/` (`levels/x.yaml`) is in no level's
scope and is refused. There is no filename reader, alias list or compatibility path.

A family marked **Level or pack** can have one pack-scope declaration. Each level uses
its own declaration if present and the pack declaration otherwise. A level replacement
must be complete. No fields, catalog entries, or nested keys carry over from the pack
declaration. A required family missing at both scopes is refused at the level. A second
pack declaration is refused with both locations, even for catalogs that support fragments
within a level. Diagnostics for a selected pack declaration point to the pack file and line.

## Closed declaration families

The compiler checks required families after discovery and merge. These are required
declarations, not required filenames.

| Wrapper | Scope | Required | Merge | Identity |
| --- | --- | --- | --- | --- |
| [`experiment`](README.md#experiment) | Pack | Yes | Singleton | Recorded experiment metadata |
| [`stratum`](README.md#stratum) | Pack | Yes | Singleton | Resume |
| [`groups`](groups.md) | Pack | Yes | Catalog | Resume |
| `actions` | Pack | Yes | Singleton | Resume |
| [`brain`](brain.md) | Level or pack | Yes | Singleton | Resume, with pack baseline recorded if declared |
| [`variables`](variables.md) | Pack | Yes | Catalog | Resume |
| [`functions`](functions.md) | Pack | No | Catalog | None. The hash of each declaration that calls or attaches one covers what it does. |
| `items` | Pack | No | Catalog | Resume |
| `effects` | Pack | If the pack runs [commands](effects.md#execution-limits) | Catalog | Resume |
| `action_labels` | Pack | No | Singleton | None |
| `presentation` | Pack | No | Singleton | None |
| `arena` | Level or pack | Spatial levels only (refused on aspatial) | Singleton | Resume |
| [`level`](#level-settings) | Level | Yes | Singleton | Resume |
| `affordances` | Level or pack | Yes | Catalog at level, singleton at pack | Resume |
| [`movement`](movement.md) | Level or pack | Spatial levels only (refused on aspatial) | Singleton | Resume, by what its functions do |
| [`rules`](rules.md) | Level or pack | No | Catalog at level, singleton at pack | Resume |
| [`drive`](drive.md) | Level or pack | Yes | Singleton | Resume |
| [`terminals`](terminals.md) | Level or pack | No | Singleton | Resume |
| [`learner`](learner.md) | Level or pack | Yes | Singleton | Resume |
| `run` | Level | Yes | Singleton | Resume (identity only) |
| [`measures`](measures.md) | Level or pack | No | Singleton | Recorded in training and evaluation. The selected progress measure gates resume. |
| [`practice`](practice.md) | Level or pack | No | Singleton | Resume |
| [`candidate`](candidate.md) | Level or pack | No | Singleton | Recorded |
| [`evaluation_worlds`](evaluation.md) | Pack | Yes | Singleton | Ordered held-out IDs recorded for evaluation |
| [`evaluation`](evaluation.md) | Level or pack | Yes | Singleton | Evaluation protocol and named baselines |
| `items_appearance` | Level or pack | No | Singleton | Resume |

Each level supplies its own `level` settings and `run` identity and output destination.
Levels can share an arena, including its geometry, placement and spawn rules. Use `items:` at pack scope for the item
catalog and `items_appearance:` for spawn rules, with its `items` list inside that mapping.
Recording and output naming live in `run.envelope`. Bare shapes and overloaded wrappers are refused.

Check what each level inherits before overriding its rewards. The effective
`brain.reward` must name the effective `drive.id`. A drive declares `novelty`
and `delivery` even if it pays zero. Step terms require `eligibility`. Step
and terminal terms both require `weight`. Conditions in `terminals` record
events and `stops` orders the ones that end play. Each measure names its
`perspective` and declares which worlds to `select`. The compiler rejects
old declarations that leave these choices implicit or supply an `outcome` verdict.

A file combining two wrapped sections can look like this schematic excerpt:

```yaml
# levels/L0/mechanics.yml — include every field required by each family DTO
rules:
  version: "1.0"
  # ... complete transition rule declarations ...
---
drive:
  # ... complete reward declaration ...
```

The omitted fields make this an illustration of transport, not a runnable pack. The family
references and shipped packs supply full field examples.

### Level arenas

The pack's `stratum` fixes the substrate family, rank, metric and movement. Each
spatial level declares its geometry, affordance placement and spawn together.
Aspatial levels do not declare an arena.

The supported ranks are:

| `substrate.type` | Rank | Field that carries the rank |
| --- | --- | --- |
| `aspatial` | 0 | None; rank is fixed at 0 and the `aspatial` block is an empty marker |
| `grid` with `grid.topology: square` | 2 | `grid.topology` |
| `grid` with `grid.topology: cubic` | 3 | `grid.topology` |
| `gridnd` | 4 and above | `gridnd.rank` |
| `continuous` | 1 to 3 | `continuous.dimensions` |
| `continuousnd` | 4 and above | `continuous.dimensions` |

For `grid`, topology determines the rank. Both continuous families use
the `continuous` block. Choose the family by rank. Positions use at least
eight coordinate fields in the token schema. Higher ranks widen the
schema. Check [resource estimates](#resource-estimates) before running.

```yaml
arena:
  structure_disclosure: whole_region
  max_structure_regions: 2
  axes: [{size: 5, boundary: clamp}, {size: 3, boundary: clamp}]
  blocked: [[2, 0], [2, 2]]
  zones:
    home: {box: [[0, 0], [1, 2]]}
    work: {box: [[2, 0], [4, 2]]}
  placement:
    resample: never
    affordances:
      Bed: {type: random, zone: home}
      Job: {type: fixed, at: [2, 1]}
  spawn: {type: random, zone: work, avoid_affordances: true}
```

See [the runnable two-zone pack](../../configs/test/two_zones/levels/L1_two_zones/arena.yaml).

A grid declares one `axes` entry per axis in coordinate order and a required
`blocked` list of in-bounds integer cells of that rank. Use `blocked: []` for
an open grid. A zone is either a box with inclusive corners `[low, high]` or a
list of cells, such as `{cells: [[0, 0], [1, 0], [1, 1]]}`. All coordinates
must have the grid's rank and be in bounds. Box corners satisfy
`low <= high` on each axis. Both forms select free cells. Large boxes can stay as bounds. Zones may
overlap and do not restrict movement. Declare `zones: {}` when there are none.

In rank 2, `boundary` and `map` replace `axes`, `blocked` and `zones`. The
two boundary modes are in `[x, y]` order. Each map row is a string, all rows
have the same nonzero width, and every character has a legend entry. Columns
are x, rows are y, and the top-left cell is `[0, 0]`. A character is
`blocked`, `free` (unassigned), or `{zone: name}` (free and in that zone).
For example, use the following geometry with the placement and spawn entries
from the example above.

```yaml
arena:
  structure_disclosure: whole_region
  max_structure_regions: 2
  boundary: [clamp, clamp]
  map:
    rows: ["aa#bb", "aa.bb", "aa#bb"]
    legend: {"#": blocked, ".": free, "a": {zone: home}, "b": {zone: work}}
```

See the [runnable two-room pack](../../configs/test/two_rooms/levels/L1_two_rooms/arena.yaml).

Both grid spellings require `structure_disclosure` and a nonnegative
integer `max_structure_regions`. Use zero for an open grid. Cells sharing
a face belong to the same region, including across a `wrap` seam.
Diagonal contact alone leaves two regions, even if diagonal moves are enabled.

| `structure_disclosure` | What the policy can learn | Number of `structure` rows |
| --- | --- | --- |
| `whole_region` | Which wall a visible cell belongs to, including connections out of sight | One per whole wall. The cap must cover them all. |
| `local` | How visible cells connect to each other, in order of the first visible cell in each fragment | Exactly the declared cap. It must cover the largest number of simultaneous visible fragments from any free cell. |

The compiler refuses an insufficient cap. Each present token reports a
visible cell, its offset from the observer and the visible extent and count.
Unused rows are zero. See [walls in the observation](../architecture/STRATA.md#74-walls-and-the-structure-token).
The choice leaves other readings and action masks independent. Review
[spatial disclosures](../compiler-diagnostics.md#spatial-disclosure) before training.

The action mask excludes moves whose destination is blocked, and a move
submitted anyway leaves the agent in place. Diagonals check only the
destination, not either corner. A wrapped move checks the cell on the other
side of the seam. Walls do not occlude other entities. Distance and vision
range follow the substrate's metric, so an affordance behind a wall can
still be visible and nearby. Random item placement draws only unblocked
cells, and a `fixed` or `scripted` item cell on a wall refuses at compile.

A continuous arena instead declares `bounds` (one `[low, high]` pair per
axis) and one `boundary` mode. It requires `zones: {}` and refuses `blocked`,
`map`, `structure_disclosure`, `max_structure_regions` and random spawn with `avoid_affordances: true`.

- The keys under `placement.affordances` must match the level's
  `level.enabled_affordances` exactly. Use `{}` when none are enabled.
- Fixed and random entries can be mixed. A fixed `at` must be a free grid cell or a
  coordinate within the continuous bounds. Fixed entries may share a position.
  The first entry in affordance declaration order whose `available_when` and `requires`
  hold receives INTERACT ([affordances](affordances.md#interaction-selection)).
- Random entries and random spawn require a `zone`. Use a declared zone name
  or `null` for the whole arena. Continuous random positions use `null` and
  draw coordinates independently within the bounds.
- On grids, each world ranks its cells, then draws random placements from unblocked cells in
  affordance declaration order, taking the first cell in each zone that is
  not already used by a fixed or random placement. Random spawn with
  `avoid_affordances: true` takes the first free cell in its zone after
  placement. With `false`, it draws uniformly within its zone without regard
  to occupancy. Fixed spawn is `{type: fixed, at: [...]}` and may share a
  position with an affordance.
- `resample: every_episode` uses the world episode's key for the layout and
  spawn. `resample: never` draws the layout once per world from the run seed
  and world ID. Resume re-derives it. Random spawn still draws each episode,
  using that episode's key even if the layout does not change.

The compiler subtracts walls and distinct fixed offers. It checks whether
earlier draws could occupy **every** available cell of a later zone. Two
earlier draws that can each take only the same one of the later zone’s cells
can consume at most one such cell. A possible shortage fails compilation
at the placement. The check never changes the declared order.

[Grid placement](../architecture/STRATA.md#drawing-a-layout) uses a shared
ordering even for overlapping zones. Large spaces use a separate, seeded
draw domain bound into `arena_hash`. A changed domain requires a fresh
run. Resuming a current checkpoint reproduces its own layout sequence.

### Resource estimates

Read `RESOURCE_ESTIMATE` in the compiler report. `RESOURCE_WARNING` flags
large expansions during compilation and again before the trainer opens
its outputs. Costs include the declared batch size and replay capacity.
These estimates cover the named tensors.

- Each grid or axis-controlled continuous dimension adds two moves.
  Continuous 2-D uses `num_directions × (num_magnitudes − 1)` moves.
  Directions are evenly spaced from +x, so 1 moves only along +x, 2 adds −x
  and 4 gives the axis moves. Magnitudes are evenly spaced speeds from 0 to 1.
  Speed 0 adds no action, so 2 magnitudes give one speed and 1 is refused.
  For 64 directions, seven magnitudes, INTERACT and WAIT, that gives 386
  actions. The direction table has 772 entries. Every saved successor
  mask takes 386 bytes. Disabled actions still have slots.
- A 100-axis grid with two cells per axis, INTERACT and WAIT has 202
  actions. Its direction table contains 20,200 int64 entries, or 161,600
  bytes. Empty volume alone costs no rows. Each grid size must fit int64.
- `All declared storage totals` adds up the worlds, the replay buffer at capacity, the
  network with its target and optimiser copies, and the curiosity predictors. World
  storage covers the movement table, masks, positions, observations, every state field,
  history rings, pooled item state, collection references and recurrent state. For
  example, three item types sharing 13 rows, with at most two state columns per item
  and four worlds, use `4 × 13 × 2 = 104` item state elements.

There is no fixed limit on that total. A pack compiles to the same result on
every machine, however much memory it needs. A launch adds up the same list for
the worlds and transitions it will really use, and compares it with the memory
free on its device. If the device has too little, the launch stops before it
opens its outputs or allocates anything:

```text
Level 'L0' declares 16384000000681652 bytes of storage and cpu has 25081769984 bytes available.
The largest: History of money 4096 × 1000000000000 × 4 bytes = 16384000000000000 bytes
(was.expression, groups.yaml:74). Reduce these declarations or the number of worlds.
```

Each entry gives the shape, the bytes, the declaration that sets the size and its
line. A replay buffer on CPU counts only the transitions the run can collect. On
CUDA a flat replay buffer counts at full capacity, because it is reserved at once.
Passing the check does not promise that a run fits, because training batches,
temporary results and device overhead come on top.

Some limits remain because of how a value is held:

| Limit | Reason |
| --- | --- |
| 1,048,576 observation slots and actions in one level | The compiled pack holds a separate record for each, at 1 to 4 KB. Slots are item rows, effect slots for every owner, affordances, structure regions and exposed values. |
| A grid axis of 2^63 − 1 cells | Positions are int64. |
| A grid move below 16,777,216 cells | Moves are float32, which cannot tell larger whole numbers apart. |
| A zone partition of 1,000,000 coordinates | Overlapping boxes split each other on every axis, so a few boxes can multiply into very many regions. |
| 128 levels of nesting in an expression | The compiler follows an expression by recursion, and Python stops it a little past 200 levels. Bracket a long sum into groups to make it shallower. |
| 16,384 calculations in an expression and 4,096 steps in a function | A helper that calls another twice doubles the work each time. |

Warnings start above eight axes, 300 actions, 64 effect or structure slots,
256 history or collection entries, 100 affordances, 200 VFS declarations, item
types or storage profiles, and replay payloads or world storage of at least 1
GiB. A VFS declaration counts once per variable or named collection. Exceeding
a threshold never silently truncates a declaration. A collection declared for
three members still holds three.

### Grid travel

A course can have a finish line with no way back. On a clamped 3 × 1 grid,
put the worker at `[0, 0]`, a job at `[2, 0]` and enable
`{custom: [RIGHT, INTERACT, WAIT]}`. The worker can take two steps and
interact. A stationary worker on one cell can use
`{custom: [WAIT, INTERACT]}` when WAIT is a declared action.

`GRID_TRAVEL` warns when restricting directions can prevent travel or
a return trip. The compiler checks physical connections using all substrate
directions, including configured diagonals and wrapping. Walls must leave
a route from every possible spawn cell to each possible affordance and
item cell. A random item can occupy any free cell. A grid placement can
only use coordinates divisible by its spacing. A pocket no placement can
use is allowed. This check works on free boxes separated by wall coordinates.

`NO_LEGAL_ACTION` identifies a proven lack of choices at spawn. Later
legality depends on actual positions and predicates. An empty choice set
for a live decision stops execution without substituting another action.

### Continuous distance

With clamped bounds `[[100000000, 100000005]]`, a step and interaction
radius of 5 let a worker at the low end interact across the interval or
move to its high end in one step. Positions use binary64 through movement
and recording. Normalised coordinates and VFS distances use float32 after
subtraction. Preflight checks the [precision limits](../architecture/STRATA.md)
and identifies the affected arena when a declared position cannot be represented.
A reach shorter than a step is allowed and reported as
[`STEP_OVER_TARGET`](../compiler-diagnostics.md#step-over-target).

Use `distance_to_affordance("SLEEP", "euclidean")` for a straight-line
reading alongside the configured Manhattan metric. Reach, vision and
`in_range` keep the configured metric. See the
[expression guide](expressions.md#affordance) for metric and fallback arguments.

Changing an arena moves the level's `arena_hash` (a resume gate) without
changing the pack's `stratum_hash`.

## Numbers

Every number field takes a YAML number. `true`, `false` and a quoted number such as
`"64"` are refused at their own line and field. An integer field also refuses a decimal point:
write `64` rather than `64.0`. A field that takes a decimal accepts an integer, so `1` means `1.0`.
In scientific notation, write the decimal point and the sign of the exponent: `1.0e-4` or `1.0e+5`.
YAML reads `1e-4` as text. The refusal shows the number to write.

## Identity, fragments and order

Singleton identity is `(scope, family)`. Two singleton declarations collide even when their
values are identical. Catalogs identify entries by `name` or `id` within a family.
Group names must be unique across all three kinds. Each group owns the ids of its
members. For example, two item groups can both declare `durability`. Duplicate
catalog entries fail with **both declaring `file:line` origins**. Renaming a file
leaves those identities intact.

The compiler discovers files in sorted path order and documents in source order.
Each authored list keeps its order. **When two or more fragments contribute to
one ordered list in the same scope, supply `fragment_order` in each contributor.**
Map the list name to a distinct YAML integer. Lower positions come first. Gaps
are fine. Use a separate position for each split list. Omit the entry for an
empty list or a list with only one contributor.

| Where to split | Ordered lists |
| --- | --- |
| Pack `variables` | `declarations` |
| Pack `groups` | `groups` |
| Pack `items` | `item_types`, `actions` |
| Pack `functions` | `functions` |
| Level `affordances` | `affordances` |
| Level `rules` | `rules` |

For example, these two level documents replace one list containing Job
followed by Bed. Both offers are available. In an aspatial level, the first
interaction pays 10 even if the Bed file is discovered first. Change Job’s
position to 30 and the same interaction rests instead. The pack must declare
both groups, the `money` and `energy` members and both enabled affordances.

```yaml
affordances:
  version: "1.0"
  traits: {}
  fragment_order: {affordances: 10}
  affordances:
    - name: Job
      interaction_type: instant
      available_when: "true"
      requires: "true"
      interactions:
        on_start: [{modify: money, value: "money + 10.0"}]
        per_tick: []
        on_completion: []
---
affordances:
  version: "1.0"
  traits: {}
  fragment_order: {affordances: 20}
  affordances:
    - name: Bed
      interaction_type: instant
      available_when: "true"
      requires: "true"
      interactions:
        on_start: [{modify: energy, value: "energy + 0.5"}]
        per_tick: []
        on_completion: []
```

The top-level `actions` family stays a singleton. Effect definitions bind
by ID and need no position. Repeated structural headers must agree.
Every fragment of `variables`, `effects`, `affordances` and `groups` supplies its `traits`
mapping. Each `groups` fragment also supplies `member_traits`. Entries merge by trait
name within each mapping. Repeating a trait in a second fragment reports both
locations (see [traits](variables.md#traits)). Item appearance is a singleton in either scope. Within it, each
rule is identified by its `item_type`: a second rule for one type is refused, naming both
`file:line` origins.

Action-label keys are explicit YAML integers; quoted numeric keys are refused. Two keys
that would resolve to the same numeric identifier collide before any coercion can overwrite one.
The variable catalog has one explicit initialization, lifetime and exposure contract. Historical
profile and static-overlay shapes are refused. See [the variable reference](variables.md).

**Upgrading a split pack from 0.2.1.** Check the original behaviour, including
any split output from the schema 4 to 5 converter. To retain it, assign positions
in the previous pack-relative path and document order. Check the resolved order
and recompile. Missing, tied, noninteger and irrelevant positions fail validation.

Rearranging files within a scope or renumbering positions without changing
relative order preserves the effective order and its identities. Rule phases and
priorities still apply. For a family that allows a pack default, moving identical
content to pack scope preserves the selected declaration hash. The transport
`metadata.config_hash` includes document paths and text. Source locations
identify the real document after relocation or combination.

## Level settings

Each level declares exactly one `level:` mapping. Shipped packs put it in
`levels/<id>/level.yaml`. Discovery uses the wrapper and directory scope, so a renamed file or
a document alongside other declarations works too. A pack-scope `level:` is refused.

A complete level declaration can look like this.

```yaml
level:
  progress_measure: null
  episode: {time_limit: 1000}
  enabled_affordances: [SLEEP]
  enabled_actions: {custom: [WAIT]}
  active_vision: global
  vision_range: null
  active_temporal: true
  day_length: {period_of: day_phase}
```

All eight fields are required. Set `progress_measure` to the name of a
[declared measure](measures.md#measure-progress) for the training clock, or to
`null` to leave the clock inactive. Adaptive RND requires a name. `episode.time_limit` requires a positive YAML integer in ticks.
`enabled_affordances` lists deployed names and may be empty. See
[enabled actions](enabled_actions.md) for how the action list filters the pack vocabulary.

The four vision and clock fields describe the world the agent experiences. The compiler hashes the level and its selected progress declaration as `level_hash`, which gates resume.
The compiled level exposes the resolved values as `level.settings`.

The [migration tool](../../scripts/README.md#migrate-020-packs-to-the-021-integration-schema)
converts a copy of a 0.2.0, 0.2.1 or 0.3.0 pack.
To convert a 0.2.0 pack with a `curriculum:` declaration by hand, move each `curriculum:` mapping to `level:` in that level's
`level.yaml`. Copy a pack default into each level that inherited it, keeping any complete local
replacement. Remove the old declaration. Change `enabled_actions: null` to
`enabled_actions: {custom: []}`. Neither the former wrapper nor the null spelling is accepted.

## Clock period reference

`day_phase` must identify a declared global temporal variable of `type: int`
derived from ambient engine `tick`, with cyclical normalization. See the
[clock declaration](variables.md). After all families parse, the compiler resolves the
normalization `period` into an integer `day_length`. Both literal and linked periods must be
positive whole numbers no greater than 2⁶³ − 1, the largest signed tick. Missing and wrong-kind targets are refused. The artifact keeps the authored
`period_of` link and resolves it again on load. Changing the period on the variable moves
`variables_hash`, which also gates resume.

If a pack declares the coupled ambient-tick clock, an active literal day length supplies a
second authority for its period. Author the reference instead: equal or conflicting duplicated
clock facts are refused with both origins. This does not ban a literal day length in a world
with no such declared clock. Inactive levels
state `active_temporal: false` and `day_length: null` (omitting `day_length` is refused); they do not acquire active clock behavior
because a pack-level clock variable exists.

`vision_range` follows the same rule for `active_vision`. A `partial` level states its
normalized radius in `[0, 1]`; a `global` level states `vision_range: null`, because global
vision sees every entity and has no radius. The other combinations are refused at load, and
omitting the key is refused. A global level therefore cannot carry an inert radius that would
still move `level_hash`.

Every decision has a signed 64-bit integer `tick` starting at zero.
Availability and resolution read the same entry tick. The next observation
sees the next tick. Calendar operations reduce integer ticks modulo the
declared period before projecting to floating point. Use the integer value
for exact comparisons and remainders. Elapsed interactions can advance
with `day_length: null`.

## Presentation

`presentation` is a normal pack family. Discovery validates it against `PresentationConfig`,
the compiler resolves every meter and affordance it names (an undeclared reference
refuses as `[UAC-RES-PRESENTATION] <file>:<line>`), and the artifact carries it as
`CompiledUniverse.presentation`, which the live observer reads. It enters no semantic hash:
changing a label never moves a checkpoint-gated hash. A presentation declaration may live in any
pack file, like every other family. See [presentation configuration](presentation.md).

## Extending the vocabulary

Register the wrapper, strict DTO, scope, required flag, merge rule and identity role in
`FAMILIES`. Catalogs specify the identity of each mergeable list and the headers fragments
must agree on. Add hooks to the same entry only when the family needs additional validation,
resolution, hydration or a non-default content digest. Discovery and the artifact codec
use those registrations directly, as do family hashing and checkpoint admission.

The compiler retains a frozen `Decl` envelope for each parsed declaration with an origin
per authored field. An origin records the source file, one-based line and column, and its
pointer within the declaration. Validation uses those origins after fragment merge, and
reports independent declaration errors together. Meter names use the expression identifier
grammar, and expressions with excessively deep parsed trees are refused at their source.

See the [compiler architecture](../architecture/COMPILER.md).
