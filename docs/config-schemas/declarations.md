# Declaration discovery and authoring transport

`townlet.universe.families.FAMILIES` owns the closed vocabulary. Every declaration uses
one explicit wrapper key. Declaration contract 5.1.0 checks
[fragment order](#identity-fragments-and-order) before validating each combined declaration
against its registered schema. Unknown fields fail validation. The path locates a declaration
and its scope. A filename carries no behavioural priority.

## Checking pack behavior

First run `python -m townlet.universe validate <pack>`. Compilation already
reports predictable clipping, item ambiguity, token warnings and
[estimated resource costs](../compiler-diagnostics.md#resource-estimates).
These findings require no sampled play. They also appear at trainer preflight.

After a pack compiles, sample one world with random legal actions to check its authored behavior.
All three options are required.

```bash
python -m townlet.universe check configs/default_curriculum --level L1_full_observability --ticks 32 --seed 7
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
| `experiment` | Pack | Yes | Singleton | Recorded experiment metadata |
| `stratum` | Pack | Yes | Singleton | Resume |
| [`groups`](groups.md) | Pack | Yes | Catalog | Resume |
| `actions` | Pack | Yes | Singleton | Resume |
| `brain` | Level or pack | Yes | Singleton | Resume, with pack baseline recorded if declared |
| [`variables`](variables.md) | Pack | Yes | Catalog | Resume |
| `items` | Pack | No | Catalog | Resume |
| `effects` | Pack | No | Catalog | Resume |
| `action_labels` | Pack | No | Singleton | None |
| `presentation` | Pack | No | Singleton | None |
| `arena` | Level or pack | Spatial levels only (refused on aspatial) | Singleton | Resume |
| [`level`](#level-settings) | Level | Yes | Singleton | Resume |
| `affordances` | Level or pack | Yes | Catalog at level, singleton at pack | Resume |
| [`rules`](rules.md) | Level or pack | No | Catalog at level, singleton at pack | Resume |
| `drive` | Level or pack | Yes | Singleton | Resume |
| [`terminals`](terminals.md) | Level or pack | No | Singleton | Resume |
| [`learner`](learner.md) | Level or pack | Yes | Singleton | Resume |
| `run` | Level | Yes | Singleton | Resume (identity only) |
| [`measures`](measures.md) | Level or pack | No | Singleton | Recorded in training and evaluation. The selected progress measure gates resume. |
| [`evaluation_worlds`](evaluation.md) | Pack | Yes | Singleton | Ordered held-out IDs recorded for evaluation |
| [`evaluation`](evaluation.md) | Level or pack | Yes | Singleton | Evaluation protocol and named baselines |
| `items_appearance` | Level or pack | No | Singleton | Resume |

Each level supplies its own `level` settings and `run` identity and output destination.
Levels can share an arena, including its geometry, placement and spawn rules. Use `items:` at pack scope for the item
catalog and `items_appearance:` for spawn rules, with its `items` list inside that mapping.
Recording and output naming live in `run.envelope`. Bare shapes and overloaded wrappers are refused.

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
| `gridnd` | 4 to 8 | `gridnd.rank` |
| `continuous` | 1 to 3 | `continuous.dimensions` |
| `continuousnd` | 4 to 8 | `continuous.dimensions` |

For `grid`, the rank is derived from `topology` rather than stated as a number.
For continuous space, both types use the `continuous` block and differ only in
the range `continuous.dimensions` may take under that type; a rank outside the
row's range is refused. No substrate may exceed rank 8.

```yaml
arena:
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
`low <= high` on each axis. Both forms compile to free cell sets. Zones may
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
  max_structure_regions: 2
  boundary: [clamp, clamp]
  map:
    rows: ["aa#bb", "aa.bb", "aa#bb"]
    legend: {"#": blocked, ".": free, "a": {zone: home}, "b": {zone: work}}
```

See the [runnable two-room pack](../../configs/test/two_rooms/levels/L1_two_rooms/arena.yaml).

Both grid spellings require `max_structure_regions`, a nonnegative integer.
Use `0` for an open grid. The compiler counts connected groups of blocked
cells and refuses a count above the cap. Cells sharing a face belong to the
same region, including across a `wrap` seam. Diagonal contact alone leaves
two regions, even if diagonal moves are enabled. A solid rectangle counts as
one region. The doorway in the example leaves two.

Each region has one `structure` slot. A larger cap leaves the slot count
unchanged. In partial vision a region is absent when all its cells are out
of range. Otherwise the token reports a visible cell, its offset from the
observer and the visible cells' extent and count. [Walls in the observation](../architecture/STRATA.md#74-walls-and-the-structure-token)
defines those fields.

The action mask excludes moves whose destination is blocked, and a move
submitted anyway leaves the agent in place. Diagonals check only the
destination, not either corner. A wrapped move checks the cell on the other
side of the seam. Walls do not occlude other entities. Distance and vision
range follow the substrate's metric, so an affordance behind a wall can
still be visible and nearby. Random item placement draws only unblocked
cells, and a `fixed` or `scripted` item cell on a wall refuses at compile.

A continuous arena instead declares `bounds` (one `[low, high]` pair per
axis) and one `boundary` mode. It requires `zones: {}` and refuses `blocked`,
`map`, `max_structure_regions` and random spawn with `avoid_affordances: true`.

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

Grid capacity counts only unblocked cells. For random placement and avoiding
spawn, subtract the distinct fixed affordance cells in each used zone. The
remaining cells must fit the zone's draws plus earlier competing draws in
zones that overlap on available cells. The compiler charges each such draw one cell even when it
could land outside the intersection. This conservative rule can reject layouts
that a different draw order or a favorable ranking could place, but a level
that passes has room at every step for any ranking. Fixed and non-avoiding
spawns require no reserved cell, but random spawn always needs an unblocked candidate.

Reachability is checked over the level's enabled moves, which a
`level.enabled_actions` complete set can make one-way. Every possible
spawn cell, every fixed affordance cell and every free cell of a zone used for
random placement must lie in the spawn's two-way component: reachable from
spawn and able to return. So any world reaches every affordance from any spawn
cell. The check follows the level's actual movement deltas and boundary rules,
including wraps and enabled diagonals, and a refusal names the entry at the
arena. Also refused:

- a free cell that can be entered from spawn but never left back to it;
- a spawn cell with no legal move;
- a `fixed` or `scripted` item cell outside the spawn's two-way component;
- an unreachable free pocket that can receive an item. Random placement can
  use any free cell. Grid placement can only use free cells whose coordinates
  are all multiples of the placement's grid spacing. A pocket nothing can use
  is allowed.

Open grids skip this check only when every substrate movement action is enabled.
A spatial level whose agent can never move (every movement action disabled)
therefore refuses, since its spawn cell has no legal move; a stationary agent
belongs on an `aspatial` stratum. The check is bounded by the
grid cell limit (10,000 cells), so it stays cheap.

Changing an arena moves the level's `arena_hash` (a resume gate) without
changing the pack's `stratum_hash`.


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
So do Boolean seeds, world counts, episode counts and time limits.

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

The four vision and clock fields are defines (q62). They describe the world the agent
experiences. The compiler hashes the level and its selected progress declaration as `level_hash`, which gates resume.
The compiled level exposes the resolved values as `level.settings`.

The [0.2.1 migration tool](../../scripts/README.md#migrate-020-packs-to-the-021-integration-schema)
applies the integration changes together on a copy of the pack.
For a manual conversion, move each `curriculum:` mapping to `level:` in that level's
`level.yaml`. Copy a pack default into each level that inherited it, keeping any complete local
replacement. Remove the old declaration. Change `enabled_actions: null` to
`enabled_actions: {custom: []}`. Neither the former wrapper nor the null spelling is accepted.

## Clock period reference

`day_phase` must identify a declared global temporal variable derived from ambient engine
`tick`, with cyclical normalization. After all families parse, the compiler resolves the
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

The reference changes authoring authority only. It does not redesign time units, clock runtime,
normalization, observation or reward semantics.

## Presentation

`presentation` is a normal pack family. Discovery validates it against `PresentationConfig`,
the compiler resolves every meter and affordance it names in stage 5 (an undeclared reference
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
