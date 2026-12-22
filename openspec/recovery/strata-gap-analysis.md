# Strata gap analysis

**20 December 2026 · [0.2.1 on main](README.md#two-streams-of-work) · `9febd1e72c8`**
· [Design](strata-review.md) · [Audience effects](strata-audience-matrix.md) · [All findings](GAP_ANALYSIS.md)

**Can the worker reach the job?** On the same five-unit interval, changing
the origin changed the answer. Even when movement works exactly as
declared, a worker can receive the same observation four steps from the
job and 49 steps from it. These cases call for different remedies.

| Question | [Implementation status](openspec-guide.md#how-to-record-gaps) | Map |
| --- | --- | --- |
| [Does changing the origin change reach?](#five-units-from-work) | **Divergent** · An accepted interval broke both reach and the bounded observation contract. | WO1, AU4, TR3 |
| [Can the worker control a burst?](#choosing-a-move) | **Partial** · Movement by action ID works. Direct continuous control and a VFS movement profile are **missing**. | WO1, WO3–4, BR1, TR3 |
| [Can I build a one-way course?](#a-one-way-course) | **Divergent** · Mandatory return trips exclude valid designs. A discrete line and authored network space are **missing**. | WO1, AU4 |
| [What can the worker infer?](#what-the-worker-can-infer) | **Partial** · Scale can disappear. A visible region can reveal a hidden connection. | WO1, AG3, OB1 |
| [Did the stores change the start?](#where-the-worker-starts) | **Verified** for the sampled layouts. Overlapping zones and continuous placement are **partial**. | WO1, AG1, EX3, OB4 |
| [Can a dispatcher have no position?](#who-can-occupy-this-world) | **Missing** in a spatial world. A wholly aspatial agent already runs on its own. | WO1, AG1, AG3 |
| [When does the job close?](#which-tick-opens-the-job) | **Verified** for a seven-tick day. Tick publication **diverges** at a precision boundary. | WO1, WO4, EX1 |

The [four decisions](strata-review.md#what-belongs-in-the-design)
are **Approved**. Graphs are extended scope. The examples, potential
fixes and choice of diagnostic severity are **Proposed**.
[Two workers in one world](README.md#first-milestone-after-recovery)
come first after recovery. This table assigns neither release dates nor
exit criteria.

## Five units from work

Take [Schoolyard](../../examples/schoolyard/README.md) down to a continuous
line. Start at the low end. Put Job at the high end and disable Bed’s
availability. Set both step and reach to five, use Euclidean distance and
clamp at the ends. Translate the whole setup. Both versions compiled.

| Declared interval | Measured distance | Normalised Job position and offset | INTERACT at reset | Position after moving right |
| --- | ---: | ---: | --- | ---: |
| 0 to 5 | 5 | 1 | Legal. Working paid 10. | 5 |
| 100,000,000 to 100,000,005 | 8 | 1.6 | Masked | 100,000,008 |

In the translated world the worker’s normalised velocity was also 1.6. The
[geometry check](../../src/townlet/config/stratum_config.py#L65-L84)
accepts two distinct float32 endpoints. The high end rounds up. The
[normaliser](../../src/townlet/substrate/continuous.py#L189-L224)
still divides by the declared span of five. Clipping the report to one
would leave the wrong action mask.

**Repair criterion.** Preserve the authored distances, reach and bounds
together or locate the unrepresentable declaration before the run.
Check the translation again at the compiler, observation and movement
boundaries. A technical limit needs an explanation of what cannot be
represented. The author can then choose another origin or precision.

## Choosing a move

[Strata §§5–6](../../docs/architecture/STRATA.md#5-topology-boundaries-distance)
understates cubic movement and overstates the size of a direction menu.
I counted movement actions in the compiled Schoolyard variants, excluding
`INTERACT` and an authored `WAIT`.

| World | Actual movement choices |
| --- | --- |
| Continuous line | Two signed steps |
| Continuous plane, eight directions and three magnitude bins | 16. [The generator](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/substrate/continuous.py#L417-L471) skips zero. |
| Cubic grid, diagonals off then on | Six then ten. [Four diagonals](../../src/townlet/substrate/grid3d.py#L146-L190) lie in the XY plane. |
| [GridND and ContinuousND](GAP_ANALYSIS.md#changing-the-size-of-the-world) | Two per axis through rank eight. Both rejected nine, ten and 100. |

The [current ranges](../../src/townlet/config/stratum_config.py#L40-L61)
are 8–32 directions and 3–7 magnitude bins in 2D. The
[executor](../../src/townlet/environment/action_executor.py#L74-L94)
looks up a displacement by action ID. A larger menu still cannot
carry the brain’s chosen vector, duration and intensity or re-evaluate
a decay curve from health each turn.

**Did this use to work?** The 2025 design separated discretisation,
direct control and a hybrid
(`2f213223d81:docs/designs/continuous-directional-movement.md:124–125,215–221,312–318,391–406`).
The status report chose discretisation for DQN
(`2f213223d81:docs/implementation-status/continuous-directional-movement-status.md:207–218`).
That establishes the alternatives and the implementation choice. I found
no evidence a working continuous policy interface was deleted.

### Passing the job

Place the worker at zero, Job at two and an unavailable Bed at four.
Set reach to 0.25. Charge 0.125 health through `acted_movement()`
after movement. Both cases warned that a step could skip a target.

| One legal move on [0, 5] | Final position | Reported velocity | Health | Can work before or after? |
| --- | ---: | ---: | ---: | --- |
| Right four, clamp | 4 | 0.8 | 0.875 | No |
| Right five, wrap | 0 | 0 | 0.875 | No |

The [movement charge](../../src/townlet/environment/vectorized_env.py#L1794-L1802)
fired even on the full lap. A legal move, a changed coordinate, distance
travelled and passing a point are different facts. The current
[spatial queries](../../src/townlet/world/expression/functions.py#L1482-L1513)
use positions. The [path rule](strata-review.md#passing-the-job)
needs the route within the turn, including wraps, with no extra brain
decision. A crossing alone confers no right to work.

## A one-way course

On a clamped 3 × 1 grid, put the worker, Bed and Job at 0, 1 and 2.
With all directions enabled, two right moves and `INTERACT` earned 10.
Enable only `RIGHT`, `INTERACT` and `WAIT`. The compiler refused the
same trip because Job could never be left to return to spawn.

On a 1 × 1 clamped grid, put everything at the only cell. With all
directions enabled the only legal actions were `WAIT` and `INTERACT`.
Waiting worked. Name exactly those two actions as the enabled set and
compilation fails because there is no move. A stationary actor on a
continuous plane could wait with just those actions enabled.

The [validator](../../src/townlet/universe/validation/semantics.py#L324-L407)
skips an open grid with every move enabled. Otherwise it checks
round trips and movement at spawn. The [guide](../../docs/config-schemas/declarations.md#grid-travel)
and [tests](../../tests/test_townlet/regressions/test_arena_walls.py#L457-L482)
confirm the restriction was deliberate. Keep the diagnostic. An authored
return requirement or a live actor with no legal choice is a different
failure from a legal one-way journey.

**A strip still has two axes.** A rank-one `gridnd` declaration failed
at the minimum rank of four. A `graph` declaration failed the
[family check](../../src/townlet/config/stratum_config.py#L114-L156).
Neither a second coordinate of size one nor ordinary VFS references
supply the missing spatial semantics of a true line or a route network.
See [the earlier plans](strata-review.md#which-places-connect).

**What happened to lifts?** The old movement schema accepted
`teleport_to` in place of a delta
(`88343d3123d:src/townlet/environment/action_config.py:91–96`).
At the same revision the executor applied a table of movement deltas
(`88343d3123d:src/townlet/environment/action_executor.py:25–32`).
I found no execution of that destination field. Preserve the question
of how to author a legal transition under [q31](strata-review.md#how-hard-to-push)
without claiming that deleting the field removed a working lift.

## What the worker can infer

### Four steps or 49

On a square grid of side N, place the worker at the origin, Job at
(N − 1, 0) and Bed at (0, N − 1). Keep global vision and all other
rules fixed. At N = 5 and N = 50 the **entire 24-value initial
observation was identical**. Walking right to Job took four or 49 turns.
Tiredness on arrival was 0.04 or 0.49. Both observations are valid for
an author who wants to hide scale.

Before the [bounded position contract](../../docs/architecture/STRATA.md#71-canonical-bounded-position-encoding),
the publisher called the substrate encoder
(`88343d3123d:src/townlet/environment/observation_encoder.py:272–278,397–413`).
The grid could include extents or give raw coordinates
(`88343d3123d:src/townlet/substrate/grid2d.py:329–378,445–451`).
After the token change the selector no longer determined width, though
it could still alter offsets
(`b7fc3951906:docs/product/decisions/0133-position-encoding-is-one-bounded-contract.md:8–26`).

Keep bounded tokens. Where permitted, publish a separate VFS reading
in physical units. [Distance to a named target](../../src/townlet/world/expression/functions.py#L1482-L1501)
already helps on an open grid. Direct distance cannot tell the worker
how long a detour around a wall will take. General read-only location
per instance remains missing.

### Giving the worker a distance reading

Try adding this entry to the agent’s `members` in a copy of
[Schoolyard’s groups](../../examples/schoolyard/groups.yaml). I used the
corner placements above with Schoolyard’s original action list.

```yaml
- id: job_distance
  type: scalar
  lifetime: tick
  expression: 'distance_to_affordance("Job")'
  initial_value: 0.0
  bounds: null
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: [agent]
  semantic_type: custom
  normalization: {kind: minmax, clip: true, min: 0.0, max: 100.0}
```

| Setup | Distance at reset → after one right move | Values reaching the policy | Job token present? |
| --- | --- | --- | --- |
| 5 × 5, clamp | 4 → 3 | 0.04 → 0.03 | Yes |
| 50 × 50, clamp | 49 → 48 | 0.49 → 0.48 | Yes |
| 50 × 50, wrap on the first axis | 1 → 2 | 0.01 → 0.02 | Yes |
| 50 × 50, clamp, partial vision of 0.1 | 49 → 48 | 0.49 → 0.48 | No |

With wrap the shortest trip is one step left. With partial vision the
worker still has an explicitly published distance reading even when
Job’s own row is empty. That may be the intended instrument. If Job
must be unknown outside sight, apply that restriction to derived
readings too. Adding the member changes the input layout. Check a
saved model’s compatibility before reusing it.

### Two distances to the same target

**A replacement that can change a decision.** A historical pack fixture
read Manhattan and Euclidean distances together
(`20e9c12696e:tests/test_townlet/unit/vfs/test_spatial_expression_variables.py:130–160`).
The [migration guide](../../docs/concepts-index.md#rewards-drive) pointed to the
substrate’s one metric. `distance_to_affordance` has since regained an optional
[metric](../../docs/config-schemas/expressions.md). An author may need a walking distance and a
straight-line reading at once. Strata still owns the rules for reach.

On the merge I tried a 10 × 10 Schoolyard, starting at (0,0). Give
the worker an engine-only `vec2f` called `origin_vec` containing two
zeros. The direction has unit length in the substrate metric. VFS
can rescale it to estimate another distance, here in a Manhattan world.

```text
distance_to_affordance("Job") * distance(direction_to_affordance("Job"), origin_vec, "euclidean")
```

At reset and after a step right and back, Job at (3,4) gave 7 and 5.
Wrapping the first axis and placing Job at (7,4) also gave 7 and 5.
At Job both readings were zero. At (1,4) in a clamped world the
reconstructed value was 4.123106002807617. The direct float32 norm
of (1,4) was 4.123105525970459. Using that threshold, the VFS
`<=` test failed. With Euclidean as the primary metric the same
test passed. Changing the world metric can also affect other rules.

Preserve simultaneous readings against one displacement and boundary.
Check threshold decisions before declaring the old capability recovered.
This is a limitation of the reconstruction. It supplies no reason to
change how the declared metric governs movement or permit hidden inputs.

### Two visible ends

On a 7 × 7 Manhattan grid, the worker at (3, 3) sees one cell in
each direction with `vision_range: 0.25`. Block columns 2 and 4
from rows 1 through 3. In a copy, join them at (3, 1) and block
(6, 6) separately. All changed cells are out of range. Both worlds
have two regions, 44 observation values and the same legal moves.

| What the worker sees locally | Active wall rows | Contents |
| --- | ---: | --- |
| Two ends, disconnected beyond sight | 2 | One visible cell in each row |
| The same two ends, joined beyond sight | 1 | Two visible cells in one row. The spare row is zero. |

The [compiler groups whole walls](../../src/townlet/config/arena_config.py#L28-L55)
before the [publisher filters cells](../../src/townlet/environment/token_publishers.py#L567-L655).
This implements the [region report](../../docs/architecture/STRATA.md#74-walls-and-the-structure-token)
from q30. **Knowing which wall it is** can be intentional. For a local
view, hiding the unseen cells still leaves a clue. Check row grouping,
identity, order, summaries and action masks against permitted facts.
A wall currently blocks entry while allowing sight past it.

## Where the worker starts

**One store or six.** I repeated the [store exercise](uac-gap-analysis.md#one-burger-store-or-six)
with random spawn avoiding affordances. On the 5 × 5 grid I fixed Job
and Bed at (1, 0) and (4, 0). The first store was at (1, 1). Together the six
filled columns 1 through 3 of rows 1 and 2. I kept the seed at 42
and used 32 independent worlds named `w0` through `w31`.

- For each layout a repeat and a reversed batch reproduced every start
  by world ID. There was one worker per world.
- Between layouts **8 of 32** starts moved. In `w2` the worker started
  at (1, 2), then at (4, 1). A new store occupied the old start.
  [Avoidance](../../src/townlet/environment/arena_placement.py#L68-L124)
  worked. To isolate the effect of store choice, fix common starts
  clear of all stores, or record and compare the realised starts.
  A change to the available starting area can itself be the experiment.

**Two overlapping zones.** On a strip A–B–C, place Job and Bed randomly
without replacement in {A, B}. Spawn the worker in {B, C}, avoiding
both. Either draw order leaves C free. The
[capacity check](../../src/townlet/universe/validation/semantics.py#L171-L195)
rejected the pack because it charged both previous draws against two
cells, although they compete for only B. Preserve refusal when a draw
can genuinely strand the next one. This case needs no retry or change
in distribution.

**Continuous regions.** A box from (0, 0) to (2, 2) inside a 5 × 5
continuous arena parsed and then failed validation. The
[validator](../../src/townlet/universe/validation/semantics.py#L249-L261)
also refuses avoidance at random continuous spawn. [Strata §2](../../docs/architecture/STRATA.md#2-pack-stratum-and-level-arena)
claims continuous boxes. That text overstates delivery. For continuous
separation the author needs to express the relevant distance.

**Zones during play.** The older VFS design wanted regional summaries
and travel costs. The same document acknowledged storage without
membership (`88343d3123d:docs/architecture/VFS.md:165,446–453,2506`).
Recover [membership and aggregation](strata-review.md#who-is-in-the-yard)
independently of placement. A former zone count cannot answer who is
inside now.

**Sparse layouts.** Earlier code calculated capacity, sampled only the
requested positions, then fell back to enumeration on repeated collisions
(`25db3cd25b1:src/townlet/environment/vectorized_env.py:1504–1539`).
It counted agents together. Preserve isolation and seeded draws while
recovering efficient sparse sampling. [Ranking the entire grid](GAP_ANALYSIS.md#changing-the-size-of-the-world)
for a few targets makes some valid shapes impractical.

## Which tick opens the job

**A recurring window.** Start on Job. Enable the clock, set a seven-tick
day and use `time_in_window(tick, 5, 1)`. Wait each turn. Availability
and the interaction mask agreed. Job opened at ticks 0, 5, 6 and 7 and
closed at 1 through 4 and at 8. The end is exclusive. The period comes
from the [level clock](../../src/townlet/universe/clocks.py#L34-L57).
[Strata §9](../../docs/architecture/STRATA.md#9-time) supersedes its own
status table. [A three-tick job](uac-gap-analysis.md#an-interrupted-shift)
still depends on an enabled calendar despite using only elapsed time.

**Precision boundary.** In a separate two-tick day with a 20-million-tick
limit and `time_in_window(tick, 1, 2)`, ordinary steps opened Job on
ticks 1 and 3. I then set the engine counter directly and called the
[normal publishing path](../../src/townlet/environment/vectorized_env.py#L831-L842).
This isolates conversion without simulating millions of decisions.

| Engine tick | Integer hour | Published VFS tick | INTERACT |
| ---: | ---: | ---: | --- |
| 16,777,215 | 1 | 16,777,215 | Legal |
| 16,777,216 | 0 | 16,777,216 | Masked |
| 16,777,217 | 1 | 16,777,216 | Masked |
| 16,777,218 | 0 | 16,777,218 | Masked |

At tick 16,777,217 the integer clock put Job inside its opening window,
yet the worker could not interact. Preserve exact tick identity across rule evaluation,
eligibility and replay. A clock that rounds away a turn changes the world.

## Who can occupy this world

The [aspatial transaction stream](uac-gap-analysis.md#a-stream-with-no-verdict)
runs with no coordinates. The [compiler](../../src/townlet/universe/validation/semantics.py#L677-L689)
rejects partial spatial vision there despite the
[manual’s pass-all entry](../../docs/manual/pomdp_compatibility_matrix.md#compatibility-matrix).
A pass-all spatial filter alone says nothing about VFS disclosure.

A [single geometry](../../src/townlet/substrate/factory.py#L16-L33)
determines [position width](../../src/townlet/environment/vectorized_env.py#L602-L613)
for all actors. The [group declaration](../../src/townlet/config/groups_config.py#L116-L138)
accepts one agent per world. **Missing** · the explicit
[aspatial participant in a spatial world](strata-review.md#who-is-in-the-yard)
and the [second worker](GAP_ANALYSIS.md#the-second-worker). Multiple
independent locations across a batch cannot exercise either case.

## Scope of the checks

I used temporary copies of the recovery packs and CPU manual episodes.
The targeted substrate, configuration, visibility, spatial expression,
arena, clock, placement and wall tests passed (496 tests).
[Existing wall tests](../../tests/test_townlet/regressions/test_arena_walls.py#L221-L273)
cover several intended restrictions. A green result can preserve a
restriction under review. These checks establish no training quality,
GPU performance or support for the proposed interfaces.
