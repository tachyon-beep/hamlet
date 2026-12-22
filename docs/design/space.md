# Strata recovery review

**20 December 2026** · [Capability map](capability-map.md#world)
· [Audience matrix](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-audience-matrix.md) · [0.2.1 findings](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md)

**Can a tired worker still reach the job before it closes?** Let the
worker choose a direction, how long to move and how hard to push.
Let the author decide how health affects that effort, what happens on
the way and whether a late arrival matters. These are separate choices.

## What belongs in the design

John settled four questions in this review. The numbers identify those
decisions here and in the [audience matrix](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-audience-matrix.md).
They do not renumber the [earlier rulings](../architecture/OPEN_QUESTIONS.md).

| Decision | What the author can rely on | Map |
| --- | --- | --- |
| [1 · Networks can be space](#which-places-connect) | VFS can define places and directed or two-way links. Strata can use that network as the world’s space. Graphs and other irregular spaces belong to the extended design. | WO1, AG3, OB1 |
| [2 · Both forms of movement are core](#how-hard-to-push) | Offer selectable moves and direct continuous control. VFS defines how a choice becomes movement, including duration, intensity and decay. | WO1, WO3–4, BR1, TR3 |
| [3 · Decisions stay on ticks](#passing-the-job) | Authored rules can respond along the path. Crossing a point can change the move without asking the brain to choose again between ticks. | WO1, WO3–4, EX1, OB2 |
| [4 · A participant can be explicitly aspatial](#who-is-in-the-yard) | In a spatial world, provide a location or declare the agent aspatial or universal. Diagnose a missing declaration. | WO1, AG1, AG3, AU4 |

**Core** includes worlds without space, discrete lines, planes and
volumes, continuous space in one through three dimensions, and both
forms from four dimensions up to actual technical limits.
[No fixed dimension ceiling](authoring-from-primitives.md#spatial-dimensions-without-a-fixed-ceiling)
applies to both. Keep discrete positions on their declared lattice.
A continuous input controlling a grid move needs an explicit mapping
to legal steps. A continuous arena can offer a finite menu, direct
control or compatible combinations.

**Extended** includes authored networks. A 2025 plan already described
one-dimensional grids and hexagonal neighbours
(`2f213223d81:docs/plans/task-002a-phase9-hex-1d-topologies.md:1–31`).
A line is now core. Keep hexagonal layouts as a test of generic
connectivity and distance. Triangular layouts were exploratory
(`2f213223d81:docs/research/RESEARCH-SPATIAL-SUBSTRATES.md:521–526`).
[Visualisation decision 4](visualisation.md#find-the-worker-in-space)
adds a 3D camera and selectable slices. The rendering technology remains open.

**Deferred** under q30 and q63 respectively are continuous walls and
mixing discrete and continuous axes within a single space. A rule
responding to a crossing, two kinds of control and the presence of
an aspatial agent do not require either feature. Core describes
intended functionality. [Recovery exit](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/README.md#where-recovery-ends)
and [the first milestone after it](../roadmap.md#two-workers-in-one-world)
are separate decisions.

## What the compiler can settle before movement

**Design amendment · 21 December 2026.** The author can use typed VFS
constants for dimensions, bounds, bins, coordinates and other fixed
Strata inputs. An inherited arena width can vary by level under the
[override ruling](compiler.md#level-overrides). A shared structure
needs explicit specialisation before it can vary. Validate each effective
geometry, including rank, feasible positions, representation and cost.

The same author can use a live predicate to choose eligible starting
positions and weight them. Preserve the subject, eligible set and seeded
choice. Changing a health value during play can change a request for
speed or reach within the compiled controls. VFS needs the input before
the reach decision. A predicate that runs only after a fixed radius has
already excluded a target cannot extend reach. Strata owns feasible
motion, contact and the resulting position. Let VFS query occupancy,
entry, exit, crossings and the outcome of a request at the relevant instant.

**Try an empty placement.** The [current grid check](../architecture/STRATA.md#drawing-a-layout)
rejects a required draw that earlier draws can strand. With live
weights, exercise both a predicate excluding every free cell and
several eligible cells whose weights are all zero. Report the subject,
constraints and reason. A required initial placement needs a feasible
start or an explicit failure. For an optional arrival, let the authored
rule handle refusal and any retry. Silently drawing uniformly would
change the distribution. Preserve the draws of other worlds.

## How hard to push

**Decision 2.** A menu entry can mean “walk right”. A compatible brain
can also choose a displacement such as (0.37, 0.12), or choose a
direction, duration and intensity for a longer move. An author can fix
some inputs and let the brain choose the others. An authored policy and
a learned policy can issue the same kind of request.

For example, the worker chooses three ticks east at intensity 2.
The author defines effective speed as requested intensity times health
times a decay factor. Health is on a scale from zero to one. Decay starts
at one and halves each tick. The worker has space to finish the move.

| Elapsed ticks at step start | Health now | Decay | Travel using live health | Travel using health saved at launch |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 2 | 2 |
| 1 | 0.5 | 0.5 | 0.5 | 1 |
| 2 | 0.5 | 0.25 | 0.25 | 0.5 |
| Total | | | **2.75** | **3.5** |

This illustration assumes another rule halves health after the first
step. No training result or built-in health rule is implied. Use the
[same named VFS calculation](authoring-from-primitives.md#reuse-a-named-predicate-or-save-its-answer)
with live inputs, or explicitly save a reading at launch. A spacecraft
can use charge in place of health. An input can be a constant, a
calculation or an authorised policy output.

- **BAC** proposes a legal control through an agreed interface. Distinguish
  a requested intensity from the speed the world allows. Keep proposal,
  veto, authorised choice and actual movement available to the appropriate
  training and diagnostic readers.
- **VFS and UAC** express the curve, active duration, costs, interruptions
  and whether other actions can coexist. Use the same
  [commitment rules](worlds.md#follow-one-action-through-the-world)
  as a job. An ongoing move need not solicit a new request every tick.
- **Strata** resolves movement and owns location under q31. A rule may
  request a move or read an authorised position. It cannot write a new
  coordinate around the movement rules. A lift between discrete floors
  is a useful test. Check the starting place, destination, capacity,
  elapsed time and charge. No privileged lift action is needed.

A menu-only learner cannot silently round an arbitrary vector to the
nearest button. Check the model’s outputs, units, limits, timing, and
what its training record and game interface retain. An incompatible
learner needs a located diagnostic. This decision selects no algorithm.

## Passing the job

**Decision 3.** A worker travels from zero to four. Job is at two.
Neither endpoint is in reach. A world can count a crossing, stop the
worker at two or allow the worker to pass straight through.
[Today’s endpoint example](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#passing-the-job)
misses the opportunity entirely.

An author who stops the worker at two can offer work at the next
decision tick. If Job closes before then, a stop alone earns nothing.
An author can instead declare an automatic consequence on crossing.
An automatic payment is a world rule. A newly chosen interaction
would need a brain decision. The latter waits for a declared tick.

**What the path must preserve.** Check a wrap back to the starting
position, a bounce that crosses the same point twice and a rule that
stops the first crossing before a later one can occur. Keep enough
information to explain encounter order and the actual distance travelled.
If two movers compete for one opportunity, resolve simultaneous claims
through the authored [contention rule](schoolyard.md#two-requests-for-one-unit).
Record the result for replay. Do not assume that worker order decides it.

**Cost test.** In an empty world with no path readers, avoid recording
every intermediate point. Where a path matters, test whether the
compiler can restrict checks to relevant segments and targets. A
first-contact query and a count of every crossing require different
work. Preserve the distinction before considering a new primitive.

## Which places connect

**Decision 1.** A tiny galaxy has routes A → B ↔ C → D. Drawing A
beside D leaves them three jumps apart. No route leads back from D.
A room, station or process stage can serve equally well as a place.
A bank agent classifying a stream need occupy none of them.

The old task called eight phases complete while its design principles
still included graph and hybrid worlds
(`2f213223d81:docs/tasks/completed/TASK-002A-CONFIGURABLE-SPATIAL-SUBSTRATES.md:3–5,927–954`).
A separate plan proposed varying exits, directed edges and shortest
paths (`2f213223d81:docs/plans/task-002a-phase10-graph-substrate.md:1136–1179`).
Earlier sketches also considered complete, seeded and proximity-based
connections (`495538c035a:docs/TASK-000-CONFIGURABLE-SPATIAL-SUBSTRATES.md:83–96,461–471`).
Recover the ability to describe the network. Treat individual generators,
editing tools and route algorithms as design candidates.

**Walk the example.** Place the same worker at B. Open or close the
link to C through a VFS condition. Inspect five different answers.

1. Which exits exist here? Keep the identity of the destination and
   chosen connection through selection, masking, learning and replay.
2. Which can this worker use now? A toll, a closure or occupancy can
   change eligibility while the connection remains known.
3. Is D reachable? State which connections the question considers.
   A trip without a return can be valid. Preserve the difference
   between unreachable and zero distance.
4. What can the worker see? Permission to travel, permission to observe
   and permission to interact can use different rules. Moving a label
   in the viewer must change none of them.
5. How much travel does the question measure? Number of hops,
   elapsed time and an authored cost can disagree. A place identifier
   has no numerical distance to another identifier.

Use ordinary relationships for a friendship or payment that nobody
traverses. Use Strata when the network supplies spatial meaning. Ask
whether a sparse network can serve local exits without materialising
every possible pair or recomputing every route on every turn.

**A useful warning.** [The compiler rejects one-way trips](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#a-one-way-course).
Warn when a place may strand a worker. Reject a violation of a declared
round-trip requirement. Preserve the [failure for no legal action](schoolyard.md#when-the-worker-cannot-choose).
A worker who can still act at a destination may have completed exactly
the journey the author intended.

## Who is in the yard

**Decision 4.** Keep the three cases distinct.

| Participant | Spatial meaning | What the author declares |
| --- | --- | --- |
| Worker | Has a position and may move | Where to start, allowed controls and blocking |
| Lookout | Has a position and can stay fixed | Where to stand, what is in view and which non-movement actions remain legal |
| Dispatcher | Participates without a location | Explicit aspatial or universal status, reports it can read and assignments it can issue |

John allowed a warning or an error if the compiler finds an agent
without a location in a spatial world. **This review recommends a
compile error** when the compiler can establish that neither a valid
placement nor an explicit opt-out exists. Show the declaration and
both remedies. Random placement counts. A known position at compile
time is unnecessary. The exact keyword remains open.

The dispatcher has no invented origin, distance or occupied cell.
Apply the [normal access rules](variables.md#what-the-worker-can-know).
The author can grant a global report or send only a queue count. Selecting
a worker still requires an identifiable, permitted target. A completely
[aspatial experiment](../../examples/transaction-alerts/README.md) requires no
arena and should pay no spatial processing cost.

**Add a second worker.** Keep one world. Under q33 Strata defines
occupancy and blocking physics. Groups declare participation, spawn
and separation. Two workers can be allowed to stand together and
still compete for one shift. Alternatively, they can compete to enter
a cell before either can apply. Resolve each contest once under q38,
using recorded, world-local seeded draws where required. Never make
workers in independent worlds compete.

If only one worker can enter the cell, establish who is in reach
before resolving a job that requires arrival. If admission reserves
both the cell and the job, state which changes commit together.
Record requested movement, actual displacement and offer outcome
separately. A [mixed-boundary move](../architecture/STRATA.md#5-topology-boundaries-distance)
can be legal even with no displacement.

**Where does a zone end?** Let two service areas overlap. As the
worker enters the overlap, count them in both areas while counting
the worker once in the population. Use a named membership test, group
state and reductions for local crowding or travel costs. Declare whether
the rule reads membership before movement, on a crossing or after
arrival. A placement zone alone cannot answer those questions.
The same group operations can classify transaction cohorts without a map.

## Space and distance

Declare the kind of space for the experiment. At each spatial level,
supply compatible extents, edges, placements and spawn rules. The
[boundary choices](../architecture/STRATA.md#5-topology-boundaries-distance)
keep their distinct meanings. On a clamped grid a step out of bounds
is masked. Wrapping connects opposite faces. A bounce reflects the
remaining travel. A sticky edge can leave one coordinate unchanged
while another advances.

Movement, distance and reach can answer different questions. A grid
diagonal can take one action while spanning two units of Manhattan
distance. In continuous space a target can be within interaction
radius before positions coincide. Keep Manhattan, Euclidean and
Chebyshev distance available and honour the declared boundary when
computing offsets. Ask separately whether an obstacle affects the
path, vision, targeting or all three.

[Try the distance reading](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#giving-the-worker-a-distance-reading).
Changing one edge from clamp to wrap turns a 49-step trip to the
right into a one-step trip to the left. The VFS reading follows the
geometry, even when the worker cannot see the target itself.

## What the worker can see

[Visualisation decision 6](visualisation.md#give-an-agent-eyes)
lets the author place a sensor, bind it to a moving reference such as
an agent’s face and publish structured readings, an image or both.
[Turning in place](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/visualisation-gap-analysis.md#turn-in-place) tests
whether other inputs still reveal what should be out of sight.

Keep spatial eligibility, VFS access and the report to each reader
separate. A wall can block travel while allowing vision. An author
can also require a clear sight line or reduce what a worker sees when
lights go off. In the target design, a general obstruction query can
supply facts to visibility, reach and signalling rules. The author
chooses which obstructions matter to each one.

Apply the same rule per observer. A worker can lose sight while a
neighbour’s sensor still works. A reported zero, a withheld reading
and an absent subject are different. Explain which facts can still be
inferred from legal choices or related rows. Keep the compiled observation
layout and the reader’s permissions intact.

- **Same view, different wall.** A region report can reveal that two
  ends belong to one wall. A strictly local report must avoid that clue.
  [The two layouts](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#two-visible-ends) differ
  beyond sight and have the same observation width. Hiding one field
  after grouping is insufficient.
- **Same wall, changing light.** In a row of three connected cells,
  a VFS rule hides the middle cell at night. Local grouping must now
  report two fragments without revealing the hidden connection. A
  layout with one row cannot support that rule. [Size the layout](../architecture/STRATA.md#74-walls-and-the-structure-token)
  across allowed masks and viewpoints or diagnose insufficient capacity.
  Withholding a whole row after grouping is a different operation.
  **Proposed sizing rule.** Each visible fragment contains at least
  one distinct visible cell. An upper bound on the number of cells
  that can be reported together therefore bounds fragments too. The
  declared blocked cell count is a conservative bound independent of
  arena volume. Tighten it with the sensor's maximum footprint where
  possible. Compare reservation, per-observer grouping and replay cost
  for local and whole-region reports. Avoid enumerating every mask.
  If the conservative bound exceeds a budget, distinguish inability
  to prove a tighter bound from a known overflowing view.
- **Same view, different travel.** Keep a common bounded coordinate
  representation for transfer. Let the author separately expose scale,
  distance or a permitted estimate of travel time. A [larger town](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#four-steps-or-49)
  can look identical at reset.
- **Same seed, different start.** [Adding five stores](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#where-the-worker-starts)
  can displace an avoiding spawn. Show which starts changed alongside
  each layout. Fix shared starts when the intended comparison calls for it.

## When the shift closes

A day can repeat every seven ticks. A three-tick burst needs elapsed
time even in a world with no day. A training cutoff, an episode ending
and a learner update each answer a different question. The [21 December
clock ruling](../architecture/OPEN_QUESTIONS.md#clocks-and-dates)
clarifies q32 and q62. The level period belongs to the current helper.
An authored VFS clock needs no level calendar. Different operating
windows and private schedules can coexist over the same tick. The
author can keep every phase reading private. Rules for movement,
work, rewards and [stopping](worlds.md#3-define-stopping-conditions-through-vfs)
can reuse the same VFS predicate or use different ones.

Compare two copies of a trained brain in one yard. Give both the same
movement choices and rules. Give one the closing window and let the
other see only whether Job is open. Preserve input compatibility and
record what each actually saw. Whether either learned to save energy
is an experimental result. Whether their journeys respected those
declarations is a [design check](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#which-tick-opens-the-job).
