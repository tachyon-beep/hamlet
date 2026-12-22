# Primitives and templates: the language and its standard library

**21 December 2026 · Recovery revision `2ce7dbc0e27`.** Start with the
[primitive test](#2-what-a-primitive-is) and the worked examples of
[inventory](#inventory-as-a-vfs-library) and [time](#clocks-and-dates). Section 1 preserves the original
discussion. The [recovery decisions](OPEN_QUESTIONS.md#recovery-decisions)
extend q10 and q11. The [experiment values decision](OPEN_QUESTIONS.md#experiment-values-and-level-overrides)
applies throughout the catalogue. The versioned template mechanism in §4
remains a design. Earlier file references describe `07b865072` or the
revision named in the note.

## 1. What John has ruled

From the conversation on 11 Dec 2026, in his words:

- This is "where we start to go 'what's a primitive', 'what's a collection of primitives we
  should template for them' and so on".
- "We don't want an 'inventory system' inside our core code, but we might provide a templated
  one."
- "Items is fine: they're entities in the system. But the concept of an object having 'a
  collection of items' is not the same."
- "Object and object array = primitive. The concept of having an object array as an inventory,
  drop and pick-up commands, weight, splitting stacks and so forth are all 'value add'."
- The analogy is original C: the language and bare-bones libraries came first, "but 20 years
  later you're going why does `#include <String.h>` have a capital".

So the core is a small language of primitives; conveniences built from them are a library on top;
and the library's names and shape are hard to fix once people depend on them.

On 12 Dec 2026 he added, in his words (spelling tidied):

- Inventory as a whole ("the whole array + ownership + stacks and splits + sorting + item commands
  and so forth") is "either a template or a compound primitive (we need a better name, I'm thinking
  molecule vs atomic) - the idea being that its still low level but its a 'precompiled library' of
  primitives we made for a specific purpose (and anyone else can make their own libraries too)".
- "A molecule can only ever be made of atoms - e.g. the system only ever supports primitives, its
  nocode end to end from the users perspective ... if they can't do something that's a gap in our
  primitive library (or they lack imagination)."
- "They are writing libraries of primitives, they aren't writing native python."
- "The libraries would likely be either yaml defining relationships between primitives or some
  other similar sort of markup that gets compiled into something actually fast."

**Atom** and **molecule** are John's proposed names for primitive and template, not yet settled
("we need a better name"). These documents keep "primitive" and "template" until he picks.

## 2. What a primitive is

A primitive supplies a general operation the compiler or runtime needs
to understand. A template packages declarations in that language.
Under [q10 as amended](OPEN_QUESTIONS.md#authorship-and-collections),
a possible but impractical composition still warrants investigation.

1. Write the smallest faithful pack. Change its policy and use the same
   operations in a second setting. Can an author do both without code,
   a special name or a rule copied for every instance?
2. Inspect the expanded declarations, state, observations, repeated
   simulation work and replay cost. Prefer compilation once over work
   repeated for every world, actor, step or learning update.
3. Try improving the compiler plan first. Preserve timing, types, access,
   identity, branch validity and the number and order of seeded draws.
   If the existing operations still force the problem, isolate the
   smallest reusable operation that removes it. A convenient domain
   name alone adds no capability.

[Exact membership in a sparse fixed set](../../openspec/recovery/first-three-repairs.md#an-editable-set-of-sparse-codes)
illustrates the cost test. A fog rule and a transaction alert can both
check the same codes. A dense table grows with the largest code. The
[`one_of` function](../config-schemas/expressions.md#logic-and-masks) prepares the
immutable set once and tests exact membership with one search.

A changing debt between two workers needs a different representation.
Bind the debtor and creditor by typed reference and store the balance
for each live relationship. A settlement can remove the relationship.
Avoid reserving a balance for every possible pair. This design also
serves a changing permission between an observer and a sensor.

For example, a collection can index objects that stay where they are. An
inventory can also attach each member to the actor so it moves with them.
Conflating membership with location would make the first policy impossible.
The [editable examples](../../examples/collections/README.md) use the same
world with no collection, a satchel and a watchlist. They are ordinary pack
files. The versioned import and expansion mechanism in §4 remains a design.

### Clocks and dates

**Time of day and date are authored VFS values.** The engine supplies
an exact decision `tick`. The author chooses how a tick relates to time,
the starting date, rollover rules and what each observer can read.
An ordinary VFS library can package those declarations. It would
expand visibly and use the same compiler as a hand-written pack.
The [owner clarification](OPEN_QUESTIONS.md#clocks-and-dates) sets the
performance goal for compiled VFS. A Python calendar would give one
library behaviour that other authors could not express.

For example, let one tick represent one hour. Start the episode on day
17 at 22:00. In this illustration the date is an ordinal day. These are
ordinary [global declarations](../config-schemas/variables.md) and a
[rule](../config-schemas/rules.md), shown as a fragment of a pack.

```yaml
variables:
  version: "1.0"
  traits: {}
  declarations:
    - id: hour
      type: int
      lifetime: episode
      initial_value: 22
      bounds: null
      expression: "((tick % 24) + 22) % 24"
      readable_by: [engine]
      writable_by: [engine]
      exposed_to: []
    - id: day_number
      type: int
      lifetime: episode
      initial_value: 17
      bounds: null
      expression: null
      readable_by: [engine]
      writable_by: [engine]
      exposed_to: []
rules:
  version: "1.0"
  rules:
    - id: midnight
      phase: tick
      priority: null
      condition: "hour == 23"
      writes:
        - {variable_id: day_number, expression: "day_number + 1",
           composition: overwrite, condition: null, phase: null,
           priority: null, clamp: null, telemetry_label: null}
```

At decision entries 0, 1 and 2 the intended readings are day 17 at
22:00, day 17 at 23:00 and day 18 at 00:00. The rule reads the entry
hour. On the midnight step, `after_tick` can see the new day number
while `hour` is still 23. Do not use that pair as a timestamp.

**Keep the pair together.** For a late rule or payment that needs
the decision time, add two stored integers and an unconditional rule
in the same `tick` phase. Copy `day_number` and `hour` into those
integers on every step. The [shared phase snapshot](VFS.md#62-the-phase-graph-and-the-order-of-a-step)
captures day 17 at 23:00 even when the midnight rule fires. Read both
copies for the accepted job. After the successor profiles run, read
both current variables for the next decision, day 18 at 00:00.
Both values are private here.
Publishing a clock, testing `hour >= 9 and hour < 17` and accepting a
three-tick job are independent choices.

Neither expression needs a built-in day. For a different rate or
calendar, change the declarations. The current [level clock binding](../config-schemas/declarations.md#clock-period-reference)
is used by the existing `time_in_window` helper and observer fields.
[Strata](STRATA.md#9-time) describes that implementation boundary.
A change to those fields must preserve the pack’s intended choices,
recordings and the scheduler’s separate ability to delay work.

**Extending the example.** A worker's eight-hour shift starting at 22
continues through midnight and ends at 06:00. A machine can use the
same [window predicate](VFS.md#one-clock-and-two-workers) for maintenance.
A library should take the period, phase, start and length as typed
inputs. This exposes a current gap. An item representing the machine
cannot declare a computed member or store an integer deadline.

### Which settings belong in VFS?

**The author defines the behaviour in VFS.** This follows from the
[general decision](../../openspec/recovery/design-review.md#prefer-vfs-for-definitions)
and the [library clarification](OPEN_QUESTIONS.md#what-belongs-in-a-vfs-library).
An author can supply a constant, a live expression or a stored value
when the meaning calls for it. A stored deadline needs a scope and a
lifetime. An expression can derive readiness from the deadline and
`tick`. A separate Boolean enabling the concept of time adds nothing.

| Current setting | Author controls in VFS | What compilation and execution must preserve |
| --- | --- | --- |
| [`level.active_temporal` and `level.day_length`](../../src/townlet/config/level_config.py) | Rate, period, phase, date, opening predicates and publication. A world can have two clocks or none. | Exact ticks, wrap and endpoint semantics, disclosure, recorded readings and identity. No replacement enable flag. |
| [`stratum.temporal_support`](../../src/townlet/environment/vectorized_env.py) | When a delayed operation is due, independently of any calendar. | Scheduling, admission, cancellation and pending work. Preserve the current permission to schedule when removing the calendar dependency. |
| `level.active_vision`, `vision_range` and effect `observable` | What a reader can sense within its permissions, including conditions such as changing light. | [Spatial queries](STRATA.md), disclosure limits, layout and absence. |
| `grid.diagonals` and `arena.spawn.avoid_affordances` | A fixed definition can supply the movement set. Live conditions can restrict a move or weight an eligible start. | The compiled action vocabulary, spatial geometry, feasibility checks and placement draws. |
| [Item `cooldown` and `duration`](../../src/townlet/items/manager.py) | Whether an object expires and whether a replacement can appear. | Today cooldown prevents spawns of that type across sources in one world. Expiry belongs to an instance, even when unplaced. Preserve both behaviours and their timing. |
| [Appearance schedules](../../src/townlet/config/items_config.py) | Deadline, window, successful-spawn count, admission and retry rules. | Deferred initial batches, despawn-relative timing, expiry and the order of seeded draws. A `when` predicate alone cannot queue an attempt. |
| [Interaction mode and duration](../../src/townlet/config/affordances_config.py) | Progress, conditions to continue, interruption and settlement. | Track the commitment (q13), the chosen participant and target. Settle each completed or interrupted commitment once. |
| [Spawn quantity and intensity](../../src/townlet/config/effects_config.py) | How many instances to request and how strong an effect should be. Today both take literals. | Evaluate at the declared instant. Enforce type, range, capacity and failure behaviour. |
| [Effects and delays](UAC.md#55-values-at-request-and-delivery) | Which values to capture, which to read at delivery, when to reapply or cancel and how to respond to refusal. | Keep the subject and pending operation distinct. Preserve deadlines, outcomes, ordering and cancellation on destruction. |

The table states design obligations. The precise replacements for current
fields remain engineering work. Build efficient plans for due operations.
An indexed timer can execute an authored deadline without scanning every
object on every tick. Apply the cost test above.

### Inventory as a VFS library

Take a stack of seven units and split off three into a second collection.
In one possible library the author declares the unit count, the maximum
stack size, which objects can merge and who may transfer them. A successful
split leaves four on the original and three on the new object. If the
author requires an all-or-nothing transfer and no destination is eligible,
the original seven must remain available. Another library may allow
partial transfers. Neither policy follows from the object type.

In the extended design, select the source and destination by reference.
Sum the weight of the destination's live members, using zero for an
empty selection in this example. Check the author's carrying limit and
permission to transfer. If the split needs a new object, bind it to the
[creation result](UAC.md#65-creating-and-replacing-an-object). Apply
the dependent writes according to the declared outcome. A second use
is assigning queued tasks to a processor with a limit on outstanding
work. The author chooses what state a split copies and how it affects
wear, ownership and visibility.

[Existing collections](../../examples/collections/README.md) hold
item references. They support occupancy, counts and ordered iteration.
Summing an arbitrary member field currently takes an accumulator and
commands. The [OpenSpec inventory example](../../openspec/recovery/design-review.md#inventory-from-vfs-primitives)
asks whether transfers can avoid enumerating every pair of slots.
An impractical answer identifies a general selection or write problem.
A built-in stack command would hide that problem from the next author.

## 3. A candidate catalogue of primitives

The table separates delivery from the proposed classification of each
operation. The rulings below and the [extended VFS design](VFS.md#experiment-values)
settle who controls behaviour. The exact set of low-level operations
needed to implement it remains open.

| Area | Concept | Built today | Proposed verdict |
| --- | --- | --- | --- |
| Space | stratum family, topology, boundary, distance (STRATA.md) | Built | Primitive |
| Space | [Arena geometry and placement](STRATA.md#drawing-a-layout) | Fixed geometry and placement modes | Strata checks feasibility and resolves geometry. VFS supplies fixed inputs, selection rules and relative weights. |
| State | variable: type, bounds, scope, lifetime, access, exposure, normalisation (VFS.md §3) | Built | Primitive |
| State | Instanced group with fixed capacity ([VFS §9](VFS.md#9-variable-groups-and-instancing)) | Built in A44. One agent per world. | Primitive |
| State | **Object** (a group instance) and **object array** (a bounded collection) | A44 implements named, bounded collections of item references on agents, affordances and items. See [VFS §9](VFS.md#9-variable-groups-and-instancing). | **Primitive (John's ruling)** |
| State | [Items and their behaviour](UAC.md#64-inventory-as-an-authored-program) | Item groups and a specialised catalogue still coexist | Objects and references are general. Inventory and item policies are authored VFS. |
| Expressions | operators, functions, domain errors (VFS.md §7) | Built | Primitive |
| Expressions | reductions with `where:` and `empty:` (VFS.md §10) | Built in 0.2.1 for the world's one agent. Filtering across named groups and object arrays remains pending (q27). | Primitive |
| Change | action writes, legality (`when` and `available_when`), named rule phases (UAC.md §4.4-4.5) | Built | Primitive |
| Change | [Timed effects](UAC.md#55-values-at-request-and-delivery) | Scoped effects with fixed reapplication modes and budgets | General scheduling, identity, cancellation and capacity enforcement support authored VFS policies. |
| Change | [Affordance](UAC.md#46-affordances) on a brainless group | Instant or fixed-duration interaction with commands | A template uses general commitment and exactly-once settlement. The author defines progress, interruption and refunds in VFS (q13). |
| Endings | events and ordered stops ([UAC](UAC.md#47-facts-and-stopping)). Measures express success or failure | Built | Primitive |
| Reward | [BAC](BAC.md) binds the drive. VFS defines delivery and the learner configures novelty | Built | Primitive |
| Mind | brain slots, learner (BAC.md §2) | Built | Primitive |
| Mind | bindings of brains to agents (AGENTS.md §4) | Target | Primitive |
| Experiment | [Episode measures](../config-schemas/measures.md) (EXPERIMENTS.md §3) | Built in 0.2.1 | Primitive |
| Experiment | Evolution operators ([Experiments](EXPERIMENTS.md), q21) | Decided for after per-brain learners | Tournament or truncation selection, elites, weight-noise mutation and declared-measure fitness. CAC can schedule the generation boundary (q50). |

These examples show which parts of each concept an author can already compose.

| Concept | Where it lives today | What it would be built from |
| --- | --- | --- |
| **Inventory** with pickup, use and drop | [Pack declarations](../config-schemas/items.md#inventory-management) select objects, name programs, check predicates and state what changes. | A collection, selection, membership edits, spatial placement, ordinary writes and optional removal. No verb or member name is reserved for inventory. |
| **Needs with decay** (the bars vocabulary: per-move and per-interact rates, `recovery`, `lethal_*` bounds, cascades that fire below a threshold) | `config/bars_v2_config.py`; cascades and modulations lowered in `vfs/vtc.py`. *Landed since (#121):* the `bars` family is deleted from core (`universe/declarations.py:23-29`, 00f971ec); packs write the rates and cascades as `rules` and the lethal bounds as `terminals` by hand (`configs/default_curriculum/rules.yaml`) | bounded variables, per-tick and per-action rule writes, and terminals. The `std/needs` template that gives the vocabulary back (q12) is *not built* |
| **Opening hours** | An `available_when` conjunct such as `time_in_window(tick, 9, 17)` uses the active level’s period (q32). | An [authored VFS clock](#clocks-and-dates) and an availability predicate. |

> **John's ruling (12 Dec 2026, CHANGES.md q11):** An object array starts as a member of a group (an agent's `bag`); an object array as its own group with an owner reference is a later template.

> **Open question for John:** are bars (needs with decay and cascades) a template over rules, or
> a primitive? They are the most-used surface in the demonstration pack, so moving them is the
> largest test of the template layer.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q12):** Bars become a template over rules, not a primitive.

> **Open question for John:** is an affordance a primitive, or a template over a brainless group,
> custom actions and legality? Multi-tick progress (an agent committed to an affordance for
> several ticks, with refunds on interruption) is the part that looks like it needs runtime
> support.

> **John's ruling (12 Dec 2026, CHANGES.md q13):** An affordance is a template over a brainless group, custom actions and legality; multi-tick progress (commitment over several ticks, refunds on interruption) is the primitive part.

Read “multi-tick progress” here and in the historical rulings below
with the [later decision](../../openspec/recovery/uac-review.md#follow-one-action-through-the-world).
The engine preserves a commitment across decisions and settles it
once. A single authored rule could advance repair work by the worker's
current strength or pause it when a relay loses power.

## 4. Templates (target, not built)

A **library** packages reusable declarations. A **template** is one
named expansion in it. An inventory library can supply groups, actions
and rules as well as VFS expressions. A **starter** supplies a working
starting configuration, including any declared brain and learner.
[Q17](UAC.md#2-the-authoring-test-uac-must-pass) also calls for writing
the expanded files out for editing.

> **Proposal, decided (molecule ruling and q14, below):** a template is a named, versioned,
> inspectable config fragment that expands to primitives at compile time.

Only the experiment may [enable an advanced operation](../../openspec/recovery/design-review.md#advanced-primitives-and-explicit-enablement).
Check after expanding all dependencies, including bundled templates.
Report each missing opt-in, which declaration needs it and how to enable
it. A template cannot grant itself permission.

A template has the following properties.

- **Explicit.** A pack selects a template by name and version. Nothing is applied unless named,
  so a template is never a hidden default.
- **Visible.** The compiler records the expansion in the artifact, and `inspect` shows every
  value it produced. A diagnostic in expanded content points at the pack line that selected the
  template and names the template's own line.
- **Hashed as expanded.** Identity covers the expanded values, not the template's name, so two
  packs that expand to the same world have the same world identity, and a template upgrade that
  changes a value changes identity.
- **Explicit overrides.** Record which values came from the library and
  which the author supplied. A level may override a constant for an
  already level-scoped product. A shared product needs
  [explicit level specialisation](COMPILER.md#constants-and-level-overrides)
  before a level can change its inputs, including indirect dependencies.
- **No new semantics.** A template can only produce declarations the compiler already accepts.
  If a template needs a new capability, that capability is a primitive and goes through the
  pillars first.
- **Typed parameters and local names.** A library can declare a pure VFS
  predicate with typed inputs and result. A worker and a machine can
  each supply their own start and period. Resolve local names in the
  defining scope. A caller's variable named `start` cannot silently
  replace a library's `start`. Keep draws, writes and scheduled work
  explicit in the expanded declarations. Expansion needs no general
  programming language or Python hooks.

> **John's ruling (12 Dec 2026, molecules):** these properties stand as the definition of a
> molecule. "No new semantics" is the ruling that a molecule is made only of atoms; "Parameterised,
> not programmable" is the ruling that users write libraries of primitives in markup, never
> Python. Molecules expand at compile time. The compiler lowers their atoms to tensors.

> **John's ruling (22 Dec 2026, defaults and execution limits):** a template may carry
> defaults for its own settings, such as 24 hours in a day in `std/time`, because they show in
> the compiled pack before the run. A template never sets an
> [execution limit](../../openspec/changes/archive/2026-12-23-complete-command-isolation-and-allocation/design.md#declared-execution-limits).
> Only the pack or its starter can. A limit covers the whole world, so two templates could
> otherwise bring different values, and importing a library must not change the experiment's own
> settings. Template expansion enforces this once templates exist.

> **John's ruling (22 Dec 2026, tick length):** a pack declares the real
> length of a tick once. A template that needs it, such as time or physics,
> takes it from the pack and never supplies its own. It describes the whole
> world, so it is not one of a template's own settings. See
> [move functions](OPEN_QUESTIONS.md#move-functions).

Expansion itself adds no per-tick dispatch. The expanded declarations
still incur storage, evaluation, publication and learning costs (§2).

### 4.1 The standard library (target, not built)

Following the C analogy, and learning from `<String.h>`:

> **Proposal (namespace and version per template decided, q14; the deprecation path deferred by
> the no-backward-compatibility policy below; listing not decided):** templates live outside the
> compiler's core, in a library with:
>
> - a **namespace** from the first template (`std/inventory`, `std/needs`, `std/job`,
>   `std/bed`, `std/starter/small_dqn`), so names can be organised before people depend on them;
> - a **version per template** (`std/inventory@1`), separate from the compiler's version, so a
>   template can be fixed or replaced without touching the compiler;
> - a **deprecation path**: an old version keeps expanding the same way until it is removed, and
>   its removal is a loud refusal naming the replacement (in line with "no compatibility shims":
>   an old version is either supported exactly or refused);
> - **one source of truth for listing**, so the web front end and `inspect` can show what exists
>   and what each template expands to.

> **John's policy (12 Dec 2026): no backward compatibility until Hamlet is a working product
> people use.** Until then the deprecation path above is not built: a template version that
> changes simply replaces the old one, and a pack naming a removed version is refused, naming the
> replacement. Versions in names stay, so the path can be added once people depend on them.

**Reproducing a run and editing its source.** The compiled experiment
contains the resolved expansion. Running it needs no library lookup.
An editable fork needs the pinned definitions, including dependencies
(q60–61), or the ordinary declarations written out in full. Keep origin
and version information alongside the expansion. A removed pin cannot
silently select a newer version. [Expansion checks](../../openspec/recovery/compiler-review.md#reuse-a-library-and-inspect-its-work)
should identify both import paths for an irreconcilable requirement,
detect cycles and bound the work before allocation. The distribution
of shared libraries remains open.

Candidate first templates, chosen by what the reference experiments need:

| Template | Expands to | Used by |
| --- | --- | --- |
| `std/job` | an affordance (or brainless group plus action) that trades one variable for another | Schoolyard |
| `std/bed` | an affordance that restores a variable over ticks | Schoolyard |
| `std/needs` | bounded variables with per-tick decay, rule writes and an optional stop and a separate measure | Schoolyard, the survival demonstration |
| `std/inventory` | an object array on the agent group, pick-up / use / drop actions, a capacity rule | packs with authored collections |
| `std/time` | time of day and date as ordinary VFS values derived from the exact `tick`: an hour from `tick % period`, an ordinal day, a smooth day cycle from [`phase_sin` and `phase_cos`](../config-schemas/expressions.md#temporal), and windows for opening hours or shifts ([clocks and dates](#clocks-and-dates)) | packs with opening hours, shifts or a day and night cycle |
| `std/physics` | gravity, drag, lift, whole-cell rounding and landing as ordinary [move functions](STRATA.md#61-move-functions). The tick length comes from the pack. The [side view example](../../examples/side_view/README.md) holds the same declarations today | packs seen from the side or with momentum |
| `std/starter/*` | brain, learner, evaluation and run values (EXPERIMENTS.md §5.3) | every experiment |

Templates and starters may help meet the [20-minute authoring target](HLD.md#11-three-users).
The original Schoolyard counts describe an older sketch. Time an author
building and changing a working pack before claiming a saving.

q14 calls for a versioned, namespaced standard library in the repository
and pack-local libraries. Hash the expanded declarations. The name
`std/inventory@1` illustrates this convention. Its contents remain to be
built.

> **John's ruling (12 Dec 2026, molecules):** the `std/` library is Hamlet's own molecule
> library, and a pack's local templates are a user-written molecule library; both follow the
> same rules. `std/inventory` is the first molecule in this sense: the object array (an atom,
> q11) plus ownership, stacks and splits, sorting and the item commands. Under q13 an affordance
> is a molecule whose one atomic part is multi-tick progress.
>
> **Two follow-up questions for John:**
>
> 1. **[OBVIOUS] Can a molecule use another molecule?** Obvious default: yes, every molecule
>    expands in the end to atoms only, and the one it uses is pinned by version
>    (`std/needs@1`). Policy it hides: libraries come to depend on each other, so a fix to one
>    `std/` molecule reaches every library built on it, which is the `<String.h>` problem
>    again. John's "only ever made of atoms" could also be read as forbidding this.
> 2. **[OBVIOUS] Can a user's library be used outside the pack that wrote it?** q14 allows
>    pack-local templates; John's "anyone else can make their own libraries too" reads wider.
>    Obvious default: a library is its own namespace and version, imported by name, hashed as
>    expanded, the same way as `std/`. Policy it hides: Hamlet then has a library ecosystem,
>    so somebody has to decide where shared libraries live and who may publish one.

> **John's ruling (12 Dec 2026, CHANGES.md q60):** A molecule may use another molecule, pinned by version; everything expands in the end to atoms only.

> **John's ruling (12 Dec 2026, CHANGES.md q61):** A user's molecule library may be used outside the pack that wrote it, as its own namespace and version, imported by name and hashed as expanded, like `std/`. Where shared libraries live is left for later.

## 5. What this means for the pillars

| Pillar | Consequence |
| --- | --- |
| VFS | object and object array become first-class state; reductions run over them (VFS.md §9-10) |
| UAC | Authors can write needs and opening rules directly. The old fields are gone. The [window helper and display](STRATA.md#9-time) still depend on a level period. Inventory, needs and clock libraries must expand to ordinary VFS. |
| Compiler | Bind names and check structure, then [expand templates](COMPILER.md#124-template-expansion-target-not-built) with definition and use sites intact. Check opt-ins on the full expansion. Resolve fixed inputs before validating concrete values and allocating storage. The stage boundaries remain open. |
| BAC | Starters supply brain and learner declarations. The [filter step](BAC.md#filters-choices-and-evidence-of-a-decision) enforces the author’s preferences and vetoes according to the declared rules. |
| Strata | Supply geometry, movement and visibility queries for authored conditions. Preserve [time as a VFS definition](STRATA.md#9-time). |
| [CAC](CAC.md) | A curriculum can reuse VFS conditions over authorised practice measures. Keep lesson changes and their record separate from world rules. |

## 6. Open questions for John (collected)

1. **Historical q10, extended by the [20 December amendment](OPEN_QUESTIONS.md#authorship-and-collections).** **Decided 12 Dec 2026 (John accepted the lean): the primitive test stands: a primitive needs its own compiler semantics and cannot be expressed by composing others.** (CHANGES.md q10) Was: Is the primitive test in §2 the right one?
2. **Decided 12 Dec 2026 (John accepted the lean): an object array starts as a member of a group (an agent's `bag`); an object array as its own group with an owner reference is a later template.** (CHANGES.md q11) Was: Object array: a member of a group, its own group with an owner, or either?
3. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): bars become a template over rules, not a primitive.** (CHANGES.md q12) Was: Bars: template over rules, or primitive?
4. **Q13, 12 December 2026, clarified by the [extended VFS design](UAC.md#46-affordances).** An affordance is a template over a brainless group, actions and legality. General operations keep commitments across ticks and settle once. The pack defines how work advances and whether interruption earns a refund.
5. **Decided 12 Dec 2026 (John accepted the lean): a versioned, namespaced standard library (`std/inventory@1`) ships in the repo, and packs may define local templates, namespaced to the pack and hashed as expanded.** (CHANGES.md q14) Was: Where does the template library live?
6. **Decided 12 Dec 2026 (John accepted the lean): a versioned, namespaced standard library (`std/inventory@1`) ships in the repo, and packs may define local templates, namespaced to the pack and hashed as expanded.** (CHANGES.md q14) Was: Can a pack define local templates?
