# Variable & Feature System (VFS): the state, observation and transition ABI

[Later amendments](DECISIONS.md#later-amendments) · [Field reference](../config-schemas/variables.md)
· [Project status](../../README.md)

VFS supplies the common language for definitions, the typed state of
the world, the observation contract and the transition schedule. This
chapter distinguishes the current one-agent implementation from accepted
extensions and open choices.

The current formats are declaration contract 9.0.0, compiled artifact 1.106,
token 2.2 and native checkpoint 43. The contract includes declared
[execution limits](../config-schemas/effects.md#execution-limits),
[functions](../config-schemas/functions.md) and [movement](../config-schemas/movement.md).
Named formulas read their [consumer's snapshot](../config-schemas/variables.md#transition-phases-and-evaluation-order).
The version of these expression semantics is part of `vfs_hash` and resume identity.

## 0. What VFS is

[UAC](UAC.md) defines world rules and named facts. [Strata](STRATA.md)
owns space and movement. The [compiler](COMPILER.md) builds the typed
registry, item bindings, transition programs and observation layout.
[Runtime](RUNTIME.md) executes these products. The VFS Transition
Compiler (VTC) owns the phase schedule (§6). [BAC](BAC.md) consumes
permitted observations and legal choices and binds its reward function.

**Shared language, separate inputs.** The [design principle](../design/authoring-from-primitives.md#prefer-vfs-for-definitions)
extends VFS definitions to learning, reporting and visualisation. A
function can use only inputs supplied at its evaluation point. Giving
a learner access to a training statistic gives no such input to a
worker. [Measures](EXPERIMENTS.md#3-measures) can aggregate across
worlds. A simulation rule cannot.

**Objects, time and progress are VFS state.** Use global, participant
or object scope according to who owns each fact. Time of day, opening
windows, interaction progress, eligibility to spawn and expiry all fall
within [authored definitions](PRIMITIVES.md#which-settings-belong-in-vfs).
The compiler can specialise their execution. A dedicated runtime path
today does not settle what authors should be able to express. See the
[history of time in VFS](DECISIONS.md#time-in-vfs).

**Survival and calendars are author choices.** A meter is a bounded variable.
An author can declare a stop, set a time limit or record a fact without
stopping play. An author can also compose time of day and dates from
ordinary [VFS definitions](PRIMITIVES.md#clocks-and-dates). The current
window and display code still has specialised dependencies (§7).

The high-school example ("just declare an agent, health, money, tiredness and then give them a
job and a bed") is, in VFS terms, three bounded `agent` variables. The job and the bed are
affordances ([UAC](UAC.md)) whose interactions write them. Here is the agent group
alone. A pack with a job and a bed adds their two affordance groups to the same list.

```yaml
groups:
  version: "1.0"
  traits: {}
  member_traits: {}
  groups:
    - name: student
      kind: agent
      capacity: 1
      identity: observed
      members:
        - {id: health, type: scalar, lifetime: episode, semantic_type: custom, expression: null,
           initial_value: 1.0, bounds: [0.0, 1.0], readable_by: [engine, agent], writable_by: [engine],
           exposed_to: [agent], normalization: {kind: minmax, min: 0.0, max: 1.0, clip: true}}
        - {id: money, type: scalar, lifetime: episode, semantic_type: custom, expression: null,
           initial_value: 0.0, bounds: [0.0, 100.0], readable_by: [engine, agent], writable_by: [engine],
           exposed_to: [agent], normalization: {kind: minmax, min: 0.0, max: 100.0, clip: true}}
        - {id: tiredness, type: scalar, lifetime: episode, semantic_type: custom, expression: null,
           initial_value: 0.0, bounds: [0.0, 1.0], readable_by: [engine, agent], writable_by: [engine],
           exposed_to: [agent], normalization: {kind: minmax, min: 0.0, max: 1.0, clip: true}}
```

See the [reference experiments](REFERENCE_EXPERIMENTS.md) for the design and
[groups.yaml](../../configs/test/items_smoke/groups.yaml) for a complete group family
with an agent, three item groups and an affordance.

---

## 1. Status

| Capability | Status | Evidence |
| --- | --- | --- |
| Global, agent and affordance columns in the registry, item state in the arena | Built | [Variables](../config-schemas/variables.md), §3 |
| Groups with fixed capacity, typed members and collections | Built | [Groups](../config-schemas/groups.md), §9 |
| One agent per world with static engine and agent permissions | Built | [Access policy](../../src/townlet/vfs/access_policy.py), §4 |
| Several agents per world and observer-relative access | Accepted, pending | [Agent model](AGENTS.md), §11 |
| Seven token types, normalisation, identity checks and binding reports | Built | [Brain inputs](../config-schemas/brain.md), §5 |
| Exposure per experiment, presence per observation | Built | q29, §4.4 |
| Phase writes, progress, rules, bounds and single-holder claims | Built | [Transition schedule](../../src/townlet/vfs/transition_schedule.py), §6 |
| Several places on one offer | Built from source-bound typed members and authored selection. One agent per world. | [Occupancy claims](#64-occupancy-claims) |
| Pure formulas, saved readings, history and reproducible sampling | Built | [Expression language](../config-schemas/expressions.md), §§3.5 and 7 |
| In-world filtered reductions | Built for one agent | Group argument and general collection reductions pending, §10 |
| Identity and exact resume | Built | [Schema hashes](../../src/townlet/vfs/schema_hashes.py), §8 |
| Typed constants across families, general initialisers and captured payloads | Target | [Experiment values](#experiment-values) and [compiler](COMPILER.md#constants-and-level-overrides) |
| Sparse relationships, reusable contention outcomes and editable constant sets | Representation open | §§6.4, 7 and 9.3 |

---

## 2. Principles

1. **Physics are data; values are data.** The engine enforces rules; declarations state them.
   Rewards and endings are declared (drive terms, terminals), not engine code.
2. **No hidden defaults.** Authors declare behavioural choices, including
   meaningful nulls. Derived values and optional descriptions follow the
   [declaration contract](../config-schemas/declarations.md).
3. **State is typed.** The declaration supplies type, shape, lifetime, bounds,
   initial value and access policy. Its location determines scope. Check
   types and row shapes before execution wherever declarations suffice.
   Some [command checks](UAC.md#43-expressions) still run at execution.
   Proving the expression's shape alone can miss a storage constraint (§6.4).
4. **Visibility is modelled.** Read access and exposure say what an observer may know, not only
   what code may touch. Today the only observers are the engine and "the agent" (§4, §11).
5. **The observation layout is an ABI.** It is compiled, hashed and checked at resume, never
   hand-counted. Do not copy a dimension into a document: read `token_spec.total_dims`,
   `token_spec.census` and `token_spec.row_layout()` from the compiled level.
6. **Transitions are compiled and hashed.** The transition schedule is part of run identity.
7. **One authority for each fact.** A meter is a bounded variable. An author
   can declare death as a terminal. [Strata](STRATA.md) supplies position
   to permitted VFS queries and resolves movement. Storing another writable
   position would create two authorities for the same fact.
8. **No user Python.** Everything a designer can express, including anything advanced, is a
   declared primitive "in the box". The expression language is closed (§7).

### Experiment values

**Target · [21 December decision](DECISIONS.md#experiment-values-and-level-overrides).**
Every experiment state value must be expressible in VFS. Start with the
author’s change. Can the author give one worker night hours, change how
fatigue builds during those hours and pay for a completed shift without
changing Python? Follow each value all the way to the operation that uses
it. A literal-only operand, an unavailable subject or an expensive scan
can defeat an otherwise adequate expression language.

| When a value is needed | What the author defines | What compilation and execution must preserve |
| --- | --- | --- |
| Before allocation | A typed constant, such as the number of cells per room | Resolve it in the [effective scope](COMPILER.md#constants-and-level-overrides). Validate each use. A constant needs no mutable per-world storage. |
| Creation, reset or spawn | An initial balance derived from a grant, or a tool’s initial condition | Bind the new instance, order dependencies and sample once per declared lifetime. Resume restores the existing value and draw position. |
| Decision or transition phase | A predicate, amount or computed member such as current fatigue cost | Check owner, reader, inputs and snapshot. Simultaneous writes see phase entry. Ordered commands can see earlier commits. |
| An event and its later consequence | A quoted wage captured on acceptance or a price read on delivery | Preserve the selected instant, instance identity, due time, cancellation and outcome. A reused slot cannot inherit someone else’s payment. |
| No participant is present | Whether the world stops, advances queued work or admits a new actor under [declared conditions](../design/schoolyard.md#after-the-last-worker-leaves) | Run world rules without fabricating an actor, a decision or an action draw. |
| Lesson change or learning update | Replay eligibility, permitted successor choices, contributions to a shared update and their weights | Check access to retained facts and the objective's authority. Preserve the source task, payment and draws. Keep one updater per live parameter set initially. |
| Replacement | Which model and learning state each successor inherits | Resolve each source, component and recipient. Reject incompatible state or an unauthorised transfer. |
| Measurement, learning or presentation | An overtime count, teaching weight or viewer reading | Bind only the permitted evidence and population at that instant. A cross-world report never becomes an input to a worker. |

**Built from this table.** A [practice plan](../config-schemas/practice.md) writes
its lesson changes, replay eligibility, replay priorities and reward scale as
VFS rules over training records. The [candidate rule](../config-schemas/candidate.md)
works the same way. A final [measure](../config-schemas/measures.md) and the predicates
and amounts of a transition are VFS expressions too. Permitted successor choices
and the weights of a shared update are not built.

These [authoring decisions](DECISIONS.md#decisions-from-the-three-audits)
apply to behaviour as well as values. Bind typed facts at the point of
use. For instance a learner can compare an example's collection task
with the active task. The comparison needs no new field in an actor's
observation. A compiler may specialise that predicate once, provided
the next sample still reflects the right task and permissions.

The compiler should identify which part is missing. If a rule needs
an existing count at a new point, supply a checked live read there.
If no general operation can compute or apply the value efficiently,
investigate a [primitive gap](PRIMITIVES.md#2-what-a-primitive-is).
Optimise the expanded program before adding a primitive for cost alone.
The author must be able to replace a library with its ordinary declarations.
For each [consumer](../design/variables.md#what-a-consumer-needs)
show which forms it accepts today, how it handles failure, what changes
its identity and which costs recur on each use.

#### One clock and two workers

This example uses mathematical notation to describe an experiment.
One turn is an hour. The world starts at midnight, with a positive integer
period `P = 24`. Define the hour as `tick % P`. Complete days are the
integer quotient of `tick` by `P`. An exact day counter can instead advance
once at rollover. Ordinary [division](../../src/townlet/world/expression/types.py)
produces a float. Reduce the phase before computing a sine/cosine reading.
Clock arithmetic works even when the author hides every time reading.

Give each worker a start in `[0, P)` and length in `[0, P]`. In this
example the worker is on shift when
`((hour - start + P) % P) < length`. A zero length gives no shift.
Length `P` covers the whole day.

| Tick | Day and hour | Start 08, length 8 | Start 22, length 8 |
| --- | --- | --- | --- |
| 15 | Day 0 at 15:00 | On | Off |
| 16 | Day 0 at 16:00 | Off | Off |
| 24 | Day 1 at 00:00 | Off | On |
| 30 | Day 1 at 06:00 | Off | Off |

The author can use that predicate for eligibility, fatigue or a premium.
An accepted job can keep its quoted wage even if the rate changes.
Completion can update XP, trigger a brain-specific reward and increment a
report independently. The same window works for maintenance on a machine.
No calendar, payroll or machine mode belongs in the engine.

**Current boundary.** The author can already use tick arithmetic and
agent state for a single schedule. S1 still limits a world to one worker.
Separate worlds cannot stand in for a [second worker in the same world](AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending).
The example also requires general constant binding and broader object
members for the machine case. See the [OpenSpec walkthrough](../design/variables.md#one-clock-many-schedules).

---

## 3. Variables

### 3.1 The declaration

A pack declares the world's own variables in `variables.declarations`. The
[groups](../config-schemas/groups.md) family declares all other variables in each
group's `members` list. Both families have pack scope. The loader binds each
[variable](../config-schemas/variables.md) to its scope and, for item members,
to its owning roster. An authored `scope` or `item_profile` on a variable is an error.
A stored variable has `expression: null` and either a literal `initial_value` or a
supported initialiser. Only exposed variables carry `semantic_type` and `normalization`.

| Field | What it decides |
| --- | --- |
| Location in the pack | The scope the compiler supplies to `VariableDeclaration` (§3.3) |
| `type` | `scalar` (float32), `int` (signed 64-bit), `bool`, vectors, tensors and typed references, subject to [scope restrictions](../config-schemas/variables.md) |
| `lifetime` | `tick` (reset before each step), `episode` (reset with the environment), `persistent` (carried across resets and saved in checkpoints) |
| `semantic_type` | Only exposed variables declare `temporal` or `custom`. The token descriptor and current level clock binding read this field (§7). |
| `bounds` | `[low, high]` on a stored float scalar or `null`. Phase writes compose before the variable bounds apply (§6.3). |
| `readable_by`, `writable_by`, `exposed_to` | the access policy (§4) |
| `normalization` | how an exposed value is scaled into its token (§5.2) |
| `expression` | `null` for stored state, otherwise an expression recomputed each instant (§3.5) |

A variable id follows the expression identifier grammar. Agent, world and affordance
columns share a namespace. An item member id must be unique within its own group.
The engine reserves bare names such as `tick`, `self` and `count`. Renaming an id changes
the schema and refuses resume.

### 3.2 Meters are bounded variables

A meter is a bounded member of the agent group, read by its bare id.
The [demonstration pack](../../configs/default_curriculum/rules.yaml)
uses transition rules for depletion, recovery and cascades (§6.5).
A lethal threshold is an authored [stop](../config-schemas/terminals.md).
A raw comparison with 2 and a comparison of `fraction(x)` with 0.2
coincide on [0, 10] and differ on [0, 20]. The author chooses which
meaning to preserve. Any bounded variable can carry a cost (q26).
A meter can stay hidden (q28). A [viewer cue](../config-schemas/presentation.md)
is an independent declaration. The former `bars` family is refused.

### 3.3 Scopes and the S1 world axis

| Scope | One value per | Storage (engine-internal) |
| --- | --- | --- |
| `global` | world | `[num_worlds, *payload]` |
| `agent` | agent | `[num_agents, *payload]` |
| `affordance` | affordance, in each world | `[num_worlds, affordance_count, *payload]` |
| `item` | item instance, by profile | the item arena, `[num_worlds * items_per_world, max_profile_vars]` (`item_vfs`) |

**S1 has one agent per independent world.** Agent and world row numbers
coincide. Episode resets are batched. The engine advances an integer
`tick` in lockstep. Each live world updates only its own resources,
items, histories and simulation draws. With actions and shared inputs
fixed, changing a neighbour's actions must leave these values bitwise
unchanged. Shared learner updates can affect future decisions.

Under S1 an `agent_ref` is the world's own agent or null. An `item_ref`
can name a storage row in that world or null. Both use −1 for null.
A raw row can later have a different occupant. Use a live reference in
a collection when membership must end on removal (§9.1). The retired
`pair`, `message`, `zone`, `group` and `agent_private` scopes remain invalid.

The [next milestone](../roadmap.md#two-workers-in-one-world)
needs distinct world and actor identities. A policy can share weights
across instances while each keeps its own history, legal choices and
reward. Bind presence, subject, controller and observation to the
appropriate world, episode, actor and tick (§11). A row number alone
cannot identify the participant through a controller change.

### 3.4 Affordance and item state

Each affordance group declares the same ordered member schema. Descriptions may
differ and each group supplies its own scalar initial values. The loader combines
the repeated roster into **one registry column per member**, indexed in the level's
affordance order. Transition rules and the writes of an action with a
declared `source_affordance` can update these columns (§6.4).
An affordance's own `available_when`, `requires` and commands can read its row.
Hidden members may include integers. Only scalars can have distinct
initial values across groups or be exposed. Exposed rows follow their
affordance's presence. An [effect attached to that offer](UAC.md#52-bindings-and-budgets)
does not yet receive the same variable bindings.

Each item group has its own roster. At spawn the manager binds the instance to
one row in the world's pooled arena (§9.1). `read_item` and `write_item` check the
member's access policy. The compiled VFS calls this roster an item profile. An
item member can be a scalar, bool or reference with episode lifetime.
Neither item nor affordance members currently support
computed expressions. A member can have the same id in several item groups.

The same member has different spellings at three interfaces.

| Where | Example | Meaning |
| --- | --- | --- |
| Expression inside an item hook | `item.durability` | Read the bound instance in this world |
| `groups.member_traits` | `medkit:durability` | Name the declaration across all instances |
| Compiled token binding | `medkit.durability[2]` | Reserve a row for this member at item slot 2 |

The last two spellings cannot select an instance in an expression. Where the
owner is chosen at run time the member must be available on every possible owner.

**Target.** Give object and affordance owners the same means to define
initial state and computed members as other owners wherever the inputs
exist. A machine can hold an exact integer deadline and derive availability
from it. Check a common member across all possible owners or require a
typed selection that narrows them. Bind creation, placement and removal
results to the actual instance. The [object walkthrough](../design/worlds.md#follow-an-object-past-its-owner)
applies this to expiry, transfers and replacement.

### 3.5 Expression variables (derived state)

The compiler checks each `global` or `agent` formula, proves its row
shape and orders dependencies. A cycle requires a `lag` to break it.
Profile evaluation runs after the transition phases and before
terminal checks. Authored writes to a formula are refused.

Writes, rules, command operands and item spawn predicates evaluate pure
formulas on their own snapshot. Those reads preserve declared bounds
and the level period where configured. For example, a guard using a named
`fraction(stock)` sees a committed restock immediately. Simultaneous
rules see the same entry stock. See the [phase example](../config-schemas/variables.md#transition-phases-and-evaluation-order).

A profile formula that calls a history, position, interaction, collection,
agent reduction or random function requires its own evaluation context.
Consumers read its stored result. The compiler rejects reads when a
`tick` reset would erase the sample before use. A pure formula can combine
an earlier sample with fresh state while preserving the sample's identity.
For example, storing the product of stock and a draw samples **both**
operands together. Storing just the draw lets a rule multiply it by
current stock. Global profiles run first. [Agent reductions](../config-schemas/variables.md#agent-reductions)
cannot read agent expression variables, even through `lag`. Reduce
stored inputs directly when the expression context permits it.

The compiler counts references to shared pure calculations within one
consumer, including a rule and write condition evaluated together. It
checks logical expansion depth before sharing nodes. At load it rebuilds
the plan from checked declarations. Device binding visits each distinct
literal once. The evaluator keeps the typed result and each row's
invalidity until the last use, then releases both. A change of subject,
snapshot or evaluation starts afresh. Each branch still selects its own
invalid rows, and independent draws keep their order.

The [expression reuse contract](../../openspec/specs/vfs-expression-evaluation/spec.md)
also applies after cache reuse and reload. In the [measured doubling chain](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/first-three-repairs.md#vfs),
eight named doublings in one rule took eight additions, against 255
without sharing. This measures one evaluation. It leaves work in other
consumers and training updates to be assessed separately.

History operators (`lag`, `delta`, `ema`, ...) and random draws (`uniform`, `normal_dist`,
counter-based and reproducible per world) are specified in
[variables.md](../config-schemas/variables.md#history-operators) and
[§ Random draws](../config-schemas/variables.md#random-draws).

### 3.6 Abstract variables and generalisation

Calling a variable `health` or `N_042` gives it no built-in behaviour.
The author defines what changes it and who can read it. A brain can
still bind a [learned identity](BAC.md#23-network-inputs-and-parameter-identity)
to the declaration key. Renaming an input can therefore change transfer
even when the world rules stay the same.

A proposed [experiment comparison](EXPERIMENTS.md#4-comparing-experiments)
holds the relationships fixed, randomises variable and affordance names
in training and tests on unseen names. Record which identity keys, traits
and positional clues the policy can use. Hamlet has no dedicated support
for this split today. An earlier test-only checker was removed.

---

## 4. Access control and exposure

### 4.1 What is built

Every registry variable and item-profile variable carries a static, frozen policy:

| Field | Admitted values |
| --- | --- |
| `readable_by` | `engine`, optionally `agent`; `engine` is required |
| `writable_by` | `[engine]` or `[]` to forbid authored writes |
| `exposed_to` | `[]` or `[agent]`; exposure requires `agent` in `readable_by` |

[`validate_static_access`](../../src/townlet/vfs/access_policy.py)
defines the closed vocabulary used by declarations, publishers and
registry operations. Policies contribute to `variable_schema_hash`,
so a changed policy prevents exact resume. See §4.3 for write checks.

The validator checks the profile, shape and initialization fields against
scope and type. `normalization` is required for an exposed variable. A
stored variable must declare `expression: null`. Descriptions are optional.

### 4.2 What it means today

- **"The agent" is the one agent of its world.** `agent` as a reader means "the policy of the
  world this row belongs to". There is no other agent to read anything.
- **Read permission and publication are separate.** With
  `readable_by: [engine, agent]` and `exposed_to: []` a checked agent
  read is permitted but the policy receives no direct token. The list
  `readable_by: [agent]` alone is invalid.
- **Follow every route.** An exposed expression over engine-only stock
  can publish a Boolean availability flag. A custom action's `when`
  can expose the same fact through the legal mask even with no token.
  Changing a hidden input can therefore intentionally change the
  permitted choices. Inspect derived readings, entity presence,
  ordering, masks and retained memory as well as direct publication.
- **Check each reader independently.** The acting policy gets its
  observation and legal choices. A learner can use payments based on
  hidden state. An operator can inspect additional information in the
  [viewer](VISUALISATION.md). None of those routes confers acting
  permission. The [hidden-subject test](../../openspec/specs/object-references/spec.md)
  holds all other permitted facts fixed. Changing only the hidden
  association must preserve every policy field, row order and legal mask.

For example, put these two entries under the agent group's `members`
to keep ground truth beside a perception of it.

```yaml
- id: "true_health"
  type: "scalar"
  lifetime: "episode"
  expression: null
  initial_value: 1.0
  bounds: null
  readable_by: ["engine"]
  writable_by: ["engine"]
  exposed_to: []

- id: "perceived_health"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  expression: null
  initial_value: 1.0
  bounds: null
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: ["agent"]
  normalization: { kind: "minmax", min: 0.0, max: 1.0, clip: true }
```

`perceived_health` is written by an action write, an effect or a rule; there is no
"perception model" writer. True state, self-perceived state, publicly signalled state and
socially inferred state are the raw material for partial observability, misperception and
deception. Only the first two are expressible until several agents share a world (§11).

### 4.3 Engine dynamics and the write check

**No cost bypasses the check (q24).** Movement costs,
prices, rates and cascades are ordinary rules or commands. They require
engine write permission. A policy chooses an action and the engine
applies its authorised writes.

| Operation | Check |
| --- | --- |
| Authored action, rule, interaction, item or effect write | [Static validation](../../src/townlet/universe/validation/static_access.py) checks the target even behind a condition. |
| Write to `item.<member>` in a collection loop | The same validation checks every group the collection holds. |
| Write to `item.<member>` in an item effect | The same validation checks every group on which a command can spawn the effect. |
| Write in a [move or after-move function](../config-schemas/movement.md) | The compiler checks the function's list of writes, and that each target is a stored agent member with engine write permission. |
| Setting of a [practice stage](../config-schemas/practice.md#stages-and-settings) | The engine writes it at the start of each episode. An authored write to it is refused (`PRACTICE-SETTING-WRITE`). |
| Loading a compiled pack | Repeat the static validation. |
| Runtime reads and writes | [Registry](../../src/townlet/vfs/registry.py) checks the actor, including on `set_engine_value` and attempted writes of an unchanged value. |
| Item state | Check the live row, owning group and member permission again when the command runs. |
| Token publication | Require exposure and agent read permission before publishing a present row. |
| Refused admission | [Rollback](../../src/townlet/effects/admission.py) restores protected state and draw positions. This restores a previous value without granting a new writer role. |

<a id="44-exposure-by-level-target-not-built"></a>

### 4.4 Experiment-wide exposure and per-observer masks

**Exposure is fixed for the experiment (q29).** Both `variables` and
`groups` are pack declarations. A level can affect presence through
deployment and vision. Even [explicit level specialisation](COMPILER.md#constants-and-level-overrides)
cannot grant access to an extra private variable.

To change exposure, give each experiment its own declarations.
A [labelled information comparison](../config-schemas/comparison.md)
can compare publication differences under matched physical and
evaluation conditions. Each checkpoint must pass admission against
its own experiment. A changed observation contract still gates exact
resume.

**Target.** An [observer-relative mask](../design/authoring-from-primitives.md#masking-values-with-ordinary-vfs-expressions)
can transform or withhold an authorised input at a particular instant.
Darkness could hide a wall from one observer. An absent report differs
from a reported zero. Withholding a reading does not by itself erase
earlier memories. [Local wall reports](STRATA.md#74-walls-and-the-structure-token)
illustrate why filtering can change the number of visible fragments.

A legal purchase can reveal that stock is positive even when the
count is private. Trace the permission for that public fact through
the predicate, mask, outcome, row order and joins. Vary the count
from one to two while keeping all authorised facts fixed. The worker
should see the same inputs. Changing it to zero may change the mask
if the author intended the clue. Check [each reader](../design/variables.md#what-the-worker-can-know)
independently, including an operator who can inspect the count.

---

## 5. The observation ABI

### 5.1 Tokens

Each compiled level has a [TokenSpec](../../src/townlet/universe/dto/token_spec.py)
with seven types, payload schemas, capacities and deterministic slot
bindings. The types are `self`, `affordance`, `agent`, `item`, `effect`,
`variable_element` and `structure`. A meter publishes as a
`variable_element`. A `structure` describes a [whole region or local fragment](STRATA.md#74-walls-and-the-structure-token).
Publishers write presence and payload together. Read `total_dims` for
compact serialisation and `fixed_total_dims` for capacity times fixed
row widths summed across types. A publisher given more live rows than its
compiled capacity raises an error that names the type and capacity. It never
drops a row.

An exposed registry variable publishes as `variable_element` tokens: global and agent state
through the registry arena, affordance state one row per affordance slot, item-profile state
one row per item slot. Partial vision does not change the layout: publishers clear presence
and payload of out-of-range entities, so full- and partial-vision levels of one pack share a
token schema.

An exposed variable's descriptor includes scope, semantic type, normalisation,
bounds, dtype, lifetime, initial value and shape. Equal descriptors and equal traits
leave a set encoder without learned identities unable to distinguish two otherwise
identical declarations from a single frame. The compiler applies the following
per-brain rules, which also cover observed item groups (§9.2).

**Learned identity follows the entity** ([12 December 2026](DECISIONS.md#token-identity)). Learned slot identity is
keyed by the entity it binds (variable id, affordance name, effect id, observed item group or
whole blocked region) instead of by static slot. Local wall fragments are the exception. Their key
is the fragment's place in the visible order, so [the same embedding can refer to a different
wall](../config-schemas/brain.md#slot-identity) on the next step. Measured on that date: zero-shot transfer error 0.020 against 0.187 with static-slot keys, as
good as designer-declared traits, and it tells effect twins apart. Designer-declared traits come with
it and were reported to add no schema or hash cost.
Items join through the numeric slot fields described in §9.2 (q53a).
Agents have no join key while each world holds one agent.

**The summing brain stays as a weak baseline** (12 December 2026). The `token_set` brain with a
linear row encoder and `mean` pooling is kept as a real weak
baseline instead of being refused outright: it warns, and refuses only what would be inert. It sees
totals and how many tokens are present, never which token holds which value. This replaced an earlier
decision that every `token_set` collision refuses. The rule for each brain, including which
twins this brain still refuses, follows.

**The twin rule depends on the kind of brain** (12 December 2026). It is set out in the
[v3 design](../design/token-identity-v3.md), §4.1, with decisions A and B made after it.
R1 to R9 are the labels of its [list of reports](../design/token-identity-v3.md#6-check-reports).
The tools print a report's text without its label.

- **Flat MLP:** compiles with no check, warning or stamp; it reads slots by position. Declared
  traits are never read (report R7).
- **Feedforward set brains** (attention, or a small network per token) under `none`: twins
  refuse (`TOKEN-IDENTITY`). Every frame is symmetric in the twins and there is no history;
  swapping energy and health on L1 moved nothing under any of the four set brains.
- **Recurrent set brains** under `none` (decision A): twins compile with warning **R6** and a
  **`history_only`** stamp. v3's fallback (refuse, as the feedforward row) does not apply.
  Measured: they recover which twin is which from history when the twins' rules
  differ, 1.25× to 10.5× slower than learned identity, and on one setup 2 of 5 seeds didn't get
  there. The compiler can't tell twins whose rules differ from twins whose rules are equal
  (which can never be told apart), so they get the stamp rather than a clean pass.
- **Linear row encoder with `mean` pooling**, feedforward or recurrent: under `none`, twins
  whose presence varies refuse; twins that are always present compile. Under `learned`, the
  level is refused where no embedded slot has varying presence (`BRAIN-SLOT-IDENTITY-INERT`)
  and compiles otherwise. Report **R1** ("brain reads sums only") fires on every such level, and
  (decision B) the **`sums_only`** stamp fires whenever R1 fires, once for each token type with two
  or more value-carrying slots, under either setting, not only for always-present twins.
  Traits on always-present tokens are inert here and reported (R5), not refused.

A stamp is a `degraded:` line carried by the compiled level, its artifact, the run's records,
the checkpoint and the evaluation report. It enters no hash and gates no resume.
Not yet measured: the evidence is supervised learning on one toy dynamic; real RL training with
sequence replay hasn't been tried.
With [`item_join: members`](../config-schemas/brain.md#slot-identity) a member's value
weights its descriptor and owner slot before pooling.
This can preserve distinctions lost with `coordinates` even under
linear mean pooling. Positions and group roles still enter separately.
The compiler derives binding findings per level, including `sums_only`
and `history_only`, and rechecks them on load.

**Aliased item types.** Report R9 (`aliased_item_types` in `universe/compilers/observation.py`)
checks each pair of declared item behaviours, even if the level spawns neither.
It compares program names, command lists, duration and cooldown. If the
behaviours differ, the report checks whether the brain can distinguish the
selector entries and the exposed members. Learned rows and flat one-hot inputs
distinguish separate entries. Under `slot_identity: none` the signatures include
traits. R9 reports equal selectors with no exposed members or, under `none`, equal
multisets of member signatures. It is advisory. It neither simulates histories
nor tests whether a trained model can bind a visible value to its owner (§9.2).

**Declared traits** (12 December 2026, decision D on the v3 design) are one root mapping per
family (`variables`, `effects`, `affordances`), naming each role and the entities that play it:
`traits: {role: [entity, ...]}`, or `traits: {}` when there are none. No entity carries a
per-entity trait field; this replaces v3 §3.1's per-entity list. Each family is its own
vocabulary, so the same word in two families is two traits. Item-profile variables are spelled
`profile:id` everywhere (in trait lists, identity keys and reports).

**Traits on groups.** `groups.traits` names observed item groups. `groups.member_traits`
names variable members as `group:member`, including on the agent. World variables
remain under `variables.traits`. Both sets of variable traits feed the same
`variable_element` vocabulary. Effects and affordances keep their family mappings.
A set encoder reads one vector per published trait name per token type. Keyed
transfer matches identities by declaration and traits by type and name. The
transfer report also lists group changes and changes in published trait membership.

### 5.2 Normalisation

Normalisation belongs to exposure: it is required exactly when a variable is exposed and
refused on a hidden one. `require_exposure_normalization` (`universe/dto/token_spec.py`) admits
only bounded kinds, and `CompiledValueNormalizer` (`environment/token_publishers.py`)
applies them. The declared kind and every parameter enter `variable_schema_hash`.

| Kind | Status | Why |
| --- | --- | --- |
| `minmax` (with `clip: true`) | Compiles | bounded range kind |
| `log_scaled` (with `clip: true`) | Compiles | bounded range kind |
| `cyclical_sin_cos` | Compiles | bounded; fills both value lanes |
| `binary` | Compiles | bounded |
| `minmax` / `log_scaled` with `clip: false` | Refused at exposure | unbounded |
| `none`, `zscore`, `masked_value` | Parses, refused at exposure | unbounded |
| `one_hot` | Parses, refused at exposure | widens one value to C lanes, which the two-lane value block cannot hold |
| `rank_scaled` | Parses, refused at exposure | ranks across the batch, which under S1 is across independent worlds |

Exposed values must be bounded because a large input can swamp a normalised
layer, and curiosity can keep paying for a number that only drifts. A cyclical
value puts its sine and cosine in one row, so the brain need not match two rows
to read a clock.

A range narrower than the declared bounds can saturate several
readings at the same value. The compiler reports that as an advisory.
A display scale alone cannot establish that a value is valid for a
receiving declaration (§7).

**Exact counters.** Health and energy already work as bounded scalar
variables. XP can be stored and compared as an integer. Currently
[integer bounds](../../src/townlet/config/variables_config.py) are refused
and [direct integer exposure](../../src/townlet/vfs/schema.py) requires
a cyclical encoding. Scores one period apart then look identical.
The design requires checked integer bounds and explicit non-cyclic
projections. Keep the exact counter for thresholds. Let the author
choose a bounded reading, bands or another permitted projection and
explain any lost distinctions. Preserve exact ticks and counts through
command bindings too. A float observation need never replace the source.

### 5.3 Token schema changes

The #121 change removed the meter token, lethal lanes, opening-hour
lanes and affordance command summary. Capped regions (q30) and item
joins (q53a) later changed the ordinary-width schema to
`5381c6505095d490`. The conditional item selector changes the
compact layout when used.

Token 2.2 changes the ordinary-width schema hash to `56125837a547f7aa`.
The effect's subject coordinate identifies a visible entity in the same world.
Wider coordinate blocks use rank-specific feature lists and hashes.

The [format comparison](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md#format-changes)
records both hashes and the levels it covers. A matching compact width cannot
establish compatibility.

---

## 6. Transitions: the VFS Transition Compiler (VTC)

The name is VTC throughout; "BAC" is reserved for Brain as Code.

### 6.1 What compiles into the schedule

Each [compiled transition schedule](../../src/townlet/vfs/transition_schedule.py)
contains five typed programs and the phase graph.

| Program | Source |
| --- | --- |
| Action writes and occupancy claims | `actions.custom_actions[].writes` |
| Interaction progress | Effective affordance types and durations |
| Transition rules | Effective `rules` declaration |
| Bounds clamps | Bounded, engine-writable variables |
| Movement | The [`movement`](../config-schemas/movement.md) declaration's `move` and `after_move` functions. `null` where there is no space. |

[Runtime](RUNTIME.md) runs the movement program between the first two phases. It
also inserts custom commands, object actions, interaction resolution and scheduled work between phases.
A price uses a rule or a predicate and a command. The compiled
[BAC drive](BAC.md) uses the committed transition and recorded
facts for payment. It is separate from the five VTC programs.

### 6.2 The phase graph and the order of a step

The [environment](../../src/townlet/environment/vectorized_env.py)
binds entry availability, attempted actions and object selections
before resetting tick-scoped state. A potential term reads its entry
value before that reset. The [phase graph](../../src/townlet/vfs/transition_graph.py)
defines the following order.

```text
 0 before_movement
 1 after_movement                          <- engine moves agents first (move function, movement, velocity, after-move function, item actions, custom-action command lists)
 2 resolve_affordance_access_and_occupancy <- engine resolves this step's interactions first
 3 after_access
 4 advance_interaction_progress
 5 after_interactions
 6 after_completions                       <- last phase that admits action writes
 7 tick
 8 after_tick
   (due delayed commands, effects, then zero-delay work and commit)
 9 after_effects
10 clamp_and_validate
```

Phases 2–6 all follow one interaction resolution. The names provide
sequencing points. Every phase reads the decision tick. All action
writes and rules in one phase share **one entry snapshot**. The next
phase reads their combined commit. A [sequential command list](../config-schemas/enabled_actions.md)
instead sees earlier commands in the list. The graph, order and
`last_action_phase` enter `transition_graph_hash`.

**Which value does a reader see?** Follow [one step](../../src/townlet/environment/vectorized_env.py) (`_advance_physics`)
from decision tick `k` to successor tick `k + 1`.

| Reader | State available to it |
| --- | --- |
| Entry mask and selection | Entry geometry and `available_when`. Preserve availability across the tick reset. |
| Move function | The phase 0 commit and the position before the move. Its writes commit once the space has resolved the move. |
| After-move function | The move function's writes and the new position. Its own writes commit next. |
| Custom and item commands | Both functions' commits. Commands run in movement and commit before phase 1. |
| Interaction | After phase 1, check reach and `requires` with the saved availability. Run the [applicable hooks](UAC.md#46-affordances) in order and commit once before phase 2. A phase 2 claim cannot undo them. |
| Due commands, effects and zero-delay work | Phase 8 has committed. Earlier mutations are visible within the command work. [Commit](../../src/townlet/vfs/registry.py) bounds registry **and item** rows for the affected worlds before phase 9. A final item clamp follows phase 10. |
| Profiles, history and events | Advance to `k + 1`. Expiry clears live memberships. Evaluate global then agent profiles and commit history. Match all events and select the stop before scheduled replacements. |
| Replacement predicates, payment and closing samples | Process scheduled replacements in worlds live on entry, even on a stopping step. Payment follows. Events and sampled profiles remain fixed. The [legacy display hour](STRATA.md#9-time) still describes entry. Capture newly terminal samples before cancelling pending work. |
| Next observation and legal mask | Read surviving and newly placed objects with the updated clock. Only permitted inputs reach the actor. |

**Command work is bounded by the pack.** The author declares how much
one world may run in a tick, how many delayed blocks may wait, how long a
delay may be and how deep hooks may nest. The
[execution limits](../config-schemas/effects.md#execution-limits) reach
every action, affordance, item and effect program at that level. A missing
declaration is a compile error, since the engine has no default. Going past
a limit fails the whole step. The error names the world, tick, scheduling
chain and declaring line. The values are part of `effects_hash`, so they
gate resume.

An expiry can leave an inbox empty at the event check even if a new
object appears on the ground in the observation. Ground placement
does not insert it into the inbox. A later reward or measure can use
the recorded event without re-evaluating it. See [one event with several
readers](../design/variables.md#one-event-with-several-readers).

An action write is admitted only at phases 0-6; a later or unknown phase is refused at compile
with the write's `file:line` (`VTCWriteRefusalError`). A rule may use any phase. A write to a
bounded variable must run at `clamp_and_validate` or earlier.

### 6.3 Write semantics

A write (`WriteSpec`, `vfs/schema.py`; the rule-write DTO is `config/rules_config.py`) names a
target by bare id, an `expression`, an optional `condition`, a `composition`, a `phase`, a
`priority`, an optional `clamp` and a label. A write fires only in rows that are live, selected
it (for an action write) and pass its condition.

The [commit function](../../src/townlet/vfs/vtc.py) groups candidates
by target. With only additive deltas, it folds active deltas for
each element in ascending value order. [Order-dependent conflicts](../config-schemas/rules.md#writes-that-share-a-target)
need explicit priorities. Candidates compose in ascending priority,
with action writes before rules on ties, then in declaration order.
Every expression and condition still reads the same snapshot. Variable
bounds apply once to the resulting written cells. An additive write
sharing its target and phase with another write must use `clamp: null`,
even when priorities differ. Starting at 5 with bounds [0, 10], adding
10 and −10 in one phase leaves 5. Clamping either delta locally is
[refused](../../src/townlet/vfs/transition_schedule.py).
For an order-dependent pair that can fire together, a numeric priority
on the rule or its write suffices. Inheriting only the declaration
index with both priorities null does not.

In the [mixed example](../config-schemas/variables.md#transition-phases-and-evaluation-order)
an action overwrites 0.8 with 0.5. A higher-priority rule overwrites
the same target with half its entry value. The result is 0.4 in one
phase and 0.25 when the rule moves to the next phase.

| Composition | Behaviour | Note |
| --- | --- | --- |
| `overwrite` | stores the expression value | |
| `priority_write` | stores the expression value | the later priority wins, by commit order |
| `additive_delta` | current + value | the expression is a delta |
| `multiplicative_modifier` | current × value | |
| `min`, `max` | elementwise against current | |
| `claim_if_free` | writes the claimant only where the row is [empty](#64-occupancy-claims) | action writes with `source_affordance` only. `clamp` must be `null`. |
| `capacity_claim` | operation takes the first free slot of N | action writes only. `clamp` high declares N. See [declaration limits](#64-occupancy-claims). |

Composed results that are non-finite (or leave int64) raise before any clamp, naming the write.
An ordinary write's `clamp` limits its result. A variable's `bounds`
constrain the committed value. The slot operation in §6.4 uses
`clamp` for a different purpose.

The compiler checks expression and condition types and their row axes
against the target (`VTC-WRITE-TYPE`, with `file:line`). Ordinary
[vector and tensor writes](../../src/townlet/vfs/vtc.py) (`_element_payload_refusal`)
accept only constant payloads. A numeric clamp on a Boolean or reference
is refused. A row reference must be provably world-local. A write to
a formula is refused (`UAC-STATIC-WRITE`).

### 6.4 Occupancy claims

The schedule recognises `claim_if_free` and `capacity_claim` on actions
with `source_affordance` at `resolve_affordance_access_and_occupancy`.
The write addresses the acting agent's world's row of that affordance.
Under S1 a world has one agent, so
claims never contend across worlds. A claim composition on any other
scope, or in a rule, is refused.

**Numeric slots.** The [pack example](../../tests/test_townlet/unit/vfs/test_occupancy_wiring.py)
covers `claim_if_free`. For `capacity_claim` the [write compiler](../../src/townlet/vfs/vtc.py) (`_claim_payload_refusal`)
expects a slot axis after world and affordance. It uses the upper
`clamp` endpoint as a nonnegative integer count within that width.
The lower endpoint does not set a minimum. A `claim_if_free` has one place
and stores its value as written, so a `clamp` on it is refused
(`VTC-WRITE-TYPE`). The count and payload must
fit on compilation and reload. A [scalar column](../../src/townlet/vfs/registry.py)
has no slot axis and a [row reference](../../src/townlet/vfs/vtc.py) (`REFERENCE_WRITE_COMPOSITIONS`)
does not admit this composition. A numeric vector alone cannot guarantee
world-local owners. Numeric values also retain their old numbers under
a world permutation where typed references would be remapped.

**An empty slot.** A numeric slot is empty only while its value is below
zero. Zero counts as taken. Write −1 for an empty slot, in `initial_value`
and in any write that releases it. A slot with several elements is empty
while every element is below zero. A reference is empty while it is null,
and a Boolean while it is false.

The compiler warns (`CLAIM_NEVER_EMPTY`) when it can prove that every slot
a claim looks at stays at zero or above. It checks the initial value, the
bounds, and each rule and action write that can reach those slots. It proves
only constant values, so a release worked out from state gives no warning.

**Typed places.** Use [general typed storage and selection](../design/variables.md#east-and-west).
An action's transition expressions and conditions can read its declared
source's own row. An ordinary write can update that row in any action
phase. The [worked example](../config-schemas/enabled_actions.md#selecting-a-place-once)
selects once in phase 2 and writes the selected reference in phase 3.
Separate physical width, the author's limit on this request and
numeric value bounds. In a row with two places the author can select
the first eligible empty place, bind the outcome once, update only
that place and later release it independently. A repeat request can
fail while the requester still holds a place. Expose the result to
other VFS expressions so pay, effort and reporting can use that same
decision. The author defines eligibility, tie-breaking, repeated
admission, release and the consequences of refusal. The same operations
must work for assigning processors and lending tools. Two places do
not by themselves add another agent to a world.

This illustrative custom action uses three phases. The pack would
declare `ambulance_cost` as a global scalar and `occupied_by` as an
affordance-scope `agent_ref`. `DOCTOR` is a `default_curriculum` offer.

```yaml
custom_actions:
  - name: "CALL_AMBULANCE"
    description: "Pay for emergency care and take the doctor's slot if it is free"
    when: "true"
    commands: []
    source_affordance: "DOCTOR"
    writes:
      - variable_id: "occupied_by"
        expression: "agent_id"
        condition: null
        composition: "claim_if_free"
        phase: "resolve_affordance_access_and_occupancy"
        priority: 0
        clamp: null
        telemetry_label: "ambulance_claim"
      - variable_id: "money"
        expression: "-ambulance_cost"
        condition: null
        composition: "additive_delta"
        phase: "after_access"
        priority: 0
        clamp: null
        telemetry_label: "ambulance_cost"
      - variable_id: "health"
        expression: "0.25"
        condition: null
        composition: "additive_delta"
        phase: "after_interactions"
        priority: 0
        clamp: [0.0, 1.0]
        telemetry_label: "ambulance_heal"
```

**What this example does not guarantee.** The later charge and healing
are unconditional. A failed claim does not suppress them. An existing
holder can make another request without changing the stored owner.
The occupancy field alone cannot prove success on this turn.

The [two-worker design](../design/schoolyard.md#two-requests-for-one-unit)
needs the identity of each successful request in this world, on this
target, at this decision. Apply any authored tie-break once (q38).
A later phase can read a committed result. Effects that have already
run cannot depend on it. Preserve attempts, successes and durable
ownership separately. A raw count can lose the winner's identity.
The representation and point of resolution remain open.

Position stays under [Strata's movement authority](STRATA.md#8-position-is-substrate-state-not-an-agent-variable)
(q31).

### 6.5 Transition rules

A rule is the general declared per-tick dynamic: a `phase`, an optional rule `condition`, and
one or more writes to `global`, `agent` or `affordance` variables, a meter included. Reads are
derived from the ASTs; there is no `kind` and no `reads`. Rules may also read `acted("NAME")`,
`interacted("NAME")` and `completed("NAME")` for this step. The declaration is a level family
with a pack default; a level's own `rules` replaces the pack's whole. The field reference and
failure modes are in [rules.md](../config-schemas/rules.md).

The [demonstration rules](../../configs/default_curriculum/rules.yaml)
include passive depletion and conditional cascades. A rule can also
consume `interrupted("NAME")` for an authored refund. For this step's
interaction facts, schedule it at or after
`resolve_affordance_access_and_occupancy`.

**Passive depletion**

```yaml
- id: "energy_base_depletion"
  priority: null
  phase: "tick"
  condition: null
  writes:
    - variable_id: "energy"
      expression: "-0.005"
      composition: "additive_delta"
      condition: null
      clamp: null
      phase: null
      priority: null
      telemetry_label: null
```

Threshold cascade:

```yaml
- id: "low_satiation_hits_energy"
  priority: null
  phase: "after_tick"
  condition: "satiation < 0.2"
  writes:
    - variable_id: "energy"
      expression: "-0.015 * ((0.2 - satiation) / 0.2)"
      composition: "additive_delta"
      condition: null
      clamp: null
      phase: null
      priority: null
      telemetry_label: null
```

A threshold relationship between two meters, as a full declaration:

```yaml
rules:
  version: "1.0"
  rules:
    - id: "low_health_hits_mood"
      priority: null
      phase: "after_tick"
      condition: "health < 0.2"
      writes:
        - variable_id: "mood"
          phase: null
          priority: null
          telemetry_label: null
          expression: "-0.010 * ((0.2 - health) / 0.2)"
          composition: "additive_delta"
          condition: null
          clamp: null
```

Each social example below stands alone. The pack supplies an observation
fact and a recorded action code, with distinct codes for distinct acts.
S1 has no second worker to witness them. To test this step's actual
action instead, a pack declaring a `HELP` action can use
`was_observed and acted("HELP")`. The last two examples express the
same help condition by splitting it across a rule and its write or
putting it all on the rule.

*Illustrative names: declare `public_reputation`, `was_observed` and `chosen_action` on the agent group and `STEAL` as a global code.*

```yaml
rules:
  version: "1.0"
  rules:
    - id: "seen_stealing_damages_reputation"
      priority: null
      phase: "after_effects"
      condition: "was_observed and chosen_action == STEAL"
      writes:
        - variable_id: "public_reputation"
          phase: null
          priority: null
          telemetry_label: "reputation_delta"
          expression: "-0.15"
          composition: "additive_delta"
          condition: null
          clamp: [0.0, 1.0]
```

*Illustrative names: declare `public_reputation` and `chosen_action` on the agent group and `CALL_AMBULANCE` as a global code.*

```yaml
rules:
  version: "1.0"
  rules:
    - id: "ambulance_abuse_social_penalty"
      priority: null
      phase: "after_effects"
      condition: "chosen_action == CALL_AMBULANCE and health >= 0.7 and mood >= 0.8"
      writes:
        - variable_id: "public_reputation"
          phase: null
          priority: null
          telemetry_label: "reputation_delta"
          expression: "-0.10"
          composition: "additive_delta"
          condition: null
          clamp: [0.0, 1.0]
```

*Illustrative names: declare `public_reputation`, `was_observed` and `chosen_action` on the agent group and `HELP` as a global code.*

```yaml
rules:
  version: "1.0"
  rules:
    - id: "observed_help_raises_reputation"
      priority: null
      phase: "after_effects"
      condition: "chosen_action == HELP"
      writes:
        - variable_id: "public_reputation"
          phase: null
          priority: null
          telemetry_label: "reputation_delta"
          condition: "was_observed"
          expression: "0.05"
          composition: "additive_delta"
          clamp: [0.0, 1.0]
```

*Illustrative names: `public_reputation`, `was_observed`, `chosen_action` and `HELP` need declarations. Here `HELP` is a stored code.*

```yaml
rules:
  version: "1.0"
  rules:
    - id: "public_help_increases_reputation"
      priority: null
      phase: "after_effects"
      condition: "was_observed and chosen_action == HELP"
      writes:
        - variable_id: "public_reputation"
          phase: null
          priority: null
          telemetry_label: "reputation_delta"
          expression: "0.05"
          composition: "additive_delta"
          condition: null
          clamp: [0.0, 1.0]
```

The [example test](../../tests/test_townlet/unit/config/test_vfs_doc_transition_rule_examples.py)
supplies illustrative declarations and exercises each rule separately.
Combining these examples can give multiple additive writes to the
same target in the same phase. Put the shared bounds on the variable
and remove the local clamps in that case (§6.3).

Declare priorities, write phases and telemetry labels even when they inherit.
With `null`, a rule uses its declaration index, and a write uses the rule's
phase and adds its own index to the rule's priority. Its diagnostic label is
then `rule_id:variable_id` unless the write supplies text such as
`reputation_delta`. Changing that label leaves behavior and resume identity intact.

An affordance can bind an intermediate value with `let` in its
command list and apply that result where the author chooses.
The separate `modulations` list was removed.

---

## 7. Expressions

One closed, typed language serves variable expressions, action writes,
rules, effect and interaction commands, item spawn predicates, terminals
and drives. It also serves action legality, move functions, final
measures, practice and replay rules and the candidate rule. The
[resolver](../../src/townlet/vfs/namespace.py) checks
names in each context. See [what each expression can read](../config-schemas/expressions.md#what-each-expression-can-read). Use the variable's bare id, `item.<x>` for bound
item state and `tick` for decision time. Some consumers still check
shapes at execution (§2). Domain errors are marked per row so `where`,
`and` and `or` can exclude them. Using a marked value in a live world
raises a located error. See the [expression reference](../config-schemas/expressions.md).

The expression language excludes `eval`, imports and arbitrary
attribute access. A pack can declare its own [functions](../config-schemas/functions.md):
[typed, parameterised VFS compositions](COMPILER.md#compiler-quality)
over the same closed operations. Authors can name a predicate such as
`in_window(phase, start, length, period)` and pass each subject’s data
explicitly. A call cannot acquire extra permissions, draw randomness or
perform a write by concealing it inside a pure predicate.

**Functions that write (built).** [Move functions](DECISIONS.md#move-functions)
need a second kind of function, because a helper can record the asked move
in VFS. Decided on 22 December 2026: such a function lists every
variable it writes, including through its helpers, and the compiler
checks the list. The [change](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-attach-move-functions/design.md#a-function-names-what-it-writes)
says where each kind can be called. A pure function works in any
expression that could contain its body. A writing function works only as a
whole statement in another writing function or as an attached hook, so the
rule above on pure predicates still holds. The
[`movement` declaration](../config-schemas/movement.md) is the one place
that attaches hooks today.

The kit relies on the following expression features.

- **Within-world reductions.** Under S1 the candidate is the world's one agent. The
  predicate can exclude it. A reduction never reads a neighboring world (§10).
- **[Named collections](../config-schemas/expressions.md#named-collections).**
  `count(inbox)` and `count(inbox, ticket)` read the current world's
  occupancy. The compiler checks the group against `holds`. A program can
  test a slot, capacity, membership or location, and iterate the members of
  an agent, affordance or bound item. A terminal can read a derived agent
  member. An expression may use only bindings supplied by its context.
- **Time of day and dates.** The engine supplies an exact signed 64-bit
  `tick`. Authors compose calendars from [ordinary VFS primitives](PRIMITIVES.md#clocks-and-dates)
  and decide how to expose them. A clock library expands to the same
  calculations and should compile to the same efficient work. Current
  `time_in_window` and display paths still depend on a
  [level period](STRATA.md#9-time). This dependency is due for replacement.
  The independent permission for delayed commands must survive.
- **Draws.** [VFS expression draws](../config-schemas/variables.md#random-draws)
  bind to world, episode, tick, site and element. [Command draws](../config-schemas/effects.md#command-draws)
  additionally distinguish operands, bound subjects and invocations.
  Reuse one stored sample to share a draw. A different operand has
  its own identity. The [world randomness contract](../../openspec/specs/world-randomness/spec.md)
  preserves draw position across refused effect admissions and supported
  saves. [Item placement and timing](UAC.md#65-creating-and-replacing-an-object)
  currently share a stream within each world.

**Design still to complete.** Check a [transformed result](../design/authoring-from-primitives.md#a-valid-result-or-a-clear-failure)
against the receiver's type, shape, bounds, vocabulary and absence
rules. Reject a reachable invalid branch at compile time when known.
For a failure that depends on live data, halt with the expression,
origin, inputs, recipient, world, decision and stack. An intentional
replacement is itself subject to these checks.

An editable sparse set uses [`one_of`](../config-schemas/expressions.md#logic-and-masks).
For codes 2, 5 and 1,000,003 a dense integer lookup [used 8,000,032 bytes
per world](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/first-three-repairs.md#an-editable-set-of-sparse-codes), and explicit
comparisons repeated work per code. `one_of` stores each member once,
shared by every world, and finds a code with one search. Name the set in
a [function](../config-schemas/functions.md) to share it between signal
masking and transaction alerts. Mutable collections and relations require
live reads.

---

## 8. Identity, provenance and resume

The compiler derives identity from [VFS products](../../src/townlet/vfs/schema_hashes.py)
and [token contracts](../../src/townlet/universe/token_hashes.py).
Two experiments with identical weights can differ in exposure,
normalisation, observation bindings or transition rules.

| Hash | Covers | Computed by |
| --- | --- | --- |
| `variable_schema_hash` | every registry variable's full declaration (type, scope, shape, lifetime, semantic type, initialiser, bounds, policy, normalisation) and every item-profile variable, in separate namespaces | `compute_variable_schema_hash` |
| `expression_schema_hash` | expression semantics version and the global and agent dependency graphs, independent of evaluation order | `compute_expression_schema_hash` |
| `action_schema_hash` | action ids, enabled masks, checked writes and custom legality, in action-id order | `compute_action_schema_hash` |
| `transition_graph_hash` | the whole lowered transition schedule, phase graph included | [`identity(transition_schedule)`](../../src/townlet/universe/compiler.py) |
| `observation_schema_hash` | compact layout, slot bindings, fixed payloads and published traits. `token_type_schema_hash` covers the payload schemas. | `compute_observation_schema_hash` |
| `token_type_schema_hash` | token payload schemas and vocabularies (required for token-network transfer) | `compute_token_type_schema_hash` |
| `layout_hash` | capacities, slot bindings and compact layout (the flat-network contract) | `compute_token_layout_hash` |
| `vfs_hash` | the five terms variable, observation, action, transition graph, expression | `compute_vfs_hash` |

The [checkpoint gate](../../src/townlet/training/checkpoint_utils.py)
checks the selected `level_name`, format, brain, VFS, interface and
resume families. `groups` participates in resume. The join setting
enters `brain_hash`. The expression semantics version
`consumer-snapshot-v4` distinguishes current reads, parallel branch snapshots, exact
[effect counters](../config-schemas/effects.md#effect-counters) and `agent_id` as a reference from older semantics even when the
expression text is unchanged.
[Compiler identity](COMPILER.md#9-identity-and-hashes) separates those
contracts. On a supported episode-boundary resume, persistent variables
are restored and episode and tick state are freshly initialised.

---

## 9. Variable groups and instancing

**Built.** A group declares a named roster of state
and the maximum number of instances per world. The [group family](../config-schemas/groups.md)
binds that state to an agent, an item type or an affordance. Behaviour is still
declared separately. An agent combines its state with the level's brain and
action set. [AGENTS](AGENTS.md) covers the future binding choices.

**Inventory is a library built from VFS primitives.** An object can exist
without a collection and a reference can exist without ownership.
Membership, attachment, possession and location have different meanings.
A pack can define an inventory, a watchlist or neither. See the
[stack example](PRIMITIVES.md#inventory-as-a-vfs-library).

Three implementation limits matter when assessing that promise.

- The [group validator](../../src/townlet/config/groups_config.py)
  restricts collection members to item references and requires each item
  group to have a matching entry in the item catalogue.
- The [variable schema](../../src/townlet/config/variables_config.py)
  allows stored expressions on global and agent declarations. An item
  can supply state to a command but cannot declare its own computed
  member in the same way.
- The [manager](../../src/townlet/items/manager.py) maintains instance
  lifetimes, per-world type cooldowns and pending spawns outside the
  ordinary authored rule graph. General operations must preserve
  identity, reference cleanup, eligibility and the order of draws.
  Keep physical storage capacity separate from a carrying policy.

### 9.1 Capacity and storage

The compiler derives a [GroupTable](../../src/townlet/universe/dto/group_table.py)
for each level. Group names are unique across all three kinds. The table lists
the agent first, then items in declared group order, then affordances in the
level's affordance order. It records each group's member ids, capacity and identity,
the item rosters, each collection, the selected projection and the pooled arena size.

| Kind | Per-world limit | Row binding |
| --- | --- | --- |
| `agent` | One observed group of capacity 1 | The observer's registry row. Other-agent token capacity is zero. |
| `affordance` | One observed group of capacity 1 per affordance name | A fixed slot. The level determines deployment. |
| `item` | Each group's capacity is between 1 and the size of the pool | A live instance takes one free row in the world's arena until despawn. |

`items.arena_capacity` is the number `N` of live object rows per world.
`items.max_items_in_world` limits ground spawns. Each group also has a
live limit. An item in several collections occupies one row. The
[smoke pack](../../configs/test/items_smoke/items.yaml) declares 13 arena
rows and a ground spawn limit of 10. An author can change the number of
references without resizing the arena.

A [collection](../config-schemas/groups.md#declare-a-collection) is an
ordered set of same-world item references on an agent, affordance
or item. A declaration names the member, lists the groups it can hold and
sets its capacity. For example, `{id: queue, type: collection, holds: [ticket], capacity: 3}`
gives each instance of the group three independent slots. A fixed slot can be
empty. Insertion into a vacant slot leaves all other indices stable.

The [store](../../src/townlet/vfs/collections.py) holds instance ids.
The compiler, cost estimate and runtime use the same owner layout. Each
eligible group can claim at most its declared count of live owners.
Wide, scarce owners can have their own blocks. Narrower groups can share
blocks across the pooled rows. The owner index is rebuilt from saved live
references. Releasing a block clears its contents before the next claim.
Each world advances its own spawn counter. Interleaving the sequences
gives every live object a distinct id in the batch. Spawning in one world
leaves the other worlds' stored references bitwise unchanged.
Despawn clears live collection entries before the arena row is reused.
A stored [raw row number](#33-scopes-and-the-s1-world-axis) can outlive
the object. Membership and placement are independent.
An object can stay on the ground, follow another
object or agent, or have no position. [RUNTIME §11](RUNTIME.md#11-effects-and-items-at-runtime)
describes the lifetime rules.

**Separate storage and observation costs.** In the [four-world example](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md#collection-storage)
one 256-place bag per world, a 512-row pool and three fixed reference
slots needed 2,080 integer cells including owner indices, against
1,052,696 in an earlier layout. A queue of pending requests used the
same layout. This gain concerns collection storage. Each exposed scalar item member still
reserves one observation row per pool slot (§9.2). Adding a member
to a rare group in that example would reserve 512 more rows per
observation even if only one owner can be live.

Inspect `token_spec.census`, compact width and repeated publication,
encoding and replay work. A possible improvement is to bind member rows
by eligible capacity while preserving the join to the live item. Check
presence, hidden rows, slot reuse, transfer and per-step indexing costs
before changing the representation.

### 9.2 Identity and state

An [item token](../config-schemas/items.md) participates in four distinct lookups.

1. **Which group?** If any item group is `observed`, each compact item row
   carries a `context_index`. Its catalog lists observed groups in declaration
   order followed, in a mixed pack, by one shared `*` entry for all
   `interchangeable` groups. With only interchangeable groups there is no
   catalog or selector lane. Presence masks the entire compact row.
2. **Which instance owns this state?** Each exposed item member reserves `N`
   `variable_element` rows. Only a visible instance of that member's group
   publishes a present row. For slot `s` its member's `owner_slot` and the item's
   `item_slot` carry the same float32 `s / N` (q53a). Match present rows in
   the same world. A level [compiles at most 2^20 slots](../../src/townlet/universe/validation/limits.py),
   so adjacent keys differ by at least 2^-20, well above float32 spacing near one. A capacity
   change can still rescale the same slot. A member's learned key is
   shared across all these slots.
3. **Which collection slot, if any?** The item's own `owner_slot`
   and `owner_slot_applicable` describe membership in the one collection
   named by `items.projection`. A null projection omits this information.
   The `carried` flag describes attachment to the agent, directly or
   through another object. Spatial placement determines visibility and
   relative coordinates. Adding a distant object to a watchlist gives
   the observer no additional sight.
4. **Which effect acts on this item?** When the definition permits the
   association and the item is visible, its effect has the same `s / N`
   key in `owner_slot` with `owner_slot_applicable = 1`. A hidden join
   clears both fields. The engine retains the live generation and
   [operator records](../config-schemas/effects.md#subject_disclosure-required)
   distinguish two occupants of a reused row.

A `flat_mlp` expands the item selector to a presence-masked one-hot vector at
the network input. A `token_set` uses it to gather identity and trait vectors.
Under `learned` each catalog entry has its own key, including `*` when present.
Under `none` an item's group signature consists of its traits. A traitless
observed entry and the shared entry are twins. The per-brain rules in §5.1
apply, including the recurrent `history_only` case. An interchangeable group
may still expose state that distinguishes it from another group.

Every `token_set` declares `item_join`. With `coordinates` the encoder receives
the separate rows. With `members` it also adds a value-weighted projection of
each present member to its owner before pooling. A compiled binding selects
the owner by index. Both settings retain the original member tokens and read
both slot coordinates. The [M1 and P3 measurements](../experiments/a44-encoder-join.md)
show binding on trained slots for the tested `members` encoders. Errors on
unseen slots can be large. This is supervised evidence on rollout frames.

The [v3 constraints](../design/token-identity-v3.md#24-items-and-agents) still
apply. Dynamic slots get no per-slot embedding. No identity key includes a slot
index, except that of a [local wall fragment](STRATA.md#74-walls-and-the-structure-token). Presence and table construction use binding metadata. An agent member
can have a group owner in the key model. Today the observer's own members have
`owner_kind: none`. Multiple agents in one world, their lifecycle and their
exposure to one another are not built.

#### Earlier decisions

The 12 December v3 design carried no item group fact on the item row and deferred
item traits. The [16–18 December decisions](DECISIONS.md#item-identity)
supersede that part. The decisions below record the original
scope of instancing. A44 implements q5 and q6. The per-agent terminal setting
in q7 still needs the agent axis.

- **Capacity** ([q6](DECISIONS.md#q6), 12 December 2026). Instance capacity is a maximum fixed at
  compile, which keeps the token layout and checkpoint shapes fixed. Nothing is created at run time
  past it.
- **One mechanism** ([q5](DECISIONS.md#q5), 12 December 2026). Agents, items and affordances share one
  group mechanism, with a brain or without one.
- **Departure** ([q7](DECISIONS.md#q7), 12 December 2026). What happens to an agent instance that
  finishes mid-episode is a required setting per agent group, with no default. The first option built
  is "leaves": presence goes false until the episode ends, and capacity stays fixed. Staying brainless
  and waiting stay on the list as later options. This fixes what presence means in VFS. See
  [EXPERIMENTS](EXPERIMENTS.md) and [AGENTS](AGENTS.md).
- **Objects** ([11 December 2026](DECISIONS.md#primitives-and-value-add)). An object and an object array are primitives. An instance of a group
  is an object; a bounded collection of objects held as state is an object array. Using an object
  array as an inventory (pick up, drop, weight, stacks) is added value for the template layer, not
  VFS (`PRIMITIVES.md`).

The 11 December sketch proposed an `owner: villager_ref` field. The decision
was an object array on the holder ([q11](DECISIONS.md#q11)). A44 implements named collection members (§9.1).
The [21 December clarification](DECISIONS.md#what-belongs-in-a-vfs-library)
resolves the earlier wording about templates. Inventory **is a VFS library**.
Its contents are ordinary VFS declarations. Core provides general objects,
references, collections and operations. Authors define every inventory rule.

### 9.3 Relations between instances

A [directed relationship](../design/variables.md#east-and-west)
can carry state and its own permissions. A debt from East to West
survives a controller change. Zero debt and an absent relation can
be distinct. Test sparse storage and lookup on debts and depot routes.
A sparse store that scans every pair per tick still defeats the purpose.
Specify whether two obligations between the same endpoints share a
record. Bind each endpoint to its intended life. Define what remains
readable after expiry, departure or replacement and how to handle
simultaneous edits or a full store. These details remain open.

> **Proposal (not decided):** a relation is itself a group whose members include two typed
> references (`from: villager_ref`, `to: villager_ref`) and its state (`trust`, `obligation`).
> Capacity bounds the number of relations, rules create and update them, and reductions (§10)
> read them ("mean trust towards me"). This reuses instancing, references, reductions and token
> publication instead of adding dense N×N storage.

---

## 10. Reductions across instances, with filters

Take the average health of every living agent in one world (#117). Under S1 the
[expression](../config-schemas/expressions.md) is `mean_over(health, where: alive, empty: 0.0)`.
When the only agent is dead, the author has chosen to report zero.
Reductions over multiple agents in one world are not built.

### 10.1 Two different reductions

There are two quantities that both get called "group fitness". They must stay separate:

| | In-world reduction | Experiment measure |
| --- | --- | --- |
| Reduces over | the instances of a group **in one world** | worlds, episodes or runs of an experiment |
| Reader | A rule, reward or stop can use the result. An actor needs an exposed reading. | A report or an explicitly selected training control outside simulation |
| Defined by | VFS expressions over world state (this section) | [Experiment measures](EXPERIMENTS.md) using VFS expressions over authorised evidence |
| Leakage rule | must not cross worlds (variables.md's S1 non-goal stays) | may cross worlds by design |
| Needs | Several agents per world, not built | Recorded variables |

Under S1 an in-world mean over living agents returns the sole living
agent’s health or the declared empty result. A batch-wide mean is an
experiment measure. Keep it out of the world's predicates and actor
observations. [Shared learning](RUNTIME.md#3-the-s1-model-and-what-it-means-for-every-structure)
can affect later choices and the learner's novelty contribution.
Selection in a proposed [evolutionary loop](EXPERIMENTS.md) can use the
measure in its own context outside the world.

### 10.2 Primitive and proposed group extension

`sum_over`, `min_over`, `max_over`, `mean_over`, `any_over` and `all_over` take a value,
a Boolean `where:` filter and a required, typed `empty:` fallback. Use them in global
expression variables and in rules targeting globals or affordances. The examples below
extend that surface to groups and include a proposed `count_over`.

**Accepted capability, proposed syntax.** The group extension preserves
a filter over present instances in the current world. The exact spelling,
additional consumers and any specialised count form remain open.

```text
mean_over(villager, health, where: alive, empty: 0.0)        # average health of every living villager
count_over(villager, where: alive)                            # empty is 0 by definition
sum_over(villager, money, where: alive and tiredness < 0.5, empty: 0.0)
max_over(bread, freshness, where: owner == self, empty: 0.0)  # freshest owned loaf
count_over(bag, where: edible) > 0                            # edible member of this collection
```

The proposal would work as follows.

- `where:` runs in each candidate instance's context; `self` names the instance doing the
  reading (when there is one), so "the others" is `where: villager != self`.
- Existing reductions keep their required typed `empty:` result.
  The proposed count example uses zero for no matches.
- Allowed in global expressions, group member expressions, rule writes and conditions,
  terminals and drive terms. A reduction never crosses worlds.
- Its result is a scalar per world (from a global context) or per instance (from a member
  context); the shape checker proves which, as it does for every function today.
- Absent instances (presence false) are never candidates; the filter decides the rest.

The `bag` example proposes selecting a collection on a bound holder.
An owned loaf on a shelf can satisfy the ownership predicate without
being in the bag. A tool in both a bag and a repair list contributes
once to a reduction over that bag. General reductions over members
still need typed access to each selected instance and its fields.

**Filtered reductions come first** ([q27](DECISIONS.md#q27), 12 December 2026). The general
reductions (`*_over` with `where:` and `empty:`, e.g. `mean_over(villager, health, where: alive, empty: 0.0)`)
come first. #117's narrow `sum_agents`, a sum over the agents of one world with no filter, is not
built separately.

The original unfiltered functions in #123 have been removed. The
[migrator](../../scripts/README.md#migrate-020-021-or-030-packs) supplies
`where: true` to preserve their behavior under S1.


---

## 11. Access control with several agents and brains *(target, not built)*

Today's two actors are enough for one agent per world. Once several agents (of one or more
kinds) share a world, and several brains drive them (a brain scoped to all, half, one or a
random set of the agents, or to pairings the user nominates; see [AGENTS](AGENTS.md)), "who can
read whose variables" has to be stated per variable, and the answer has to be in the
declaration, not in engine code.

In the [first shared-world milestone](../roadmap.md#two-workers-in-one-world)
the group has room for two workers and one shared brain. Changing
only the active count must give each actor a distinct view. Apply
presence, spatial eligibility and the observer's permissions before
joining any exposed state to another agent's token. Swapping the
controller must leave those rights unchanged. An absent actor is
excluded from reductions even if its old storage still exists.

An [addressed signal](../design/brains.md#choosing-who-receives-a-signal)
additionally needs a sender, eligible recipients, delivery time and
a rule for absence or expiry. A visible cue, a stored belief and
an operator report each have different readers. A plain variable
alone leaves delivery unspecified.

### 11.1 What has to be distinguishable

| Observer | Example question |
| --- | --- |
| the engine | everything; writes physics |
| this instance (self) | can I see my own `money`? |
| other instances of my group | can I see another villager's `money`? its `public_reputation`? |
| instances of another group | can a villager see a wolf's `hunger`? |
| a brain | can a brain read state of agents it does not drive (for example a centralised critic at training time)? |
| an observer at a distance | can I see another agent's `health` only when it is within vision range? |

### 11.2 Proposed shape

> **Proposal (not decided):** keep the engine as the only *writer* and widen only the *reader*
> and *exposure* vocabulary, relative to the observing instance:
>
> - `readable_by` / `exposed_to` take `engine`, `self`, `others` (other instances of the same
>   group) and `group:<name>` (instances of another group). `self` is
>   meaningful for a participant's own state.
> - Exposure to `others` publishes the value for the other instance, joined to its `agent`
>   token row by the key that §9.2 calls for (the `agent` payload has no value lanes today), under
>   the stratum's visibility rule, so "visible only within range" is the existing partial-vision
>   mechanism, not a new one.
> - A **brain** sees exactly what its agents observe, one observation per agent. Any read
>   beyond that (a centralised critic, a team-level value function) is a declared brain
>   privilege in [BAC](BAC.md), never an implicit one.
> - Writes to another instance's variables go only through declared mechanics that name the
>   target (a rule or command whose write target is a typed reference such as
>   `target: villager_ref`); a policy never writes, and there is no `writable_by: [agent]`.

**Unresolved cases.** A global clock, shared offer or unplaced object
has no unique observing self. Specify eligible readers directly for
these facts. An object's owner, a list containing it and a controller
are independent of that permission. When extending an S1 experiment,
identify the intended readers of each existing grant. Diagnose an
ambiguous grant before it can widen or remove access.

Three points are decided (12 December 2026):

- **Privileged reads** ([q64](DECISIONS.md#q64)), such as centralised training or a shared team critic,
  are allowed for training only, declared per brain, never when acting. They are not needed while
  cooperation uses a shared team reward (q40), so they come with a learner beyond DQN.
- **Competing brains** ([q65](DECISIONS.md#q65)) get no access boundary of their own. Access stays per
  variable and per observer instance, and brains act only through agents.
- **A richer actor set** ([q66](DECISIONS.md#q66)) is built with several agents per world, not before.
  Under S1 every new reader would be unobservable.

---

<a id="12-known-gaps-and-open-questions"></a>

## 12. Known gaps

The [later amendments](DECISIONS.md#later-amendments) record the
decisions behind these points.

- **Shared worlds.** Preserve isolation between worlds while adding
  per-instance presence, observer-specific publication, group
  reductions and one reusable outcome per contested request (§§6, 10–11).
- **Definitions and masks.** Preserve an input's meaning when it is
  withheld or transformed. A fixed set of codes has exact membership
  (§7). Named expressions share equivalent work.
- **Relations and collections.** Check filtered questions such as
  total carried mass before insertion with expiry and transfer in
  play. General filtered collection reductions remain pending. Assess
  the costs of sparse relations and dense member observations (§9)
  separately from the collection store.
- **Generality.** An ordinary library must have no privileged operations.
  Apply the [primitive test](PRIMITIVES.md#2-what-a-primitive-is) to
  inefficient compositions and specialised clock dependencies.
- **Settled points.** Engine write permissions (q24), refusal of inert
  fields (q25), raw thresholds (q26) and exposure per experiment (q29)
  are settled. The [default curriculum](../../configs/default_curriculum/)
  declares rules but its empty effect and item catalogs cannot exercise
  expiry, membership or subject disclosure. Use the relevant
  [object scenarios](../../openspec/specs/object-references/spec.md)
  when reviewing those changes.

---

## 13. Where things live

| Concern | Code | Authoring contract |
| --- | --- | --- |
| Declaration DTO and validation | `config/variables_config.py`, `vfs/access_policy.py`, `vfs/schema.py` | [variables.md](../config-schemas/variables.md) |
| Variable compile and item spawn predicates | `universe/compilers/vfs.py` | |
| Expression check and shape proof | `universe/compilers/expressions.py`, `world/expression/` | [expressions.md](../config-schemas/expressions.md) |
| Reference resolution | `vfs/namespace.py`, `world/expression/references.py` | variables.md "One spelling per reference" |
| Store and access checks | `vfs/registry.py` | |
| Derived variables | `vfs/profiles.py`, `vfs/evaluator.py`, `vfs/history.py`, `vfs/random_draws.py` | |
| Transition compile and run | `vfs/vtc.py`, `vfs/vtc_kernels.py`, `vfs/transition_graph.py`, `vfs/transition_schedule.py` | [rules.md](../config-schemas/rules.md), [terminals.md](../config-schemas/terminals.md) (`bars.md` went with the family, #121) |
| Static write authorisation | `universe/validation/static_access.py` | |
| Authored functions and movement | `vfs/functions.py`, `vfs/movement.py` | [functions.md](../config-schemas/functions.md), [movement.md](../config-schemas/movement.md) |
| Collections | `vfs/collections.py`, `vfs/collection_reads.py` | [groups.md](../config-schemas/groups.md) |
| Token spec and publishers | `universe/dto/token_spec.py`, `universe/token_hashes.py`, `environment/token_publishers.py`, `environment/observation_encoder.py` | |
| Identity | `vfs/schema_hashes.py`, `universe/compiler.py`, `training/checkpoint_utils.py` | |
| Where the engine calls VFS | `environment/vectorized_env.py` (`_run_vtc_transition_phases`, `_commit_vtc_transition_state`, `_evaluate_vfs_profiles`) | [RUNTIME](RUNTIME.md) |

Examples include [agent members](../../configs/default_curriculum/groups.yaml),
[an exposed time reading](../../configs/default_curriculum/variables.yaml),
[hidden and exposed state](../../configs/static_epistemic_access/groups.yaml),
[item rosters](../../configs/test/items_smoke/groups.yaml) and
[an aspatial world](../../configs/aspatial_test/).
