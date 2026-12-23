# Universe as Code (UAC)

[Decisions](DECISIONS.md#later-amendments)
· [Authoring reference](../config-schemas/declarations.md) · [Project status](../../README.md#project-status)

A shift can add 10 to a worker's balance, pay the brain 2 and leave the
episode running. An observer can count successful shifts without judging
the worker. These are separate declarations. [UAC defines the world](../design/worlds.md#decisions-from-the-walkthrough),
including the rules, facts and stops. [BAC](BAC.md) owns the brain's
reward. [Experiments](EXPERIMENTS.md) owns measurement and comparison.
[VFS](VFS.md) provides the common expression language.

## Status at a glance

| Capability | Implementation | Evidence |
| --- | --- | --- |
| Named groups, typed state, access, bounds and lifetime | One agent per world, deployed affordances and pooled items | [Groups](../config-schemas/groups.md), [VFS §9](VFS.md#9-variable-groups-and-instancing) |
| Custom actions and transition rules | Ordered commands and simultaneous phase writes | [Actions](../config-schemas/enabled_actions.md), [rules](../config-schemas/rules.md) |
| Affordances | One resolved offer per attempt, elapsed work, interruption and restart | [Interaction selection](../config-schemas/affordances.md#interaction-selection) |
| Facts and stops | Every matching fact, first qualifying stop, no compulsory verdict | [Events and stops](../config-schemas/terminals.md) |
| Reward and measures | Effective brain binds a drive, level can select a progress measure | [Drive](../config-schemas/drive.md), [measures](../config-schemas/measures.md) |
| Effects and items | Effect duration expressions, fixed item timers, subject disclosure, selection and collections | [Effects](../config-schemas/effects.md), [items](../config-schemas/items.md) |
| Author feedback | Static warnings at compile and trainer preflight, sampled behaviour in `check` | [Compiler](COMPILER.md), §10 |
| Multiple agents in one world | Not built. This is the [next milestone](../roadmap.md#two-workers-in-one-world). | [Agent design](AGENTS.md), §7 |
| General templates, starters and dynamic observation gates | Design work | [Primitives](PRIMITIVES.md), §11.1 |

---

## 1. What UAC is

### 1.1 The define tier: "the physics of the world"

A Hamlet pack defines a world's initial state, rules, actions and
interaction targets. The [settings tiers](EXPERIMENTS.md#5-settings-tiers-and-no-hidden-defaults)
distinguish the experiment definition from operator and user controls.
Which component owns a program and which fields an author can adjust
during training are separate questions. The [curriculum design](CAC.md)
retains its own compilation and record. A reward term list can be fixed
throughout a run while remaining a property of the brain's payment
program. Two drives can therefore describe different incentives in the
same physical world.

**Accepted VFS extension.** UAC defines the operation and who may
attempt it. [VFS](VFS.md#experiment-values) supplies the values it uses.
For a job, a pack can set a fixed number of places, read a worker's
current eligibility, capture the rate on acceptance and calculate pay
from the recorded work on completion. Changing tomorrow's rate leaves
the existing agreement intact in this example. The runtime enforces
capacity, keeps the agreement bound to the right worker and settles it
once. The sections below distinguish this design from the current fields.

The [walkthrough decisions](../design/worlds.md#decisions-from-the-walkthrough)
separate world facts and stopping from payment and measurement. The selected
brain binds a drive. Measures express the author's questions. The fact and
stop declarations, drive program and learner settings all gate exact resume.
Reporting measures may change independently. A selected progress measure
also identifies a learning input.

### 1.2 Where UAC sits among the pillars

| Pillar | Question it answers | Authored in | Document |
| --- | --- | --- | --- |
| Strata | Where can things be? Substrate family, rank, metric, movement; each level's arena | `stratum`, `arena`, [`movement`](../config-schemas/movement.md) | `STRATA.md` |
| UAC | What exists, what changes and which events stop an episode? | Groups, variables, actions, affordances, rules, effects, items, terminals and level settings | this document |
| BAC | How does a brain act, receive payment and learn? | `brain`, `drive`, `learner` | [BAC](BAC.md) |
| VFS | How are values defined, changed and shown to each reader? | Typed declarations and expressions across families | [VFS](VFS.md) |
| CAC | What is practised next and when does it change? | [`practice`](../config-schemas/practice.md), [`candidate`](../config-schemas/candidate.md) | [CAC](CAC.md) |
| Compiler | Which declarations are valid and what do they mean together? | A frozen `CompiledUniverse` with an effective contract per level | [Compiler](COMPILER.md) |

The [runtime](RUNTIME.md) executes the compiled declarations. A
[viewer](VISUALISATION.md) can show extra information to an operator.
Its display settings confer no additional inputs on the acting policy.

### 1.3 No built-in survival

The engine has no notion of survival, death, health or money. Survival is the content of the
demonstration pack `configs/default_curriculum`, written through the same door as any other pack
(README; `docs/vision.md`, "The judge of success"). [Transaction alerts](../../examples/transaction-alerts/)
uses an aspatial stream with payments, no events, no authored ending and
no measures. The time limit cuts the stream after 32 decisions.

A level selects a directed [progress measure](../config-schemas/measures.md#measure-progress)
or explicit `null`. Adaptive RND consumes only selected readings. A
descriptive measure may have no direction. The curriculum, evaluator and
TensorBoard report the [declared results](../config-schemas/evaluation.md#episode-results)
alongside the duration and actual closure reason.

### 1.4 Agents, affordances and items as variable groups

**An agent is an instanced variable group, a bound brain and an action set.**
The [groups family](../config-schemas/groups.md) declares the agent, item
types and affordances. Each group has a unique name, kind, capacity,
identity setting and member roster. A world holds one agent, a static row
for each affordance and a pool of item rows. Each live item uses one row.
[VFS §9](VFS.md#9-variable-groups-and-instancing) explains the limits.

A batch currently contains independent single-agent worlds (S1).
[AGENTS](AGENTS.md) owns the path to several agents in one world
and explicit brain bindings (§7).

---

## 2. The authoring test UAC must pass

A high-school student's experiment is the yardstick: declare an agent with health, money and
tiredness, then give it a job and a bed. A student who can write that, train it and see what the
agent learned, without Python, is the user UAC is built for. [The original audit](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/experiments/reference-experiments-audit-2026-12-11.md) sketches it beside a
Stellaris-like experiment and the `zyjkl` experiment.

How the example maps onto today's surfaces:

| The student says | Today's UAC spelling | Friction today |
| --- | --- | --- |
| "an agent" | Declare one observed group of kind `agent` with capacity 1. | Several agents in one world need A45. |
| "health, money, tiredness" | Three bounded members of that group, with rules for changes each tick. | Each variable needs its state and access policy, plus normalisation when exposed (§4.1). |
| "a job" | An affordance whose `on_start` interaction writes `money`, with its price on `tiredness` as a `requires` conjunct and a leading command (since #121) | A spatial level must also place it in the arena |
| "a bed" | An affordance that writes `tiredness` down | An `available_when` conjunct such as `time_in_window(tick, 9, 17)` uses the level's `day_length` (q32). |
| what they are measuring | `measures` | The level can select a progress measure (§1.3) |
| what "done" means | `terminals` (for example `health <= 0.0` as a named stop) | None |

Start with the [editable one-worker pack](../../examples/schoolyard/).
A change to the wage can affect the balance while leaving the brain's
declared reward and the reporting question alone. Compare a second
[worker in the same world](../design/schoolyard.md#one-worker-then-two)
with an increase to `run.identity.worlds`. Only the latter is currently
supported. Independent worlds cannot compete for the same job.

The budget for this (set 11 December 2026) is 20 minutes to write out a config and send it, with zero
setup. The [original sketch](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/experiments/reference-experiments-audit-2026-12-11.md#1-schoolyard) took 16 files and about 159 lines,
most of them brain, learner, evaluation and run rather than world. Templates (`PRIMITIVES.md` §4)
and starters (`EXPERIMENTS.md` §5.3) are the proposed way down to that budget.
The estimate describes a historical sketch. For a timed trial record
the author's experience, guide, supplied starter and editable files.
Distinguish writing the pack from training and interpreting a policy.

**The shorter on-ramp (target, not built)** ([q17](DECISIONS.md#q17), 12 December 2026) will take two
forms. A pack selects a named, versioned starter in one line, which the compiler expands, records in the artifact and
shows in `inspect`. A command also writes the starter's full files into the pack for a student to
see and edit. Both keep the rule against hidden defaults: the settings a beginner does not write
come from a named, visible tier, not from code.

**The written acceptance test** will be the Schoolyard experiment, once it is a reference pack
compiled in CI ([q22](DECISIONS.md#q22)).

---

## 3. Pack anatomy and declaration discovery (built)

[Declaration contract 9.0.0](../config-schemas/declarations.md#scope-and-discovery)
uses wrapper keys to select schemas and `levels/<id>/` to select a
level. Discovery reads lower-case `.yaml` and `.yml` files recursively
outside dot paths. One file can carry several documents or wrappers.
[FAMILIES](../../src/townlet/universe/families.py) defines scope,
cardinality, merge rules and identity. A duplicate names both origins.

Keep list order within each declaration. When several fragments
contribute to one ordered list in the same scope, declare
[`fragment_order`](../config-schemas/declarations.md#identity-fragments-and-order)
on each. Renaming a file preserves the priority of Job over Bed.
Changing their declared order can change which one runs.

- **Pack only.** `experiment`, `stratum`, `groups`, `actions`, `variables`,
  `items`, `effects`, [`functions`](../config-schemas/functions.md), `action_labels`, `presentation` and `evaluation_worlds`.
- **Level with an optional pack default.** `affordances`, [`movement`](../config-schemas/movement.md), `rules`, `terminals`,
  `drive`, `arena`, `learner`, `evaluation`, `measures`,
  [`practice`](../config-schemas/practice.md), [`candidate`](../config-schemas/candidate.md) and `items_appearance`.
  A level declaration replaces the corresponding pack declaration in full.
- **Brain.** A level can supply its own `brain` or inherit one. The artifact records a pack baseline when declared.
- **Level only:** `level` and `run`.

Required families are checked after discovery and merge: a required declaration, not a required
file. The conventional layout, as `configs/default_curriculum` uses it:

```
configs/<pack>/
├── experiment.yaml     # experiment:  pack identity and metadata
├── stratum.yaml        # stratum:     substrate family, rank, metric, movement
├── functions.yaml      # functions:   the pack's own named calculations (optional)
├── movement.yaml       # movement:    which function decides each action's move (with space only)
├── groups.yaml         # agent, item and affordance groups and their member variables
├── variables.yaml      # world variables
├── actions.yaml        # actions:     the custom action vocabulary
├── brain.yaml          # brain:       encoder, memory and head (BAC)
├── items.yaml          # items:       item catalog (optional)
├── effects.yaml        # effects:     effect catalog (optional)
├── presentation.yaml   # presentation: how the viewer shows variables, its critical cue (optional)
├── arena.yaml, affordances.yaml, rules.yaml, terminals.yaml, drive.yaml, learner.yaml, evaluation.yaml
│                       # pack defaults, plus evaluation_worlds in evaluation.yaml
└── levels/<level>/
    ├── level.yaml      # enabled actions and affordances, vision, clock, step cap
    ├── run.yaml        # seed, world count, episodes, checkpoint interval, recording
    └── ...             # any level family this level replaces (arena, drive, rules, terminals, ...)
```

**Built (q46, q62).** Each level supplies its own [`level:` declaration](../config-schemas/declarations.md#level-settings).
Its vision and clock fields are defines. The compiler refuses the old `curriculum:` wrapper.
What changes during training is declared separately, in an optional [`practice`](../config-schemas/practice.md)
plan. A pack plan applies to every level without its own.

In the [extended constant design](COMPILER.md#constants-and-level-overrides),
a level can override a constant for a product that already has level
scope. For example, one level can change the number of places offered
by a job. If the same count sizes a shared collection of reservations,
that collection needs explicit level specialisation. The compiler reports
the resulting layout and identity changes before launch.

`learner` is a family of its own. See the [declaration reference](../config-schemas/declarations.md)
for scopes and [group authoring](../config-schemas/groups.md) for the division
between state, behaviour and appearance.

---

## 4. The world-rules surfaces (built)

### 4.1 Variables

World variables go in `variables.declarations`. Declare agent, item and
affordance variables in the owning group's `members`. The location determines
the scope. Each declaration provides an id, type, lifetime, access policy,
bounds, initial value or initialiser and expression. For stored state write
`expression: null`. Only exposed variables declare `semantic_type` and
`normalization`. See the [variable contract](../config-schemas/variables.md)
and [VFS](VFS.md).

The [static policy](VFS.md#4-access-control-and-exposure) requires
engine read access. A variable may also grant agent reads. Publishing
to the policy requires both a read grant and exposure. Engine writes
require `writable_by: [engine]` even for a price, rate or scheduled
effect (q24). A command cannot overwrite a derived expression.

### 4.2 Meters are bounded variables (#119)

A meter is a bounded `agent` scalar. The [demonstration rules](../../configs/default_curriculum/rules.yaml)
express depletion and recovery. A second rule can compare a raw value
with a threshold or call `fraction(x)` for a relative threshold (q26).
The author can name a condition, make it a stop or leave it out.
Publishing the meter is optional (q28). The compiler rejects `bars`.
The [viewer cue](../config-schemas/presentation.md) is a separate choice.

### 4.3 Expressions

Every expression in a pack (variable definitions, `when` and `available_when`, `requires`, rule
conditions and writes, terminals, drive terms, item spawn predicates, effect and interaction
commands) is one closed, typed language, checked at compile in the read context of the site
that uses it. The [checker](../../src/townlet/world/expression/checked.py)
reports unknown names, retired spellings (`bar.x`, `vfs.x`), incompatible
types, provable shape mismatches and unavailable inputs at their source.
Some shape checks still run when a command executes.

At run time, evaluation is eager and per world. An invalid operation (log of a non-positive
number, an out-of-range index, an overflow, a non-finite float) marks only its own world's lane;
the site raises `ExpressionDomainError`, naming the site and the worlds, only if a marked value
is selected and used in a live world ([source](../../src/townlet/world/expression/domain.py)). In a drive term the same
fault is [`NonFiniteRewardError`](../../src/townlet/environment/reward_ledger.py) naming the term. `where`,
`if`, `and` and `or` can guard a lane away. Reference: `docs/config-schemas/expressions.md`
("World axis").

A pack can name a calculation in [`functions`](../config-schemas/functions.md) and call it
from any of these expressions. A function that writes never appears in one. It runs where a
declaration attaches it.

Authors build time of day and dates from [VFS primitives](PRIMITIVES.md#clocks-and-dates).
A library can package the same definitions. Current `time_in_window`
and display consumers still use a [level period](STRATA.md#9-time)
(q32). This coupling is specific to those consumers. Elapsed work and
an authored clock can run without it.

The [expression language](../config-schemas/expressions.md) includes
filtered `*_over` reductions within a world, `perlin_noise` and
[collection reads](../config-schemas/expressions.md#named-collections)
where the owner is in scope.

### 4.4 Actions and legality

Read `level.action_metadata` for the compiled order. Movement precedes
`INTERACT`, then custom actions and item actions follow in authored
order. [Enabled actions](../config-schemas/enabled_actions.md) controls
the level's subset. A custom action declares `when`, `source_affordance`,
`commands` and `writes`. An illegal choice cannot apply its updates.

The entry mask uses current geometry and declared gates. Keep it distinct
from the mask after the transition. The compiler refuses a statically
dead level. At runtime a live state with no legal action raises
`NoLegalActionError`. Hamlet supplies no automatic `WAIT`.

In a pack with space, [`movement`](../config-schemas/movement.md) attaches one
[move function](STRATA.md#61-move-functions) to every action, including `INTERACT` and `WAIT`.
The function takes the action's own move and decides the one to request. A second, optional
function reacts to the result. Strata resolves the request against edges and walls.

### 4.5 Rules and named phases

`rules` is the general declarative dynamic: a rule has an `id`, a `phase`, an optional
`condition`, and one or more writes to `global`, `agent` or `affordance` variables, meters
included. What a rule reads is derived from its expressions; there is nothing to annotate. The
family is optional, level scope with a pack default, and a resume gate (`rules_hash`, computed
over the lowered rule program by [`_resolved_rule_identity`](../../src/townlet/universe/families.py)).

The phase graph is closed: `before_movement`, `after_movement`,
`resolve_affordance_access_and_occupancy`, `after_access`, `advance_interaction_progress`,
`after_interactions`, `after_completions`, `tick`, `after_tick`, `after_effects`,
`clamp_and_validate` ([`DEFAULT_TRANSITION_PHASES`](../../src/townlet/vfs/transition_graph.py)). Action writes are admitted only up to
`after_completions`; a write to a bounded variable must run at `clamp_and_validate` or earlier;
an unknown phase is refused. All action writes and rules in a phase
use the [same snapshot](VFS.md#62-the-phase-graph-and-the-order-of-a-step)
and commit together. Each later phase sees the earlier commit.
A sequential command list sees its own earlier mutations. A custom
action's `before_movement` writes commit **before** its command list.
The list commits before `after_movement`. See the [execution order](../../src/townlet/environment/vectorized_env.py) (`_run_action_phases`)
and [action schema](../../src/townlet/config/actions_config.py).
The [named expression contract](../../openspec/specs/vfs-expression-evaluation/spec.md)
preserves that distinction for reusable formulas and stored answers.

### 4.6 Affordances

A group declares each offer's state. The level selects behaviour and
deployment. A spatial arena places each deployed offer. The
[interaction contract](../../openspec/specs/interaction-resolution/spec.md)
separates three questions.

1. **Can the actor try?** A reachable deployed offer passing
   `available_when` on entry can enable `INTERACT`. A rule can charge
   for the attempt with `acted("INTERACT")`.
2. **Which offer ran?** After movement and the preceding rules, check
   reach and `requires` in the current state. Reuse the entry value of
   `available_when`. If a rule closes Job after entry, Job can still run
   when reachable and eligible. An offer closed on entry cannot become
   eligible this way. Take the first qualifying offer in declaration
   order. If Job fails, Bed may still run. If both fail the record has an
   attempt with no resolved offer. Use `interacted("Job")` for success at Job.
3. **Did work finish?** An instant interaction runs `on_start`. For
   elapsed work, successful consecutive attempts run `on_start` once,
   `per_tick` on every successful tick and `on_completion` on the last.
   The [interaction hooks](../../src/townlet/environment/affordance_engine.py)
   commit together before phase 2. A break clears progress.
   The author decides whether `interrupted("Job")`
   refunds a deposit and `completed("Job")` earns a payment. The
   [restart example](../config-schemas/affordances.md#restarting-a-three-tick-interaction)
   needs no calendar.

**Reporting.** Since 22 December 2026 the training summary
[counts completion events](../../openspec/specs/interaction-reporting/spec.md)
on the resolved subject. Two interrupted two-tick attempts at a
three-tick job read as four ticks, two interruptions and no completion.

The [step record](../config-schemas/affordances.md#interaction-selection)
identifies the attempted action, resolved subject, elapsed work, completion
and any interrupted offer. A price uses a predicate and command. A window
uses availability. The old cost and opening-hour fields are refused.

**Current limits.** Declaration order lets the world choose between
offers. The policy cannot name a different eligible offer through
`INTERACT`. The [progress program](../../src/townlet/vfs/vtc.py) adds
one tick at the same offer and position and compares the result with
`duration_ticks`. [VFS expressions](../config-schemas/expressions.md#affordance)
can read an unfinished fraction and step events. The step record also
has an exact elapsed count.

**Accepted design (q13).** Keep the commitment and exactly-once
settlement as general operations. An author can bind the participant,
intended target, elapsed ticks, work done, location changes and interruption
reason. VFS rules decide when to advance, pause, finish, refund or release
a claim. A repair could progress while the mechanic moves with a vehicle.
A shift could pause for a handover. Neither needs another interaction mode.
Keep first-eligible resolution expressible alongside
[choosing an operation and target in one decision](../design/schoolyard.md#choosing-a-target-in-one-decision).
The encoding of that choice is still open. Compare the cost of scoring
eligible targets with generating an action for each slot.

<a id="47-terminals-the-only-ending-fact"></a>

### 4.7 Facts and stopping

[Events and stops](../config-schemas/terminals.md) share the state
after expiry and profile evaluation, before scheduled replacement.
Payment and final samples follow replacement. They can reuse the
recorded matches. See the [reader timeline](VFS.md#62-the-phase-graph-and-the-order-of-a-step).
The compiler checks all
named `conditions` and binds their IDs to the ordered `stops` list.
The world evaluates each predicate once and retains all matches. The
first matching stop wins even on the final allowed tick. Both lists may
be empty. A report-only fact can remain true over many responses.

The step receipt includes world, episode sequence, local actor, decision
tick, successor tick, matches and the selected stop. Reuse `event.id`,
`rose.id` or `selected.id` in a drive or a final measure. The previous
event reading starts false. A first-transition match counts as a rise
even if the condition was true at reset. [Variable history](../design/variables.md#one-event-with-several-readers)
starts with the reset value. When consumers must agree, give them the
same committed occurrence. For randomness, sample into a variable at
the intended phase and share that reading.

An authored stop sets `done` and prevents bootstrapping. A time cap
preserves the real successor observation and legal mask. External cuts
and failed work cannot supply an outcome sample. Neither the selection
of a stop nor a long duration implies a judgement.

See the [closure scenarios](../../openspec/specs/world-endings/spec.md)
for a recorded event that never stops play and simultaneous events with
two eligible stops. The current local actor is always 0. The extended
design retains the participant even when its controller changes (§7).

<a id="48-drive-dac-is-a-uac-surface"></a>

### 4.8 Payment at the brain boundary

[BAC](BAC.md) binds `brain.reward` to the effective `drive.id` at compile
time and checks the program again on reload. UAC supplies committed state
and facts. Ordinary terms and novelty independently choose every live
transition or continuing play. A terminal term requires its named stop
to win. A stop requires no payment. Potential terms use the learner's
discount and zero the successor potential only on an authored terminal.

The [drive](../config-schemas/drive.md) delivers a VFS expression over
the realised extrinsic, intrinsic and shaping components and their
combined subtotal. Adjustment, composition rounding and the learner's
target transformation remain separate.

A drive can read a [filtered reduction](../config-schemas/variables.md#agent-reductions)
through a named global expression. For example,
`mean_over(health, where: health > 0.0, empty: 0.0)` selects positive
health in the current world. Under S1 the sole agent is included or
excluded. [Experiment measures](EXPERIMENTS.md#3-measures) can
aggregate across worlds outside the simulation.

---

## 5. Effects

### 5.1 What is built

An effect is a timed behaviour attached to a scope entity. The pack-scope `effects` catalog
declares each effect's `id`, `scope` (`global`, `agent`, `item` or `affordance`), `duration`,
`reapply_policy` (`stack`, `renew`, `merge`, `replace`), `observable`,
[`subject_disclosure`](../config-schemas/effects.md#subject_disclosure-required)
and four command pipelines. These are `on_spawn`, `on_tick`, `on_despawn`
(natural expiry) and `on_interrupt` (replacement, merging or explicit
interruption). A nonempty catalog declares
[`max_active_effects`](../config-schemas/effects.md) for all four scopes.
All effect IDs on one target share its capacity, including hidden effects.
An empty catalog omits the map.

Custom actions, affordance interactions, item programs and effect hooks
share the [command language](../../src/townlet/effects/sites.py).
It includes `modify`/`value`, [`let`](../config-schemas/effects.md#let-command), `spawn_effect`,
[`interrupt_effect`](../config-schemas/effects.md#interrupt_effect-command),
`spawn_item`, `remove_item`, the [collection and placement
commands](../config-schemas/effects.md#collection-and-placement-commands) (`insert`, `discard`, `attach`, `place` and `unplace`),
`if`/`then`/`else`, `switch`/`cases`/`default`, `for_each`/`do`, `parallel`, `delay`/`do` and
[`sample`](../config-schemas/effects.md#sample-command). The [compiler](../../src/townlet/effects/compiler.py) checks
the expression operands (§4.3) and lowers the command lists. The [runtime](RUNTIME.md)
executes due delayed work and effects after `after_tick`, drains zero-delay
work and commits before `after_effects`. Effects tick by scope, in the order
`global`, `agent`, `item`, `affordance`. Within a scope, a world's effects
tick [oldest first](../config-schemas/effects.md#tick-order), whether they
share a target or not. Scheduled commands use the
[delay permission](STRATA.md#9-time) independently of a level period.
A spawn needing an extra slot on a full target is refused in that world
and reported in the step. A denied admission rolls back its changes and
random draw positions. [Subject disclosure](../config-schemas/effects.md#subject_disclosure-required)
controls whether an observable effect identifies its visible subject.

#### Independent branches

**Approved.** Each branch of `parallel` reads the state at group entry.
Given x = 0, setting x to 1 and copying x into y yields x = 1, y = 0
in either order. Inside a branch, an ordered list and its immediate
hooks see their own prior changes. Nested groups take a fresh snapshot
at their own entry. Ordinary lists remain sequential.

Reject overlapping writes, including indirect effects, unless the
author explicitly resolves them in VFS. For example, compute two bids
in independent branches and use one authored selection and write after
the group. No implicit winner may depend on branch traversal. A delay
reads its ticks at enqueue. Its body runs separately at delivery, even
for zero ticks. See the [command reference](../config-schemas/effects.md#independent-branches).

The [branch analysis](../../src/townlet/effects/parallel.py) follows
immediate lifecycle calls, including possible reapplication hooks. It
refuses shared mutations and structural dependencies it cannot isolate,
such as competing admissions that use one allocator. The
[executor](../../src/townlet/effects/branch_reads.py) saves a prior
value on first write only where another branch can read it. Nested
hooks inherit these reads. Ordered delivery starts a new read context.
See [the original failure cases](../design/worlds.md#follow-a-temporary-effect).

[Effect duration](../config-schemas/effects.md#duration) accepts a positive
integer tick count or an expression. An admitted spawn evaluates the expression once in
the target's world, using the incoming intensity, before any hook runs. A renewal samples
again and resets both total and remaining ticks. A merge keeps the running timer.
Explicit interruption selects the oldest, newest or all matching instances
on a single subject. It releases the selection before running hooks in creation
order. Independently scheduled work has its own lifetime. A live item binding
includes the generation, even after the queue has released a batch for execution.
When a catalog contains an expression, each compact effect row carries the instance's
encoded total. The layout hash includes this extra field. The network reads the same
duration feature as for a literal, and catalogs of literals retain their compact layout.

<a id="52-parses-but-inert"></a>

### 5.2 Bindings and budgets

The old `as:` binder was removed. `for_each: active_effects` is refused.
`for_each: all_agents` visits this world's one agent. A loop over an
`agent_ref` visits the agent it names, or nobody when it is null. The
compiler refuses a number as an agent source. An effect can
address a named affordance collection but cannot read an affordance
variable directly. A target use for [typed reads](../design/variables.md#what-a-consumer-needs)
is an effect reading the deadline on the machine it affects.

**Budget checks.** A zero limit is valid for a scope with no spawn.
The compiler rejects a declared spawn into that scope with
`EFFECT-SPAWN-CAPACITY`. The observation reserves the sum of each
scope's per-target budget times its target capacity. Above 64 slots
per world the compiler warns. The [resource contract](../../openspec/specs/world-capacity/spec.md)
allows larger experiments within the actual batched publication budget.

### 5.3 Meter writes and bounds (rechecked after #119)

Prices, rates and cascades follow the [same write permissions](VFS.md#43-engine-dynamics-and-the-write-check)
as other state changes. Sequential commands may read earlier changes
within a list. The [effects commit](../../src/townlet/environment/vectorized_env.py)
applies bounds to [registry and item rows](../../src/townlet/vfs/registry.py)
in the affected worlds before `after_effects`. The runtime also clamps
item state after `clamp_and_validate`.

### 5.4 Exercise

The default curriculum has an empty catalog. Use
[effects_smoke](../../configs/test/effects_smoke/) to exercise effects and
[items_smoke](../../configs/test/items_smoke/) for object interaction.
Check admission, reapplication, interruption and expiry separately.
The [live subject scenarios](../../openspec/specs/object-references/spec.md)
include replacing an expired item while work is pending. The replacement
must inherit neither the old effect nor the delayed write.

### 5.5 Values at request and delivery

The current [command schema](../../src/townlet/config/effects_config.py)
takes literals for spawn intensity and item quantity. Selecting an
affordance for an effect requires an integer row expression in level
order. A [delay](../config-schemas/effects.md#delayed-work) takes an
expression and retains entity bindings. A command's local `let` ends
with its list. Effect hooks read elapsed and remaining ticks as
[exact integers](../../openspec/specs/effect-time-readings/spec.md),
so 16,777,216 and 16,777,217 stay distinct. Reordering offers can also change which one an integer
row selects. The first eligible offer and the intended recipient of
an effect are separate decisions.

**Target.** Use checked VFS operands for duration, intensity
and quantity. Check finite strength and positive integer counts and
durations when their values become known. Keep elapsed and remaining
ticks exact. Bind a named subject by identity across level reorderings.
An author can also explicitly select by position. Return the admission
or reapplication outcome and reason so the author can decide what to
charge or combine. A technical slot budget sets a ceiling on that policy.

For example, a message can carry the price quoted when sent and read
the recipient's eligibility when delivered. A pending event needs a
typed handle for cancellation independent of any active effect. Preserve
the due tick, ordering, captured values and instance identities across
any supported save boundary. An object that later occupies the same
slot cannot become the recipient by accident.

---

## 6. Items

An item is an object the author can refer to. [VFS groups](VFS.md#9-variable-groups-and-instancing)
supply identity, state and references. The current item subsystem also
controls behaviours that belong in VFS. Sections 6.1–6.3 describe the
shipping interface. Sections 6.4 and 6.5 set the design boundary.

### 6.1 What is built

Every item group has a matching `items.item_types` entry with the same id.
The group declares state, capacity and identity. The [item catalog](../config-schemas/items.md)
declares behaviour and the ground limit. A level's `items_appearance` supplies
placement, timing and spawn conditions. A level with no spawns can declare
`items: []` there. The author sizes the shared pool with `arena_capacity`,
independently of collection capacities and the ground spawn limit.

### 6.2 Collections, placement and observation

An agent, affordance or item can declare several collections. The author names
each member and specifies its capacity and permitted groups. An action selects
an instance from a collection or the ground, checks its predicate and runs
the provider's named program. Selection happens on entry, before tick-scoped
values reset. Commands operate on the selected instance in the current state.

Use `count(inbox)` for occupancy or `count(inbox, ticket)` for the number of
tickets. A derived agent member can publish a count or pass it to a terminal.
`for_each: inbox` visits a snapshot in slot order. `discard: item` removes
a reference from the named collection. `remove_item: item` ends the instance.
[Despawn](../../src/townlet/items/manager.py) (`despawn_item`) clears its live
memberships, detaches children, removes attached effects and cancels
work bound to that life. A raw `item_ref` identifies a storage row
that can later hold another instance. Use [live references](../../openspec/specs/object-references/spec.md)
where the distinction matters.
[RUNTIME §11](RUNTIME.md#11-effects-and-items-at-runtime) covers creation,
movement, attachment, removal and expiry.

Each present `item` row publishes its `item_slot`. That coordinate matches
`owner_slot` on the item's exposed member rows. The item's own `owner_slot`
indicates the projected collection slot where applicable. With any observed item
group the compact row also carries a catalog selector. See
[VFS §9.2](VFS.md#92-identity-and-state) for the identity and binding rules.

### 6.3 Exercise

`configs/default_curriculum` has an empty item catalog. The
[lunchbox pack](../../configs/reference/lunchbox) shows a carried item
with exposed state. [items_smoke](../../configs/test/items_smoke) has three
item groups. [item_profile_rows](../../configs/test/item_profile_rows)
exercises a ground-only item with an exposed member.

Item `tags` were removed under q25.

### 6.4 Inventory as an authored program

**Inventory is the reference example of a VFS library** (q5, q10–14,
[21 December 2026](DECISIONS.md#what-belongs-in-a-vfs-library)).
A pack may define pickup, use, drop, ownership, weight, stacking, splitting,
sorting and transfer entirely from general operations. A supplied library
has the same permissions as an author’s own declarations. The [worked
split](PRIMITIVES.md#inventory-as-a-vfs-library) describes the capability
the language owes.

**Partial implementation.** A44 removed the fixed bag and automatic
inventory verbs. The [editable examples](../../examples/collections/README.md)
compose a satchel and a remote watchlist. However, a collection still
accepts only item groups, an item group still needs matching catalogue
behaviour, and the [item manager](../../src/townlet/items/manager.py)
enforces expiry, cooldown and respawn rules. A general inventory library
must be able to replace those policies. The [scope and timing table](PRIMITIVES.md#which-settings-belong-in-vfs)
identifies what must survive.

For example, an author can model a cooling machine and a recently
discarded tool with the same deadline and readiness predicate. Preserve
the relevant scope in each case. Removing a collection reference,
moving an object and ending its lifetime are distinct operations.

### 6.5 Creating and replacing an object

Today [creation](../../src/townlet/items/manager.py) requires ground
capacity even when the success commands immediately unplace the object.
Expiry follows each instance, including one off the ground. A despawn
starts a cooldown for that type across spawn sources in its world.
[Appearance rules](../config-schemas/items.md#appearance-configuration)
provide four schedule kinds and one rule per type. A window can defer
the initial batch. Scripted events have their own timing and drop
refused attempts. Each world consults `when` only for its own attempt, so
an invalid value waiting in another world cannot fail it.

**Built 22 December 2026.** The [attempt contract](../../openspec/specs/spawn-attempts/spec.md)
keeps a refused periodic replacement on its cadence. A refusal at
tick 5 with period 5 makes the next attempt due at 10. The initial count
sizes only the opening batch, and a single random replacement requests one
candidate. Fixed-position search retains its declared order. A spent
`max_total` ends the rule before any check or draw. The
[Poisson schedule](../config-schemas/items.md#spawning) admits an attempt
with probability `1 − exp(−rate)` and always spends one draw.

The engine fixes this one set of behaviours. The
[authored alternatives](../design/worlds.md#authoring-retries-and-placement-candidates)
also allow a computed retry deadline and multiple candidates for a
single request. They are not built.

**Target.** Allocate a live identity independently of placement.
Give VFS the admission result, any new instance, lifecycle events and
scoped deadlines. A workshop can create a part directly in an inbox
while every floor space is occupied. The runtime checks the object pool
and destination capacity. Destruction clears live references and cancels work
bound to that life.

If two parts expire, the current timer for their type holds one next
attempt. The author should be able to schedule one replacement per
departure or one for the type. VFS defines the first attempt, eligibility,
successful count, retry conditions and response to refusal. The runtime
wakes due requests efficiently. Bind draws to declared sites, subjects
and occurrences. Today's item placement and timing share a random
stream within one world, so an extra placement draw can change a later
delay there. `inspect --level` names what draws from it. Other worlds
retain independent streams.

---

## 7. Variable groups with and without a brain

A44 implements the common group declaration. The agent uses the level's
brain and action space. Item and affordance groups have no brain.
[AGENTS](AGENTS.md) describes the path to several agents in one world.

**Accepted next milestone.** [A second worker in the same world](../roadmap.md#two-workers-in-one-world)
keeps the world count fixed and the brain shared. With capacity for two,
changing the active count from one to two must give each worker its own
state, permitted observation, action, history and reward. The declaration
syntax remains open. Separate trainable brains follow under q54. Changing
control must preserve facts about the participant. Record which controller
acted on each decision so a measure can attribute credit separately.

**Two requests for one unit.** Both workers can receive the same job
unless the author declares scarcity. The [one-unit example](../design/schoolyard.md#two-requests-for-one-unit)
requires one declared, seeded, recorded resolution per contest (q38).
Use its result for stock, pay and effort. Checking positive stock twice
and then clamping it to zero could pay both workers. A previous holder
can lose a new request. Today's [VFS claims](VFS.md#64-occupancy-claims)
operate in a single-agent world. The `capacity_claim` operation uses
the upper clamp endpoint as a slot count. A numeric slot lacks the
reference guarantees required for several typed holders. The
[two-place example](../config-schemas/enabled_actions.md#selecting-a-place-once)
uses two reference members and an authored selection with one agent.

**Target.** Separate physical slots from the limit the author
sets for this decision. Bind the contenders and intended subject, use
authored VFS priority, sharing and tie rules, and return each request's
outcome. Dependent transfers use that same resolution. Two queues
requesting one free processor need the same operations. The representation
of the request and result remains open.

Under q7 a group explicitly declares what happens when an instance
finishes. The first option leaves its slot absent until episode end.
Under q3 individual rewards use the actor's own row unless the author
declares team terms. Keep any report of the original entrants distinct
from a reduction over present actors.

**World closure after the last departure (agreed target).** Apply
the ordered [world stops](#47-facts-and-stopping). An author can
explicitly stop when no participants remain. If the world stays open
without participants, [require a VFS policy](DECISIONS.md#evaluation-and-participant-decisions)
that defines how world rules and pending work proceed and how the
world ends or receives a new participant. For example, let a queue
drain and stop when the last order clears. Diagnose missing policy.
No implicit stop, WAIT or payment follows from the empty roster.
Later arrival support must respect capacity and lifetime bindings.
Today S1 has no unattended interval.

---

## 8. Embodied assumptions still in the code

A pack can omit space, a calendar, named events and any judgement of
success. Current boundaries still matter.

| Boundary | What an author can do | Remaining design |
| --- | --- | --- |
| One agent per world | Train one shared brain over independent worlds | Several actors with independent inputs in one world (§7) |
| Agent position | Request the substrate's movement actions. Attach a [move function](../config-schemas/movement.md) that changes how far and which way any action goes. No rule or function can set a coordinate. | Read-only position by instance and direct control under [Strata](STRATA.md#8-position-is-substrate-state-not-an-agent-variable) |
| Access | Grant reads and exposure to the one agent | [Observer-relative access](VFS.md#11-access-control-with-several-agents-and-brains-target-not-built) |
| Clock | Compose time of day and dates in VFS | Replace specialised window and display dependencies while preserving delayed commands (§4.3) |
| Offer selection | Use one declared priority order | Efficient policy selection of a target in the same decision (§4.6) |

---

## 9. The token-schema hash move (built, #121)

The #121 change folded the meter into `variable_element`, removed lethal
and opening-hour lanes and added `structure`. Later changes added region
identity (q30), the item join (q53a) and a compact group selector. An
item's projected collection position remains separate from its identity.

The current format is token 2.2. An effect can identify its
visible subject, and high ranks can expand the spatial payload. See
[VFS §5](VFS.md#5-the-observation-abi) for representation, binding
checks and the recorded hash changes. Use each compiled level's current schema,
layout and semantic bindings when checking transfer.

---

## 10. Checking a pack (`check`)

Compilation and trainer preflight report [declaration-derived warnings](../../openspec/specs/author-diagnostics/spec.md),
including predictable clipping, ambiguous item observations and storage
estimates. An expensive configuration can remain valid.

`python -m townlet.universe check <pack> --level L --ticks N --seed S`
branches every legal action at sampled states in one seeded CPU world.
It reports reached dead ends and groups of indistinguishable choices.
The [behaviour report](../config-schemas/declarations.md#checking-pack-behavior)
also identifies actions, stops and rule conditions missing from the
sample. A short sample cannot establish unreachability.

---

## 11. What compilation buys

A [compiled pack](COMPILER.md#9-identity-and-hashes) identifies each
effective level through declaration hashes and derived products,
including [VFS and token identity](VFS.md#8-identity-provenance-and-resume).
Read its capacities and widths from the level's `token_spec`.

- **Resume** checks the selected level and each input that gates
  continuation. A change to the arena boundary or observations can
  invalidate a checkpoint even if tensor shapes still match.
- **Comparison** can admit a [labelled publication difference](../config-schemas/comparison.md)
  under matched conditions. Check each checkpoint against its own
  experiment.
- **Transfer** can initialise a compatible `token_set` recipient from
  trained weights. Inspect the reported differences and fresh state.
- **Deployment** in a developer's game requires a [trainable handoff](EXPORT.md#scope).
  This remains a target.

### 11.1 Declared observation gates (target, not built)

The [masking design](../design/authoring-from-primitives.md#masking-values-with-ordinary-vfs-expressions)
lets an author withhold a report or replace parts of it for an authorised
observer. Carry absence separately from a reported zero. Current pack
exposure and spatial presence cover only some of these requirements.
For example, a hidden stock count can disable a purchase in the entry
mask, leave it legal but fail at resolution, or appear in a permitted
sensor report. Each choice teaches the actor something different. Trace
the inputs to each reader through predicates, legal masks, derived
values, effect subjects and other joins. Explain indirect clues before
training so authors can keep the ones they intend. [Strata](STRATA.md#73-partial-observability)
supplies the spatial queries.

---

## 12. Decisions that govern this chapter

The [decisions and amendments](DECISIONS.md#later-amendments)
settle ownership of reward and stopping (§1), the starter goal (q17),
explicit settings (q18), refusal of inert fields (q25), raw thresholds
(q26) and optional meter exposure (q28). The current resource warning
policy supersedes the old 64-effect ceiling (§5.2). Open implementation
choices include the representation of target selection (§4.6), pending
event handles (§5.5) and request outcomes (§7). The author defines the
policies in VFS, directly or through [libraries](PRIMITIVES.md).

---

## 13. Reference index

- [Declaration families and field references](../config-schemas/declarations.md#closed-declaration-families)
- Old mechanic names and where they went: `docs/concepts-index.md`.
- Compiler and CLI (`validate`, `compile`, `inspect`, `check`): `COMPILER.md`.
- VFS (the ABI): `VFS.md`. Strata: `STRATA.md`. Brain and learner: `BAC.md`.
- Agents, brain binding and scoping: `AGENTS.md`. Measures, done, comparison, settings tiers:
  `EXPERIMENTS.md`. Environment, effects and items runtime, custody: `RUNTIME.md`. Worked
  experiments: `REFERENCE_EXPERIMENTS.md`.
- [Project status](../../README.md#project-status) and [design decisions](DECISIONS.md#later-amendments)
