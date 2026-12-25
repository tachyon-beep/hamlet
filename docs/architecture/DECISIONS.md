# Hamlet design decisions

This page is the register of Hamlet's design decisions. It states what was
decided, when and why. The project owner decides.

- **Cite a decision by its ID or heading.** `q27` always means the same decision
  and links as `DECISIONS.md#q27`. Decisions after q66 have a date and a heading
  instead of a number.
- **An entry holds** the decision, its date, the reason, its status and any
  later amendment. An amendment changes only the points it names.
- **A decision describes a required outcome.** It does not say that the outcome
  is built. The status line gives a short answer, each chapter's status table
  gives the detail and the [roadmap](../roadmap.md) lists what is still to
  build. Merged code can establish behaviour without revising a decision.
- **A proposal is not a decision.** Open proposals are listed together under
  [Proposals not decided](#proposals-not-decided).

For the latest authoring rules, start with the [later
amendments](#later-amendments) to q1–q66 and the [eight decisions from the
audits](#decisions-from-the-three-audits).

Several entries use short names.

| Name | Meaning |
| --- | --- |
| S1 | The current baseline of one agent in each independent world |
| Step B | Several agents in one world. It comes first ([q1](#q1)). |
| Step A | Several named brains in one experiment. It follows step B. |
| A44 to A49 | Planned activities on the [roadmap](../roadmap.md). A44, groups and capacity, is built. |
| VFS, UAC, BAC, CAC | [State and observations](VFS.md), [world rules](UAC.md), [brains](BAC.md) and [curriculum](CAC.md) |

## Standing rules

- **No backward compatibility before a working product** (12 December 2026).
  Until people use Hamlet as a working product, an obsolete format is refused
  with a clear error. There are no compatibility shims or deprecation periods.
- **Schema changes need no separate approval** (13 December 2026) when they have
  a sound technical reason and leave no technical debt behind.
- **A decision stands over merged code.** Where the two disagree, the decision
  stands until it is changed here. This was applied on 13 December 2026 to
  [q27](#q27), [q30](#q30), [q32](#q32) and [q58](#q58).
- **The README states intent and marks gaps** (13 December 2026). A promise that
  the code does not yet meet is marked as a gap. It is not removed.

## Numbered decisions

### Agents and brains

<a id="q1"></a>

#### q1 · Several agents before several brains

Decided 11 December 2026. Put several agents in one world (step B) before
running several brains (step A).

- **Status:** the [next milestone](../roadmap.md#two-workers-in-one-world). Not
  built.
- **Amended:** 16 December 2026, [work on step B may
  begin](#step-b-and-teaching-quality). 20–21 December 2026, [scope and
  timing](#later-amendments): a second worker is added by configuration, at a
  fixed world count and with a shared brain.

<a id="q2"></a>

#### q2 · Random assignment of brains

Decided 12 December 2026. A random brain set is drawn by a required setting with
no default, `per_run` or `per_episode`. Support both. The draw is seeded and
recorded either way.

- **Why:** per run is the easier one to compare.
- **Status:** [planned](AGENTS.md#4-binding-brains-to-agents-target-not-built)
  with several brains.

<a id="q3"></a>

#### q3 · Each agent's reward is its own

Decided 12 December 2026. Each agent's reward is computed from its own row. Team
terms enter only where declared.

- **Why:** this sets whether agents in one world are rivals, a team or
  indifferent to each other. That is the experiment's social design, so the
  author declares it.
- **Status:** planned in A45. Each world has one agent today.
- **Amended:** 20–21 December 2026, [world, payment and
  judgement](#later-amendments): the reward belongs to the brain and is
  expressed through VFS. World facts, payment and measures stay separate.

<a id="q4"></a>

#### q4 · One learner per brain

Decided 12 December 2026. Each brain has one learner with its own discount γ.
Potential shaping is evaluated per brain.

- **Why:** two minds in one world may value the future differently and still
  form one comparable experiment.
- **Status:** planned with several brains. A level has one learner today.
- **Amended:** 20–21 December 2026, [acting and learning](#later-amendments):
  distinguish models, brain copies, teachers and learners. [One
  updater](#later-learning-choices) owns each live parameter set.
- **Proposed, not decided:** [γ is required per brain](#proposals-not-decided).

<a id="q5"></a>

#### q5 · One group mechanism

Decided 12 December 2026. Agents, items and affordances share one group
mechanism.

- **Why:** one mechanism is simpler for the compiler. The cost is that
  "everything is a group" may be harder to teach.
- **Status:** built in 0.2.1 as [`groups`](../config-schemas/groups.md).
- **Amended:** 21 December 2026, [VFS
  libraries](#what-belongs-in-a-vfs-library): representing an object grants no
  special status to an item catalogue or to inventory commands.
- **Proposed, not decided:** [the author's words for
  groups](#proposals-not-decided).

<a id="q6"></a>

#### q6 · Capacity is fixed at compile

Decided 12 December 2026. Instance capacity is a maximum fixed at compile.
Nothing is created at run time past it.

- **Why:** a world cannot grow past its declaration. This withdraws an earlier
  README promise of variables created at run time.
- **Status:** built in 0.2.1 for groups. The agent group's capacity is one.

<a id="q7"></a>

#### q7 · An agent that finishes mid-episode

Decided 12 December 2026. What happens to an agent instance that finishes
mid-episode is a required setting per agent group, with no default. The first
option built is "leaves": presence goes false until the episode ends and
capacity stays fixed. Staying brainless and waiting are later options.

- **Why:** "leaves" needs no new machinery.
- **Status:** planned in A45. With one agent per world the episode ends.
- **See also:** [the last participant
  leaves](#evaluation-and-participant-decisions), 21 December 2026.

<a id="q8"></a>

#### q8 · What an agent sees of others

Decided 12 December 2026. An agent sees other agents only through declared
exposure, filtered by the stratum's vision.

- **Why:** what agents are entitled to know is the core of any experiment on
  deception, fairness or partial observability.
- **Status:** planned in A46.

<a id="q9"></a>

#### q9 · The three-layer cognitive topology is retired

Decided 12 December 2026. The three-layer cognitive-topology design is retired
in favour of the fixed pipeline. The filter pipeline comes after 0.2.0.

- **Status:** filters are [later work](../roadmap.md#brains). The [retired
  design](BAC.md#31-superseded-the-three-layer-cognitive-topology-design) has a
  short note.
- **Amended:** 20–21 December 2026, [acting and learning](#later-amendments):
  keep the fixed pipeline. Hard vetoes constrain exploration too.

### Primitives and templates

<a id="q10"></a>

#### q10 · The primitive test

Decided 12 December 2026. A primitive needs its own compiler semantics and
cannot be expressed by composing others.

- **Why:** the core stays a small language of primitives. Conveniences built
  from them are a library on top.
- **Status:** in use. See [what a primitive
  is](PRIMITIVES.md#2-what-a-primitive-is).
- **Amended:**
  - 20 December 2026, [authorship](#authorship-and-collections): a composition
    that is impractical to author or run also reveals a gap.
  - 20–21 December 2026, [composition](#later-amendments): count effort and
    repeated cost.
  - 21 December 2026: the test applies to [clocks and dates](#clocks-and-dates),
    to [VFS libraries](#what-belongs-in-a-vfs-library) and to [every experiment
    value](#experiment-values-and-level-overrides).

<a id="q11"></a>

#### q11 · Object arrays belong to a group first

Decided 12 December 2026. An object array starts as a member of a group, such as
an agent's `bag`. An object array as its own group with an owner reference is a
later template.

- **Status:** built in 0.2.1 as [named
  collections](VFS.md#91-capacity-and-storage).
- **Amended:**
  - 20 December 2026, [authorship](#authorship-and-collections): authors build
    inventory from general VFS primitives.
  - 20–21 December 2026, [composition](#later-amendments): preserve permissions,
    draws, timing, masking and validity.
  - 21 December 2026: [a collection](#what-belongs-in-a-vfs-library) is a
    bounded member holding references. [Its
    values](#experiment-values-and-level-overrides) can come from VFS.

<a id="q12"></a>

#### q12 · Bars are a template

Decided 12 December 2026. Bars (needs with decay and cascades) become a template
over rules. They are not a primitive.

- **Why:** survival vocabulary becomes one optional kit, which follows from
  having no built-in survival.
- **Status:** the `bars` family was removed in 0.2.0. Packs write the rates,
  cascades and endings as rules and terminals. The template is planned in A48.
- **Amended:** 20–21 December 2026, [composition](#later-amendments). 21
  December 2026, [VFS libraries](#what-belongs-in-a-vfs-library) and [experiment
  values](#experiment-values-and-level-overrides): a supplied kit has the same
  operations as a hand-written pack and can be replaced by its expansion.

<a id="q13"></a>

#### q13 · Affordances are a template

Decided 12 December 2026. An affordance is a template over a brainless group,
custom actions and legality. Multi-tick progress (commitment over several
ticks, with refunds on interruption) is the primitive part.

- **Why:** commitment over several ticks is the part that needs runtime support.
- **Status:** the template is planned in A48. Affordances are a declared family
  today.
- **Amended:** 20–21 December 2026, [composition](#later-amendments). 21
  December 2026, [VFS libraries](#what-belongs-in-a-vfs-library) and [experiment
  values](#experiment-values-and-level-overrides): the engine keeps a commitment
  across ticks and settles it once. Refunds are no longer part of the primitive.
  The pack defines how work advances and [whether interruption earns a
  refund](UAC.md#46-affordances).

<a id="q14"></a>

#### q14 · A standard library and pack-local templates

Decided 12 December 2026. A versioned, namespaced standard library (for example
`std/inventory@1`) ships in the repository. Packs may define local templates,
namespaced to the pack and hashed as expanded.

- **Why:** names and shapes are hard to change once people depend on them, so
  the namespace and version are there from the first template.
- **Status:** [planned](PRIMITIVES.md#4-templates-target-not-built) in A48.
- **Amended:** 20–21 December 2026, [composition](#later-amendments): the
  experiment enables advanced operations explicitly, even for bundled libraries.
  21 December 2026, [VFS libraries](#what-belongs-in-a-vfs-library) and
  [experiment values](#experiment-values-and-level-overrides): supplied and user
  libraries have the same operations.
- **See also:** [q60](#q60), [q61](#q61) and [template
  defaults](#template-defaults-and-execution-limits).

### Experiments, tiers and defaults

<a id="q15"></a>

#### q15 · A tier belongs to a field

Decided 12 December 2026. A settings tier is a property of each field. Operator
configuration may live outside the pack, with every value recorded in the run.

- **Why:** the tier says what a user may change without making a different
  experiment, and so what a published result promises. Operator configuration
  describes the machine.
- **Status:** [planned](EXPERIMENTS.md#5-settings-tiers-and-no-hidden-defaults)
  in A47.
- **Amended:** 21 December 2026, [experiment
  values](#experiment-values-and-level-overrides): settings generally accept VFS
  definitions. Field restrictions still apply.

<a id="q16"></a>

#### q16 · Reward and endings define the experiment

Decided 12 December 2026. The drive and terminals are in the define tier.
Measures are user settings.

- **Why:** changing the reward or the ending makes a new experiment. Changing
  what is measured does not.
- **Read with:** [q15](#q15) and [q55](#q55). A declared curriculum step may
  change a reward weight, so the drive's list of terms is the define and its
  weights are user-tier fields.
- **Status:** tiers are planned in A47. Drive, terminals and measures are
  separate declarations today.
- **Amended:** 20–21 December 2026, [world, payment and
  judgement](#later-amendments): an ending can be reported without implying a
  winner. 21 December 2026, [experiment
  values](#experiment-values-and-level-overrides): reward and teaching weights
  can be VFS definitions.

<a id="q17"></a>

#### q17 · Starters are expanded and can be written out

Decided 12 December 2026. Support both forms. A pack selects a named, versioned
starter in one line, which the compiler expands, records in the artifact and
shows in `inspect`. A command writes the starter's full files into the pack to
see and edit.

- **Why:** this is the shorter on-ramp for a first experiment.
- **Status:** [planned](EXPERIMENTS.md#53-starters-target-not-built) in A48.
- **Amended:** 20–21 December 2026, [sharing](#later-amendments): a shared
  experiment keeps its expanded declarations. 21 December 2026, [experiment
  values](#experiment-values-and-level-overrides). 22 December 2026, [a starter
  can carry execution limits](#template-defaults-and-execution-limits).

<a id="q18"></a>

#### q18 · The compiler enforces no hidden defaults

Decided 12 December 2026. The compiler, not a source lint, enforces that there
are no hidden defaults. The hidden defaults of affordances and items go with the
token schema change, so packs break once.

- **Why:** every omitted field is an error unless a starter fills it. That
  trades some friction for explicitness.
- **Status:** 0.2.1 made the item and action choices explicit. Enforcement of
  every field by the compiler is planned in A48. A [source
  lint](COMPILER.md#11-no-hidden-defaults-and-the-three-settings-tiers) does
  part of it today.
- **Amended:** 13 December 2026, [one more schema
  change](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec)
  carries the remaining hidden defaults. 21 December 2026, [experiment
  values](#experiment-values-and-level-overrides).
- **Proposed, not decided:** [enforcement arrives with
  starters](#proposals-not-decided).

<a id="q19"></a>

#### q19 · Progress reads a declared measure

Decided 12 December 2026. The completion clock and curiosity annealing read a
declared measure, not survival time.

- **Why:** there is no built-in idea of success. A run that declares no measure
  cannot anneal or advance.
- **Status:** built in 0.2.1 as
  [`level.progress_measure`](../config-schemas/measures.md#measure-progress).
- **See also:** [q45](#q45). The curriculum is no longer static by design.
- **Amended:** 20–21 December 2026, [world, payment and
  judgement](#later-amendments): keep reward, training targets and optional
  measures separate.
- **Proposed, not decided:** [refuse annealing that names no
  measure](#proposals-not-decided).

<a id="q20"></a>

#### q20 · Compare two runs early

Decided 12 December 2026. A minimal comparison of one run against another (one
declared measure, on the held-out worlds of [q56](#q56)) is built right after
the evaluator fix. It does not wait for brains to compete in one world.

- **Why:** comparison is half of the kit's purpose and the held-out worlds make
  it small.
- **Status:** built in 0.2.1. See [comparison](../config-schemas/comparison.md).
- **Amended:** 20–21 December 2026, [assessment](#later-amendments): allow a
  labelled information comparison between independently admitted checkpoints.

<a id="q21"></a>

#### q21 · The evolution operators

Decided 12 December 2026. The evolution set is tournament or truncation
selection, an elitism count, weight-noise mutation and fitness taken from a
declared measure. It is built after per-brain learners.

- **Status:** [planned](EXPERIMENTS.md#6-evolution-in-the-box-target-not-built).
- **See also:** [explicit inheritance choices](#later-product-scope), 21
  December 2026.

<a id="q22"></a>

#### q22 · Reference experiments are the yardstick

Decided 12 December 2026. The three reference experiments become packs compiled
in CI, as the project's yardstick. An A-against-B pair is added.

- **Why:** they define what "done" means, so they set what is worked on first.
- **Status:** Zyjkl and the Dispatch pair are [reference
  packs](../../configs/reference/README.md). So are
  [Lunchbox](../../configs/reference/lunchbox/) and
  [Workshop](../../configs/reference/workshop/), which exercise items,
  collections and effects. CI compiles all of them. Schoolyard and the competing
  empires are planned in A20.
- **Amended:** 20–21 December 2026, [scope and timing](#later-amendments): keep
  the full rivalry example in scope.
- **Proposed, not decided:** [an items-and-effects reference
  experiment](#proposals-not-decided). Lunchbox and Workshop cover those
  mechanics.

<a id="q23"></a>

#### q23 · The front end uses the declaration schemas

Decided 12 December 2026. The front end's schema is generated from the family
data models (DTOs).

- **Why:** the data models become a public contract, so changing one is a
  breaking change.
- **Status:** the compiler [reports the authored
  schemas](../config-schemas/authoring.md). The web editor is planned.
- **Amended:** 23 December 2026, [the compiled config governs its
  run](#the-compiled-config-governs-its-run): a chat with a language model may
  also write the pack.

### World rules and VFS

<a id="q24"></a>

#### q24 · Write permission binds the engine

Decided 12 December 2026. `writable_by` binds the engine's own dynamics (costs,
rates, cascades and effects) as well as agents.

- **Why:** declarations are law for the world's own physics. Nothing may write
  around what the author declared.
- **Status:** built. See [the write
  check](VFS.md#43-engine-dynamics-and-the-write-check).
- **See also:** [move functions](#move-functions), 22 December 2026. Movement
  costs were already ordinary authored rules under this decision.

<a id="q25"></a>

#### q25 · Refuse what parses but never runs

Decided 12 December 2026. Surface that parses but never runs is refused at
compile or cut. Everything advisory goes in `check`, and `compile` only accepts
or refuses.

- **Why:** this withdraws features the docs advertised instead of leaving the
  promises standing.
- **Status:** [partly
  built](COMPILER.md#122-refusing-what-parses-but-cannot-run-target-partly-built).
- **Amended:** 20 December 2026, [diagnostics](#later-amendments). This replaces
  the second sentence of the decision. Warn as soon as the facts permit, at
  compile and at preflight. `check` qualifies sampled findings. Invalid settings
  still fail.
- **Proposed, not decided:** [build `rank_scaled`
  later](#proposals-not-decided).

<a id="q26"></a>

#### q26 · Raw thresholds, costs on any bounded variable

Decided 12 December 2026. Thresholds are raw values. Costs may name any bounded
variable.

- **Why:** this drops the meter-centred, embodied vocabulary from the author's
  surface.
- **Status:** built in 0.2.0. A price is a condition and a command.

<a id="q27"></a>

#### q27 · Filtered reductions come first

Decided 12 December 2026. The general filtered reductions come first: `*_over`
with `where:` and `empty:`, such as `mean_over(villager, health, where: alive,
empty: 0.0)`. The narrow `sum_agents` of
[#117](https://github.com/tachyon-beep/hamlet/issues/117) is not built
separately.

- **Why:** the first real use, the average health of the living, already needs a
  mean and a filter.
- **Status:** built in 0.2.1 for one agent per world. Reductions that name a
  group are planned in A45.
- **Amended:** 13 December 2026, [the decision
  stands](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec) over
  an unfiltered family that had been merged.

<a id="q28"></a>

#### q28 · Neutral meter vocabulary

Decided 12 December 2026. The meter vocabulary becomes neutral, with the token
schema change: a per-tick rate, per-action rates keyed by action, authored
terminals for lethal bounds and cascades with a comparison. A meter may be
hidden from the agent.

- **Why:** existence and exposure are separate facts.
- **Status:** built in 0.2.0, and further than decided. There is no meter
  vocabulary left. A meter is a [bounded
  variable](VFS.md#32-meters-are-bounded-variables).

<a id="q29"></a>

#### q29 · Exposure is set per experiment

Decided 12 December 2026. Exposure is set per experiment, not per level. Levels
vary presence, not exposure.

- **Why:** exposure moves the token schema.
- **Status:** built. See
  [exposure](VFS.md#44-experiment-wide-exposure-and-per-observer-masks).
- **Amended:** 20–21 December 2026, [assessment](#later-amendments): publication
  stays at experiment scope, with a labelled comparison across experiments. 21
  December 2026, [level overrides](#experiment-values-and-level-overrides) do
  not change this.
- **Note:** what a level shows of its walls
  ([`arena.structure_disclosure`](STRATA.md#74-walls-and-the-structure-token))
  stays a level setting. It follows [q62](#q62), as vision does.

### Space and time

<a id="q30"></a>

#### q30 · One structure token per blocked region

Decided 12 December 2026. The `structure` token carries one token per blocked
region (a wall run), up to a declared cap. Walls for continuous arenas come
later.

- **Status:** built for grids in 0.2.1. Continuous walls are [later
  work](../roadmap.md#space). A grid level chooses one of [two
  modes](STRATA.md#74-walls-and-the-structure-token). `whole_region` gives one
  token per blocked region, as decided here. `local` gives one token per
  connected group of visible wall cells, up to the declared cap.
- **Amended:** 13 December 2026, [the decision
  stands](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec) over a
  merged version with one token per cell and no cap. 20–21 December 2026,
  [space](#later-amendments): continuous walls stay deferred.

<a id="q31"></a>

#### q31 · Strata owns location

Decided 12 December 2026. Location stays substrate state keyed by instance. It
is exposed to rules and observations as a read-only variable of the agent. Only
the stratum's movement rules change it, so rules cannot move an agent around
movement costs.

- **Why:** the stratum keeps owning geometry and movement rules, and the agent
  still sees its location as one of its variables.
- **Status:** position is [substrate
  state](STRATA.md#8-position-is-substrate-state-not-an-agent-variable), one per
  world. The instance key and the read-only variable are planned in A45.
- **Amended:** 20–21 December 2026, [space](#later-amendments): declare location
  or aspatial participation explicitly. 22 December 2026, [move
  functions](#move-functions): the clause on movement costs no longer applies to
  them. They still cannot set a coordinate or pass a wall, and charging for
  distance belongs to the author.

<a id="q32"></a>

#### q32 · The period of `time_in_window`

Decided 12 December 2026. `time_in_window` takes its period from the level's
`day_length`.

- **Status:** built in 0.2.1.
- **Amended:** 13 December 2026, [the decision
  stands](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec) over a
  merged version with an explicit period. 20–21 December 2026,
  [space](#later-amendments).
- **Clarified:** 21 December 2026, [clocks and dates](#clocks-and-dates): this concerns the existing helper. An authored
  calendar needs no level switch.

<a id="q33"></a>

#### q33 · Who declares occupancy and blocking

Decided 12 December 2026. The stratum declares what space allows: whether a cell
may hold more than one thing, and the physics of movement and blocking. Each
group declares whether its instances block and how they spawn, including
spawn separation.

- **Status:** planned in A46. See [several agents on one
  stratum](STRATA.md#10-several-agents-per-world-on-one-stratum-target-not-built).
- **Amended:** 20–21 December 2026, [space](#later-amendments): paths can
  trigger rules between decisions.

### Runtime, compiler and export

<a id="q34"></a>

#### q34 · Random state survives a resume

Decided 11 December 2026: re-seed every random stream at episode boundaries
instead of restoring live generator state. **Revised 13 December 2026:** live
custody of the random state stays.

- **Why it was revised:** the live custody works and is tested. The first
  decision reflected priorities and was not meant to remove working code.
- **Status:** built. A resume restores the random state saved at the last
  accepted episode boundary. Resuming inside an episode is not built. See
  [random state custody](RUNTIME.md#85-rng-custody). The effect streams are also
  re-seeded at episode boundaries.
- **Amended:** 13 December 2026, [the
  revision](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec).
  20–21 December 2026, [execution](#later-amendments): the wider design includes
  saves after a completed tick.

<a id="q35"></a>

#### q35 · One artifact per pack

Decided 12 December 2026. The cache is keyed by pack content alone. A training
run names its level at launch, not at compile.

- **Status:** built in 0.2.0. The [cache check](COMPILER.md#82-cache) also
  covers the compiler and the versions of the libraries it uses.
- **Amended:** 20–21 December 2026, [sharing](#later-amendments): a standalone
  experiment keeps its expanded declarations. 21 December 2026, [level
  overrides](#experiment-values-and-level-overrides): a shared product varies by
  level only where declared.

<a id="q36"></a>

#### q36 · Export reuses the transfer checks

Decided 12 December 2026. Export reuses the transfer path's checks. A command
for `transfer_artifact` can wait.

- **Why:** a model leaves Hamlet with the same identity guarantees.
- **Status:** [policy transfer](BAC.md#210-transfer) has had a command since
  0.2.1. [Export](EXPORT.md) is planned.
- **Amended:** 20–21 December 2026, [execution](#later-amendments): a developer
  must be able to continue training through their own plugin. 23 December 2026,
  [sharing a run or a brain](#sharing-a-run-or-a-brain): one export serves play
  and further training.
- **See also:** [the first external training profile](#later-product-scope).

<a id="q37"></a>

#### q37 · The documents stand alone

Decided 12 December 2026. The documents stand without the project's private
audits, which are not brought into the repository.

### Several agents in one world

<a id="q38"></a>

#### q38 · Simultaneous actions on one thing

Decided 12 December 2026. Simultaneous actions on one thing resolve by a
declared tie-break, seeded and recorded.

- **Why:** an implicit slot order would favour agent 0 in every symmetric game.
- **Status:** planned in A46.
- **See also:** [bounded
  allocation](#independent-branches-and-bounded-allocation), 21 December 2026.
  The author supplies the allocation order.

<a id="q39"></a>

#### q39 · What an agent observes of others

Decided 12 December 2026. As [q8](#q8): only declared exposure, filtered by the
stratum's vision.

- **Why:** as q8.
- **Status:** planned in A46.

### Cooperating and competing brains

<a id="q40"></a>

#### q40 · Credit between cooperating brains

Decided 12 December 2026. Both forms are allowed, each declared: one shared team
reward, or a reward per brain. A shared term plus each brain's own is also
allowed. The shared team reward is built first.

- **Why:** the first cooperation example, in which one brain picks a drink and
  another pours it, works with a shared reward on today's DQN learner.
- **Status:** [planned](AGENTS.md#41-cooperating-and-competing-brains).
- **Amended:** 20–21 December 2026, [world, payment and
  judgement](#later-amendments): the brain owns its reward.

<a id="q41"></a>

#### q41 · Cooperating brains hear each other one tick later

Decided 12 December 2026. Cooperating brains work with one tick of latency and
no re-encoding within a tick.

- **Why:** this treats them as separate actors who wait to hear each other, not
  as one mind in a single moment. It changes what a cooperation result means.
- **Status:** planned.
- **Amended:** 20–21 December 2026, [acting and learning](#later-amendments):
  signals are addressed.

<a id="q42"></a>

#### q42 · Shared or separate networks

Decided 11 December 2026. The author picks one shared network or a network per
agent. The choice is a required user-tier setting with no default.

- **Why:** both are needed. Self-play is the case for a shared network.
- **Status:** planned. [q54](#q54) gives the order.

<a id="q43"></a>

#### q43 · Frozen opponents

Decided 12 December 2026. A binding may name a frozen opponent drawn from a pool
of the brain's last N checkpoints. N is declared. The draw is uniform and
seeded, and is recorded in the run identity.

- **Status:** [planned](AGENTS.md#41-cooperating-and-competing-brains).

<a id="q44"></a>

#### q44 · Brains competing inside one agent

Decided 12 December 2026. An arbiter brain is the general case. Fixed priority
is built first. Losing brains learn off-policy from the action that was
executed, not from their own proposal.

- **Status:** [planned](AGENTS.md#41-cooperating-and-competing-brains).
- **Amended:** 20–21 December 2026, [acting and learning](#later-amendments): a
  student can also imitate proposals, with separate weights. Observed
  consequences attach only to the executed action.

### Curriculum

<a id="q45"></a>

#### q45 · Curriculum as Code is the sixth pillar

Decided 12 December 2026. Curriculum as Code (CAC) is a sixth pillar, with its
own compile step (every stage compiled) and its own record. It supersedes the
`curriculum/` module.

- **Status:** one learner can [change lessons](../config-schemas/practice.md).
  Wider [plans](CAC.md#2-the-drift-plan) are planned in A49.
- **Amended:** 20–21 December 2026, [execution](#later-amendments): the wider
  design includes continuing worlds, trial sets and validation selection.

<a id="q46"></a>

#### q46 · The level-scoped curriculum family is folded into the level

Decided 11 December 2026. The level-scoped `curriculum` family folds into the
level, with one `level.yaml` per level. `curriculum` then means only the plan.

- **Status:** built in 0.2.1. The name of the `default_curriculum` pack was left
  to a later review of all packs and is still open.
- **Clarified:** 21 December 2026, [clocks and dates](#clocks-and-dates): this
  places the current settings and does not require a level switch for a
  calendar. [Experiment values](#experiment-values-and-level-overrides): a level
  may override a pack constant.

<a id="q47"></a>

#### q47 · What a plan may change

Decided 12 December 2026. A drift plan may change anything inside the compiled
envelope and nothing that moves the brain's contract hashes.

- **Why:** this limits how much a run may change and still be one experiment
  with one result.
- **Read with:** [q51](#q51). No stage may change a define.
- **Status:** [planned](CAC.md#3-what-can-drift-the-limits) in A49. Today a
  stage can set only declared world variables.
- **Amended:** 20–21 December 2026, [execution](#later-amendments).

<a id="q48"></a>

#### q48 · Capacity for growth

Decided 12 December 2026. As [q6](#q6): a maximum fixed at compile, derived from
the drift plan.

- **Why:** as q6.
- **Status:** planned in A49.

<a id="q49"></a>

#### q49 · Changing a run by hand

Decided 12 December 2026. A person may change a running experiment by hand. The
change is logged as a manual stage in the run record, and the run is marked
hand-steered.

- **Why:** a hand-steered run must not be compared as if it were not one.
- **Status:** [planned](CAC.md#7-changing-a-run-by-hand) in A49.
- **Amended:** 20–21 December 2026, [sharing](#later-amendments): record which
  lessons arrived and the intervention.

<a id="q50"></a>

#### q50 · Evolution stays outside the curriculum

Decided 12 December 2026. Evolution's selection operators stay [their
own](EXPERIMENTS.md#6-evolution-in-the-box-target-not-built). CAC may schedule
generation boundaries.

- **Status:** planned.

<a id="q51"></a>

#### q51 · Plans are user settings and change no define

Decided 12 December 2026. Drift plans are in the user tier. No stage may change
a define.

- **Why:** a stage that changed the world's physics during a run would make
  "same world" claims unsafe.
- **Read with:** [q16](#q16) and [q55](#q55). Reward weights are user-tier
  fields, so a declared weight change is not a change to a define.
- **Status:** planned in A49.
- **Amended:** 20–21 December 2026, [execution](#later-amendments).
- **Clarified:** 21 December 2026, [level
  overrides](#experiment-values-and-level-overrides) concern compilation and give no authority to edit a definition during a run.

### Authoring format

<a id="q52"></a>

#### q52 · Keep YAML for now

Decided 12 December 2026. Keep YAML. A change of format waits until people
hand-author large packs.

- **Why:** the data models are the contract and the web front end will write
  most configurations. Declaration hashes cover resolved values, so the format
  can change behind the parser.
- **Status:** in use. See [the authoring
  format](COMPILER.md#125-the-authoring-format-q52).
- **Clarified:** 23 December 2026, [the config is source
  code](#the-compiled-config-governs-its-run), however the author writes it.

### Order of work for several agents

<a id="q53"></a>

#### q53 · What comes before step B

Decided 11 December 2026. Three things land before several agents share a world:
the token schema change with a join key for agents and items, the evaluator
fixes and the learning check
([#8](https://github.com/tachyon-beep/hamlet/issues/8)).

- **Why:** the schema then moves once.
- **Status:** all three landed. In the learning check, L0_0 beat random and
  waiting policies, but L0_5 and L1 only tied a policy that waits. The [16
  December decision](#step-b-and-teaching-quality) opened step B and left
  teaching quality as a separate investigation.
- **Amended:**
  - 12 December 2026, [token identity](#token-identity): items join through slot
    fields. Agents get no key while each world holds one agent.
  - 13 December 2026, [the item token gets its own slot
    field](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec),
    cited as q53a.
  - 16–18 December 2026, [item identity](#item-identity).

<a id="q54"></a>

#### q54 · A shared network ships first

Decided 11 December 2026. Step B ships with `per_agent: shared` only. The
setting is required and `separate` is refused as not built until the next step.
Separate networks per agent remain a required option. They come right after,
before any cooperating or competing brains.

- **Status:** planned in A45.
- **Amended:** 20–21 December 2026, [scope and timing](#later-amendments):
  separate networks stay in scope.

### Reward changes and evaluation

<a id="q55"></a>

#### q55 · Changing a reward weight during a run

Decided 12 December 2026. A reward weight may change during a run only as a
declared CAC step, with four guards:

1. Rewards are stored per drive term, so replay can be rescored with the new
   weights.
2. The weight ramps over a declared number of batch episodes.
3. A declared measure judges progress, never the return.
4. The list of terms is fixed. Only weights move.

- **Why:** the meaning of the return changes with the weights, so it cannot
  judge progress.
- **Status:** the declared schedule is [planned](CAC.md#scheduled-reward-changes)
  in A49. A weight cannot be scheduled today. It can read a practice setting, as
  the amendment of 23–24 December allows. The evidence for guard 1 is stored:
  each replay row keeps every term's [condition result, value, weight and
  payment](../../src/townlet/training/reward_evidence.py), novelty and the
  delivered reward. Rescoring and the ramp are not built.
- **Amended:** 20–21 December 2026, [execution](#later-amendments): a continuing
  world can advance the ramp by ticks or VFS-defined events. The fixed terms,
  rescoring evidence and independent measure stay.
- **Amended:** 23–24 December 2026: a reward term may also read a
  [practice setting](../config-schemas/practice.md#pay-curiosity-and-movement-after-a-change),
  so its worth can change between stages. The curiosity weight and movement
  functions may too. The compiler warns and the experiment runs. This route has
  no ramp and no rescoring, so guards 1 and 2 do not apply to it, and retained
  examples keep their original payments. Guard 3 still holds. The list of terms
  stays fixed, as guard 4 asks, but a term's condition and value may read the
  setting as well as its weight. All four guards still bind a declared schedule
  once it is built.

<a id="q56"></a>

#### q56 · Held-out evaluation worlds

Decided 12 December 2026. Each experiment declares one held-out world set,
disjoint from training. Every run in the experiment is scored on it.

- **Why:** this settles what counts as a fair comparison. No run is scored on
  worlds it trained on.
- **Status:** built in 0.2.1 as
  [`evaluation_worlds`](../config-schemas/evaluation.md).
- **Amended:** 20–21 December 2026, [assessment](#later-amendments): keep
  practice and validation separate from final evidence.
- **See also:** [donor exposure](#evaluation-and-participant-decisions), 21
  December 2026.

### Learner and run declarations

<a id="q57"></a>

#### q57 · The Q head declares its hidden stack

Decided 12 December 2026. The `q` head declares `activation`, `layer_norm` and
`dropout`, as the encoder does.

- **Why:** they were fixed in code, which is a hidden default. Declaring them
  moves `brain_hash`, so older checkpoints stop matching.
- **Status:** built in 0.2.1.
- **Amended:** 13 December 2026, [it shares one schema
  change](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec) with
  q30, the item slot field and the remaining hidden defaults. 21 December 2026,
  [direct Q projection](#later-learning-choices): the schema refuses the three
  fields when the head has no hidden layers.

<a id="q58"></a>

#### q58 · The training roster comes from the world count

Decided 12 December 2026. The training roster may be derived from the world
count (`w0..wN-1`). It is expanded at compile and shown by `inspect`. The roster
stays in the run, not in a separate file.

- **Why:** a value derived visibly from a declared one is not a hidden default.
- **Status:** built in 0.2.1.
- **Amended:** 13 December 2026, [the decision
  stands](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec) over a
  merged version with a separate roster file.

<a id="q59"></a>

#### q59 · Curiosity belongs to the learner

Decided 12 December 2026. Curiosity moves from the drive to the learner and
stays part of the run's identity.

- **Why:** intrinsic reward is a training aid, not the world's question. In the
  drive, changing it counted as a different drive and blocked transfer.
- **Status:** built in 0.2.1 as
  [`learner.intrinsic`](../config-schemas/learner.md#curiosity).
- **Amended:** 20–21 December 2026, [world, payment and
  judgement](#later-amendments): keep novelty with the learner.
- **Transfer:** decided 23 December 2026. A curiosity change is reported and
  does not block a [transfer](BAC.md#210-transfer). Until then the reward check
  still included curiosity. The donor's scores contain the novelty it was
  paid, so the report says that too. Exact resume still checks curiosity.
- **Day length:** a transfer to another day length is refused where a drive
  term depends on it, because the drive then pays for different ticks. Where
  only the curiosity weight reads it, both lengths are reported.

### Libraries

<a id="q60"></a>

#### q60 · A template may use another template

Decided 12 December 2026. A template may use another template, pinned by
version. Everything expands in the end to primitives.

- **Why:** libraries then depend on each other, so a fix to one `std/` template
  reaches every library built on it.
- **Status:** planned in A48.
- **Amended:** 20–21 December 2026, [composition](#later-amendments): a
  dependency cannot enable an advanced operation for itself.

<a id="q61"></a>

#### q61 · User libraries can be shared

Decided 12 December 2026. A user's library may be used outside the pack that
wrote it. It has its own namespace and version, is imported by name and is
hashed as expanded, like `std/`. Where shared libraries live is left for later.

- **Why:** this allows an ecosystem of libraries, which will need a place to
  live and a rule on who may publish.
- **Status:** planned in A48.
- **Amended:** 20–21 December 2026, [composition](#later-amendments): enabling
  advanced operations stays with the experiment.

### Space, settings and access

<a id="q62"></a>

#### q62 · Vision and day length are defines

Decided 12 December 2026. `active_vision`, `vision_range`, `active_temporal` and
`day_length` are defines, like the stratum and arena. They move into
`level.yaml` ([q46](#q46)).

- **Why:** a user who changes what agents see, or how long a day is, no longer
  has the same world.
- **Status:** built in 0.2.1.
- **Amended:** 20–21 December 2026, [space](#later-amendments).
- **Clarified:** 21 December 2026, [clocks and dates](#clocks-and-dates): this classifies the current
  settings. An authored calendar needs none of them. [Experiment
  values](#experiment-values-and-level-overrides): they can come from VFS
  constants.

<a id="q63"></a>

#### q63 · Mixed axes are refused for now

Decided 12 December 2026. A space that mixes continuous and discrete axes is
refused until a reference experiment needs one.

- **Why:** how metrics, movement and partial visibility combine there is not
  settled.
- **Status:** refused. See [mixed
  axes](STRATA.md#11-mixed-discrete-and-continuous-axes-target-not-built).
- **Amended:** 20–21 December 2026, [space](#later-amendments): still deferred
  on these terms.

<a id="q64"></a>

#### q64 · Privileged reads are for training only

Decided 12 December 2026. A brain may read beyond its agents' observations for
training only, never when acting. The read is declared per brain. It comes with
a learner beyond DQN.

- **Why:** it is not needed while cooperation uses a shared team reward
  ([q40](#q40)).
- **Status:**
  [planned](VFS.md#11-access-control-with-several-agents-and-brains-target-not-built).
- **Amended:** 20–21 December 2026, [acting and learning](#later-amendments).

<a id="q65"></a>

#### q65 · No separate boundary between rival brains

Decided 12 December 2026. Competing brains get no access boundary of their own.
Access stays per variable and per observer instance, and brains act only through
agents.

- **Why:** this sets what rival brains may know about each other, and so the
  fairness of any competition result.
- **Status:** planned.
- **Amended:** 20–21 December 2026, [acting and learning](#later-amendments).

<a id="q66"></a>

#### q66 · More kinds of reader come with step B

Decided 12 December 2026. A richer actor set, with more readers and writers than
engine and agent, is built with several agents per world, not before.

- **Why:** access control is not built ahead of what it governs.
- **Status:** planned in A46.
- **Amended:** 20–21 December 2026, [acting and learning](#later-amendments).

## Earlier decisions without a number

### Primitives and value-add

11 December 2026. An object and an array of objects are primitives. An item is
an entity in the system. Using an array of objects as an inventory is value
added on top. So are pick-up and drop commands, weight and splitting stacks.
The core should contain no inventory system. Hamlet may supply one as a template.

- **Why:** the original C language shows the pattern. A small language and a
  bare library came first. Names chosen early were then hard to change once
  people depended on them.
- **Amended:** 20 December 2026, [authorship and
  collections](#authorship-and-collections). 21 December 2026, [what belongs in
  a VFS library](#what-belongs-in-a-vfs-library).

### Templates are made only of primitives

12 December 2026. A template adds no behaviour of its own. It expands to
primitives and nothing else. An inventory as a whole (the array, ownership,
stacks, sorting and item commands) is a template.

Anyone can write a library of templates. Authors write it in YAML or a similar
markup that defines relationships between primitives and compiles to something
fast. They never write Python. Something an author cannot build this way is a
gap in the primitives.

- **Why:** the system stays usable without code from end to end.
- **Status:** [planned](PRIMITIVES.md#4-templates-target-not-built) in A48.
- **Amended:** 21 December 2026, [what belongs in a VFS
  library](#what-belongs-in-a-vfs-library): an inventory is a library whose
  rules the author defines.
- **See also:** [q10](#q10), [q13](#q13), [q14](#q14), [q52](#q52), [q60](#q60)
  and [q61](#q61).

### Order of the brain designs

11 December 2026. Cooperating and competing brains are both in scope, and
cooperating comes first:

1. One brain per agent.
2. Several brains cooperating inside one agent. Four brains could each control
   one limb of a robot, or one brain could pick a drink and another pour it.
3. Several brains competing inside one agent.

Brains that compete across agents, each playing its own, also stay in scope.
[q42](#q42) covers shared and separate networks and [q54](#q54) the order of the
first steps.

- **Status:** [planned](AGENTS.md#4-binding-brains-to-agents-target-not-built).

### Token identity

12 December 2026. These rules decide which entities a brain can tell apart. The
[design](../design/token-identity-v3.md) gives the reasoning and [VFS
§5.1](VFS.md#51-tokens) the current behaviour.

- **Learned identity follows the entity.** A learned slot identity is keyed by
  the variable, affordance or effect it binds, not by its slot. Measured error
  on transfer without further training was 0.020 against 0.187 before, as good
  as traits declared by a designer. It also tells effect twins apart.
- **Traits.** Each family declares one root mapping,
  `traits: {role: [entity, ...]}`, or `traits: {}` for none. Each family has its
  own vocabulary. A variable of an item profile is spelled `profile:id`.
- **Twins under `slot_identity: none`.** The rule depends on the brain:

  | Brain | Rule |
  | --- | --- |
  | Flat MLP | Never refused. It reads slots by position. |
  | Feedforward set brain | Twins are refused. |
  | Recurrent set brain | Twins compile with a warning and a `history_only` stamp. |
  | Linear row encoder with mean pooling | Kept as a weak baseline. Twins whose presence varies are refused. Twins that are always present compile. |

  The mean-pooled brain is stamped `sums_only` for each token type with two or
  more slots that carry a value, under either setting. Under `learned`, a level
  where the identity could have no effect is refused.
- **Typed tokens** (August 2026). Observations are typed tokens. Row width is
  fixed by type, a payload carries declared parameters and never a name, and a
  flat network reads the same rows by position.
- **Stamps enter no hash.** They are written to the run's records, checkpoint
  and evaluation report.
- **Items and agents.** An item token carries no profile, so instances are
  interchangeable to the brain. An item's state joins to it through its slot.
  Agents have no key while each world holds one.
- **Room for several agents.** There is no embedding per slot for a dynamic
  type, no key that contains a slot index, no branch on the names `item` or
  `effect` and no assumption that an agent variable has one owner.

**What the evidence covers.** Recurrent brains recovered twins from history when
the twins' rules differed. They were 1.25× to 10.5× slower than with learned
identity, and 2 of 5 seeds failed on one setup. This was supervised learning on
one toy dynamic. Reinforcement learning with sequence replay was not measured.
Twins whose rules are equal can never be told apart, and the compiler cannot
detect that case. The `history_only` stamp is a warning, not a pass.

- **Status:** built in 0.2.0.
- **Amended:** 13 December 2026, [the item slot
  field](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec). 16–17
  December 2026, [item type identity becomes observable where
  declared](#item-identity). 18 December 2026, [groups and
  capacity](#a44-groups-and-capacity).

## 13 Dec 2026

<a id="13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec"></a>

### Decisions after a check against the merged code

The numbered decisions were checked against the code merged by 13 December
(`00f971ec`, pull requests #121 to #125).

- **q27, q30, q32 and q58 stand.** Four pull requests had landed against them on
  12–13 December: the unfiltered `sum_agents` family (q27), one `structure`
  token per blocked cell with no cap (q30), `time_in_window` with an explicit
  period (q32) and a separate world-roster JSON file (q58). The code changes to
  match. Release 0.2.1 did this.
- <a id="q53a"></a>**Item join (q53a).** The token identity design assumed that
  an item's own token and its state rows shared a slot. In the code, the `item`
  token's `owner_slot` described the holder's inventory slot, while the item's
  `variable_element` rows carried the item's own slot. The item token therefore
  gets its own slot field beside the holder's slot. Built in 0.2.1 as
  `item_slot`, with encoding `token-2.1` ([items
  reference](../config-schemas/items.md#item-observations)). Groups and capacity
  (A44) now let the author choose which collection supplies `owner_slot`. The
  [20 December decision](#authorship-and-collections) puts pickup, use and drop
  in editable pack programs. The engine supplies only the underlying operations.
  See [the primitive test](PRIMITIVES.md#2-what-a-primitive-is).
- **One more schema change.** The Q head fields (q57), region tokens (q30), the
  item slot field and the leftover hidden defaults (q18) go in one change, so
  packs and checkpoints break once.
- **q34 is revised.** Keep live random state inside an episode, since it works
  and is tested. Re-seeding the effect streams at episode boundaries stays as
  built.
- **Gaps are marked.** The README says what Hamlet is meant to do and marks
  where the code does not yet do it, held-out evaluation at that time for
  example.
- **The learning check** landed in #125. L0_5_dual_resource and
  L1_full_observability only tied a policy that waits. Whether that was enough
  to begin step B was settled on [16 December](#step-b-and-teaching-quality).

Release 0.2.1 combined these changes with the level fold, declared measures,
learner settings and explicit fields in one migration, so each affected format
version changed once. The [integration
record](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/planning/release-0.2.1/WORKPLAN.md)
tracks the result, including the item slot and held-out evaluation.

## 15 Dec 2026

### Terminal precision

Keep comparing the stored float32 values. Rounding may shift a terminal by a
tick. Have `check` warn about sampled thresholds close to the rounding error.
The warning is advisory. It does not change a predicate, the winning terminal or
the tick when an episode ends. No tolerance field is needed in packs.

**Status:** built in 0.2.1.

## 16 Dec 2026

### Step B and teaching quality

Work on several agents per world (step B) may begin. The quality of the teaching
levels is tracked separately.

The [held-out study](../experiments/learning-0.2.1.md) completed the evaluation
requirement. The single-agent levels still need investigation. With exploration
off, the trained L0_5 and L1 checkpoints chose WAIT throughout evaluation. That
investigation is [#213](https://github.com/tachyon-beep/hamlet/issues/213).
Other work without an issue at that date is in the [activity
catalogue](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/planning/release-0.2.1/ACTIVITIES.md).

### Item identity

**16 December.** Item type identity becomes observable where the author declares
it. It is built with groups and capacity (A44).

The question came from [issue
#135](https://github.com/tachyon-beep/hamlet/issues/135). Under the [earlier
observation rule](VFS.md#earlier-decisions), a slot links an instance to its
exposed state and does not identify the authored type. The
[review](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/design/item-identity-review.md) considered what a policy can
distinguish and what survives transfer to a pack with different types or
capacity. It also measured that set brains did not learn the join from item to
state with the slot coordinate of that time, so A44 decides that encoding again.
The part of the recommendation that changes no contract is built: `check`
reports [aliased item
types](../config-schemas/items.md#what-the-brain-sees-of-an-item-type).

**17 December.** The whole recommendation is accepted. This revises the [12
December rule](#token-identity) that the observation carries no fact about item
type. Identity is keyed by item type, and the declared spelling is
`identity: observed | interchangeable`. The [selector
design](../design/item-identity-selector.md#rulings-and-what-remains) lists what
was settled and what waited for A44.

**Status:** built in 0.2.1 with [groups](#a44-groups-and-capacity).

## 18 Dec 2026

### A44 groups and capacity

The [A44 plan](../design/a44-groups-and-capacity.md#rulings-18-december-2026)
was corrected after an independent review on 17 December. Its five
recommendations are accepted as written:

1. One pooled item arena with a selector lane on the item row. A group's
   capacity is a limit on live instances. The design of 17 December stands; a
   block of rows per group is not built.
2. The two `effect_`-prefixed hash keys keep their names in A44, and the lane is
   present only where a level has an observed item group. This sets aside the
   part of the 17 December decision that had A44 rename them.
3. A `groups` family is declared now, in all 61 packs. A45 and A46 each add a
   required field to it.
4. `item_slot` and `owner_slot` stay published. A `token_set` encoder that joins
   item state does not read them, if the A44 join measurement confirms the join
   and the zeroed arm on rollouts. Otherwise they are read as now.
5. The encoder-side join is a declared, required setting of the `token_set`
   encoder.

**Status:** built in 0.2.1.

## 19 Dec 2026

### A44 measurement outcome

The condition in decision 4 above resolved to **4(a)**. Zeroing the two slot
coordinates improved withheld-slot means in all eight M1 comparisons but
worsened seen-slot means in three. Both `item_join: coordinates` and
`item_join: members` therefore retain the two coordinates. The
[production confirmation](../experiments/a44-encoder-join.md#p3-confirmation-on-the-integrated-compiler-and-networks)
supports the member join on the tested training slots. See [VFS §9](VFS.md#9-variable-groups-and-instancing)
for the implemented group and selector contract.

## 20 Dec 2026

### Authorship and collections

**Amends q10 and q11.** This applies to [A44 §2.4](../design/a44-groups-and-capacity.md#24-membership-and-bag).
Authors must be able to build inventory from general VFS primitives. A [VFS library](#what-belongs-in-a-vfs-library)
may package those declarations for convenience. The author can edit, replace
or omit the library. It adds no engine behaviour.

If a faithful solution requires Python or is impractical to author or run,
investigate the missing capability. Prefer the smallest reusable operation
that resolves the gap.

[The authoring test](PRIMITIVES.md#2-what-a-primitive-is) applies to the
language, examples and any future libraries. The author needs no Python.

## 21 Dec 2026

### Later amendments

**20–21 December 2026.** This table indexes the decisions recorded in the
[design pages](../design/capability-map.md) and the numbered decisions they
amend. The linked pages supply the wording and qualifications. A numbered
decision and a design page can both apply. Their examples, suggested syntax,
benchmarks and alternative implementations are illustrative.

| Topic and earlier decisions | Decision to carry forward |
| --- | --- |
| Scope and timing · q1, q22, q54 | Fix current defects and restore proven losses first ([the scope at that time](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/README.md#where-recovery-ends)). Where a replacement will overtake a repair, preserve the outcome through that replacement. Unwired plans and new capabilities can follow unless a current experiment needs them. Automatic advance and retreat for one learner came first and is built as [practice](../config-schemas/practice.md). The [next milestone](../roadmap.md#two-workers-in-one-world) adds a second worker by configuration at fixed world count with a shared brain. Keep the full rivalry example and separate networks in scope. |
| Composition · q10–14, q60–61 | Apply the [authorship amendment](#authorship-and-collections) to effort and repeated cost. Prefer VFS definitions, preserve permissions, seeded draws, timing, masking and validity, and require [explicit enablement](../design/authoring-from-primitives.md#advanced-primitives-and-explicit-enablement) by the experiment even for bundled libraries. |
| Diagnostics · q25 | [Warn as soon as the facts permit](../design/brains.md#when-should-the-author-see-a-warning). Report predictable consequences at compilation and selected preflight. Qualify sampled findings in `check`. Preserve deliberate expensive experiments within technical and authored limits. Invalid settings still fail. |
| World, payment and judgement · q3, q16, q19, q40, q59 | [UAC supplies facts and stopping predicates](../design/worlds.md#decisions-from-the-walkthrough). [BAC owns reward](../design/brains.md#reward-functions-belong-to-brains) expressed through VFS. Keep novelty configuration with the learner. Separate delivered reward, training targets and optional measures. An event can be reported without ending anything or implying a winner. |
| Acting and learning · q4, q9, q41, q44, q64–66 | Keep the fixed pipeline. Distinguish [models, brain copies, teachers and learners](../design/brains.md#decisions-to-preserve). Support rule-only policies, optional beliefs and foresight, addressed signals, explicit memory ownership and component training. Hard vetoes constrain exploration. Only an authored legal default that passes them can act. A student can imitate proposals and executed actions with separate weights. Observed consequences attach to execution. |
| Space · q30–33, q62–63 | [Discrete lines and direct control belong in core](../design/space.md#what-belongs-in-the-design). Paths can trigger rules between decisions. Declare location or aspatial participation explicitly. Network space is extended. Keep continuous walls and mixed axes deferred on their existing terms. [Move functions](#move-functions) amend the movement-cost part of q31. Use actual [representation limits](../design/authoring-from-primitives.md#spatial-dimensions-without-a-fixed-ceiling). |
| Arrivals | [Authors write both rules](../design/worlds.md#authoring-retries-and-placement-candidates) for a refused arrival: when to retry and how many positions to try. Either can vary alone, without Python. Both are fixed today, with the interval kept and one position tried for a random replacement. |
| Sharing · q17, q35, q49 | [A standalone experiment](../design/compiler.md#decisions-from-this-review) preserves inspectable expanded declarations. Keep the original fixed and identify editable forks. A declared teaching input may receive compatible lessons later. Record which lessons arrived and the intervention. |
| Assessment · q20, q29, q56 | Keep publication at experiment scope. Allow a [labelled information comparison](../design/variables.md#what-did-the-worker-learn) across independently admitted checkpoints with the physical problem, inputs, protocol and measure matched. Keep practice and validation separate from final evidence. |
| Execution · q34, q36, q45, q47, q51, q55 | [Preserve episode continuation](../design/execution-and-training.md#decisions-from-this-review). The wider design includes completed-tick saves, continuing worlds, typed external events, trial sets and validation selection. A continuing world can advance a reward ramp by ticks or VFS-defined events. Keep fixed terms, rescoring evidence and an independent progress measure. A developer must be able to continue training through their own plugin. |
| Visualisation | [Six decisions](../design/visualisation.md#decisions-from-this-review) cover following real training, separate human demonstrations, restricted standalone replay, spatial exploration, frozen-brain questions and authored sensors. Following real training is built, one world at a time. The other five are [later work](VISUALISATION.md). |

### Independent branches and bounded allocation

**21 December 2026.** [Five changes](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#five-approved-repairs)
to commands and claims are approved and built: bounded execution within a tick,
checks of destination and capacity, analysis of indirect conflicts, an order for
delivery and a general VFS replacement for typed allocation. They followed
[two investigations](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#two-investigations-before-relying-on-these-operations)
of typed holders and indirect command writes.

An ordinary list expresses sequence. Every branch of `parallel` starts
from the same entry state, including reads in immediate hooks. Siblings
cannot implicitly settle conflicts by executing first. Require disjoint
mutations or one explicit authored resolution. Scheduling happens now,
delivery has its own order and live inputs. Bound work even when one
job can keep scheduling its successor in the same tick.

Preserve first-free selection, typed world-local holders, a result per
attempt and selective release as general [VFS operations](VFS.md#64-occupancy-claims).
The author supplies capacity policy, eligibility, repeat handling,
allocation order and consequences. A technical limit can stop a run.
It cannot choose the experiment's winner or discard excess work silently.

### Clocks and dates

**21 December 2026 · clarifies q10, q32, q46 and q62.**

The author builds time of day and dates from ordinary VFS primitives.
A likely convenience is a **VFS library**, written in the same declarations
available to authors. No calendar-specific implementation belongs in Python.
The performance goal is for compiled VFS to serve this use directly.
Investigate repeated cost in compilation and execution before considering
a missing general operation. No library name, calendar convention or
performance figure is decided.

The engine supplies the decision tick. Authors define time of day,
operating windows and progress in VFS at the appropriate scope. The
runtime can execute a compiled timer efficiently. The author determines
what advances, interrupts and completes the work. Preserve existing
timing, observations and reproducibility when changing the interface.
See [the clock example](PRIMITIVES.md#clocks-and-dates), [today’s
wiring](STRATA.md#9-time) and the [history of the split](#time-in-vfs).

q32 chose the period source for the existing `time_in_window` helper.
q46 and q62 specify where the current level settings live and how to
classify edits. Those decisions still explain the format. A calendar
composed from VFS needs no level switch. Keeping time is independent of
scheduling delayed work, ending an episode or advancing a curriculum.

### What belongs in a VFS library

**21 December 2026 · clarifies q5 and q10–14.** Inventory is the
reference example. An object is a group instance. A collection is a
bounded member holding references. The author defines ownership,
eligibility, carrying limits, stacking, splitting, sorting, transfer,
use and disposal. A supplied library and a user library have exactly the
same operations available as a hand-written pack. Each can be replaced
by its visible expansion.

The earlier acceptance of items as entities concerns the ability to
represent an object. It grants no special status to an item catalogue,
item-specific timers or inventory commands. Preserve capabilities
when replacing the [current specialised paths](UAC.md#64-inventory-as-an-authored-program).
[The general VFS rule](../design/authoring-from-primitives.md#prefer-vfs-for-definitions)
also covers the values, conditions and transformations in spawning,
interaction and effect programs. See [which settings belong in VFS](PRIMITIVES.md#which-settings-belong-in-vfs)
and [how the item system arose](#items-and-inventory).

### Experiment values and level overrides

**21 December 2026 · applies to q10–18, q35, q46, q51 and q62.**
Authors must be able to implement any experiment state value in VFS.
World settings should generally accept VFS definitions, including
constants where the compiler needs a fixed value. The same principle
applies to each brain’s reward and teaching weights. If the author
cannot extend a clock into a shift system without Python, find the
missing [primitive or connection to a consumer](VFS.md#experiment-values).
The engine remains responsible for enforcing types, access, isolation
and the timing of reads and writes.

**A level may override a pack constant for a level-scoped product.**
If the change would also specialise a shared product, require an explicit
declaration that the product varies by level. Trace indirect dependencies
too. Refuse an undeclared split and identify the affected uses. Never let
compilation order select a value. Show the effect on geometry, layout,
identity and transfer before launch. This concerns compilation. It gives
no new authority to edit a definition during a run. Existing field
restrictions still apply. In particular, q29 keeps [exposure](VFS.md#44-experiment-wide-exposure-and-per-observer-masks)
at experiment scope even when a level specialises a related capacity.

See [constant resolution](COMPILER.md#constants-and-level-overrides)
and the [design examples](../design/compiler.md#level-overrides).
The [compiler quality pass](COMPILER.md#compiler-quality) describes how
to support this design. Declaration syntax and the choice of optimisation
algorithms remain engineering work. Today the compiler parses concrete
settings before it resolves general expressions.

<a id="choices-for-the-owner"></a>

### Decisions from the three audits

**21 December 2026.** Eight decisions followed three audits of the design.
The first is built with [practice](../config-schemas/practice.md). The other
seven settle intent and are not built. Each chapter records its implementation status,
and the [roadmap](../roadmap.md) covers later work.

**Authors must ultimately be able to define experiment behaviour in VFS.**
That includes the rules that decide who acts, which examples teach a
learner, what passes to a replacement and how evidence is selected.
Provide typed inputs and operations at the relevant boundary. An author
can change a policy without adding Python or choosing from a fixed list
of scenarios. The engine enforces permissions, compatible state, reliable
evidence and reproducible execution. The [design](../design/authoring-from-primitives.md#authoring-the-eight-decisions)
shows how to distinguish a rule the author controls from a guarantee
the engine must enforce.

#### Changing lessons

**1. Replay after a lesson change.** Require an explicit
VFS eligibility rule over permitted evidence. Keep the collection
task, original payment and realised draws with each retained example.
Define in VFS what happens to applicable priorities and scaling history.
Permission to retain an example and permission to sample it are distinct. Recheck
rights, lifetime and compatibility when using it.

**Status:** the rule is [built](../config-schemas/practice.md#replay-after-a-change).
It reads two numbers, the stage that collected the example (`collected_stage`)
and the stage in progress (`active_stage`). It cannot yet read other evidence,
such as a payment, an ending or an example's age.

In the [fixed-reward example](CAC.md#two-tasks-in-one-run), keep
compatible, permitted examples from both tasks with their priorities
and scale. An author can instead select only examples from the active
task. Neither policy is automatic. [Practice progression](../../openspec/specs/practice-progression/spec.md)
requires an exact continuation under the declared rule. Resolve conflicting
controls explicitly under [the curriculum rules](CAC.md#5-the-compiler-checks-every-stage).

#### Evaluation and participant decisions

**2. Last participant leaves · Step B.** A world may advance with no
actors when the author defines in VFS how unattended work advances and
how the world ends or receives a new participant. Honour an existing
world stop. Diagnose missing policy if the world can remain empty
without one. A departed worker makes no more decisions. See [the
Schoolyard example](../design/schoolyard.md#after-the-last-worker-leaves).

**3. Donor exposure · evaluation.** Preserve an otherwise admissible
descriptive comparison when exposure is unknown or overlaps evaluation.
Withhold an unseen-case claim unless relevant history is demonstrably
disjoint, including inherited training, teaching and selection evidence.
VFS can select eligible cases and apply stricter criteria. It cannot
certify missing history. [Comparison rules](EXPERIMENTS.md#4-comparing-experiments)
still apply independently.

**4. Hard vetoes · learning.** A constrained objective values only
world-legal successors permitted by the relevant brain. Apply that set
to [successor selection and valuation](../design/brains.md#which-choices-can-teach-a-value).
Require a separate explicit objective for an unrestricted estimate over
world-legal actions. VFS defines vetoes and their exceptions. An extra
estimate cannot override the acting veto, including during exploration.

#### Later learning choices

**5. Shared live parameters.** Start with one accountable updater per
live parameter set. Several participants may share a model and several
permitted objectives may contribute to its update. VFS defines their
eligibility, timing, weights and freezes. [Update ownership](BAC.md#43-binding-and-scoping)
must remain unambiguous. Independent writers to the same live weights
are outside this first design.

**6. Layer settings need a layer.** Reject
`activation`, `layer_norm` and `dropout` on a `q` head with `hidden: []`.
Require them independently of the encoder when the head has hidden
layers (q57). [Reject obsolete declarations](COMPILER.md#122-refusing-what-parses-but-cannot-run-target-partly-built).
VFS inputs remain subject to the same applicability rules as literals.

- **Widened:** 23 December 2026. The rule also covers a `flat_mlp` encoder
  with `hidden: []`, which had the same fault.
- **Status:** [built](BAC.md#22-brain-slots) with configuration schema 9.0.0.
  The `dueling_q` contract is unchanged.

#### Later product scope

**7. Evolution.** Require explicit inheritance choices for parameters,
target state, optimiser, replay, memory and progress. Authors define
selection, replacement and inheritance in VFS. Check each choice for
compatibility, ownership and continuing access. Preserve lineage and
the effective decision for each component. See [evolution](EXPERIMENTS.md#6-evolution-in-the-box-target-not-built).

**8. External training.** Start with a stateless token-set encoder, a
Q head and one-step DQN. Demonstrate an update to inherited parameters
from new play through the developer's plugin. Preserve the experiment's
VFS-defined behaviour and its input, action, reward and training contracts.
The [first profile](EXPORT.md#which-combinations-can-travel) sets the
initial handoff scope. Flat models and recurrent memory remain separate
extensions.

## 22 Dec 2026

### Template defaults and execution limits

**22 December 2026.** A template may carry defaults for
its own settings, such as 24 hours in a day in `std/time`. They show in
the compiled pack before the run. A template never sets an execution
limit. Only the pack or its starter can. A limit covers the whole world,
so two templates could otherwise bring different values, and importing a
library must not change the experiment's own settings.

The execution limits themselves are required declarations with no engine
fallback, and starters carry the documented starting values. The limits are
built as [`execution_limits`](../config-schemas/effects.md#execution-limits). See the
[declared limits](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-complete-command-isolation-and-allocation/design.md#declared-execution-limits)
and [`std/time`](PRIMITIVES.md#41-the-standard-library-target-not-built).

### Agent rows in loops

**22 December 2026.** Two rules follow from
[a loop that crossed worlds in a test](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-complete-command-isolation-and-allocation/design.md#the-cross-world-loop).

| Choice | Decision | Policy it settles |
| --- | --- | --- |
| Which agents an expression can name | The compiler refuses a `for_each` agent row unless it provably names an agent of its own world, by the rule that already governs reference writes. | A pack never depends on how many worlds share the batch. |
| A null `agent_ref` | The loop visits nobody, as it does for an empty collection. | An author who treats an unset reference as a mistake tests `is_null` explicitly. |

Built. See [`for_each`](../config-schemas/effects.md#for_each-command).

### Move functions

**22 December 2026 · amends q31 in part.** Strata provides
a hook for each command and the author has to attach a move function to
it. The command sets the move vector. The function decides the real
movement, if any, and the standard move is times 1.0. The compiler takes
exactly one function per command. That function is ordinary in the C
sense: small, and free to call helpers, including one that records the
unmodified move in VFS. A physics template supplies gravity, drag and lift
as functions the author can call or replace.

Four rules complete the decision.

| Choice | Decision | Policy it settles |
| --- | --- | --- |
| Longer moves | A move function may send an agent further than the command requests, with no automatic charge. | Charging for distance belongs to the author. |
| Legal moves | The mask judges the move the agent requests, not the one the function returns. | A list of legal choices does not reveal physics the brain has not been shown. |
| Helper writes | A function lists every variable its helpers write, checked by the compiler. | A library cannot begin changing an author's state without a line in the author's file. |
| Tick length | A pack declares the length of a tick once. Templates take it from there and never supply their own. | A tick has one real-world length, so time and physics templates cannot disagree. |

**What changes in q31.** The original wording said rules "can't teleport
around movement costs". The first half stands. Strata owns position, no
rule or function can set a coordinate, and walls and edges still block.
The cost half is superseded for move functions. A long move is free unless
the author charges for it. [q24](VFS.md#43-engine-dynamics-and-the-write-check)
had already made movement costs ordinary authored rules.

Move functions are built. Physics templates are not. Today the length of a tick is
an ordinary authored variable, and nothing enforces a single declaration. See the
[`functions`](../config-schemas/functions.md) and [`movement`](../config-schemas/movement.md)
references and the [side view example](../../examples/side_view/README.md). The [design](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-attach-move-functions/design.md)
gives the reasons for the engineering choices.

## 23 Dec 2026

### The compiled config governs its run

**23 December 2026.** A pack is a contract with the engine. A run that breaks
the contract loses the protection it gives, including resume. This holds for
every field in the contract, even one that looks cosmetic, such as an item's
icon. To compare two versions, design them as [two
contracts](../config-schemas/comparison.md) from the start.

**The config is source code**, written in place of Python. The author may never
see it as text. It may appear as a form with drop-down lists, sliders and check
boxes, or as a chat with a language model. Whichever way it is written, the
compiled pack is the contract. This extends [q23](#q23) and [q52](#q52).

**Status:** the contract is built. The other ways to write a pack are not. The **Identity** column in [declaration
families](../config-schemas/declarations.md#closed-declaration-families) shows
what must stay the same to resume. Two ways to [loosen the
rule](#proposals-not-decided) are proposed and not decided.

### Sharing a run or a brain

**23 December 2026 · extends q36.** There are two ways to share a result.

- **The recipe.** Share the config and the seed, and let the other person train
  their own. A recipe also names the number of episodes and the [execution
  profile](RUNTIME.md#81-what-is-promised), which includes the Hamlet version and
  the device. Identical results are promised only on the same one.
- **The finished brain.** One [export](EXPORT.md#one-export-three-uses) holds the
  weights in a format that cannot carry code, the config, and a description of
  what the brain reads and can do. Hamlet supports playing it as exported.

Anyone may train an exported brain further, including one that was only partly
trained. That is a new run under a [new
contract](#the-compiled-config-governs-its-run), and Hamlet makes no promise
about the result. A studio's own plugin starts from the same export.

**Status:** the recipe works today, but nothing packages it. The export is not
built.

### The order of effects

**23 December 2026.** Active effects tick in the order they were created, oldest
first. The order holds within each scope of a world, across all its targets.
Interrupts, delayed work and collections already used creation order.

- **Why:** two effects that change one value can give different results in a
  different order, so an author has to know it. An order that depended on the
  target would favour one worker once a world has several, which
  [q38](#q38) rejects for simultaneous actions.
- **Place:** a renewal or a merge keeps the effect's place. A replacement is a new
  effect and takes a new one.
- **Scopes:** `global` effects tick first, then those on agents, items and
  affordances.
- **Not included:** authored priorities between effects.

**Status:** built. See [tick order](../config-schemas/effects.md#tick-order). A
later change to this order needs a new version of the effect semantics, so that an
older save is refused instead of continuing under other rules.

### Saves are read as data

**23 December 2026.** Hamlet always opens a save with the restricted reader. No
option, setting or argument loads one in a way that can run code.

- **Why:** a save is a file that people copy and pass on, and nothing in it needs
  code. If some state does not fit the reader, the state is stored in another way.
  The reader is not widened.
- **Limits:** the file's digest shows damage and not who made it. PyTorch's
  restricted loading can have faults. [SECURITY.md](../../SECURITY.md#trust-boundaries)
  therefore still says to open only files you trust.
- **Later:** the [dangerous mode](#proposals-not-decided) is still only a proposal.

**Status:** built. See [restore and its refusals](RUNTIME.md#84-restore-and-its-refusals).

## 24 Dec 2026

### A failed recording stops training

**24 December 2026.** A recording that cannot be kept stops the run, as before. The
error says that recording failed, and names the cause, the setting and the last safe
save.

- **Why:** a run that asked for recordings should not finish without them and say
  nothing.
- **Cost:** a full disk or a queue that is too small can end a training run. It
  continues from the last safe save.
- **Not included:** the live view never stops training.

**Status:** built. See [recording settings](../config-schemas/run.md#recording-settings).

### Where Hamlet runs

**24 December 2026.** Training, evaluation and the live server run on Linux. On any
other system each command refuses at the start with one plain message.

| System | Decision |
| --- | --- |
| Windows | Not supported now. A [port](../roadmap.md#authoring-and-compiler) is later work. |
| macOS | Not supported. |

- **Why:** runs and saves rely on Linux file locks, folder handles and extended
  attributes. Without the check a command failed with an import error, or after its
  first save.
- **Not affected:** `python -m townlet.universe` still checks a pack on the other
  systems.

**Status:** built. See [purpose and boundaries](RUNTIME.md#2-purpose-and-boundaries).

### A changed execution profile is a warning

**24 December 2026.** A resume continues when its [execution
profile](RUNTIME.md#81-what-is-promised) differs from the one in the save. It names
each difference first, and the run records where the change happened. Another device
is still refused.

- **Why:** a new library version or thread count can change the last digits, and an
  operator may accept that to finish a run. Curiosity state is bound to its device,
  so that check stays a refusal.
- **Limits:** the profile covers what is known to matter. It carries a version, so
  that a part added later is visible.

**Status:** built.

### Feature complete and full scope

**24 December 2026.** Feature complete is a milestone with a [meaning and an
order](../roadmap.md#feature-complete). An author can put several different agents
in one world, give them different minds, reuse and share the parts, and trust that
nothing the compiler accepts is ignored.

The milestone sets the order of work and does not cut the project. The
[roadmap](../roadmap.md) and the [capability map](../design/capability-map.md) hold
the full scope. An item leaves the roadmap when it is built, or when a decision here
says that it will not be.

| Item | Placed |
| --- | --- |
| [Settings tiers](EXPERIMENTS.md#5-settings-tiers-and-no-hidden-defaults) (q15, q16), and play against saved policies (q43) | In the milestone |
| [Completed-tick saves](../design/execution-and-training.md#save-the-turn-you-just-finished) and continuing worlds | After it |
| Demonstrations and teachers, [scheduled reward weights](CAC.md#scheduled-reward-changes) (q55), [observation gates](UAC.md#111-declared-observation-gates-target-not-built) | After it |
| [Sets of trials](../design/execution-and-training.md#run-a-set-of-trials) and validation worlds | After it |

**Status:** not reached. [Repairs to 0.3.0](../roadmap.md#repairs-to-030) come first.

## Proposals not decided

These ideas are recorded so that nobody mistakes them for decisions. None of
them is required.

**Raised beside a numbered decision**

| Beside | Proposal |
| --- | --- |
| [q4](#q4) | Require the discount γ on each brain, with no default. |
| [q5](#q5) | Keep "agent", "item" and "affordance" as the author's words, through templates over the one group mechanism. |
| [q15](#q15) | Treat `learner`, `brain`, `evaluation` and `run.envelope` as operator config, and `run.identity` (seed, worlds and episodes) as user settings. |
| [q18](#q18) | Bring in compiler enforcement together with starters, so beginners are not shut out. |
| [q19](#q19) | Refuse, at compile, any annealing that names no measure. The compiler already refuses `adaptive_rnd` without a progress measure. |
| [q22](#q22) | Add a reference experiment for items and effects. [Lunchbox and Workshop](REFERENCE_EXPERIMENTS.md#what-can-i-run) now exercise both. Whether they are that experiment is not decided. |
| [q25](#q25) | Build `rank_scaled` normalisation once several agents share a world. The [roadmap](../roadmap.md#brains) lists it. |
| [q61](#q61) | Where shared libraries live and who may publish one. |
| [Templates](#templates-are-made-only-of-primitives) | Call a primitive an "atom" and a template a "molecule". The documents keep "primitive" and "template". |

**Raised beside [the compiled config governs its run](#the-compiled-config-governs-its-run)**

- A compiler flag, perhaps named `volatile`, that lets an author say a field may
  change without a refusal. The rule stays the same. An author who marks a field
  volatile gives up the contract's protection for it, and says so in the pack.
- A second path for changing a pack partway through an A/B test.

**Raised beside [sharing a run or a brain](#sharing-a-run-or-a-brain)**

- A dangerous mode, after the first release that has export. It would allow the
  import and export of full checkpoints, which can run code when they are opened. The
  operator would have to edit a setting that is deliberately hard to reach and
  says that they know the risk.
  The setting would live on the operator's machine and never in a pack, so that
  a downloaded pack cannot turn it on.
  [Saves are read as data](#saves-are-read-as-data) and no unsafe loading is left, so
  this mode would have to add it back and amend that decision.

**Described in a chapter**

- [A family for brain pairings and
  scopes](COMPILER.md#121-one-compiler-for-world-and-brain-target-partly-built),
  compiled and hashed like any other. The `bindings` syntax and [named action
  heads](AGENTS.md#41-cooperating-and-competing-brains) belong to it.
- [Relations as groups](VFS.md#93-relations-between-instances) whose members
  include two typed references.
- [Wider readers and exposure](VFS.md#112-proposed-shape), relative to the
  observing instance.
- [Mixed axes](STRATA.md#11-mixed-discrete-and-continuous-axes-target-not-built)
  declared per dimension.
- [One listing of
  templates](PRIMITIVES.md#41-the-standard-library-target-not-built) for the
  front end and `inspect`.

## Background

These two histories explain how the clock and item decisions came about.

### Time in VFS

The [current decision](#clocks-and-dates) restores the
explicit scope of the earlier VFS design. The history distinguishes the
appearance of a switch, the loss of design text and changes in execution.

| When | What changed |
| --- | --- |
| October and November 2025 | [An optional 24-tick day](https://github.com/tachyon-beep/hamlet/commit/3d44683f34c7acea91b4200e74032b3c2060d309) added two observation fields. The [7 November VFS guide](https://github.com/tachyon-beep/hamlet/blob/48c1ee2c4ca41cb39bc8faa760a5a1058e8ecda8/docs/vfs-integration-guide.md#L493-L497) already showed global time and weekday. The [15 November design](https://github.com/tachyon-beep/hamlet/commit/7c049b1345b9c2bbd29be9611799cb6695c73800) kept observation width constant for transfer. Stratum support reserved time fields, and the [curriculum switch](https://github.com/tachyon-beep/hamlet/commit/fcf039ee34313c65b3309d14edb050d6ee29fd37) let L0–L2 mask them and [L3 use them](https://github.com/tachyon-beep/hamlet/commit/65dd3b53b3c4a4cc0da4c3c175afabeaaafd7325). |
| 15 May 2026 | The [VFS design](https://github.com/tachyon-beep/hamlet/blob/2ec9290cafc9e95f64c8eda2291824004b93ac5d/docs/architecture/vfs.md#L117-L130) placed time of day, operating hours and multi-tick progress in scoped VFS variables. Its [progress example](https://github.com/tachyon-beep/hamlet/blob/2ec9290cafc9e95f64c8eda2291824004b93ac5d/docs/architecture/vfs.md#L1136-L1144) illustrated an author-defined transition. |
| August 2026 | The [observation decision](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/design/2026-08-22-token-observation-representation-design.md#decisions-this-design-is-built-on-22-august-2026) called for the tick as the time input. The [always-on tick](https://github.com/tachyon-beep/hamlet/commit/2d14d5f758e6e46a506f81b4253490071d828f7f) and [declared phase token](https://github.com/tachyon-beep/hamlet/commit/9563dc45bd79f52b73728c55ca7fc23b3d7b3817) implemented the observation path. Windows and other consumers still had separate dependencies. |
| 31 October 2026 | The [progress example was removed](https://github.com/tachyon-beep/hamlet/blob/dcf09db1d96c612d11da3a6fb1c6640659536797/docs/architecture/VFS.md#L1490-L1493) because packs lacked its inputs. The implementation generated the program. The design requirement itself remained. |
| 12–13 December 2026 | [An explicit period](https://github.com/tachyon-beep/hamlet/commit/022e16213912b3bb023bd99eb0172ec3b6286aaf) briefly replaced the fixed 24 in `time_in_window`. q32 chose the level period and [reaffirmed that choice](#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec). **On 13 December the [architecture rewrite](https://github.com/tachyon-beep/hamlet/commit/16bc0b2b9811659a317571caf47a5dada95bc9cb) removed the [explicit VFS assignment](https://github.com/tachyon-beep/hamlet/blob/00f971ec92f5a6c01a4ec1cf6337274132b80985/docs/architecture/VFS.md#L171-L172).** No decision retiring the broader authoring requirement was found. |
| 20–21 December 2026 | [0.2.1](https://github.com/tachyon-beep/hamlet/commit/2d9ea7ef429a33568fc821dcb3e48cb40e64aa42) moved the switch and period from curriculum to level (q46, q62) and implemented q32. [A later change](https://github.com/tachyon-beep/hamlet/commit/2ce7dbc0e275780dbeca95d46850290f97e95d74) removed the calendar requirement for multi-tick work. The existing window helper and observer paths still depend on the clock settings. |

### Items and inventory

The [7 November 2025 VFS goal](https://github.com/tachyon-beep/hamlet/blob/8e259a4ce6c15475e65240ae9baf159c682a2887/docs/tasks/GAP-001-VARIABLE-AND-FEATURE-SYSTEM.md#L352-L356)
already called for compiled definitions of hours and cooldowns. The
[18 November item plan](https://github.com/tachyon-beep/hamlet/blob/6199fcc063a3f144eaa3225bb8567a0493bd334f/docs/plans/2025-11-18-items-and-vfs-profiles.md#L61-L78)
put object state in VFS while [assigning lifetime, cooldown and
scheduling](https://github.com/tachyon-beep/hamlet/blob/6199fcc063a3f144eaa3225bb8567a0493bd334f/docs/plans/2025-11-18-items-and-vfs-profiles.md#L343-L357)
to a dedicated manager. [That manager landed on 20 November](https://github.com/tachyon-beep/hamlet/commit/5e83bb5d0e568f6272b63aad54a04f7f1b123548).
The split existed from the start.

The [December catalogue](https://github.com/tachyon-beep/hamlet/blob/16bc0b2b9811659a317571caf47a5dada95bc9cb/docs/architecture/PRIMITIVES.md#L93-L94)
treated an item **as an entity**. [0.2.1](https://github.com/tachyon-beep/hamlet/commit/2d9ea7ef429a33568fc821dcb3e48cb40e64aa42)
removed `items/inventory.py` and added authored collections. Its catalogue
also labelled the item group **and matching behaviour** as core. That
broadened the earlier decision. The [clarification](#what-belongs-in-a-vfs-library)
restores the distinction. [Object identity and collections](VFS.md#9-variable-groups-and-instancing)
are general capabilities. An inventory is a VFS library. The current
item-specific implementation still needs generalisation.

The [19 November 2025 effect design](https://github.com/tachyon-beep/hamlet/blob/fd1c1aaec788e48f8a6c674672d0fb38869729d2/docs/plans/vfs_uplift/2025-11-19-effects-system-design.md#L920-L925)
calculated intensity from an object’s state. On [2 September 2026](https://github.com/tachyon-beep/hamlet/commit/cb02851d2ac04ebc1fa9cdc4e2fb7f65518153e4)
the reference pack replaced a calculated intensity with `1.0` because
the compiled representation required a literal. That edit narrowed the
example. It establishes no prior working implementation. The early
[spawn quantity reference](https://github.com/tachyon-beep/hamlet/blob/9f631d64abd5d6df2ddc882c6f3d912f6a46804c/docs/plans/vfs_uplift/command_reference.md#L34-L43)
already specified a static integer. The requirement to support authored
calculations there follows from the [general VFS decision](../design/authoring-from-primitives.md#prefer-vfs-for-definitions).
