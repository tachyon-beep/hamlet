# Townlet (Hamlet): High-Level Design

This page covers what Hamlet is for, how its parts fit together and
which of them are built. The [status table](#4-honest-status) separates
current from planned work. Each chapter in the [document map](#5-document-map)
owns the detail of its subject. The [changelog](../../CHANGELOG.md) records
what changed. See the [README](../../README.md) for release status. The
[decisions page](DECISIONS.md) gives each numbered decision and its
[later amendments](DECISIONS.md#later-amendments). Use those decisions
for intent, and the implementation and tests for what the code does.
A proposal or an example alone settles neither question.

In names such as Universe as Code and Brain as Code, the code is the pack. You
write declarations, not Python.

## How to read these pages

Each statement in these pages is one of five kinds. This key says how
to tell them apart and where each kind is kept.

| Kind | How to recognise it | Where it is kept |
| --- | --- | --- |
| Required by a decision | A decision ID such as q27, or a link to a named entry. The design requires the outcome. It need not be built. | [Decisions](DECISIONS.md). Its [later amendments](DECISIONS.md#later-amendments) index the decisions recorded in design pages |
| Shipped | "Built" in a status table or status section | The [status table](#4-honest-status) below, each chapter's status section and the [configuration references](../config-schemas/) |
| Planned | "Target, not built", "Next" or "pending" in a heading or status row, usually with the decision that requires it | The chapter's target sections. The [roadmap](../roadmap.md) gives the order |
| A proposal | A block headed "Proposal". It is not required | The chapter, and the list of [proposals not decided](DECISIONS.md#proposals-not-decided) |
| An example | An example pack, design walkthrough or sketch. Its names, numbers and syntax settle nothing | [Design pages](../design/), [examples](../../examples/) and [reference packs](../../configs/reference/) |

## 1. What Hamlet is for

Hamlet (Python package `townlet`) lets an author describe a world, a mind
and an experiment in YAML. The compiler turns the pack into a frozen,
identified `CompiledUniverse`. The runtime uses batched PyTorch tensors to
run the experiment. Authors can change what a policy sees, what it can
do, what it learns from and how they judge the result.

### 1.1 Three users

Each audience gives us a way to judge the design. The
[vision](../vision.md#who-it-serves) describes the people behind them.

| Audience | What a good result lets them do |
| --- | --- |
| Gaming enthusiasts and ML fans, including students | Invent a mechanic, train an agent, watch it do something unexpected and change one rule without programming. The planned web editor uses the same declarations and diagnostics. |
| Game developers | Model the decision that matters, pre-train a brain and continue training it from experience in the real game. The developer owns the plugin. Hamlet owes a trainable model and a documented [interface](EXPORT.md#scope). |
| ML researchers | Describe different experiments, reproduce trials and compare results. Keep this longer-term use possible. Research adoption is a longer-term ambition. |

The **20-minute authoring target** is an ambition. The early
[reference sketches](REFERENCE_EXPERIMENTS.md) counted files and lines.
For a trial, record the author's experience, installed tools, starter,
instructions and help received. Time a first-time author from opening
the materials to running a changed rule and explaining the result.
For example, move a worker's shift across midnight and identify the
first affected decision. Record time spent waiting for a run separately.
A blank pack and an editable starter answer different questions.

### 1.2 Design rules

The first four rules are the authoring rule, which
[Primitives](PRIMITIVES.md#1-the-language-and-its-library) states in full.

- **Authors use primitives without code.** The demonstration curriculum
  and an author’s own pack use the same language, and no engine behaviour
  depends on a special name or convention. [Inventory](PRIMITIVES.md#inventory-as-a-vfs-library)
  and [calendars](PRIMITIVES.md#clocks-and-dates) show the VFS libraries
  this calls for. The [current item subsystem](UAC.md#64-inventory-as-an-authored-program)
  and [clock bindings](STRATA.md#9-time) still fall short of that goal.
- **Every experiment state value must be expressible in VFS.** World
  rules, rewards and other consumers read values through the same language.
  Follow [one clock into two different shifts](VFS.md#experiment-values)
  to see where context, authority and timing matter.
- **Authors define experiment behaviour in VFS.** The [eight decisions](DECISIONS.md#decisions-from-the-three-audits)
  extend this requirement through learning and evaluation. The design
  requires that a pack can decide which experience remains useful, when
  to update a shared model and what a replacement inherits. Only part of
  this is built; see the [status table](#4-honest-status).
- **Check practical cost.** Before adding an operation, apply the
  [primitive test](PRIMITIVES.md#2-what-a-primitive-is) to the
  smallest faithful composition and a second use, including the work
  repeated per world, actor, decision and update.
- **Make choices visible.** Require behavioural settings or show the
  declaration that determines them. The planned tiers apply per field
  (q15). They distinguish world definitions, operator configuration and
  user settings. Changing a field’s tier does not establish compatibility.
- **Preserve experimental meaning.** Respect declared access, units,
  order, timing and draw identity. Deliberate asymmetry and surprising
  learned strategies are valid. Diagnose impossible settings and broken
  computations. Warn about plausible but costly or ambiguous experiments.
- **Preserve capabilities across format changes.** Before 1.0 obsolete
  formats can be rejected explicitly. Change packs, readers and identities
  together. Account for each outcome before removing its old mechanism.

<a id="2-the-five-pillars-and-the-kit-around-them"></a>

## 2. The six pillars and the kit around them

[Curriculum as Code](CAC.md) joined the original five pillars under q45.
It has its own compilation step and run record in the design. The current
compiler has nine stages. The decision does not specify a tenth stage.

| Pillar | What it owns | Where the author sees it |
| --- | --- | --- |
| [Strata](STRATA.md) | Geometry, movement, reach and spatial visibility | Pack `stratum`, the selected level’s `arena` and `movement` where applicable |
| [Universe as Code](UAC.md) | World objects, actions, interactions, effects, events and ordered stopping rules | Groups and other world declarations, including `terminals` |
| [Variable & Feature System](VFS.md) | Typed state, access, expressions, timed writes and published observations | Group members, variables and expressions used across the experiment |
| [Brain as Code](BAC.md) | Decision policy, reward binding and learning | `brain.reward` selects `drive.id`. Brain, drive and learner each allow a pack default and a whole level replacement. |
| [Compiler](COMPILER.md) | Checked declarations, efficient execution plans, source locations and identities | One pack, all levels, diagnostics and inspection |
| [Curriculum as Code](CAC.md) | What may change during training and when, including the recorded transition | An optional [`practice`](../config-schemas/practice.md) plan for one learner and an optional [`candidate`](../config-schemas/candidate.md) to keep. Several learners and scheduled reward changes are planned. |

### 2.1 The agent, in one paragraph

An agent combines an instanced variable group, a bound brain and an action
set. Items and affordances have state without a brain. Today each independent
world contains one actor (S1). Its group has capacity one. One network,
learner and replay serve the batch. Increasing the world count creates
independent copies. The [first shared-world milestone](AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending)
keeps that count fixed and adds an active participant to the same world.
Their model can be shared while their readings, actions and histories differ.

### 2.2 Follow one decision

In the [interrupted shift test](../../tests/test_townlet/integration/test_schoolyard_shift.py),
Job and Bed share a square. One worker makes one INTERACT choice.
The example connects the six pillars to the systems that run and report it.

1. The compiler preserves the author’s target order. Strata supplies reach.
   A legal attempt can still fail a requirement. UAC resolves the first
   eligible target, Job. VFS commits the declared changes in phase order.
2. On the final decision, work completes and `shift_end` matches.
   All matching events remain available. The first qualifying declared
   stop closes the episode. The condition, the stop and whether the
   author considers it a success are separate facts.
3. The bound drive receives 2 for work plus realised novelty. The author’s
   `min(combined, 2.0)` delivers 2. The learner can transform its target
   separately. The [run record](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md#what-happened-in-the-two-experiments)
   shows seven decisions and zero savers. The wage, the learning signal
   and the author’s measure answer different questions.
4. Runtime retains the resolved target, masks and reward evidence.
   [Visualisation](VISUALISATION.md) must identify the source of a
   displayed decision. Playing a checkpoint produces a new trajectory.
   A [practice plan](../config-schemas/practice.md) reads eligible training
   samples when a batch is accepted. Watching or replaying a step cannot
   advance it.

## 3. One artifact and the provenance contract

### 3.1 The pipeline

[CompilationStage](../../src/townlet/universe/stages.py) defines the order.
Preflight and parsing discover declarations. Limits and semantic checks
test feasibility. Symbols and resolution bind names. Shared products,
level products and emission complete the artifact. Explicit `fragment_order`
controls split ordered lists. File discovery order determines source
capture. A rename alone cannot change which target wins.

The [compiler quality pass](COMPILER.md#compiler-quality) extends this
design. Resolve typed VFS constants early enough to size a Strata arena.
Allow [level overrides](COMPILER.md#constants-and-level-overrides) for
level products. A shared structure needs explicit specialisation before
it can vary. Keep live expressions for decisions such as how far a tired
worker can move. Show the author what supplied each value, when it is
available and what a change would affect. These are design requirements
beyond the current pipeline.

Compile the whole pack once. Select a level at launch. Obtain its brain,
action vocabulary, roster and token layout from the checked product.

```python
from pathlib import Path
from townlet.universe.compiler import UniverseCompiler

universe = UniverseCompiler().compile(Path("configs/default_curriculum"), write_cache=False)
level = universe.get_level("L1_full_observability")
spec = level.token_spec
print(spec.total_dims, spec.census, spec.row_layout())
print(level.brain_hash, level.action_metadata)
```

The compiler refuses invalid inputs and reports predictable consequences.
Trainer preflight repeats relevant warnings for the effective launch.
`check` adds a sample for one level, seed and tick budget. A terminal
missed in that sample may still be reachable. See [compiler diagnostics](COMPILER.md)
and the [q25 amendment](DECISIONS.md#later-amendments).

### 3.2 Identity

| Question | Evidence to use |
| --- | --- |
| Did the source change? | `config_hash` covers captured relative paths and YAML text. A label edit can change it without changing a single policy input. |
| Can this installation reuse its cache? | [Provenance and freshness](COMPILER.md#82-cache) also depend on the root, implementation, versions and source snapshot. One artifact serves all levels (q35). |
| Can training continue? | [Resume](RUNTIME.md) verifies the selected level, registered identity roles, interface, roster, run identity and saved state. Restore the last accepted boundary with its random streams (q34). |
| Can parameters move? | [Transfer](BAC.md#210-transfer) checks the encoder, token contract, bindings, action meanings and what the reward pays for under the requested policy. A curiosity change is reported and does not block. Matching widths alone are insufficient. The recipient starts its own training history. |
| Can two results be paired? | [Comparison](../config-schemas/comparison.md) admits each checkpoint under its own experiment, then checks the chosen treatment, common evaluation inputs and selected measure. A pairing grants no right to resume or transfer. |

### 3.3 Why the contract matters

The demonstration levels L1 and L2 have matching network interfaces.
One exposes the whole grid and the other limits vision.
Vision is a world definition (q62). A [curriculum](CAC.md) may change
neither a definition (q51) nor the brain contract (q47). Matching layouts
therefore cannot justify a stage transition. The current transfer path
also requires a token-set encoder. These levels use flat encoders.

The same separation applies to a label change. Rebuild stale local
metadata so a viewer names the right quantity. Check the actual resume
identity before discarding an otherwise usable save. See the
[family registry](../../src/townlet/universe/families.py) for the roles.

<a id="4-honest-status"></a>

## 4. What ships, what is next and what is later

| Scope | What to rely on |
| --- | --- |
| Built | One agent per world, authored collections, interactions, [functions](../config-schemas/functions.md) and [movement](../config-schemas/movement.md), typed observations, enabled actions and named phases. The learner supports DQN and Double DQN. Episode saves, checkpoint play, recordings, evaluation, [reward and information comparisons](../config-schemas/comparison.md) and compatible parameter transfer are available. One learner can [change lessons](../config-schemas/practice.md) in both directions, keep a [useful model](../config-schemas/candidate.md) beside its latest save and be watched while it trains. |
| Next, agreed but not built | [One worker, then two](../roadmap.md#two-workers-in-one-world) with the same shared model. Resolve contention under the author’s policy. Separate networks follow. [Teaching quality](DECISIONS.md#step-b-and-teaching-quality) remains a separate investigation. |
| Later, not built | Multiple brains, addressed signals, authored sensors, direct control, continuing worlds, tick saves, broader curricula, evolution, editable libraries, the web authoring workflow and trainable external export. The [roadmap](../roadmap.md) covers this work. |

[VFS](VFS.md) gives the current declaration, artifact, token and
checkpoint format numbers.

[Follow one decision through a restart](../design/execution-and-training.md#one-decision-through-a-restart)
to see how a payment, a useful policy and the next task can share one
accepted result even if a spectator sees a retry. This path is built and
its [OpenSpec change](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-connect-training-controls-and-observation/proposal.md)
gives the requirements. The [replay decision](DECISIONS.md#changing-lessons)
requires an explicit VFS eligibility rule. Keeping both tasks’ examples is one
author's choice.

A multi-tick commitment uses elapsed work. Authors can compose
[time of day and dates](PRIMITIVES.md#clocks-and-dates) in VFS.
The existing `time_in_window(tick, start, end)` helper reads a level
period. An authored calendar needs no such switch.
Authored [effect limits](../config-schemas/effects.md) bind per target.
A large declared capacity can produce a warning or exceed a real tensor
budget. There is no fixed 64-slot ceiling.

## 5. Document map

The [six pillars](#2-the-six-pillars-and-the-kit-around-them) define the
experiment. Use these chapters for the systems around them.

| Chapter | Start here to understand |
| --- | --- |
| [Agents](AGENTS.md) | Instances, action ownership, shared parameters and cooperation |
| [Experiments](EXPERIMENTS.md) | Measures, trials, treatments, settings and evolution |
| [Primitives](PRIMITIVES.md) | The authoring rule and primitive test, what ships, optional libraries and gaps |
| [Runtime](RUNTIME.md) | Execution order, replay, training, saving and evaluation |
| [Visualisation](VISUALISATION.md) | Watching training, checkpoint play, recordings, perspective and sensors |
| [Export](EXPORT.md) | The interface a developer needs to continue learning in a game |
| [Reference experiments](REFERENCE_EXPERIMENTS.md) | Runnable examples, historical sketches and remaining demonstrations |
| [Decisions](DECISIONS.md) | What was decided, when and why, with later amendments |

Use [configuration references](../config-schemas/) for fields,
[the project vision](../vision.md) for product context and
[contributor guidance](../../CONTRIBUTING.md) for implementation checks.

<a id="6-decisions-and-remaining-choices"></a>

## 6. Decisions and amendments

These four decisions shape the whole design:

- **Independent documents** ([q37](DECISIONS.md#q37), 12 December 2026). The documents stand on their
  own. Private audits are neither cited nor brought into the repository.
- **Several agents first** ([q1](DECISIONS.md#q1), 11 December 2026). Several agents per world come
  before several brains. [Agents §5.1](AGENTS.md#51-dependencies-for-several-agents) lists what that depends on.
- **Exact resume** ([q34](DECISIONS.md#q34)). The decision of 11 December 2026 was to re-seed at episode
  boundaries ([Runtime §8.5](RUNTIME.md#85-rng-custody)). Revised 13 December 2026: live mid-episode RNG custody stays,
  alongside episode-boundary re-seeding of effect streams.
- **The yardstick** ([q22](DECISIONS.md#q22), 12 December 2026). The three reference experiments become packs
  compiled in CI, and an A-against-B pair is added ([Reference experiments](REFERENCE_EXPERIMENTS.md)).

See the [eight decisions of 21 December 2026](DECISIONS.md#decisions-from-the-three-audits)
for author control of experiment behaviour and the scope of the first
external training profile.
