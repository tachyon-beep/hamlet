# Brain as Code (BAC)

BAC declares how a brain makes decisions and,
if trainable, how it learns. An author should be able to hold one trained
model fixed, change a decision rule in one copy and have both workers
compete for the same job. Seeing one decline work and another lose a
contest calls for different explanations.

The [decisions](DECISIONS.md), their [later amendments](DECISIONS.md#later-amendments)
and [brain experiments](../design/brains.md) establish
the design. Section 2 describes the current implementation. Sections
3 and 4 describe capabilities still to build.

## Status

| Scope | Capabilities |
| --- | --- |
| Built | One agent per independent world. One shared DQN learner, online and target networks, replay, exploration and optional curiosity. Explicit reward delivery, evaluation, recorded training work and trainable parameter transfer within Hamlet. One learner can [move between lessons](../config-schemas/practice.md) in both directions, keep a [candidate](../config-schemas/candidate.md) beside its safe resume point and be [watched while it trains](VISUALISATION.md#the-training-feed). |
| [Next, not built](../roadmap.md#two-workers-in-one-world) | Add a second worker to the same world by configuration, initially sharing one brain. |
| Later, not built | Independent learners, rule-based brains, foresight, beliefs, communication, component training, persistent learned memory, cooperation, competition, evolution and [external export](EXPORT.md). |

## 1. What a brain is, today and in the target

An **agent** participates in the world. A **brain** is the complete
decision maker bound to it. A **trained model** is a network with learned
parameters. A **learner** changes parameters from experience. These
identities answer different questions. Each kind of brain and each
combination below carries the status used in the [status table](#status).

- **One network brain per level (built).** The compiler stores the
  effective brain and learner on the selected level in the
  `CompiledUniverse`. There is no separate BAC artifact. Every brain
  today is a Q network built from the [brain slots](#22-brain-slots)
  and trained by the level's [DQN learner](#24-the-learner).
- **One brain serving several agents with separate histories (built
  across worlds; next, not built, within one world).** The population
  creates one online network, target network, optimiser, DQN learner
  and replay buffer for the run. The worlds share that learner while
  keeping independent simulation state. Each world holds one agent,
  with its own recurrent state when the brain has memory. Two workers
  in [one world](../roadmap.md#two-workers-in-one-world) sharing one
  brain come next.
- **A trained model without its learner (built for evaluation and
  transfer).** The [evaluator](#29-evaluation-and-serving) plays a
  published network without changing its parameters.
  [Parameter transfer](#210-transfer) starts a new trainable recipient
  from a trained model.
- **Two brains sharing one trained model (later, not built).**
  [Two brains](../design/brains.md#one-trained-model-two-brains) can use
  identical model weights with different rules. This needs several
  brains in a level and declared rules such as vetoes. See
  [§3](#3-target-the-brain-pipeline-target-not-built) and
  [§4](#4-target-brains-as-declared-bindable-things-target-not-built).
- **An authored policy (later, not built).** An authored policy can act
  and teach without a network or optimiser. Today only the evaluation
  baselines `uniform_legal` and `constant` choose without a network,
  and they serve comparison alone.
- **Several brains, cooperating or competing (later, not built).** Named
  brains bound to chosen agents, with their own learners, follow the
  shared world. See the [roadmap](../roadmap.md#brains) and
  [§4](#4-target-brains-as-declared-bindable-things-target-not-built).

## 2. What exists today

### 2.1 The authoring surface

The [family registry](../../src/townlet/universe/families.py) determines
scope, replacement and identity. A level that overrides a pack brain
replaces its whole declaration.

| Declaration | Scope and job |
| --- | --- |
| [`brain`](../config-schemas/brain.md) | Pack or level. Select reward, encoder, memory and head. |
| [`drive`](../config-schemas/drive.md) | Pack or level. Define payments, shaping, novelty eligibility and delivery in VFS. |
| [`learner`](../config-schemas/learner.md) | Pack or level. Declare algorithm, optimiser, loss, replay, cadence, exploration, curiosity and target reward transform. |
| [`level`](../config-schemas/declarations.md#level-settings) | Level only. Choose actions, affordances, vision, current time settings, episode cap and progress measure. |
| [`run`](../config-schemas/run.md) | Level only. Set training seed, worlds, declared horizon and output envelope. |
| [`evaluation`, `evaluation_worlds`](../config-schemas/evaluation.md) | Protocol and named baselines at pack or level scope. One ordered evaluation roster for the pack. |

[UAC](UAC.md) supplies events and ordered stops. BAC binds `brain.reward`
to `drive.id`. The learner supplies curiosity (q59) and the discount for
potential shaping. A stop may pay nothing. On a live stopping step,
ordinary terms and novelty follow their own eligibility rules. A true
terminal gives zero successor potential. A time limit retains the actual
successor.

To pay a completion bonus, use `completed("WORK")` in a
[drive term](../config-schemas/drive.md#3-what-a-term-may-read).
`interacted("WORK")` also counts intermediate progress ticks. If the
agreed rate matters, store it when work starts and keep it available
through settlement. A live quote at completion can differ.
[Delivery](../../openspec/specs/delivered-rewards/spec.md)
then reads only `combined`, `extrinsic`, `intrinsic` and `shaping`.
If two units of work and one of novelty are capped at two, replay and
reports keep the contributions and the delivered two. A learner
transform affects only the training target.

### 2.2 Brain slots

Each slot declares a type and its required fields.

| Slot | Variants | Responsibility |
| --- | --- | --- |
| `encoder` | `flat_mlp`, `token_set` (`mean` or `attention` pooling, `linear` or `interaction_mlp` row encoder) | Map one compiled observation frame to features. |
| `memory` | `none`, `lstm` | Pass features through, or carry a recurrent state. |
| `head` | `q`, `dueling_q` | One value per compiled action, directly or through value and advantage streams. |

All eight encoder, memory and head combinations are available. An LSTM
requires sequential replay and a sequence length. A stateless network
requires flat replay.

The [`q` head](../config-schemas/brain.md#head) declares activation,
layer normalisation and dropout independently of the encoder (q57).
The `dueling_q` streams have individual activations, a shared layer
normalisation setting and no dropout.

**Direct Q projection.** With `hidden: []` the [network](../../src/townlet/agent/networks.py)
applies only a linear projection in the head. An empty `flat_mlp`
encoder passes the observation on unchanged. In both,
[no layer would use](DECISIONS.md#later-learning-choices) `activation`,
`layer_norm` and `dropout`, so the schema refuses them even when they are
zero or false. With hidden layers it requires all three, for the head
independently of the encoder (q57). The [schema](../../src/townlet/config/brain_config.py)
holds the two forms as separate shapes, so one network without hidden
layers has one `brain_hash`. The `dueling_q` streams keep their settings
when they are empty.

### 2.3 Network inputs and parameter identity

The flat encoder reads the compact observation by position. `TokenSetEncoder`
reads the compiled `TokenSpec`, applies the declared row encoder to each
type's rows and pools with the declared aggregator. With an LSTM, the
network encodes a batch of frames and makes one LSTM call over the sequence.

Rows of every type join one set before pooling, so attention can relate rows of
different types. Attention compares every slot with every other, including empty
ones, so its cost grows with the square of the slot count. The cost of mean pooling grows in
proportion to it. Attention uses PyTorch's math backend to keep training
replay bitwise repeatable. Pooling through a few learned queries would avoid
the square. Consider it if large rosters make attention too slow.

When any item group is observed, the
[compact item selector](VFS.md#92-identity-and-state) identifies a catalog
entry. The [flat encoder](../../src/townlet/agent/token_input.py) expands that
lane into a presence-masked one-hot vector. This adds `catalog size − 1`
inputs per item slot at the network boundary. Replay stores the original
compact observation. A set encoder uses the selector to look up learned
identity and group trait vectors. Member traits share the variable vocabulary.

Every `token_set` declares `item_join`. The `coordinates` option keeps the link in the observation.
The `members` option adds a projection of each present member to its
owner's item row. The [network](../../src/townlet/agent/networks.py) reuses
the first variable projection, adds any identity and trait terms and weights
the result by the normalised value. Cyclic values supply a second lane. Its
coefficient is the projection rotated by one channel, or `tanh` of the
projection at width one. The join adds no parameters. Both options keep the
member rows and both slot coordinates. The [rollout study](../experiments/a44-encoder-join.md)
measures the scalar case and records the limitation on withheld slots.

The target level's [TokenSpec](../../src/townlet/universe/dto/token_spec.py)
supplies the roster, static context and scatter buffers. They are distinct
from learned state. Learned identity follows the declaration key.
A trait vector follows its name across the entities that carry it.

With `slot_identity: none`, check [binding findings](../config-schemas/brain.md#does-my-brain-know-which-variable-is-which)
on each level. A flat encoder reads positions. A feedforward set encoder
using interaction or attention refuses indistinguishable entities. A
recurrent one may depend on history (`history_only`). Linear mean pooling
can lose the association between instances and values (`sums_only`) and
refuses twins with varying presence. Compilation records these limitations
and checks them again on load. Read them alongside evaluation results.

### 2.4 The learner

- **Algorithm.** The current family is one-step DQN. The learner
  uses a hard target copy every
  `target_sync_updates` successful optimiser updates. Double DQN selects
  with online Q and evaluates with target Q. Vanilla DQN takes the
  legal target maximum. Both use the successor's **recorded** legal mask
  and zero continuation on a true terminal. See [Q targets](../../src/townlet/training/q_targets.py).
  Multi-step returns, soft target updates and other algorithm families
  remain possible extensions.
- **Replay.** Uniform and prioritised replay each have flat and sequential
  variants. Capacity, warmup, sampleable units and replacement policy all
  affect when an update is possible. A recurrent window stays inside an
  episode. Context rows can affect a scored decision without receiving
  a score. Keep the target network's unroll separate. Completed recurrent
  lanes enter replay after learning on the ending tick. A deliberate
  budget cut [closes the recorded prefix](../../src/townlet/population/vectorized.py) (`flush_episode`)
  with the original successor mask and terminal flags. A prefix shorter
  than the declared `fixed_full` window supplies no such window. See the
  [replay declaration](../config-schemas/learner.md#replay).
- **Cadence.** Train every `train_frequency` vector ticks when a batch is
  available. Clip gradients at `update.max_grad_norm`. Learning-rate
  schedules and target copies advance with updates. Prioritised replay
  anneals beta against completed batch episodes and the declared horizon.
- **Immediate target reward.** [Clipping or running scaling](../config-schemas/learner.md#reward-transforms)
  preserves the original replay evidence and measured returns. Running
  scaling counts real sampled rewards including recurrent context and
  repeated draws, excludes padding and commits its sample count and sum
  of squares with a successful update. Restore both on resume.

### 2.5 Exploration and curiosity

Epsilon-greedy behaviour uses one batch epsilon decayed at completed
batch episodes. Each [exploration draw](../../src/townlet/exploration/action_selection.py)
belongs to the run seed, world ID, episode sequence and decision index.
A different world's early finish cannot advance that stream.

[Curiosity](../config-schemas/learner.md#curiosity) can be disabled or use
RND, adaptive RND, ICM or counts. A provider can be private per world or
shared. A private provider owns its state, seed and service clock. A shared
provider can deliberately learn from other worlds. Neither arrangement
licenses coupling of simulation draws. The runtime scale, base weight and
authored `learner.intrinsic.weight` expression scale the provider output
on the successor. The [ICM objective](../../src/townlet/exploration/icm.py)
uses separate fixed forward and inverse weights after averaging each
loss. Adaptive RND lowers its scale when the full window of individual
progress samples beats the directed target and sample variance is below
the bound. It keeps the declared floor.

[RNG custody](RUNTIME.md) includes live generators for training and replay
(q34). Bitwise continuation requires the admitted device and execution
conditions and restores a safe checkpoint. Keeping live random state
does not create a save on every tick.

### 2.6 The training loop (summary)

The [runner](../../src/townlet/demo/runner.py) reserves world IDs and
episode sequences and starts a batch episode. The
[population](../../src/townlet/population/vectorized.py) owns rollout,
transition admission, updates and lane outcomes. Each completed lane
records its own ID, sequence, end reason, reward components, adjustment
and rounding. Only an authored stop selects a terminal ID. A cap
bootstraps from that lane's real successor and legal mask.

The [training receipt](../config-schemas/run.md) separates vector ticks,
live transitions, completed batch episodes and optimiser updates. A
deliberate budget cut can keep training work while unfinished worlds
supply no progress sample. Ordinary shutdown discards the open batch.
Read attempted and retained work separately. Elapsed ticks, learner
updates and a calendar composed by an author in VFS have distinct units.

### 2.7 Failure verdicts

- Compilation rejects a declared training horizon that provably cannot
  yield an update from the cadence, time limit and replay geometry.
  Intentional `--episodes 0` inspection is available. A short launch can
  retain zero updates with a diagnosis. A positive budget too small
  for one live vector tick reports `no_fitting_tick`. An uncut declared
  horizon completed with zero updates fails training.
- A live decision with no legal action halts before selection. An already
  terminal world needs no new choice. A failed calculation such as
  non-finite novelty or reward stops the run. Follow the
  [private diagnostic](../config-schemas/run.md#diagnosing-a-failed-decision)
  to the source, stack, actual operands, phase, world, actor, tick and
  last safe save or its absence. A sampled operand must be the value used
  at failure. Keep private state out of observations and public reports.
- The [failure contract](../../openspec/specs/run-failures/spec.md)
  excludes the failed transition and uncommitted batch from accepted
  replay, progress, results, saves and recordings. Resuming unchanged
  from the prior boundary can reproduce the same defect.

### 2.8 Curriculum

A selected [progress measure](../config-schemas/measures.md#measure-progress)
feeds the completion clock and can guide adaptive curiosity. With a
[practice plan](../config-schemas/practice.md) it also advances, holds or
retreats one learner between declared stages. Without a plan the level has
one stage. At a [lesson change](DECISIONS.md#changing-lessons)
the plan's VFS rules decide which retained examples the learner may use
and how priorities and the reward scale respond. Each example keeps its
original stage, payment and draws. [CAC](CAC.md) owns the design. Reward schedules and manual
interventions have their own later requirements.

### 2.9 Evaluation and serving

The [evaluator](../config-schemas/evaluation.md) verifies a publication
against its training roster and starts fresh on the pack's disjoint
evaluation worlds at episode sequence one (q56). It runs the network
with declared epsilon and greedy evaluation or Monte Carlo dropout,
or a named uniform-legal or constant baseline. Each report identifies
the effective protocol, events, stop, reason, duration, reward terms,
measures, sample counts and exclusions.

Curiosity can start fresh or from a training snapshot. A snapshot
requires the training device and a source mapping for private providers.
Any local updates remain in the evaluation session. A live viewer
[projects a verified checkpoint](VISUALISATION.md) on training worlds.
Actual training observation, recorded playback and held-out evaluation
answer different questions. See the [held-out study of 0.2.1](../experiments/learning-0.2.1.md)
for measured results and [comparisons](EXPERIMENTS.md#4-comparing-experiments)
for the limits of repeated play and inherited experience.

### 2.10 Transfer

[Parameter transfer](../config-schemas/brain.md#transfer-a-trainable-policy-inside-hamlet)
initialises a trainable recipient inside Hamlet. It is distinct from
resuming a run, testing a publication and [exporting to a game](EXPORT.md).
The [implementation](../../src/townlet/training/transfer.py) checks the
source publication and both named levels before installation. Both
require a token-set encoder, compatible token type schemas, matching
`brain_hash` and matching action heads including reward meaning. A flat
encoder is ineligible.

The reward check asks whether a score still means the same thing. It
compares the drive and the target transform. It compares the discount only
where the drive pays a potential, and the day length only where a drive term
depends on it. A term can call `time_in_window` itself, read a named formula
that does, or pay on a terminal condition that does.

Curiosity never decides a transfer ([q59](DECISIONS.md#q59)). The report
names each changed setting with both values and says when the donor's scores
include novelty payments. A day length that only the curiosity weight reads
is reported in the same way. The donor's curiosity state stays with the
donor. Resuming a run is different: there curiosity must match.

For an object action the source, checked predicate and named program define what
the head selects. The level can change which groups offer that program, their
capacities and how they implement it. A description change or an equivalent
spelling that compiles to the same predicate keeps the head's meaning. Changing
the source collection, a fixed slot, the predicate or the requested program
requires a different head. Both transfer policies enforce this check.

Read the [plan before installation](../config-schemas/brain.md#read-the-plan-before-installation).
It describes changed inputs, scales, permissions, visibility, bindings,
clocks, actions, memory and learning settings. Doubling a normalisation
maximum can halve the input for the same raw value. Without potential
shaping a discount change can remove future credit while allowing reuse.
Matching tensors do not establish equivalent decisions or learning.
The functions attached to an action's movement are part of its head, so a
changed move or a new cost after moving is refused as a different action.
A function called anywhere else is reported at each expression that calls it.
One reporting limitation is that an effect's `description` is compared with
the rest of its declaration. A wording edit there appears in `meaning_changes`.

- `strict_complete` requires complete parameter transfer. `partial`
  allows compatible overlap only after the same identity and head checks.
  Report loaded, dropped and newly initialised parameters and individual
  keyed rows. Identity follows keys and traits follow names. A change
  in trait carriers alone can preserve the learned vector.
- [DemoRunner](../../src/townlet/demo/runner.py) (`_require_fresh_transfer_run`) requires a new
  training run and saves the transferred initial boundary. The transfer report
  in `metrics.db.transfer.json` is bound by digest to its checkpoints and
  required for resume. [Standalone evaluation](../../src/townlet/demo/policy_evaluation.py)
  can report the digest without loading the donor. Zero local updates
  cannot establish that the starting model was untrained.
- The [population operation](../../src/townlet/population/vectorized.py) (`apply_artifact_transfer`)
  can also install parameters in a settled recipient. `fresh_target`
  resets its replay, optimiser, scheduler, reward scaling, local update
  count, rollout memory and curiosity learning. `retain_compatible`
  keeps the recipient's compatible state. Both copy the staged parameters
  to the online and target networks, clear gradients and preserve the
  recipient's lifetime work, exploration cadence and ownership of random
  streams. Neither copies donor learning history. The donor stays unchanged.

### 2.11 Telemetry

[Training telemetry](../../src/townlet/training/telemetry.py) reports
loss, TD error, Q values, gradient and weight norms, clipping, learning
rate, target copies, replay, curiosity and drive contributions.
[Normalised score entropy](RUNTIME.md#9-telemetry-metrics-and-recording) describes
the spread of softmax scores across the full Q vocabulary. It ignores
legality and exploration, so it can be high with just one legal action.
Slot diagnostics include dueling streams, set encoders and LSTM
resets. Read the [TensorBoard axes](../manual/TENSORBOARD_INTEGRATION.md)
alongside the database's committed outcomes, launch receipts and any
selected recordings. Aggregate diagnostics cannot reconstruct every
decision.

### 2.12 Provenance

`brain_hash` belongs to the named level and covers the network and reward
reference. [Inspection](../../src/townlet/universe/inspection.py) (`execution_summary`)
shows whether the level inherits, replaces or supplies the brain.
`pack_brain_hash` records the optional pack baseline. Its presence in a
checkpoint cannot establish compatibility with the selected brain.
`drive_hash` covers the reward program. `learner_hash` covers the learning
rules, `run_hash` covers effective run identity and `level_hash` includes
the selected progress measure and its definition. See the
[registry](../../src/townlet/universe/families.py) and
[checkpoint admission](../../src/townlet/training/checkpoint_utils.py)
for the complete resume checks. Evaluation protocol and roster are
recorded separately. A learner should never resume a different
experiment merely because the network tensors fit.

## 3. Target: the brain pipeline (target, not built)

Q9 keeps the sequence **perceive → remember → evaluate → filter → act**.
The author can vary a component while holding the surrounding decision
model fixed. An [authored policy](../design/brains.md#a-non-ml-policy-is-a-complete-brain)
can make the entire decision with ordinary primitives. It needs no
artificial scores, gradients or optimiser. It can compete, supply
demonstrations and serve as a baseline in its own right. Compile the
same VFS controller for each role, checking that role's information
rights, action vocabulary and random draws. A baseline still follows
the evaluation protocol.

Bind each model to the inputs and outputs it supports. An authored
sensor can supply structured readings, images or both. A movement
head can request a vector, intensity or duration when its learner and
world support those controls. Check units, bounds, timing and any
mapping to a menu. Preserve the request and actual outcome separately
in training and [external handoff](EXPORT.md#authored-sensors-and-direct-controls).

### Evidence, beliefs and predictions

A worker remembers a signal, estimates that a job is still open and
expects another worker to arrive first. The signal, estimate and forecast
can each be wrong for a different reason. The design separates them.

| Choice for each brain | What an author can vary independently |
| --- | --- |
| [Evidence](../design/brains.md#which-evidence-reaches-each-part-of-the-brain) | Give a component permitted observations, beliefs, both or neither. Use VFS to mask or transform all or part of an input. A learner can study a demonstration without giving its acting policy the teacher's view. |
| [Beliefs](../design/brains.md#what-does-the-worker-believe-is-happening-now) | Learn or author an estimate of the present, optionally with confidence, or omit the estimate. Keep the actual hidden value private. |
| [Foresight](../design/brains.md#configurable-foresight) | Vary depth and candidate count without retraining the decision model. Use a learned or authored world model, or turn explicit foresight off. |
| [Predictions about others](../design/brains.md#choosing-each-prediction-source) | Predict a next action and infer a goal independently. Each can be learned, authored or disabled. |
| [Imagined experience](../design/brains.md#learning-from-imagined-experience) | Choose a learned, authored or disabled training model separately from the model for play. Preserve the distinction between simulated alternatives and real outcomes. Choose how forecast confidence affects learning and play separately. |
| [Goals](../design/brains.md#choosing-a-goal-and-acting-on-it) | One brain can choose a new goal and act on it this tick. A cooperating brain first reads the instruction next tick (q41). |

Check the shape, meaning and valid range of each result at its recipient.
Missing evidence, zero and an unknown signal may need distinct encodings.
Reject identifiable mismatches before launch. A mismatch reached in play
halts the run with the relevant state and stack. Q64–65 allow explicitly
declared privileged inputs for training alone. No component can use them
to bypass acting permissions.

For a forecast, identify the predicting model and version, its permitted
inputs, the predicted subject, horizon and candidate choice. Only the
executed branch can supply an observed outcome for that decision. Keep
imagined transitions identifiable through replay and mark which objectives
may use them. Account for simulated steps and model calls separately from
live decisions. Changing foresight depth changes that cost even with the
same parameters.

### Filters, choices and evidence of a decision

The [world](UAC.md) offers legal actions. The brain can express preferences,
overrides and [hard vetoes](../design/brains.md#when-a-rule-insists-on-a-forbidden-choice)
over permitted inputs. A preference can influence the choice immediately.
A reward penalty can influence subsequent learning. A hard veto excludes
the choice even from exploration and forced actions. An author expresses
exceptions in the condition itself. Filter order cannot defeat a veto.

For example, one brain can refuse an extra shift when its observed
fatigue exceeds its own limit. Another can take it in the same world.
Putting the limit in the world's legality predicate would change the
choices for both. Keep the world mask, the brain's exclusions and the
executed choice distinguishable even during random exploration.

An author may name [one default action](../design/brains.md#an-author-specified-default-action).
Resolve it at compile time. Check its legality and vetoes when needed.
If a required decision still cannot be made, halt and identify the world
mask, rules, relevant state and any failed default. Never invent a wait
or a teaching transition. Distinguish an empty world mask from a brain
vetoing the last legal action.

**[Successor values](../design/brains.md#which-choices-can-teach-a-value).**
A constrained learner values only choices legal in the successor
and permitted by the policy being valued. Apply its VFS vetoes before
the target maximum in vanilla DQN or the online selection in Double
DQN. An author may declare a separate objective over all world-legal
choices. Its estimate cannot override acting restrictions. Preserve the
successor evidence and applicable rule version for each objective.

A [decision trace](../design/brains.md#what-a-decision-trace-can-show)
keeps permitted inputs, goals, scores where present, proposals, applied
rules, selected action and world resolution distinguishable. A brain's
optional account of its reason is separate evidence. Show disagreements
and leave missing accounts absent. A high score alone proves no proposal.

### Acting memory and training history

Today an LSTM resets at the episode boundary. The [memory decisions](../design/brains.md#what-happens-to-information-already-remembered)
let the author separate four choices.

1. **What is remembered.** Masking new observations, keeping, clearing
   or transforming stored information and masking a particular reader's
   view are independent operations. A remembered VFS value and learned
   recurrent state can have different lifetimes.
2. **Who keeps it.** Each copy can reset or retain compatible learned
   memory across episodes. On [reassignment](../design/brains.md#who-keeps-a-memory-when-two-brains-swap-workers),
   each persistent memory can stay with the agent, follow the individual
   brain copy or clear. Verify permissions for the new reader. Record the
   world, agent, copy, reassignment and outcome. Reusing a storage slot
   grants no access. A hidden vector can still encode the old worker's
   private reading after that input is masked. Check rights to the history
   behind the vector before carrying it across the swap. Resume restores
   the assignment. Fresh held-out play starts without training memories.
3. **What the learner sees.** Select no earlier context, a window or
   the full permitted history, including earlier episodes. Identify the
   scored decisions separately. Each compatible component can start
   from [recorded memory or reconstruction](../design/brains.md#which-memory-should-the-learner-start-from)
   with current parameters. Record the original producer and version.
   Check that the required history exists.
4. **How far learning reaches.** Choose backpropagation through none,
   a span or all of the available earlier computation per trainable
   component. A stored state alone provides no graph through its past.
   A zero span still permits learning at the scored step. Context across
   episodes neither extends return across a terminal nor substitutes a
   reset frame for a capped successor.

Warn at compilation when risks are known and before launch or resume
with actual settings. Identify private information that could change
hands, older memory versions and storage or recomputation costs.
Honour valid expensive choices within declared budgets and technical
limits. For a cross-episode window, establish how long the permitted
frames, resets and producer versions survive replay eviction and resume.
Estimate storage and repeated unroll cost for the requested gradient span.
If required context is unavailable, explain which examples or requested
reconstruction cannot be used. Silently shortening a history changes the lesson.

### 3.1 Superseded: the three-layer cognitive-topology design

Q9 retires the earlier cognitive topology, module registry and free-form
execution graph. The [component choices](../design/brains.md)
describe experiments an author must be able to run within the fixed
pipeline. Their declarations and efficient compilation remain design
work.

## 4. Target: brains as declared, bindable things (target, not built)

[Agent bindings](AGENTS.md) answer who acts. BAC also needs to name
whose experience teaches whom, which parameters can change and who
owns the update.

### 4.1 What blocks it today

The brain and learner families are singletons per level. Batched worlds
currently each contain one actor. Two larger batches cannot make two
workers compete for the same remaining resource. In the first shared
world, change only the active count in a group with room for two,
observe both workers, resolve simultaneous requests by an authored rule
and keep another world independent.

### 4.2 What a brain declaration must carry to support binding

| Declared or derived information | Why it matters |
| --- | --- |
| Brain, copy, trained components, rules, version and parameter ownership | Identify what is shared, independently copied, frozen or replaced, including shared encoders. |
| Agent assignments, permitted inputs, memory and action meanings | Check each binding and reassignment against the observation, timing and action contract. |
| Reward, objectives and learner | Give each trainable brain its own learner, discount and potential shaping (q4). An authored teacher or frozen opponent can act without learning. |
| Replay ownership, permitted sources and teaching targets | Identify the examples eligible for each objective and those actually sampled. |
| Behaviour, curiosity and random streams | Record exploration, private or shared predictors and ownership of each draw. |
| Checkpoint, telemetry and evaluation identities | Restore the right component, memory, optimiser, replay and clocks. Attribute each result to the correct participant and model version. |

#### Teaching sources and objectives

A [student](../design/brains.md#who-learns-from-whom-during-play)
can learn from its own play, teachers and peers in the same match.
Teaching can be one-way. For each source, identify the agent, brain copy
or exact pairing **at collection**. Keep world, episode and decision.
[Reassignment](../design/brains.md#who-teaches-the-student-after-a-swap)
never relabels saved examples. Recheck rights and any current eligibility
condition before sampling. An eligible example weighted at zero can
still be in the batch. A paused source can leave old examples available
if the author permits them.

If a teacher proposes work but waits after a veto, a student may imitate
the [proposal, execution or both](../design/brains.md#learning-from-a-corrected-choice)
with independent weights. Reward and the observed successor belong only
to waiting. A default without a proposal provides only an executed target.
Combine imitation and learning from outcomes as declared. Preserve the
source, ordering and compatible evidence in [saved lessons](CAC.md#7-changing-a-run-by-hand).

#### Values at a learning update

Use [VFS](VFS.md#experiment-values) with the inputs available at each
use. Bind a [teaching weight](../design/brains.md#weighting-an-example-when-it-is-reused)
to each component and objective and evaluate it per example. A constant
suffices. For example, give extra weight to predicting an exhausted
teacher's choice while the student still predicts it poorly. Read fatigue
from the saved decision, error from the student's **pre-update**
prediction and lesson progress from the current learner. A draw owned
by the original decision travels with it. A draw per update is a
different declaration.

Apply the weight **before** reducing the batch. Keep sample selection,
replay importance correction, gradient permissions and the original
payment independent. Record the inputs, effective weights and updates.
The [reduction rule](../design/brains.md#how-much-does-one-example-count)
remains open. Averaging over eligible examples and dividing by the sum of
their weights produce different gradients. Specify the denominator and
what happens with no eligible examples or zero total weight.

Two proposed extensions use different inputs. A training-only VFS
transform could apply `tanh` to the delivered amount when forming the
target without changing the ledger. A schedule could raise exploration
after a measured stall. Declare the clock, evidence window and point of application.
Keep the optimiser and numerical kernels responsible for executing
the update. Any extension to delivery itself must preserve additional
realised inputs for [rescoring](CAC.md#scheduled-reward-changes).
Refuse a rescore that needs an unavailable operand. A changed reward
can leave replay priorities, target values and running scaling statistics
based on earlier payments. The author must specify the response in VFS.
The fixed-reward [lesson example](CAC.md#two-tasks-in-one-run) supplies
no rule for a new objective.

#### Component reuse and update permissions

An author can [combine compatible components](../design/brains.md#combining-parts-from-separately-trained-brains)
from separate trained brains, compare the combination before training,
then train a copy jointly or selectively. Preserve the originals. Keep
parameters shared with a frozen component fixed. Refuse a request for
isolated training when that leaves no viable update.

[Initialisation under a new reward](../design/brains.md#what-can-a-new-learner-inherit-when-the-reward-changes)
is a separate future operation. With the same observations and actions,
reuse a compatible encoder and choose fresh or inherited action scores.
Check the parameter structure and action meanings. Record the source
and new reward and warn that inherited scores reflect the earlier reward.
The policy-transfer checks in §2.10 still reject reward mismatch.

Three permissions need [explicit author opt-in](../design/brains.md#who-enables-a-primitive-inside-a-library),
including when a starter or nested library uses them.

- **Conditional freeze** protects parameters, mutable learning state,
  optimiser history and step count while active. Zero teaching weight
  alone can leave momentum or scheduled steps active. Acting memory
  follows its own rules.
- **Learning through a live teaching weight** allows a named objective
  to train the components computing that differentiable weight. Ordinary
  weighting treats the value as fixed. Recorded confidence alone carries
  no gradient.
- **Learning across brains** requires permission for each directed
  connection from a named objective through a live calculation to a
  receiving component. A path through a weight also needs the previous
  permission. Only the receiving learner updates its parameters.
  [A freeze takes precedence](../design/brains.md#can-a-students-loss-train-a-separate-teacher)
  over every training path.

### 4.3 Binding and scoping

[Agent selectors](AGENTS.md#4-binding-brains-to-agents-target-not-built)
can bind a brain to all, half, one, an explicitly nominated set or a
random set of agents. Q2 requires a seeded, recorded choice of per-run
or per-episode random assignment. Keep the rule and effective seed
with the realised assignments so a learner can identify each source.

Q43 allows a frozen opponent sampled uniformly from the last declared
N checkpoints with a recorded draw. Specify which publications qualify,
how to start with a short or empty pool and which opponents remain
eligible after rewind. Restore the pool and draw position. Retaining
access to a frozen policy need not duplicate its learner's replay.
This draw is independent of [training candidate selection](EXPERIMENTS.md#selecting-a-save-and-running-a-study).

Q42 and q54 require an explicit sharing choice. Start with one shared
brain and separate observations, actions and memories. Refuse unsupported
separate networks until available. Then support separate networks,
cooperating brains and finally rival brains inside an agent.
[Separate ownership](../design/brains.md#keep-distinct-ways-of-sharing--ag1-br2-br46-ex3)
can mean a learner per agent slot across worlds or one per instance
within each world. Name the owner of each mutable parameter, optimiser
state and replay buffer.

**[One accountable updater](DECISIONS.md#later-learning-choices).**
Initially, each live trainable parameter set has one updating learner,
including parameters shared by several components. Reject overlapping
update ownership. Authors can use VFS to select examples, weight
permitted contributions and control when learning occurs. Only the
owner applies the update, subject to freezes and gradient permissions.
Several copies can share initial weights and later diverge. Sharing
inference alone gives a caller no update rights.

### 4.4 Cooperating and competing brains

- **Credit.** Each agent starts from its own reward row, with team terms
  only by declaration (q3). Inside one agent, q40 supports a shared team
  reward first, a reward per brain or a shared term plus individual terms.
- **Cooperation.** Four controllers can each choose a limb movement on
  the same tick. Named action heads are a proposal. Each arm may lift
  an object alone when the agent lacks strength to lift both together.
  Independent masks admit that impossible pair. Preserve joint validity
  in selection, replay and successor valuation without silently
  serialising the choices. Q41 delays
  reading another brain's new instruction by one tick. There is no
  second encoding of the world in the same decision.
- **Signals.** Each brain can learn or author sending, interpretation
  and recipient selection independently. The world determines eligible
  recipients. Declare whether sending consumes the action or can accompany
  another choice. [Delivery](../design/brains.md#when-a-signal-arrives)
  can be next tick, after a fixed delay or after a VFS-calculated delay.
  Bind the recipient instance, delay unit, first readable tick and the
  rule for departure or reassignment before delivery. A replacement
  occupying the same slot gains no automatic right to the message.
- **Rival proposals.** Q44 starts with fixed priority and allows an
  arbiter brain. Each [arbiter](../design/brains.md#can-a-learned-arbiter-see-the-current-proposals)
  may see committed proposals if authorised or use earlier information
  alone. It chooses whom to follow. Proposers cannot revise, reobserve
  the world or take another action. Legality and vetoes still apply.
  Losing brains learn off-policy from the executed action. Preserve
  who proposed it, which vetoes applied and whose evidence each learner
  may use. An explicit imitation objective can separately teach proposals.

The [successor rule](#filters-choices-and-evidence-of-a-decision) applies
to entire permitted combinations. How the compiler represents simultaneous
choices and joint constraints while preserving a reused model's interface
remains open.

### 4.5 Evolution belongs in the box

[Selection and mutation](EXPERIMENTS.md#6-evolution-in-the-box-target-not-built)
follow per-brain learners. BAC must identify each brain and parameter
that may be copied, frozen, scored, perturbed or replaced. The author
defines selection and [inheritance](DECISIONS.md#later-product-scope)
in VFS, specifying what happens to parameters, target network, optimiser,
replay, memory and progress. Check compatibility and continuing access
for every inherited component. Copying a network grants no access to a
parent's private lessons. CAC may schedule the generation boundary.

## 5. The bridge: token observations

The [compiled token contract](VFS.md) supplies presence, payload, masks,
layout and identity. An agent needs permission to read exposed state.
A brain can further restrict its components' inputs. Shared token types
enable reuse of row projections. Check all of §2.10 before treating a
policy as transferable. A [viewer](VISUALISATION.md) can help inspect
these choices without becoming a policy input.

## 6. References

- [Current brain settings](../config-schemas/brain.md) and [learner settings](../config-schemas/learner.md)
- [Brain decisions and worked experiments](../design/brains.md)
- [Training and execution decisions](../design/execution-and-training.md)
- [Policy transfer requirements](../../openspec/specs/policy-transfer/spec.md)
