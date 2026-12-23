# Compiler-directed batching for Hamlet

**Design proposal · 20 December 2026**

This page proposes how the compiler could group compatible work into
batches. The grouping is not built. The proposal uses the
[brain decisions](brains.md#decisions-to-preserve) through 12f,
the per-component training spans in 12i, the teaching sources in 12m
and the training permissions in 15–17.
[Runtime](../architecture/RUNTIME.md) and [BAC](../architecture/BAC.md#2-what-exists-today)
describe current behaviour. The measurements below are isolated experiments.

Hamlet runs on Python 3.14 and PyTorch 2.15. The separate
[upgrade plan](python-pytorch-upgrade.md) proposes starting fresh experiments
on Python 3.15 and PyTorch 2.16. Use that stack
as the reference for batching, world isolation and exact resume.
Reproducing pre-upgrade trajectories and loading obsolete checkpoints
are outside scope.

**Start with the compiler choosing which work belongs together.** Let
PyTorch execute those groups. Use ordinary batched tensor operations as
the first implementation of a group. Compile a group with Inductor when
it passes the required numerical checks and saves enough time to pay for
the extra preparation. The best choice differed across all three
[measurements](#what-ran-on-the-gpu).

An author should be able to change a rule, add a second worker or give one
learner another objective without knowing anything about dispatch, tensor
layouts or kernels. The compiler should be able to explain what the change
will cost and whose experience it can affect.

## Three decisions the compiler must keep separate

| Question | When yes | What can still differ |
| --- | --- | --- |
| Can these calculations run together? | Put compatible inputs in separate rows of one operation. | Observations, memories, state owners, weights and results can differ. |
| Can these calls read the same parameters? | Use one unchanged version of a model for several rows. | The workers still make separate decisions and retain their own histories. |
| Can one result serve several consumers? | Compute it once and retain the binding to each use. | Consumers can have different masks, error sites, learning objectives or permissions. Each use must be authorised. |

The last test is strongest. Require the same operation, typed inputs,
snapshot, permitted information, model version, execution mode and event
identity wherever they matter. Reuse an upstream calculation only when
its gradient path also means the same thing to every consumer, or route
the gradients explicitly. Identical shapes, identical current tensor
contents or descent from one saved brain establish none of this.

For example, two learners can read one saved decision. Each may sample
it at a different time with its own priority. A weight derived from a
learner's current prediction error belongs to that update. A random
weight drawn for the original decision belongs to the decision.

## A plan for one compiled level

Proposed division of work, building on the existing
[level compiler](../../src/townlet/universe/compiler.py) and
[transition schedule](../../src/townlet/vfs/transition_schedule.py).

1. **While compiling the pack**, resolve each level's references, types,
   layouts, permissions, draw sites, phase reads, update routes and source
   locations. Build dependencies between reads and writes. Mark where a
   result becomes visible. Resolve one occurrence per use before looking
   for equivalent work. Keep ordered operations, casts and exact literal
   bits, including signed zero.
2. **While preparing a run**, bind that plan to the selected level, world
   roster, agent and learner identities, devices, precision and available
   memory. Allocate stable rows, masks, lookup tables, bounded queues and
   scratch buffers. Select and warm eligible kernels outside live play.
   The same pack can serve a CPU laptop and a CUDA host.
3. **At a tick or update**, fill the prepared inputs from the correct
   snapshot. Evaluate ready groups, carrying validity and fault information
   with the values. Restore the mapping to original consumers. Resolve
   contests and publish effects only at the declared boundaries.
   Rebind changed parameter versions after the update.

Each instruction needs enough information to answer the following questions.
These are proposed compiler data, with no new author-facing settings.

| Information | Example of a decision it enables |
| --- | --- |
| Phase, read version, producers and consumers | A learner can reuse a pre-update prediction. A later update must refresh it. |
| Operation, types, element axes, casts and reduction order | Four float expressions can use a common computation. An integer overflow check has different semantics. |
| Logical row owner and binding to physical storage | A forecast row can identify a world, observer, target, candidate and depth. Moving the row preserves all five. |
| Permissions, masks, event identity, diagnostic sites and ordering | A training-only value stays out of an acting brain. One bad row can still name the first failing declaration and every affected world. |
| Parameter and buffer ownership, version, mode and allowed updates | Two copies can share read-only storage until one changes. A gradient into one copy must leave the other untouched. |
| Capacity, legal shapes, memory lifetime and allowed execution methods | A fixed number of recipients permits an indexed gather. A shape that exhausts memory gets a useful diagnostic before training. |

Within a phase, group independent operations with compatible semantics.
Keep the map back to each original use. Only combine adjacent tensor work
when the intermediate value has no intervening observer or write that
requires it materialised. A compiler can build an internal dependency graph
without adding a programmable graph language to Brain as Code.

### What the first group could look like

The [four after-tick rules](../../configs/default_curriculum/rules.yaml#L73-L98)
are small enough to work out by hand. The existing runtime already batches
worlds and binds numeric literals. Here the extra axis is **independent
calculations at one phase entrance**.

| Distinct read and threshold | Consumers | Destination |
| --- | --- | --- |
| Satiation, 0.3 | Multiply the same relative shortfall by −0.004 and −0.006 | Health and energy |
| Mood, 0.2 | Multiply by −0.001 | Energy |
| Hygiene, 0.4 | Multiply by −0.003 | Mood |

For a level with `W` worlds, use three rows of inputs and four rows of
candidate writes. The following is a sketch of the resulting tensor work
for this example. Names, thresholds, multipliers and indices are compiled
from the expressions. The engine recognises typed operations, never the
scenario or its vocabulary.

```text
phase entry     x[3,W]      threshold[3,1]        active[W]
shared reads    test = x < threshold
                gap = threshold - x
                ratio = gap / threshold
fan out         source = [0, 0, 1, 2]
                candidate = factor[4,1] * ratio[source]
                selected = active & test[source]
validate        project intermediate faults through each consumer's mask
publish         return four values and masks, fired flags and ordered faults
```

The two energy deltas still reach the same commit. All rules read the
same phase-entry snapshot, so the fourth rule's write cannot change the
third rule's mood input. Preserve
[the existing composition](../../src/townlet/vfs/vtc.py) (`commit_phase_writes`), including
action writes, value-sorted additive folds, authored ordering where required,
the write observer, access checks and the clamp on written cells at that
phase commit. The [later general clamp](../../src/townlet/vfs/transition_schedule.py)
(`_run_bounds_clamps`) remains separate.

The current [candidate loop](../../src/townlet/vfs/vtc.py)
(`VTCTransitionRuleProgram.phase_writes`) reads firing flags separately.
The [expression evaluator](../../src/townlet/world/expression/evaluator.py)
(`check_live`) also checks live errors. A grouped kernel can return one small status
tensor. Read it once on success. On an error, select the first failing site
in original evaluation order and recover its full set of world IDs before
any writes. A shared expression retains its value **and** its row-level
invalid mask. A masked consumer cannot clear an error for another consumer.
Keep composition checks separate.

Start with pure, same-phase scalar expressions. Test the same lowering
against an unrelated pack with a different number of expressions and
targets. A second use is a threshold on recorded evidence in an
[objective weight](schoolyard.md#practising-a-mistake-until-it-gets-easier).
Its available inputs, lifetime and permissions change. The arithmetic
can use the same operations.

## Three different nine-worker matches

All three matches take place in **one world**. The nine workers can
affect one another. World isolation applies between independent worlds.

| Experiment | Work the compiler can prepare | Work that must remain separate |
| --- | --- | --- |
| [Predict rivals' actions and goals](schoolyard.md#nine-brains-one-trained-model) | With all rivals visible, 6 × 8 action forecasts and 6 × 8 goal estimates. Each output kind splits into 24 learned and 24 authored estimates. Form permitted observer–target pairs and group compatible heads. | A worker's history and evidence belong to that observer. These are 96 outputs, with nine decisions. No requirement for 96 forward calls. |
| [Imagine during training and plan during play](schoolyard.md#nine-workers-using-world-models-for-training-and-play) | W1–3 practise with learned predictions, W4–6 with authored ones. In play W1/4/7 use learned foresight and W2/5/8 use authored foresight. | The example fixes the predictor and lets the decision models learn independently. W3 still practises with predictions. W7 still plans. Practice pauses for this match. |
| [Estimate the present and plan ahead](schoolyard.md#nine-workers-estimating-the-present-and-planning-ahead) | B1–3 use learned beliefs, B4–6 authored beliefs. B1/4/7 use learned foresight and B2/5/8 authored foresight. The saved weights stay fixed here. | B7 and B8 plan without an explicit belief. B9 still observes, remembers and decides. The reviewer can see ground truth without exposing it to the worker, even indirectly through a legality mask. |

With four candidate sequences and six successive prediction steps, the
second match can supply **12 learned and 12 authored rows at each depth**
per world if all six planners use those bounds. Up to 144 predicted
transitions occur over six dependent rounds. Batch candidates at the same
depth. A later depth needs its own predecessor. A full branching search
would describe a different experiment.

Give imagined work its own state, history and random events. Carry the
predictor version, candidate identity and optional confidence with each
sequence. An absent estimate differs from zero. [Decision 11a](brains.md#confidence-in-an-imagined-future)
permits different VFS uses for training and play. Share an estimate only
when both uses really refer to that forecast. Imagining an action spends
no live resource, sends no live signal and consumes no live draw.

### Four ways to use the same trained weights

In the [four-copy experiment](schoolyard.md#four-decision-models-with-different-inputs),
all four belief estimators may read the clues. Prepare the decision inputs
separately. A gets observations, B gets beliefs, C gets both and D gets
neither. D is a **live decision** using a valid constant input. Its row
must survive. All four can use one forward call if the trained interface
supports each representation and the model operates independently on rows.

Keep three different masks. A physical padding row has no consumer. A
withheld input has a consumer and a declared representation. An illegal
action has a separate restriction on choice. Applying one mask in place
of another can change behaviour or leak evidence.

The [fog example](schoolyard.md#one-signal-in-place-of-three) maps three
report codes to 9 while another component can still see the original.
Validate every possible code against each recipient before grouping.
Reject the transformation if 9 is reachable and forbidden there. Where
static checking cannot decide, keep a runtime check. On failure halt with
a stack trace including turn, worker, original value, rule, result,
expected contract and source through template expansion. Retain enough
information to inspect what each recipient saw. Zero means “closed” here.
It cannot silently stand in for a missing report.

[Decision 12d](schoolyard.md#what-the-workers-remember-after-the-fog)
adds a separate write boundary. Batch the new observations, the declared
edits to stored records and each component’s permitted reads at their own
times. One worker can keep an earlier count, another clear it and a third
retain only a timestamp and an indication of availability. Record the
before and after values separately from the views. A masked read leaves
memory intact. Reject a selective edit to an opaque learned state when
the named field cannot be isolated. Clearing the entire state would
discard other information. A stored edit cannot undo earlier learning.

### Two copies with different reset rules

In [the returning rivals match](schoolyard.md#two-rivals-return-for-another-episode),
the same recurrent model can run both rows. At the episode boundary,
gather previous state by world, continuing agent and brain copy. Reset A
to its initial state and retain B’s own final state. For an LSTM apply
the selection to both hidden and cell tensors at every layer. A newly
assigned worker must never inherit the former occupant’s state merely
because the storage slot was reused.

Record which episodes share history. Checkpoint the retained state and
its owner, reproduce the first observation and choice after restore,
and carry the lifetime rule into the external training interface. Start
fresh held-out matches without either training history.

[Decision 12f](brains.md#can-an-earlier-episode-supply-learning-context)
lets authors choose empty replay context, a selected window or all
permitted history across episodes, independently of memory during play.
Group compatible histories by length and keep the context and scoring
masks separate. Never shorten an authored history to fit a batch.
[Decision 12i](brains.md#can-todays-lesson-train-how-yesterdays-memory-was-formed)
sets the gradient span separately for each trainable component. Two
examples with identical histories can require different backward passes.
Reuse a shared prefix only under the right model version and gradient
rules. Compute the cost of rebuilding it. Returns still end at
terminals. A truncation uses its recorded successor. Neither bootstraps
from the opening observation of the next episode.

## One shared model and 48 workers

In the [signalling trial](schoolyard.md#48-brains-one-world), a compatible
fixed decision model could read 48 different rows at once. Each row still
needs its own evidence, memory, filters and action. A rule-only controller
can skip neural evaluation altogether.

1. Deliver due signals before their first permitted read. Preserve the
   sender and multiplicity when several reports arrive together.
2. Bind the two permitted contacts per sender once for the example's
   fixed contact lists. That is 96 directed entries in place of scanning
   2,256 possible non-self pairs. Compute positions and choices at runtime.
3. Evaluate compatible decisions. Enforce joint legality for sending and
   requesting work. Apply hard vetoes even on exploration. Preserve the
   proposal and executed choice. If a needed authored default cannot fire,
   report the triggering state. Same-brain goals can affect this decision.
   A separate cooperating brain receives the new instruction next tick.
4. Resolve real requests once per contested resource in its world. Reuse
   the winning binding for payment, stock and every dependent effect.
   A concurrent permitted signal can survive a lost contest. Freeze the
   selected recipient and delay at send time.

The [example bounds](authoring-from-primitives.md#delivery-time-and-capacity) give
16 × (1 + 2 + 15) = **288 pending deliveries per world** immediately
after draining arrivals and admitting new sends. A uniform 15-slot window
per sender would reserve 720. Separate windows by maximum delay can save
432 records per world. Arrival bursts can exceed 48 even with at most 48
new sends per tick. Size the drain separately. Retain due ticks, declared
ordering and queue contents across resume. A memory estimate must also
include histories, activations, optimizer state, replay and scratch space.

The same indexed selection and single resolution apply to transfers
between collections or requests competing for a queue slot. If the
declarations force enumeration of every pair even for known endpoints,
revisit the [primitive test](authoring-from-primitives.md#when-a-primitive-is-missing).
Batching a quadratic scan leaves the quadratic cost in place.

## Learning without coupling independent brains

Compile the [teaching relationships](brains.md#which-objectives-can-change-each-component)
before choosing a tensor layout. For each learner, source of examples,
objective and component, resolve the allowed update, VFS weight function
and parameter ownership. Check aliases, including tied parameters and
mutable buffers. Reject impossible requests to independently train and
freeze the same parameter. A frozen component may still need to transmit
a gradient to a trainable component upstream.

### One forward evaluation can need two different backward passes

Take [C1 and C2](schoolyard.md#two-copies-of-c-with-different-teaching-weights).
Let `W` be the world model parameters, `D` the decision parameters,
`F` forecast loss, `I` imitation loss and `E` experience loss. Both
decision models can use their own forecasts. For illustration only, use
raw weighted sums and disjoint parameter sets.

| Copy | Gradient for W | Gradient for D |
| --- | --- | --- |
| C1 | ∂(3F)/∂W | ∂(3I + E)/∂D |
| C2 | ∂(3F + I)/∂W | ∂(3I + E)/∂D |

One loss of `3F + 3I + E` backpropagated everywhere would teach both
world models with the wrong weights. Detaching every forecast would
remove C2’s intended teaching path.

1. Compute predictions and individual losses from one pre-update version
   per learner. Keep the proposal, executed choice and observed consequence
   distinct. An absent proposal contributes no proposal imitation. Its
   executed choice can still teach. Leave example and time axes intact.
2. Evaluate the [VFS weights](brains.md#weighting-an-example-when-it-is-reused)
   using recorded evidence, current error and current lesson progress.
   Pair each weight with its example. Apply it exactly once before reducing.
3. Request gradients only for allowed parameters. For ordinary mixing
   with unweighted vector losses, supply the detached per-example coefficients and
   reduction factors as `grad_outputs` to
   [`torch.autograd.grad`](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.grad.html).
   Where the author explicitly enables learning through a live weight,
   differentiate the weighted product, including the selected weight
   calculation. Group only compatible paths. Retain the forward graph
   until the last use. Record contributions for the selected lesson.
4. Collect the gradients before mutating either model. Clip within each
   learner’s declared scope and advance only eligible parameters and
   optimizer states. Even a zero gradient can advance Adam’s step and
   apply existing momentum. Keep absent learners out of that update.

[Decision 15](brains.md#does-zero-teaching-weight-pause-the-optimiser)
requires a separate freeze condition per selected component. In the
[shared match](schoolyard.md#mixing-a-lesson-down-to-zero-and-freezing-a-component),
East and West can both run forecasts in the same batch. Protect East’s
world model from training writes, including mutable buffers and optimiser
state. Preserve West’s scheduled step with zero teaching signal. A shared
batch cannot impose either copy’s freeze condition on the other.

A scalar CPU check on 2.16 used `F = (W − 1)² / 2` and
`I = (DW − 1)² / 2`, with W = 1, D = 2 and experience omitted.
The two gradient pairs were **(0, 3)** and **(2, 3)**. This is a small
test for a future implementation of the routing rule.

**[Decision 16](brains.md#can-a-lesson-train-the-model-that-sets-its-weight).**
For one example with loss `L` and weight `w`, both paths report `w × L`.
For eligible parameters, ordinary mixing gives `w × ∇L`. Training through
the weight gives `w × ∇L + L × ∇w`. In the [confidence comparison](schoolyard.md#learning-to-change-a-confidence-score),
only West receives the second term. A constant zero contributes neither
term. A live weight can evaluate to zero while its derivative is nonzero,
so the compiler cannot drop that example on the value alone.

**[Decision 17](brains.md#can-a-students-loss-train-a-separate-teacher).**
In the [teacher comparison](schoolyard.md#only-west-can-train-the-teacher),
let `c` be the teacher’s live confidence. Both students receive a value
of 0.8. Use a detached value for East. Only West’s loss can contribute
a gradient to the teacher through `c`. For the example’s independent
products, the signal at `c` is West’s raw loss of 1.00. Adding East’s
0.25 would give 1.25 and train the teacher from an unauthorised source.
Preserve the teacher version used for the lesson. Its learner applies
the permitted contribution subject to any freeze. Neither student
steps the teacher’s optimiser.

**Questions that affect the experiment.** How should weights be normalised
across examples, sequences and available targets, including when a
proposal is absent? How should a weighted mean with a zero denominator
be defined?
Derive learner ownership from declared bindings before planning batches.
The [four-worker example](schoolyard.md#who-learns-from-four-workers)
uses the same observation count with one, two or four learners. Group
compatible forward passes while keeping each learner's updates, replay
and checkpoint state distinct. Private curiosity also needs the world ID.

Under [decision 12m](brains.md#who-teaches-the-student-after-a-swap),
use the agent and controlling brain recorded on each example. In the
[three-student match](schoolyard.md#three-students-follow-different-teachers-in-one-world),
one East/B decision can serve all three learners. Putting East/C and
West/B in the same batch must never manufacture an East/B match.

### What can be reused on replay

- Share immutable evidence where authorised. Keep sampling, priorities,
  progress and updates with their owners. A [replay importance weight](../../src/townlet/training/replay_contract.py)
  (`ReplayBatch.weights`) is a positive float64 per sampled unit. An objective weight can be
  zero and can vary inside that unit. Keep separate tensors. Preserve
  [real recurrent prefixes, successor state and loss reduction](../../src/townlet/training/dqn_learner.py)
  (`_recurrent_predictions`).
- Follow the [existing VFS draw identity](../../src/townlet/vfs/random_draws.py).
  A decision-owned draw follows the recorded decision. A later update
  can recompute the error using new weights. Give update-owned and
  imagined draws separate event identities. Use logical owners, sites
  and occurrences. Never use the physical batch position as the key.
- Pass randomness explicitly into pure groups. [`vmap(randomness="error")`](https://docs.pytorch.org/docs/2.16/generated/torch.vmap.html)
  helps catch accidental PyTorch draws. It misses Python and NumPy draws.
  Check dropout, exploration and sampling separately. Preserve live native
  generator states on resume. Padding must consume no random event, alter
  no statistics and produce no replay entry.

## What ran on the GPU

These are local microbenchmarks on Hamlet 0.2.1 at
`84cee601d48` in a disposable copy, with Python 3.14.10, PyTorch
2.16.0+cu132 and one GeForce RTX 4060 Ti. All three use the compiled
`L1_full_observability` dimensions, FP32, one host thread and no gradients.
The level has eight worlds, 102 input values and ten action scores.
The 48 rows are synthetic inputs to a newly initialised Hamlet Q network.
The Schoolyard matches above are design examples.

| Region, median µs per call | Reference | Grouped, eager | Grouped, Inductor |
| --- | ---: | ---: | ---: |
| Four after-tick rules × eight worlds, through candidates and status | 924.69 | 143.75 | **54.04** |
| One shared model, 48 input rows, compared with 48 single calls | 1,612.51 | **39.44** | 72.81 |
| Eight private random network distillation (RND) scores, compared with eight model pairs in a loop | 695.31 | 560.15 | **102.72** |

Each result is the median of nine blocks after six warm-up calls per
method. The order rotated. Each block used 40 calls (20 for the shared
model) with CUDA synchronisation at both boundaries. Times include host
dispatch. The VFS comparison includes input staging, masks, fired flags
and status reads. It excludes constructing and committing writes.
The RND comparison covers only raw feature mean squared error with
parameters already stacked. It excludes normalisation, receipts, stack
refresh and training. These figures cannot predict episodes per second.

**How much came from the upgrade?** In a separate pass with default
settings and the same Python, the grouped eager rules took 149 µs on
2.15.0 and 146 µs on 2.16.0. The shared batch took 41 and 40 µs and
compiled private scoring took 109 and 108 µs. The CUDA libraries changed
too. One pass per environment gives little reason to expect a large
speedup from changing the version alone. The larger differences came
from how the work was grouped. On CPU the eager private group was slower
than the loop, 384 versus 343 µs.

### Three numerical checks that change the recommendation

1. **World writes.** In 32 synthetic phase snapshots, grouped eager
   matched all 1,024 candidate values bitwise. Default Inductor changed
   132, including 23 selected for writing. In 64 additional snapshots
   biased towards small target values, 46 of 1,536 resulting cells still
   differed after Hamlet’s actual additive commit and clamp. The generated
   Triton used ordinary division. With the internal [Inductor setting](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_inductor/config.py)
   `eager_numerics.division_rounding=True` it used rounded division.
   This is the setting used in the table. Both grouped approaches then
   matched every candidate and final cell tested. Masks agreed and an
   injected overflow failed on the live row only. The probe identified
   the same rule and row, using a simplified error. Full diagnostic
   equivalence remains to be tested. Retest each operation
   and build. This switch covers one cause of drift.
2. **Shared policy.** One eager matrix changed 374 of 480 GPU scores
   relative to individual calls, by at most 8.94 × 10⁻⁸. All 48 unmasked
   argmax indices agreed. Legality, policy filters and exploration were
   outside this check. Keeping the first nine inputs and
   shrinking the batch from 48 to nine changed 72 of their 90 scores
   in eager and 74 in compiled execution. Holding the compiled shape
   at 48 and replacing the other 39 inputs with zeros preserved all 90.
   This is a concrete way for activity elsewhere to affect an untouched
   row. A close tie can turn it into a different action.
3. **Private curiosity.** In a further 256 scores, eager vectorisation
   changed 110 and compiled vectorisation changed 123 relative to the
   owner loop. These values feed reward. Keep the loop as the comparison
   while investigating any change to the numerical contract.

**Use stable row assignments wherever independent worlds share a call.**
Only pad row-independent operations with safe internal inputs. Exclude
padding from reductions, hidden-state updates and every publication.
If the operation normalises across rows, carries mutable state, draws
randomness or changes its algorithm with shape, prove isolation or split
the group. Test both changing a peer and changing its liveness. The
[PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html#batched-computations-or-slice-computations)
explain why equal mathematics need not give bitwise equal results.
Repeating a fixed plan and replacing an existing plan are separate tests.

## Where PyTorch 2.16 helps

**Prepare a known set of shapes before launch.** The most useful new
feature for this design is the prototype multi-variant capture in
[`torch.compiler.precompile` in 2.16](https://github.com/pytorch/pytorch/releases/tag/v2.16.0).
Hamlet knows many capacities before it plays. The level compiler could
enumerate the shapes a hot region will actually need, supply valid example
inputs, check coverage and load prepared code on later launches.

This was tried on the pure arithmetic, masks and status outputs of the four
rules. The callable was an importable function with the thresholds,
factors and source indices passed as tensors.

| Stage | Observed result |
| --- | --- |
| Capture with `DynamoTracer(dynamic=False)` for 8 and 48 **worlds** | One frame, no graph breaks, two guarded variants and two backend graphs. |
| Load in a fresh process and fresh compiler cache under `precompile.no_compilation()` | Calls for 48, 8, 8 and 48 worlds matched every returned tensor against eager, bit for bit. |
| Request nine worlds without capturing them | `PrecompileError`. The missing variant was detectable. |

Use that check in preparation with all promised shapes, layouts, modes
and relevant guard values. A missing case should produce a diagnostic
before play. Select an already qualified method at preparation time and
keep it fixed through the run. The prototype is optional. A full call
to the stateful trainer has many more guards, effects and failure paths.

### Pick the execution method for each group

- **Independent VFS expressions.** First lower the typed operations to
  grouped eager tensors. Then try [`torch.compile(fullgraph=True, dynamic=False)`](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html)
  on pure regions. A graph break should fail the experiment visibly.
  Keep diagnostics, authorisation, commits and host effects outside.
  In the timed run, compilation and the first VFS call took 2.17 s.
  Saving about 90 µs over grouped eager would take roughly **24,000
  calls** to repay that cost, assuming that startup cost recurs.
  Measure cache reuse, preparation and peak memory separately.
- **Shared parameters.** Start with a single eager call. Gather by the
  compiled interface, run the model, then apply each row’s rules and
  record the action. Even `mode="reduce-overhead"` took 53 µs here.
  Check workspace, output lifetime and replay of CUDA graphs before
  using that mode. Evaluate 2.16’s short-row gather improvements on
  token and recipient lookups. Preserve an explicit tie rule for
  ranking choices. Kernel tie ordering can change between versions.
- **Private parameters.** For equal structures and modes, try
  [`stack_module_state`](https://docs.pytorch.org/docs/2.16/generated/torch.func.stack_module_state.html),
  `functional_call(strict=True)` and `vmap` over the owner axis.
  Stack once and refresh changed versions on update, reset and restore.
  Stacked parameters are new leaves, independent of the original modules.
  Name one authoritative owner for training. Keep [event receipts and clocks](../../src/townlet/exploration/scoped_curiosity.py)
  and [running statistics](../../src/townlet/exploration/rnd.py) (`RunningMeanStd`)
  per declared scope. Only eligible owners can advance. Include copying,
  validation and publication in the next benchmark.

### Keep the plan, code cache and experiment identities distinct

Derive the groups from the validated schedule on [fresh compilation](../../src/townlet/universe/compiler.py)
and [cache load](../../src/townlet/universe/compiled.py). Both call `lower_transition_schedule`.
The schedule feeds `transition_graph_hash`. Keep machine scheduling data
outside it. Existing [cache provenance](../../src/townlet/universe/compiler.py)
(`_build_cache_fingerprint`) already includes Python, PyTorch, source and dependencies.

Key local executable artifacts by the region and lowering version, input
layout, shapes, mode, dtype, numerical switches, Python, backend and
PyTorch builds, CUDA libraries, Triton and device architecture. Load only
trusted, locally generated code. Keep it out of YAML packs, checkpoints
and exported brains. A trained model still needs a usable external
training interface.

Record the numerical execution choices needed for [replay](authoring-from-primitives.md#determinism-within-a-seed).
If a different plan changes results, treat it as a change of execution
conditions. Validate those conditions before touching run outputs on exact
resume. Restore logical owners, clocks, queues, memories, model and optimizer
state, sampling and live random streams. Rebuild scratch storage.
Handle compatible parameter transfer separately. PyTorch [does not
guarantee reproducibility across all platforms or releases](https://docs.pytorch.org/docs/2.16/notes/randomness.html).

## Proposed sequence

1. **Establish the new baseline.** Upgrade Python and PyTorch together
   on `main`. Measure fresh runs with scheduling unchanged.
   Record startup, steady-state ticks and updates per second,
   peak host and device memory and one full run with recording. Separate
   the new runtime’s effects from any scheduling changes.
2. **Make repeated costs visible.** Have `inspect` report the expanded
   operations, distinct reads, rows per call, bounded storage, number
   of sequential rounds, expected host reads and reasons groups split.
   Show per-level differences before launch. The examples above give
   test cases for repeated expressions, sparse contacts and planning.
3. **Implement one generic group.** Use pure same-phase expressions
   with the existing commit path. Test a second unrelated pack. Compare
   fresh compilation and cache load, phase boundaries, multiple writers,
   active and inactive domain errors, source diagnostics and exact final
   values. Extend the [commit](../../tests/test_townlet/unit/vfs/test_commit_unit.py),
   [domain](../../tests/test_townlet/unit/environment/test_expression_domain_at_runtime.py)
   and [world-axis](../../tests/test_townlet/integration/test_expression_world_axis.py)
   tests. Measure total tick time before introducing Inductor.
4. **Exercise the ownership boundaries.** Perturb only world zero’s
   actions, termination time and random activity. Hold peers’ actions
   and local history fixed. Check their simulation state and draws
   bitwise. In [private mode](brains.md#preserve-private-and-shared-curiosity--br2-ex2-ex3)
   also compare their novelty and total reward bitwise while predictors
   learn. Shared curiosity may deliberately change another bonus.
   Separately test intended learning through a shared learner. Check
   near ties, forbidden information,
   contested effects, simultaneous arrivals, hidden states and a paused
   run against uninterrupted execution on each supported device.
5. **Expand to learning when the semantics are settled.** Compare
   component gradients with separate reference calculations, including
   frozen, inactive and shared parameters. Check replay priorities and
   private reward statistics. Extend the [private isolation](../../tests/test_townlet/regressions/bac/test_private_isolation.py),
   [learning](../../tests/test_townlet/regressions/bac/test_learning_path.py)
   and [CUDA training](../../tests/test_townlet/integration/test_cuda_training.py)
   checks. Keep an optimisation only when it preserves the experiment
   and improves the complete workload within the available memory.
