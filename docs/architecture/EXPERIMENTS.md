# Experiments: what you measure, what you call done, and how you compare

A world can record a fact, stop play, pay a brain
and supply evidence for a study. The author specifies each independently.
A worker reaching a target can earn nothing. A study can value reaching
it even when a learner has been paid to do something else.

## Status

| Available today | Remaining work |
| --- | --- |
| [Events and ordered stops](../config-schemas/terminals.md), [delivery](../config-schemas/drive.md) and [episode measures](../config-schemas/measures.md) | Live and event-based measures, separate participant endings and orderly stop requests. |
| [Training receipts](../config-schemas/run.md), directed progress, curiosity annealing, a [candidate](../config-schemas/candidate.md) kept by an authored training criterion and [practice](../config-schemas/practice.md) that advances and retreats | Several learners, scheduled reward changes and manual interventions. |
| [Held-out evaluation](../config-schemas/evaluation.md) and [comparison of two policies](../config-schemas/comparison.md) | Declared sets of trials, separate validation-based selection and comparisons inside one world. |
| Explicit pack and level settings | Full settings tiers, visible starter expansion and evolutionary operators. |

See the [decisions](DECISIONS.md) and their
[later amendments](DECISIONS.md#later-amendments).
A reference experiment illustrates a question. Its settings and predicted
strategies need measurement before anyone treats them as evidence.

## 1. Who an experiment is for

| User | What the experiment must support |
| --- | --- |
| Students and game designers | Write, run, watch and change a small experiment without programming. Inspect all values supplied by a starter or library. |
| Professional game developers | Test a decision in a small world and [continue training in a game](EXPORT.md) through a developer-owned plugin. |
| Researchers | Reproduce an intervention, inspect exclusions and compare repeated training on matched conditions. |

The [20-minute authoring goal](HLD.md) is a design target. To assess it,
identify the author's prior experience, the starting pack or blank page,
available tools and help. Time a declared change through running it and
explaining the expanded rules. Report incomplete attempts and where the
author needed assistance. For the future authoring interface q23 calls
for schema generation from the family DTOs, with source locations,
diagnostics and visible expansions.
[Visualisation](VISUALISATION.md) distinguishes watching training from
replaying evidence or trying out a saved policy.

## 2. Episode boundaries

Each world reports all its [matching events](../config-schemas/terminals.md)
on the committed successor. The first matching ID in `terminals.stops`
ends it. A time cap without that stop retains a real successor observation
and legal mask for bootstrapping. A terminal at the cap wins and suppresses
bootstrapping. Budget, shutdown and fault are separate reasons. The run
keeps failed attempts outside the accepted history.

The [curriculum clock](../config-schemas/measures.md#measure-progress) reads
a directed measure chosen by the experiment. For example, equally long
episodes can have different `dispatch_rate` samples when only one ship
leaves on time. A [practice plan](../config-schemas/practice.md) moves between
stages on these samples. Adaptive RND uses the selected sample and the
declared direction of improvement. Duration
remains an explicit choice. See [episode results](../config-schemas/evaluation.md#episode-results).

For example, if one world saves enough, one hits its cap and a third is
interrupted by the budget, the saver rate is one in two eligible worlds.
The duration among savers answers a different question from duration
across both completed worlds. Never silently change the denominator.

**Target.** With [several agents per world](AGENTS.md), one agent can finish while
play continues. Q7 requires an explicit setting per group. The first
option to implement is leaving, with presence false until the episode
ends and capacity unchanged. Waiting and staying brainless come later.
If the last worker leaves, [unattended play](DECISIONS.md#evaluation-and-participant-decisions)
requires explicit VFS rules governing advancement and how the world
ends or admits another participant. Diagnose a missing policy when
no world stop applies.
The [continuing world design](../design/execution-and-training.md#learn-without-resetting-the-world)
also separates reporting and learning intervals from world resets.

Give a [VFS condition](../design/worlds.md#3-define-stopping-conditions-through-vfs)
each intended consequence explicitly. An empty queue could update a
display, end a worker's shift or end the episode. To finish the queue
**when asked to stop**, the control rule also needs permission to read
a pending request. An empty queue on its own leaves the run open in
that example. The [runtime](RUNTIME.md#6-one-batch-episode-and-lane-outcomes)
still enforces hard limits and shutdown.

## 3. Measures

A **measure** records what the experimenter wants to assess. The score is never
an observation or a reward term. A selected progress measure can affect subsequent
curiosity weights. Among measures today, only that selection and its definition
gate resume.

Keep calculations inside the world separate from reporting across worlds.

| | In-world reduction | Episode measure today |
| --- | --- | --- |
| Reduces over | instances of a group in one world | selected worlds in one batch episode |
| Visible to agents | yes, if a variable exposes it | never |
| Lives in | [VFS](VFS.md) expressions (q27) | [Measure declarations](../config-schemas/measures.md) |
| May cross worlds | never (S1 isolation holds) | yes, by design |

Consider the average health of the living agents in a world. Each independent world
currently holds one agent. A global expression variable can hold a per-world result, including an
explicit value for the case where that agent is absent from the selection (§10 of
[VFS](VFS.md)). A measure can then average the final value of that variable across
completed worlds. The two empty cases are different. A world whose filter selects
no agent still contributes its chosen value. A committed batch with no eligible
world uses the measure's own `empty`. A discarded batch publishes nothing.

### Declaring an episode measure

An author can name a selected stop, a final scalar, a VFS expression or
the number of live transitions. Each [measure](../config-schemas/measures.md)
declares its source, selection, perspective, aggregation over worlds
(`mean`, `min` or `max`), empty value and direction. A null direction
leaves a reading unranked. For example, the
[terminal goal pack](../../configs/test/terminal_goal) can use this declaration.

```yaml
measures:
  goal_rate:
    source: {terminal: goal, stat: rate}
    select: "true"
    perspective: actor
    aggregate: {over: worlds, by: mean}
    empty: null
    better: higher
```

A terminal rate counts the selected stop. A final expression can read
`event.goal` for a match on the closing transition, `rose.goal` for a
new match then, or `selected.goal` for the chosen ending. The previous
event reading starts false, so a match on the first transition always
counts as a rise. [Variable history](../design/variables.md#one-event-with-several-readers)
can give a different answer.

To count earlier occurrences today, store a counter in the world using
the underlying condition. Check its initial reading and update phase
against the event you intend to count. The perspective labels the
author's question. It grants no additional access. A calculation can
read a draw already stored in the committed state but cannot draw again.

Training pins the selected value at each world's own terminal or cap,
including the final action. A retained budget cut excludes unfinished
worlds. Shutdown discards the open batch. Training publishes the
samples, aggregate, count and exclusions
with the committed episode, alongside the exact declarations and their
hash. Evaluation applies the same rules.
`check` validates the declaration and samples one seeded trajectory.

The optional `measures` mapping is a user setting (q16). A level can
replace it in full, including with `measures: {}`. Reporting-only edits
change the recorded measure identity. Changing `level.progress_measure`
or the chosen measure's definition changes `level_hash` and requires a
new run. Broader studies can combine episode results without making
cross-world statistics readable by an acting agent.

**Target.** Trace what consumes the reading, including indirect
[VFS dependencies](VFS.md#experiment-values). A change to what the
learner practises affects continuation identity. A criterion used
only to select a publication needs its own reproducible selection
history. A display edit alone leaves both decisions intact.

### Choosing when and whom to measure (target)

For a [live or event-based reading](../design/worlds.md#a-question-with-no-preferred-answer),
declare the sample instant, population, selection, value, order of
reductions, empty result and perspective. Keep the counts and exclusions
at each reduction. If the question concerns everyone who started,
retain departed participants in that population.

For example, one worker completes a single shift four hours late.
Another finishes three shifts on time. Average overtime is **one hour**
when each shift counts equally. The workers' individual averages are
four and zero hours, so the mean is **two hours** when each worker
counts equally. Declare how to handle a worker with no completed shifts.
A report can accumulate permitted readings outside world state without
adding policy inputs.

## 4. Comparing experiments

The [comparison command](../config-schemas/comparison.md) implements q20
and the [paired evaluation contract](../../openspec/specs/paired-evaluation/spec.md).
Give each side a pack, level and published checkpoint, and say
[what it plays](../config-schemas/comparison.md#choose-what-each-side-plays):
the latest learner, the candidate or a declared baseline. Select one common
measure and a repeat count. Each publication must pass admission against
its own experiment, identity and information rights. Two sides that play
the same policy are refused, whichever files they came from. Comparison
grants no permission to serve, resume or transfer between experiments.

**Common conditions.** Match level name, physical rules, access rights,
vision, stops, ordered held-out worlds, protocol including evaluation seed,
cap and the whole selected measure declaration. Q56 gives the experiment
one evaluation roster disjoint from its training rosters. Match worlds
by ID and episode sequence, starting at one. Each policy can make
different choices and receive different results. Two saved models must also
share epsilon, policy mode and selection draws. A baseline has its own way
to choose, so the report records these for each side instead.

| Treatment | What may differ |
| --- | --- |
| `--treatment reward` (default) | The [Dispatch comparison](../config-schemas/comparison.md#try-the-dispatch-experiment) varies sorting incentives. Training seeds, rosters, brains and learners may also differ. Inspect `family_differences` and describe the joint change if several vary. |
| [`--treatment information`](../config-schemas/comparison.md#compare-what-a-policy-sees) | Change only publication through `exposed_to` and the semantic type and normalisation required for that publication. Both sides retain the underlying variables, read and write rights and physical input generation. |

The [information checks](../../scripts/compare_runs.py) also hold
reward, learner, brain, training seed, horizon, requested limits, prior
budget cuts, transfer report digest and completed batch episodes fixed.
Actual transitions and updates can differ. The
[comparison guide](../config-schemas/comparison.md#compare-what-a-policy-sees)
extends **both** copies of the [Transaction alerts draft](../../examples/transaction-alerts/)
with a threshold flag and the `fatigue_end` measure. It exposes the exact
amount in one copy and the flag in the other. The comparison matches
all 64 ordered inputs across two worlds. Equal observation width cannot
establish this.

[Input matching](../../scripts/compare_runs.py) checks the sources,
sequence and digests of recorded external inputs at every decision both
policies made. If one policy stops early, the inputs only the other met are
reported as unmatched. A draw that play can change withholds an information
pair. A reward pair stands and discloses it. A mismatch leaves independently
valid scores with `paired: false` and no paired difference. See [which random values must match](../config-schemas/comparison.md#which-random-values-must-match).
A future external event protocol must distinguish a fixed offer from
an answer caused by the policy's previous choice. Define which inputs
can be matched and how early stops affect coverage before comparing them.

**Reading the result.** For each episode, take only worlds with eligible
samples on both sides. Apply the declared aggregation separately to each
side on that same population, then subtract B from A. Average the
differences across episodes with common samples. An empty fallback
cannot supply a missing score. With no common samples the difference is
null. Check direction before interpreting the sign.

For example, suppose both policies finish an easy shift equally quickly
and only B finishes a hard shift. A duration measure restricted to
completed shifts reports a tie on the one common shift. B completed two
out of two and A completed one. Report eligible counts on each side,
the intersection and exclusions using [`excluded_sides` and `paired_samples`](../../scripts/compare_runs.py).
Keep the declared denominator. Use a separate completion measure to ask
how often each policy finishes. Pairing alone cannot isolate the effect
of an incentive when the brain or learner changed too.

**What counts as independent evidence.** Read the effective training
seeds, source runs, checkpoint identities, retained work, interruptions,
updates and evaluation repeats. Two checkpoints from one run share
history, and so do a learner and its candidate. Replaying one trained
policy a hundred times supplies one trained policy.
The [held-out study](../experiments/learning-0.2.1.md)
used three training seeds per arm and named baselines. Neither Delirium
arm encountered a decision below the energy threshold, so that study
could not establish the hypothesised behaviour in a crisis.

**Limit after transfer.** A [recipient](BAC.md#210-transfer) can begin
with trained weights and zero local updates. The
[comparison counts](../../scripts/compare_runs.py) describe the local run.
Standalone evaluation records a transfer report digest and checks the
recipient's training roster. It does not verify disjointness from every
donor. For example, a recipient trained only on `w0` could evaluate on
`w1` with the same seed and episode sequence used to train its donor.
A valid pair therefore establishes matched evaluation conditions.

**[Approved evidence rule](DECISIONS.md#evaluation-and-participant-decisions)
for inherited experience.** Preserve an otherwise valid descriptive
comparison. For each side, trace relevant exposure through the donor
chain, teaching examples, validation and any reuse as practice. Report
known overlap and unknown exposure separately. Only verified disjoint
histories support a claim that the cases were unseen by both policies.
In the example, report the matched results for `w1` and disclose the
donor's exposure. Separate recipient seeds cannot establish independent
origins when two runs share a trained ancestor.

Authors can use VFS to select cases, impose stricter eligibility and
define measures over permitted evidence. The runtime preserves the
evidence for those choices. A predicate cannot certify a missing
history or turn a known overlap into an unseen case.

### Selecting a save and running a study

The runner makes periodic and final saves. A
[`candidate`](../config-schemas/candidate.md) declaration adds a separate
VFS criterion over **training** evidence. For example, keep the first
model with the highest eligible goal rate, skipping empty samples. The
author states which batches are compared and how ties count. The batch
receipt records the held model, its boundary, score, sample count and
reason. It names the lesson that produced the score, even when the same
batch selects another lesson. Every save carries the held model, and a
rewind brings back that save's candidate. The run still resumes from the
latest safe save, even when its score is poor. Training scores are
in-sample evidence. A comparison can play the candidate in the held-out
worlds, and keeps that label beside the result. This selection is independent
of [changing practice](CAC.md#2-the-drift-plan) and
q43's seeded draw of a frozen opponent.

The [later validation design](../design/execution-and-training.md#choose-which-save-to-test)
chooses among named candidates on separate validation worlds with declared
ties and missing-value rules. Keep validation isolated from training state
and final held-out evaluation. Record the candidates, evidence, rule and
result. Once a failed test becomes a lesson, disclose that reuse and
obtain fresh evidence for an unseen-case claim.

A [declared set of trials](../design/execution-and-training.md#run-a-set-of-trials)
would expand alternatives, seeds, starting models, budgets, evaluation
conditions and measures before launch. Two alternatives by three training
seeds require six runs regardless of parallelism. Show estimated costs
including validation, keep each attempt and intervention identifiable,
and report missing pairs, differences within seeds and spread across
seeds. The existing study harness is one specific protocol.

## 5. Settings tiers and no hidden defaults

### 5.1 The rule

Q15 assigns each field one tier. **Defines** establish the world's
rules. **Operator configuration** describes machinery and may live
outside the pack if every value is recorded. **User settings** describe
the experiment. For example, q16 fixes the terminal rules and drive
term list, while measures and drive weights are user settings. Q55 limits
[a scheduled weight change](CAC.md#scheduled-reward-changes).

In the [target design](DECISIONS.md#experiment-values-and-level-overrides),
an author can derive a fixed training horizon from VFS constants. The
compiler still validates the count and includes it in the run identity.
A progress rule reads evidence later, when samples exist. Neither
definition can override a launch budget or alter held-out world IDs.

### 5.2 Where it stands

Today the family schemas require explicit behavioural settings. The
compiler checks declarations and exposes derived values such as training
world IDs. The [source lint](../../scripts/README-no-defaults-lint.md)
tracks exceptions. Full per-field tier resolution and compiler enforcement
through starter expansion remain design work (q18).

[Launch controls](../config-schemas/run.md#launch-overrides) have different
effects. `--run-seed` sets the effective seed and must agree on resume.
`--episodes` limits completed batch episodes for this launch.
`--max-world-steps` bounds retained live transitions counted from the
start of the run. Neither limit changes the declared training horizon.
Read attempted and retained work, unused budget and the last safe save.
A vector tick may need more live transitions than the remaining budget.

### 5.3 Starters (target, not built)

Q17 allows both an explicitly selected, versioned starter expanded at
compile time and a command that writes the editable files. Record and
hash the expansion and show it in `inspect`. The
[author enables each required primitive](../design/brains.md#who-enables-a-primitive-inside-a-library)
that needs explicit opt-in, even through nested templates or a bundled starter. Identify missing
permissions and how to enable them. Libraries use the same
[primitives](PRIMITIVES.md) available directly to the author.

## 6. Evolution in the box (target, not built)

Q21 places evolution after per-brain learners. The author names a directed
measure for fitness independently of teaching reward. A worker can learn
from its own payments while selection favours the health of a group.
Authors compose the selection policy from general operations. The first
cases are seeded tournament or truncation selection, an elite count and
weight-noise mutation. Q50 lets CAC schedule a generation boundary.
The selection operators remain here.

**[Approved inheritance rule](DECISIONS.md#later-product-scope).**
For each replacement the author defines selection and inheritance in
VFS. Specify the source and treatment of each applicable component
separately, including learned parameters, target parameters, optimiser
state, replay, acting memory and progress history. For example, a child
could copy a parent's online weights, initialise its target from the
copy and start the other four components fresh. Declare this even when
the two learners have identical interfaces.

Check the entire [replacement](../design/execution-and-training.md#change-the-lesson-or-the-population)
for compatibility, ownership and continuing permission before installing
it. Copying weights grants no access to private examples. Live sharing
initially requires [one accountable updater](DECISIONS.md#later-learning-choices)
per mutable parameter set. Refuse an incompatible choice and identify
the affected component. Record fitness evidence, parent and recipient
identities, effective component choices, replacements and draws.

## 7. Changing the experiment during a run

[Curriculum as Code](CAC.md) owns the compilation and record of stage
changes. A [practice plan](../config-schemas/practice.md) changes what one
learner practises, using a VFS condition over a training measure. The rest
of this section is the target. An operator's mid-run intervention is
recorded separately from the original plan.
Include that distinction when comparing runs.
Make [replay eligibility](DECISIONS.md#changing-lessons) explicit
in VFS. Preserve each retained sample's collection task, original
payment and draws. Record what happens to priorities and scaling.
Later plans with multiple learners need to identify which recipient
and lesson an intervention affects when it coincides with a replacement.
Declare the scope of any change to a shared world. One learner's
progress cannot silently change another's practice.

## 8. Reference experiments as the yardstick

Q22 selects Schoolyard, Zyjkl, a competing-empires example and an
A-against-B pair as the authoring and CI yardstick. Current
[reference packs](../../configs/reference/README.md) include Zyjkl and
the Dispatch pair. The [Schoolyard working example](../../examples/schoolyard/README.md)
starts with one worker. The [next milestone](../roadmap.md#two-workers-in-one-world)
adds a second worker to the same world by configuration. Independent
worlds cannot demonstrate competition for the same job.

Read the [status of each example](REFERENCE_EXPERIMENTS.md#what-can-i-run)
separately from CI discovery and evidence of learning. Zyjkl's one
legal action can demonstrate reaching a target. It cannot demonstrate
learning a preference. Where there is a choice, compare the trained
policy with uniform-legal and constant baselines on the same evidence.
An [authored policy](BAC.md#3-target-the-brain-pipeline-target-not-built)
can supply a further baseline when available.

The future four-empire comparison needs to identify each seat, controller,
training history and opponent. State which assignments change, how seats
are balanced and whose outcome counts. Replacing a rival changes the
decision problem beyond either treatment in §4.

## 9. Decisions on inherited experience

The [comparison rule](#4-comparing-experiments) governs the claims
supported by inherited experience. The [evolution rule](#6-evolution-in-the-box-target-not-built)
governs what a replacement learner can receive. Both are approved design
requirements. The current transfer report alone cannot enforce either.

## 10. Related

- [Events, rewards and measures](../../openspec/specs)
- [Brain, training and transfer](BAC.md)
- [Run boundaries and recovery](RUNTIME.md)
- [Reference experiment designs](REFERENCE_EXPERIMENTS.md)
