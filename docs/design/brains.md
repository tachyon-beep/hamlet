# Brain as Code recovery review

**20 December 2026 · [Architecture review](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/architecture-review.md) · [Capability map](capability-map.md#brains)**

**What can the author change about a mind while holding its world fixed?**
A worker can go to bed because the job is closed, because it predicts a rival
will get there first, because it remembers a signal or because a rule forbids
working. The same recorded action fits all four stories.

**Owner amendments · 21 December 2026.** The [successor rule](#which-choices-can-teach-a-value),
[update ownership](#keep-distinct-ways-of-sharing--ag1-br2-br46-ex3)
and [direct Q head decision](../architecture/BAC.md#22-brain-slots)
extend the design below. Authors express experiment behaviour in VFS.
The compiler and runtime enforce types, permissions and ownership.
These decisions describe planned capabilities.

**John’s decisions on 20 December** · [Audience matrix](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/bac-audience-matrix.md)

| Experiment | What the author can vary |
| --- | --- |
| 1–2a · Reuse one trained model | [Brain rules](#one-trained-model-two-brains), [foresight](#configurable-foresight) and [the source of a world forecast](#learned-and-authored-world-models). |
| 3–3a · Challenge the teacher | Run a [non-ML brain](#a-non-ml-policy-is-a-complete-brain), [train a student from it](#learning-from-a-non-ml-policy) and [play both students against their teacher](#one-teacher-two-learning-objectives). |
| 3b–3d · Control learning | Choose [whose play teaches each brain](#who-learns-from-whom-during-play), [how to combine objectives](#combining-objectives-for-one-student) and [when weights change](#changing-the-balance-during-training). |
| 4–4a · Predict other agents | Compare [four prediction settings](#anticipating-another-agent) and [nine combinations of prediction sources](#choosing-each-prediction-source). |
| 5–5c · Exchange signals | Compare [four brains sending and interpreting](#can-agents-learn-a-convention), [eight choosing recipients](#choosing-who-receives-a-signal), [sixteen with different action rules](#when-sending-consumes-an-action) and [48 with different delivery times](#when-a-signal-arrives). |
| 6 · Pursue a goal | [Choose a new goal and act on it](#choosing-a-goal-and-acting-on-it) inside one brain, or have a second brain act on the instruction one tick later. |
| 7 · Apply a hard veto | [Define exactly when a veto applies](#when-a-rule-insists-on-a-forbidden-choice) through generic VFS primitives. Once active, it excludes the action even during exploration. |
| 7a · Diagnose an impossible decision | [Identify the defect and the state that triggered it](#when-no-choice-survives) when a required decision has no permitted action. |
| 7b · Name a default action | [Specify one action](#an-author-specified-default-action) to take if needed. If it cannot fire, the trainer reports the error. |
| 7c · Choose what to imitate | [Teach one student from both the proposal and the executed action](#learning-from-a-corrected-choice) at the same time. Weight each target independently. |
| 8 · Vary access to the world | [Teach two students with different observations](#learning-without-observing-the-world). Run both against each other and their teacher in one world. |
| 9 · Report a reason | [Let a brain give its own account](#what-a-decision-trace-can-show). Show it separately from the recorded decision, even when they disagree. |
| 10 · Build a manual curriculum | [Save and select demonstrations](#reusing-demonstrations-from-an-earlier-run) to teach new students in later experiments. Choose which lessons each learner receives and in what order. |
| 10a · Teach one part of a trained brain | [Train only the world model in one copy and only the decision model in another](#teaching-one-part-of-a-brain). Run both against the unchanged original in one world. |
| 10b · Combine trained components | [Build C from A’s world model and B’s decision model](#combining-parts-from-separately-trained-brains). Run all four together before any further training. |
| 10c · Train the combination | [Copy C and train both models together in D](#training-the-combined-brain). Run all five against each other in one world. |
| 10d · Decide how each part learns | [Set each objective’s relative weight independently for each component](#which-objectives-can-change-each-component). Race two copies of C against each other and the original. |
| 10e · Calculate teaching weights | [Specify every objective weight as a VFS function](#calculating-teaching-weights-with-vfs). The simplest is a constant float such as `1.0`. |
| 10f · Weight individual examples | [Combine recorded state, current learner state and training progress](#weighting-an-example-when-it-is-reused). Examples in one update can have different weights. |
| 10g · Reproduce random weights | [Use deterministic VFS draws](#random-weights-within-a-seed) to vary the weight each turn and reproduce the same experiment from its seed. |
| 11 · Learn from imagined experience | [Choose world models independently for training and foresight](#learning-from-imagined-experience). Run all nine combinations together from the same trained brain. |
| 11a · Use confidence in a forecast | [Choose how confidence affects learning and play independently](#confidence-in-an-imagined-future). Inspect the estimate for each imagined sequence. |
| 12 · Estimate the present | [Choose belief estimation and foresight independently](#what-does-the-worker-believe-is-happening-now). Run all nine combinations from the same trained brain in one world. |
| 12a · Choose each component’s inputs | [Race four copies](#which-evidence-reaches-each-part-of-the-brain) whose decision models receive observations, beliefs, both or neither. |
| 12b · Mask or transform inputs | [Use ordinary VFS expressions](#masking-and-transforming-inputs) to hide all or part of an input or give several values one meaning under a condition. |
| 12c · Enforce valid results | [Check each result against its recipient](#when-a-result-is-invalid). Catch mismatches at compile time wherever possible. Any runtime mismatch halts the run with a stack trace. |
| 12d · Control what an agent remembers | [Keep, clear or transform an earlier report](#what-happens-to-information-already-remembered) independently of the mask on new observations or on a component’s view of that memory. |
| 12e · Choose what survives an episode reset | [Race two copies of one trained brain](#can-learned-memory-survive-an-episode-reset) in the same world. One keeps its recurrent state. The other starts every episode with no prior memory. |
| 12f · Choose earlier context for training | [Teach the same first move](#can-an-earlier-episode-supply-learning-context) with different amounts of earlier history. Keep memory during play the same. |
| 12g · Warn about expense across Hamlet | [Show the cost](#should-cost-alone-limit-an-experiment) and honour the declaration. Enforce technical constraints and explicit resource budgets. |
| 12h · Remove the fixed ceiling on spatial dimensions | [Run a 100D world or go higher](#how-many-dimensions-can-a-world-have) when resources permit. Preserve each axis through movement, observation and transfer. |
| 12i · Train how a memory was formed | [Choose how far a training signal reaches](#can-todays-lesson-train-how-yesterdays-memory-was-formed) independently for each trainable component. Hold replay context and scored decisions fixed. |
| 12j · Choose the source of replay memory | [Use recorded or reconstructed memory](#which-memory-should-the-learner-start-from) independently for each compatible component. |
| 12k · Warn before the author commits to a run | [Show the consequences](#when-should-the-author-see-a-warning) at compilation when known and before the trainer starts or resumes. |
| 12l · Choose who keeps a memory | When brains swap agents, [keep each persistent memory with its agent, move it with its brain copy or clear it](#who-keeps-a-memory-when-two-brains-swap-workers). |
| 12m · Choose who teaches after a swap | [Teach three students in one world](#who-teaches-the-student-after-a-swap). One follows the agent, one the brain copy and one only the exact pairing. |
| 13 · Change the reward | [Start a new brain with fresh or inherited action scores](#what-can-a-new-learner-inherit-when-the-reward-changes). The author may want a deliberately weak player. |
| 14 · Choose between rival proposals | [Run two copies of one trained arbiter](#can-a-learned-arbiter-see-the-current-proposals) in one world. Give only one copy access to this tick’s proposals. |
| 15 · Freeze a component | [Run two copies of one trained brain](#does-zero-teaching-weight-pause-the-optimiser) in one world. Freeze one world model and set every teaching weight for the other to zero. |
| 15a · Enable primitives explicitly | [Require the experiment’s opt-in](#who-enables-a-primitive-inside-a-library) even for Hamlet’s own starters. Explain every missing primitive and how to enable it. |
| 16 · Train through a teaching weight | [Compare two ways to use live confidence](#can-a-lesson-train-the-model-that-sets-its-weight). Only one lets the lesson train the model through its weight calculation. |
| 17 · Train across brains | [Let one student’s loss train a separate teacher](#can-a-students-loss-train-a-separate-teacher). Two students use the teacher’s live score. Only one sends a training signal back. |

- [Decisions to preserve](#decisions-to-preserve) include an owner requirement
  that vanished from the guide, plus rulings obscured by older wording.
- [Experiments to recover for discussion](#experiments-to-recover-for-discussion)
  use earlier ideas to test what authors can express with the recovered design.
- [Learning and transfer](#learning-and-transfer) identifies differences that
  a general promise to train, resume or export can conceal.

This review compares documents at `84cee601d48` with named historical revisions.
The [implementation comparison](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/GAP_ANALYSIS.md#brain-as-code) covers BR1–BR16
at the [0.2.1 merge](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/README.md#two-streams-of-work). Codes such as BR1 identify
rows in the capability map.

## Decisions to preserve

### One trained model, two brains

**John’s decision, 20 December 2026 · BR1, BR3–4, AG1, OB2, TR2**

> I should be able to take the same trained model, put it in two different
> brains and run them against each other in the same world.

The **trained model** in this example is the network with its learned
weights. The **brain** is the complete decision maker. Here it includes
the model and the declared rules that determine how the agent acts. Two
brains can use the very same model and differ in those rules. A brain
can also [act entirely through rules](#a-non-ml-policy-is-a-complete-brain).
The **agent** is the participant in the world to which the author binds a brain.

**Try it in [Schoolyard](schoolyard.md#two-requests-for-one-unit).** Select
one trained model. Use it in two brain declarations and bind one to each
worker. Both compete for the same remaining job. The world permits both to
work. Only the second brain vetoes work above a declared fatigue threshold
when another legal choice exists. The author builds that rule from general
operations over information the worker can see.

Before the match, show the common model and the rule that differs. During
play, trace each worker’s inputs, model scores, filter decisions and actions.
The world resolves any competing attempts. A worker declining to compete and
one losing the contest have different explanations. Two separate trials
cannot show how the workers affect one another.

**Scope.** Holding weights fixed in this example removes learning during
the match as a source of change. Swap the two brains between starting
positions to check whether one worker had an advantage. [Decision 3b](#who-learns-from-whom-during-play)
allows training during a match. Q4 still gives each trainable brain its own
learner. [Independent copies](#teaching-one-part-of-a-brain) can learn
separately. A live parameter set initially has [one updater](#keep-distinct-ways-of-sharing--ag1-br2-br46-ex3).
Each worker keeps its own observation history. Q44 covers rival
proposals for one agent’s action, a different case.

### Configurable foresight

**John’s decision, 20 December 2026 · BR7, BR1, BR4, OB2, OB5**

> I should be able to take the same trained model and run it against itself
> with different levels of foresight, including none at all.

An author can turn explicit foresight off for either brain. When enabled,
the author can vary **depth** (how many future steps to consider) and
**candidate count** (how many possible futures to evaluate at a decision).
The two competitors can use the same trained decision model, unchanged,
in one shared world. Changing either setting must be possible without
retraining that model. A brain with foresight off can still act on what
it learned about long-term rewards.

**Example comparisons.** The numbers illustrate the controls. They carry
no recommendation about useful settings.

| Change | Brain A | Brain B |
| --- | --- | --- |
| Enable foresight | Off | 4 candidates, up to 6 steps each |
| Vary depth | 4 candidates, up to 2 steps each | 4 candidates, up to 6 steps each |
| Vary candidate count | 2 candidates, up to 6 steps each | 4 candidates, up to 6 steps each |

Hold the trained weights, memory configuration, rewards and discount fixed
for these comparisons. Each actor has its own history. Show which futures
each brain considered, what it chose and what actually happened. A longer
forecast may help, mislead or make no difference. A [same-world contest](schoolyard.md#the-job-closes-at-five)
also lets each choice change the opportunities left for the other actor.

**Original proposal.** The [early brain design](#historical-sources)
(Brain 82–96, 124–128, 199–215, 355–360, 861–863) proposed a learned
predictor. It takes a possible action and the agent's estimate of the
current situation, then predicts what would happen next. The archived
`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:54–63, 153–160, 271`
describes following a few candidate sequences by feeding each prediction
into the next step. The earlier success criteria (188–209) include a
comparison with prediction turned off.

### Learned and authored world models

**John’s decision 2a, 20 December 2026 · BR7, BR4, OB2, OB5**

> I should be able to run the same trained model against itself in the
> same world, one brain using a learned world model and the other using
> an authored one.

Keep the trained **decision model** and its weights the same. Each brain
can independently select the **world model** it uses to predict the
consequences of possible actions. One learns those relationships from
experience. The other uses rules the author composes from general
primitives. Either can be wrong. The live world has one set of rules
for both competitors.

In [Schoolyard](schoolyard.md#the-job-closes-at-five), let both brains
consider the same number of candidates over the same depth. One estimates
fatigue from experience. The author gives the other an optimistic estimate
of the cost of work. Does that change which worker attempts the last job?
Record each prediction separately from the action and its actual result.
Varying one worker's estimate must leave the real cost unchanged.

The [earlier design](#historical-sources) described the learned predictor.
The new decision adds an authored alternative. The ability to turn
foresight off still stands. Under [q64](../architecture/VFS.md)
(1208), neither source may read hidden state when acting. A training-only
label can still help a predictor learn.
An imagined path must leave the live state and its random draws untouched.
[Decision 11](#learning-from-imagined-experience) lets a learner practise
on imagined paths even when the acting brain has foresight turned off.
Check [runtime cost](authoring-from-primitives.md#bac--brain-as-code) for both sources.

### A non-ML policy is a complete brain

**John’s decision 3, 20 December 2026 · BR1, BR4, BR5, BR8, AG1**

A policy composed entirely from generic primitives can control an agent,
cooperate, compete, participate in experiments and teach another brain.
It can be deterministic or use declared random choices. A neural network
is optional. A worker following rules still makes decisions. A passive
object with no brain makes none.

The [fixed pipeline](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
(332–354) illustrates evaluation with network scores. Preserve the ability
to choose among legal actions directly from declared rules. Requiring a
dummy network, optimiser or replay buffer would force the author to configure
and potentially run machinery the policy never uses. Q4 still applies to
each trainable brain. Both kinds of brain obey the world's access and
legality rules.

### Learning from a non-ML policy

**John’s decision 3, continued · BR8, BR2, AG2, OB2, OB5**

> I should be able to train a model from a non-ML policy and then run it
> against the policy that trained it in the same world.

An enthusiast should be able to train a learner from a non-ML policy
without writing code. A **policy** chooses what to do. A **world model**
predicts what might happen. An author can express both using primitives,
but writing a forecast alone supplies no example of a choice.

**Try it in [Schoolyard](schoolyard.md#teacher-and-student-in-one-world).**

1. Author a policy and watch it run. Keep the version that taught the learner.
2. Train a model from that policy. Let the trained brain choose independently.
3. Bind the original policy to one worker and its student to another. They
   compete for the same opportunity in the same world. Both choose afresh
   as the other changes the situation. A recording of the teacher cannot
   react to a move the student makes.
4. Check which decisions each made and what happened. Try swapping starting
   positions. A victory can reflect a better starting position or a tie-break.
   It does not by itself establish how well the student learned.

**Historical basis.** Brain 237–258 and
`3191cd90c89:docs/architecture/hld/02-brain-as-code.md:292–305`
propose behavioural cloning from earlier agent runs. In that design,
the learner used the earlier agent’s observations to predict its choice.
[Decision 8](#learning-without-observing-the-world) lets authors choose
each learner’s inputs. The original plan put imitation before learning
through the agent’s own play
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:170–179`).
The [teaching study](../experiments/teaching-quality-213.md#the-scripted-policies)
(37–38, 285–300) separately describes a hand-written policy used for
comparison. John confirmed the teacher can also compete directly against
its student.

The [earlier design](#historical-sources) also proposed declaring the
source of examples and the training objective separately (Brain 195–197,
213–215, 233–235, 250–258). Reusing an existing model’s weights and
[learning from saved demonstrations](#reusing-demonstrations-from-an-earlier-run)
are distinct operations. Decision 10 preserves both ways to start a new student.

### One teacher, two learning objectives

**John’s decision 3a, 20 December 2026 · BR1–2, BR4, BR8, AG1–2, OB2, OB4–5**

> I should be able to train two models from the same non-ML policy, one
> using imitation and the other using experience, and run them against
> each other and their teacher in the same world.

The author chooses the teaching policy and each learner’s objectives
independently. Both students can learn from the teacher before either
plays for itself. Each has its own model and learner.

| Objective | What the student learns from the teacher |
| --- | --- |
| Imitation | Using the inputs allowed for that student, predict [the teacher’s proposal, its executed action or both](#learning-from-a-corrected-choice). Even an unsuccessful attempt can be an example to copy. |
| Experience | Use what the teacher saw, its action, the reward, what it saw next and how play continued or ended. Estimate how well the action worked in that situation. One attempt gives no direct evidence about an untried alternative. |

In [Schoolyard](schoolyard.md#one-teacher-and-two-students), bind each
student and the original teacher to a different worker. All three act
independently in **one shared world at the same time**. Each can change
both rivals’ opportunities. Three pairwise matches miss this interaction.
The [two-worker challenge](#learning-from-a-non-ml-policy) remains available.

**Comparison advice.** Two runs of the same teaching policy can encounter
different situations. To isolate the effect of the objective, try giving both
learners the same demonstrations and record any differences in training
budget or model design. Sharing identical demonstrations is a proposed
control. The decision requires the same teaching policy. For scored
evaluation, use held-out worlds ([q56](../architecture/CHANGES.md),
line 79) and keep the competing models fixed. An [unseen-case claim](../architecture/OPEN_QUESTIONS.md#evaluation-and-participant-decisions)
also needs disjoint exposure through earlier teaching and inherited
parameters. If that history is unknown or overlaps, keep an otherwise
valid descriptive comparison and withhold the claim.

### Who learns from whom during play

**John’s decision 3b, 20 December 2026 · BR2, BR4, BR8, AG1–3, OB2**

> I should be able to have one student learn from both the teacher and the
> other student, while the other student only learns from its own experience,
> all in the same world.

[BAC §4.2](../architecture/BAC.md#42-what-a-brain-declaration-must-carry-to-support-binding)
(405–406) separated who controls an agent from whose play trains a learner.
The author can select multiple compatible participants **for each learner**
during a training match. Learning from a rival can go one way.
[Decision 12m](#who-teaches-the-student-after-a-swap) defines which
agent or brain supplies new examples when an assignment changes.

| Participant in [Schoolyard](schoolyard.md#learning-from-rivals-during-play) | Sources during this match |
| --- | --- |
| Authored teacher | Acts by its rules and supplies examples. Its rules stay fixed. |
| Student A | Learns from both the teacher and B. It can also use its own play. |
| Student B | Learns exclusively from B’s own experience. Its play still teaches A. |

Both students can start with the models from [3a](#one-teacher-two-learning-objectives).
B retains what it learned earlier. If B samples an old teacher example for
a new update, it is still learning from the teacher during this match.
Each learner keeps its own updates, discount and shaping (q4). The author
can change who teaches A without changing who controls a worker or earns
the reward (q3).

Keep the acting and training views separate. Under [q64–65](../architecture/VFS.md)
(1208–1214), any privileged access is declared per brain for training only.
Using B’s examples gives A no extra access to B’s private state when acting.
Trace which participants supplied examples for an update separately from
which participants were eligible to supply them.

### Combining objectives for one student

**John’s decision 3c, 20 December 2026 · BR2, BR8, OB2, OB5**

> I should be able to have the same student learn from the same teacher
> using both imitation and experience at the same time, and configure
> the relative weighting of each.

For each learner, the author can choose one or more objectives for each
source. One student can imitate the teacher while learning from the
consequences of a rival’s actions. It can also learn **both ways from
the same teacher concurrently**, with author-selected relative weights.
[Decision 10d](#which-objectives-can-change-each-component) lets those
weights differ between components of the same learner.
The two objectives can use the same example. The author needs only one
student model and one teacher. [Decision 7c](#learning-from-a-corrected-choice)
lets the author vary the balance between two imitation targets while
holding the balance between imitation and experience fixed.

In [Schoolyard](schoolyard.md#learning-two-ways-from-one-teacher), keep
the source and the example fixed. Compare imitation alone, experience
alone and a weighted combination. The earlier [two-student comparison](#one-teacher-two-learning-objectives)
and [one-way learning](#who-learns-from-whom-during-play) still stand.

**How to read the weights.** Each [VFS weight function](#calculating-teaching-weights-with-vfs)
scales an objective’s contribution to a component. Show the contributions
before and after weighting. The number of examples drawn, the reward earned
in the world and how often the student agrees with the teacher are separate
quantities. The exact calculation and treatment of different loss scales
remain design questions.

**Historical basis.** The [earlier design](#historical-sources) paired
datasets with objectives per module (Brain 195–197, 213–215, 233–235,
250–252). The original plan combined losses for perception and prediction
but described policy imitation as pre-training before reinforcement learning
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:170–179, 203–207`).
Decision 3c adds concurrent, weighted objectives for a single student.

### Changing the balance during training

**John’s decision 3d, 20 December 2026 · BR2, BR8, EX4, OB2–3, OB5, TR1**

Every plan uses [VFS weight functions](#calculating-teaching-weights-with-vfs).
A constant float keeps a weight fixed. A function of progress can change
it on a schedule. The [curriculum controls](../architecture/CAC.md#2-the-drift-plan)
(102–128) can trigger a stage change when a declared measure meets a
condition. The learner evaluates the functions for the active stage.

In [Schoolyard](schoolyard.md#when-to-reduce-imitation), A can gradually
give less weight to copying the teacher and more to the consequences of
the teacher’s actions. Keep the settings for B’s examples and B’s own
training fixed. A can still learn from the teacher even if imitation
reaches zero.

The [q55 ruling](../architecture/CHANGES.md) (78) governs weights
on **rewards**. Here the job can pay exactly the same amount throughout.
Changing the relative weight of two learning objectives neither changes the
rewards already earned nor requires the author to change the world.
The [replay comparison](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/GAP_ANALYSIS.md#when-the-reward-changes-during-a-run)
shows why restoring three old reward subtotals would still leave q55 open.

**Check the design.** Can an author see the planned change, the condition
that actually fired and the weights used for the next update? Can a resumed
run pick up partway through the change? [Curriculum](../architecture/CAC.md#6-provenance-resume-and-comparison)
describes recording triggers and restoring progress. A [lesson change](../architecture/OPEN_QUESTIONS.md#changing-lessons)
requires VFS eligibility over retained, permitted examples. Changing
the weight alone confers no right to sample a lesson. Preserve the
original task, payment and draws, and specify the effect on priorities
and scaling. The example sets no default threshold, timing or interpolation rule.

### Anticipating another agent

**John’s decision 4, 20 December 2026 · BR9, BR1, BR4, BR7, AG1–3, OB2, OB5, TR2**

> I should be able to put the same trained model in four different brains
> in the same world, one predicting actions, one predicting goals, one
> doing both and one doing neither.

The author can independently enable **next-action prediction** and **goal
inference** about other agents for each brain. Put the same trained
decision model in all four brains without retraining it. Bind each to a
different participant in **one world at the same time**.

| Brain | Predict the rival’s next action | Infer the rival’s goal |
| --- | --- | --- |
| A | Yes | No |
| B | No | Yes |
| C | Yes | Yes |
| D | No | No |

Each brain can use its enabled predictions when choosing an action.
D can still see a rival, remember past encounters and act on what the
decision model has learned. Turning off explicit predictions leaves the
ordinary observation rules intact. Hold [world-model foresight](#configurable-foresight)
constant to study the effect of these two choices.

**Try it in [Schoolyard](schoolyard.md#four-brains-one-trained-model).**
One rival can take the [expected step for an unexpected reason](schoolyard.md#one-move-two-possible-goals).
Record the observer, the rival, the forecast before the choice, the move
chosen and its outcome. Check a goal prediction against an independently
recorded goal when available. A later action alone cannot establish intent.

Keep the current scene fixed and vary which earlier movements the observer
saw. A visible fact, a signal and an inference can disagree. The observer
can also miss a correction (`00f971ec:docs/architecture/VFS.md:540–597`).
Any privileged labels stay in training under [q64](../architecture/VFS.md)
(1208). An agent cannot consult a rival’s private goal when choosing a move.

**Historical basis.** The original *social model* used permitted cues and a history of observed
actions to predict **what another agent might do next** and **what goal
it might be pursuing**. The policy could consult that prediction separately
from its forecast of the world. The early criteria proposed disabling
prediction of other agents to study competition for an assembly line
(Brain 87–90, 217–235, 355–360, Criteria 209,
`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:65–76, 131–139, 158–163`).

### Choosing each prediction source

**John’s decision 4a, 20 December 2026 · BR9, BR1, BR4, AG1–3, OB2, OB5, TR2**

> I should be able to put the same trained model in nine different brains
> in the same world, one for each combination of learned, authored or
> disabled action and goal prediction.

For each brain, choose the source of the next-action prediction and the
source of the goal inference independently. Each can use a learned predictor,
an authored rule composed from generic primitives, or neither. The earlier
proposal learned both predictions
(`3191cd90c89:docs/architecture/hld/02-brain-as-code.md:276–290`).

**One match, nine brains.** Each cell names a different brain controlling
one worker. All nine use the same trained decision model, unchanged, in
the same world at the same time. A–D retain their roles from [decision 4](#anticipating-another-agent)
with learned predictors wherever prediction was enabled.

| Next-action prediction | Goal inference disabled | Goal inference learned | Goal inference authored |
| --- | --- | --- | --- |
| Disabled | D | B | F |
| Learned | A | C | G |
| Authored | E | H | I |

In [Schoolyard](schoolyard.md#nine-brains-one-trained-model), compare
A, C and G to vary only how goals are inferred. Compare B, C and H to
vary only how actions are predicted. Keep the same learned predictor
or authored rule wherever that source recurs. Allow each worker its own
observations and history. Rotate starting positions between matches.

Both prediction sources obey the same access rules when acting. Disabling
one forecast leaves the other available. Disabling both leaves the decision
model, ordinary observations and any memory available. The choices here
are independent of the [world model](#learned-and-authored-world-models).

### Can agents learn a convention?

**John’s decision 5, 20 December 2026 · BR10, BR1, BR4, AG1, AG3–4, OB2, OB5, TR2**

> I should be able to put the same trained model in four different brains
> in the same world, one for each combination of learned or authored
> sending and interpretation of signals.

The author chooses independently, **for each brain**, how it selects a
signal to send and how it interprets a signal it receives. Each choice
can use an authored rule or learned behaviour. Compose the rules from
generic primitives. Hamlet assigns no inherent meaning to a symbol.

In [Schoolyard](schoolyard.md#four-brains-sending-and-interpreting-signals)
each cell names a different brain. All four use the same trained decision
model, unchanged, and act together in one world. Each worker sends and
interprets signals.

| Sending | Authored interpretation | Learned interpretation |
| --- | --- | --- |
| Authored | P | Q |
| Learned | R | S |

P still uses the trained model to decide what to do. Authored communication
does not require an entirely rule-based brain. Q can send according to a
rule while interpreting other workers’ signals through learning. R reverses
those choices. S can learn both. The four brains can disagree about the
meaning of a signal. No useful convention is guaranteed.

[Delivery](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/architecture-review.md#a-message-needs-a-recipient--ag3-ag4-br5)
can work even if a worker ignores the message. Check what the sender could
observe, which symbol it chose, who received it and what each recipient
did. In the [two-worker comparison](schoolyard.md#two-symbols-and-a-hidden-job-status),
scramble the symbols and look for changes in behaviour. A response alone
does not tell us what a learned policy took the symbol to mean.

**Historical basis.** The roadmap (`05cfbaa7192:README.md:386–396`)
proposed discrete symbols whose meaning could emerge through shared
experience. Two examples gave the same symbol opposite uses. The
[early curriculum](#historical-sources) (131–142) imagined a worker
learning from `123` to skip a trip to the job. The earlier proposal
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:410–420`)
imagined learning from `123` to head towards the job. Both were sketches.

### Choosing who receives a signal

**John’s decision 5a, 20 December 2026 · BR10, BR1, BR4, AG1, AG3–4, OB2, OB5, TR2**

> I should be able to put the same trained model in eight different brains
> in the same world, one for each combination of learned or authored
> recipient selection, sending and interpretation of signals.

The author can declare delivery to an individual, a group or everyone
eligible for a broadcast. The author can also let a brain **choose whom
to contact** from the permitted recipients. That choice can use a rule
composed from generic primitives or learned behaviour. The choice of
recipient, the choice of signal and its interpretation are independently
configurable for each brain.

**One world, eight brains.** Each letter names one brain controlling
one worker in the [same match](schoolyard.md#eight-brains-choosing-whom-to-tell).
All eight use the same trained decision model without retraining it.

| Sending | Interpretation | Authored recipient selection | Learned recipient selection |
| --- | --- | --- | --- |
| Authored | Authored | P | T |
| Authored | Learned | Q | U |
| Learned | Authored | R | V |
| Learned | Learned | S | W |

P–S retain the sending and interpretation choices from [decision 5](#can-agents-learn-a-convention).
In the earlier ring the world fixed the recipient. Here P–S use a rule
inside the brain to select among eligible recipients. T–W use learned
selection. Compare P with T to vary how the recipient is chosen while
holding the other two settings fixed. Repeat for Q and U, R and V,
then S and W.

Keep a record of who was eligible, who was chosen, what was sent and
what arrived. A worker that received nothing had no chance to interpret
a symbol. Count those opportunities before comparing responses.

**Historical basis.** The earlier proposal delivered a signal to other
members of the sender’s group
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:359–361, 382–388`).
A later design called for addressed delivery, sender information, message
age and a reader (`00f971ec:docs/architecture/VFS.md:524–526, 2691–2695`).
Decision 5a lets the sender’s choice itself become part of the experiment.

### When sending consumes an action

**John’s decision 5b, 20 December 2026 · BR10, BR1, BR4, WO4, AG1–3, OB2, OB5, TR2**

> I should be able to put the same trained model in sixteen different
> brains in the same world, the eight combinations above each with and
> without signalling consuming an action.

The author uses general action composition to decide which choices can
occur together. Each [communication setup from 5a](#choosing-who-receives-a-signal)
appears twice in [one Schoolyard match](schoolyard.md#sixteen-brains-one-last-shift).
All sixteen brains use the same trained decision model, unchanged.

| Recipient selection | Sending | Interpretation | Sending uses the action | Can also act that tick |
| --- | --- | --- | --- | --- |
| Authored | Authored | Authored | P1 | P2 |
| Authored | Authored | Learned | Q1 | Q2 |
| Authored | Learned | Authored | R1 | R2 |
| Authored | Learned | Learned | S1 | S2 |
| Learned | Authored | Authored | T1 | T2 |
| Learned | Authored | Learned | U1 | U2 |
| Learned | Learned | Authored | V1 | V2 |
| Learned | Learned | Learned | W1 | W2 |

P1 can send **or** request work. P2 can send **and** request work.
In this example either can stay silent. A penalty alone would still let
P1 make both choices. Splitting P2’s choices over two ticks could lose
the job. A single rule for the entire world would prevent this match.

**Historical basis.** The early design gave a worker one primitive action
and described sending as an action
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:95–98, 359–361`).
The [later proposal](../architecture/AGENTS.md#41-cooperating-and-competing-brains)
(201–226) combines several choices in one tick. The decision preserves
both behaviours. How to express them while keeping the trained model’s
input and output meanings stable remains a [design question](authoring-from-primitives.md#bac--brain-as-code).

### When a signal arrives

**John’s decision 5c, 20 December 2026 · BR10, BR4, WO1–4, AG1–4, OB2, OB5, TR2**

> I should be able to put the same trained model in 48 different brains
> in the same world, the sixteen combinations above each with next tick
> delivery, a fixed delay and a calculated delay. (subject to hardware
> limitations)

For every [combination from 5b](#when-sending-consumes-an-action), the
author can declare delivery on the next tick, after a fixed number of
ticks or after a delay calculated from VFS primitives. The calculation
can use distance, environmental conditions or available infrastructure.
The earliest delivery in this comparison is the next tick. When the
sender may act and when the recipient can first read the signal are
separate choices.

**One match, 48 brains.** Each label identifies a different worker’s brain.
All use the same trained decision model, unchanged. Each row keeps the
[recipient, sending and interpretation choices](#choosing-who-receives-a-signal)
of P through W. Within each cell, **1** spends the action on sending
and **2** can send alongside another action.

| Setup | N · Next tick | F · Fixed delay | C · Calculated delay |
| --- | --- | --- | --- |
| P | P1N, P2N | P1F, P2F | P1C, P2C |
| Q | Q1N, Q2N | Q1F, Q2F | Q1C, Q2C |
| R | R1N, R2N | R1F, R2F | R1C, R2C |
| S | S1N, S2N | S1F, S2F | S1C, S2C |
| T | T1N, T2N | T1F, T2F | T1C, T2C |
| U | U1N, U2N | U1F, U2F | U1C, U2C |
| V | V1N, V2N | V1F, V2F | V1C, V2C |
| W | W1N, W2N | W1F, W2F | W1C, W2C |

For example, P1N, P1F and P1C differ only in their delivery rule. All 48
workers can affect each other in [one Schoolyard world](schoolyard.md#48-brains-one-world).
Separate worlds for each column would remove those interactions.

**Hardware limits.** This is a design requirement subject to available
resources. The example establishes neither a 48-brain ceiling nor a
performance claim. Check [capacity and pending deliveries](authoring-from-primitives.md#delivery-time-and-capacity)
before treating a machine as able to run it.

**Historical basis.** The old VFS design distinguished a message’s age
from its delivery (`00f971ec:docs/architecture/VFS.md:524–526`).
[Q41](../architecture/CHANGES.md) (351) covers cooperating brains
inside one agent. Decision 5c governs signals between different agents.

**Design implication.** Apply the [general VFS principle](authoring-from-primitives.md)
to expiry and replacement too. Let the author declare when a delivered
signal expires and which messages a later one replaces. A message leaving
an inbox need not erase what a worker learned or remembered from it.
The example sets no universal expiry rule.

### Choosing a goal and acting on it

**John’s decision 6, 20 December 2026 · BR1, BR5, EX1, OB2**

A brain can select a new goal and use it to choose an action **in the
same tick**, using the observation it already has. Selecting the goal
requires no second look at the world and grants no extra world action.
If one cooperating brain writes a goal for another brain inside the
same agent, the second can first read that choice **on the next tick**.
[Q41](../architecture/CHANGES.md) (351) still applies.

The author can use generic VFS primitives to define goals, completion
tests, interruptions and when to reconsider. A goal can end while both
the agent and the episode continue. [Agent and world endings](../architecture/EXPERIMENTS.md)
(94–103) have their own conditions.

**Try it in [Schoolyard](schoolyard.md#changing-goals-before-closing-time).**
A worker reaches the job by tick 16. One brain can switch from getting
there to earning a wage and request work that tick. A controller that
needs a separate brain’s new instruction must wait until tick 17. By
then the job has closed.

**Historical basis.** The [early design](#historical-sources) proposed a
strategist that picks a goal periodically or on completion and a controller
that picks an action each tick (Brain 91–96, 237–248, 761–795). The
original sketch used the new goal immediately
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:78–98, 151–164`).
Keep the [fixed pipeline](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
required by [q9](../architecture/OPEN_QUESTIONS.md) (135). The
old execution graph remains retired. Reconsidering the goal every 50
ticks was one example.

### When a rule insists on a forbidden choice

**John’s decision 7, 20 December 2026 · BR3, WO4, EX2, OB2**

> If I want exceptions I should be able to configure those through VFS
> primitives.

The author composes the veto condition from generic VFS primitives over
information the brain may use. **When the condition holds, the action is
excluded for that decision.** A forced choice cannot reinstate it. Random
exploration draws only from the remaining choices. The order of an
override and a hard veto cannot weaken the veto.

An exception changes **when the veto applies**. In [Schoolyard](schoolyard.md#an-exception-to-a-veto),
a rule can exclude work whenever the worker is exhausted, or only when
exhausted and another tick remains before closing. On the last tick the
second condition is false. Work still needs to be legal and pass every
other applicable veto. The exception leaves the choice to the brain.

**Historical basis.** An emergency override could replace a proposed
action in the [early design](#historical-sources). A hard veto still took
precedence (Brain 134, 362–366, 1123–1143, 1162–1170). The
[later proposal](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
(344–360) left exploration open. Decision 7 resolves that point. The
author defines any exceptions without a special emergency rule in Hamlet.

**Keep the other experiments distinct.** The early design described two
ways to discourage an allowed action (Brain 1142, 1240–1246). A preference
can change the choice now. A penalty changes the reward used for learning.
Freeze the policy and keep the reward out of its inputs and forecasts.
Only the preference can then change the choice. Neither mechanism excludes
the action. [A conflict that leaves no choice](#when-no-choice-survives) is a
defect. [Decision 7c](#learning-from-a-corrected-choice) covers learning
from interventions that do leave a permitted choice.

### When no choice survives

**John’s decision 7a, 20 December 2026 · AU4, BR3, WO4, OB2**

> I think the default state here is that the experiment is defective,
> there's no honest 'escape hatch' so we rely on the trainer being clear
> about what the problem was and what the state was when it happened

If a live agent must choose an action and its brain excludes every legal
choice, **the experiment is defective**. The trainer must halt with a
stack trace and report the conflict and the state at the failed decision.
Preserve all the vetoes.
Do not insert an undeclared wait, pick a forbidden action, award a
result or invent an experience for the learner. An
[author-specified default action](#an-author-specified-default-action)
is subject to the same constraints.

[Schoolyard shows a sample diagnostic](schoolyard.md#when-the-worker-cannot-choose).
Distinguish a world that offered no legal actions from one where the
brain eliminated the last legal option. The proposed report identifies
the decision, the choices available before filtering, the conditions
that fired and the values that made them true. An author should be
able to find the conflicting declarations from that report.

**Historical basis.** The [early design](#historical-sources) suggested
a safe fallback (Brain 1140–1143). Such a choice must itself be legal
and survive the vetoes. [Strata](../architecture/STRATA.md)
(284, 294–295) makes waiting an authored action.
[UAC](../architecture/UAC.md#44-actions-and-legality) (301–307)
and [Runtime](../architecture/RUNTIME.md) (191–200) discuss
world legality. Decision 7a covers the conflict inside the brain.

A worker can still forfeit a shift if the author models that behaviour
explicitly, for example with a legal action or an ending condition.
Silently treating a contradictory decision as a forfeiture would hide
the defect and change the experiment.

### Which choices can teach a value?

**[Owner decision · 21 December 2026](../architecture/OPEN_QUESTIONS.md#evaluation-and-participant-decisions).**
Decision 7 settles acting. For a constrained objective the learner
must also exclude vetoed choices when valuing a successor. An unrestricted
estimate requires a separate explicit objective. It still respects world
legality and grants no new acting permission.

[Today's DQN](../architecture/BAC.md#24-the-learner) uses the
recorded world mask for a successor that needs a value. Consider a
successor where the target network scores work at 8 and rest at 3.
Both are legal. A worker's VFS fatigue rule vetoes work. Under the
approved design vanilla DQN takes 3 before discounting for the
constrained objective. A separately declared unrestricted objective
can use 8. In Double DQN restrict online selection to the permitted
set for each objective, then evaluate the selected choice using the
target network. A true terminal needs no successor value.

Bind the objective to the policy being valued. Make the choice of
historical or current rules explicit when they can differ. A losing rival can
learn from an executed action under q44 without adopting the winner's
permissions or exclusions. Preserve the rule version and the authorised
successor evidence needed to reconstruct the chosen set. If a replay
example lacks that evidence or the set is empty, require an explicit
VFS rule for its use. Never silently substitute the unrestricted
objective or invent missing evidence. Neither case establishes a
world terminal. A live required decision still follows decision 7a.

### An author-specified default action

**John’s decision 7b, 20 December 2026 · AU3–4, BR3, WO4, OB2**

> yes, the default still triggers an error if it can't actually fire,
> but its the 'cheapest possible primitive' for this issue - 'do this'

An author may name **one default action**. If the decision otherwise
produces no action, the instruction is simply “do this”. Hamlet has
no implicit choice. The author need not write a second policy or supply
another condition just to name the action.

**At compile time**, resolve the named action against the actions
declared for this experiment. If it does not exist, reject the declaration
and identify the unresolved name and where the author specified it.
Leaving the optional default unspecified is a different case.

**At runtime**, check whether the default can fire when it is needed.
It must be legal in the world and pass every [active hard veto](#when-a-rule-insists-on-a-forbidden-choice).
If it cannot fire, the trainer must [report the defect](#when-no-choice-survives),
including the default, the reason it failed and the relevant state.
Do not try another action, relax a veto or silently advance the tick.
A temporary restriction on an unused default does not invalidate a
different permitted choice.

In [Schoolyard](schoolyard.md#when-the-worker-cannot-choose), the author
names waiting as the default. The same default works on tick 15 and fails
on tick 16. Trace whether the brain selected waiting itself or used the
author’s instruction. The visible action alone cannot tell the two apart.

This preserves [q18](../architecture/OPEN_QUESTIONS.md) (63).
The choice comes from the declaration. The [audience matrix](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/bac-audience-matrix.md)
explains what each audience would lose if the trainer chose for them.

### Learning from a corrected choice

**John’s decision 7c, 20 December 2026 · BR2–3, BR8, OB2, OB5**

> I should be able to have the same student learn from both the teacher's
> original proposal and its final executed action at the same time, and
> configure the relative weighting of each.

One student can imitate the teacher’s original proposal, its final
executed action, or **both from the same decision in the same update**.
The author sets the relative weights for that learner and teacher.
Keep both contributions visible even when the targets disagree.

In [Schoolyard](schoolyard.md#one-teacher-two-imitation-targets), the
teacher proposes work, a veto excludes it and the teacher waits. The
student can learn from “work” and “wait” together. Each brain still
obeys its own vetoes when acting. The same student can also
[learn from experience](#combining-objectives-for-one-student) at the same time.
The observed reward and next state belong to waiting. The teacher never
tried working on that tick.

**What the record means.** If the teacher proposed work and did work,
the targets agree. There was still only one event in the world.
If a [default action](#an-author-specified-default-action) supplied
“wait” because the teacher made no proposal, only the executed action
exists to imitate. A high model score alone does not establish a proposal.
A [failed decision](#when-no-choice-survives) supplies neither an
executed action nor a resulting transition for learning.

**Historical basis.** The [early design](#historical-sources) recorded
the proposal, any emergency adjustment and the final action separately
(Brain 733–755). The [later BAC proposal](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
(356–360) asks which choice should train the learner. Decision 7c
preserves both as imitation targets. [Q44](../architecture/CHANGES.md)
(354) still governs rival brains competing for control of one agent.

### Learning without observing the world

**John’s decision 8, 20 December 2026 · AG1–3, BR1–2, BR4, BR8, OB2, OB4–5**

> I should be able to train two students from the same teacher, one
> with access to changing world state and one without, and run them
> against each other and their teacher in the same world.

Both students learn. The author gives A access to selected changes in
the world and gives B a constant policy input. The teacher, A and B
then control three different agents **at the same time in one world**.
The teacher keeps making decisions. Each participant can change the
opportunities available to the other two.

**What B can learn.** In [Schoolyard](schoolyard.md#two-students-with-different-observations),
both students learn to imitate the same teacher’s executed choices. A
can learn when tiredness changes the teacher’s choice. B can learn an
overall preference from the same examples. The teacher’s action
is a training target. Neither student gets it as an input when deciding.
A [fixed evaluation action](../config-schemas/evaluation.md)
(58–65) bypasses learning and cannot stand in for B.

**What to compare.** Keep the observation restriction in effect when
training each policy and when the three meet. Compare preferences as
well as actions. With fixed weights, a constant input and no memory, B
can still sample different actions. World legality always applies. A
change in the available actions can change the result without a change
in B’s preferences. [Check other sources of information](authoring-from-primitives.md#what-the-student-can-observe)
before attributing a win to observation.

**What the history establishes.** The [August design](#historical-sources)
proposed disabling perception to compare behaviours (Brain 124).
The [November baseline](#historical-sources)
(15, 43) sought to preserve constant policies expressed through a
zero-width hidden layer. A review mentioned the resulting bias values
(`1499ecf4f25:docs/remediation/bac/plan-reviews/round-02-independent-T01.md:13`).
The [December review](#historical-sources) (132) treated zero widths
as a defect. [The brain guide](../config-schemas/brain.md)
(17–21, 184–191) requires positive hidden widths. Decision 8 preserves
the experiment by letting authors specify what each student observes.

### What a decision trace can show

**John’s decision 9, 20 December 2026 · BR1, AG3, OB1–2**

A brain may report why it chose a goal or action. Let the author
compose this behaviour from generic primitives. A symbol with an
author-supplied label is enough to express a reason without generating
prose. Reporting is optional.

**Keep the two accounts separate.** For the same brain and decision,
show what the brain reported alongside the recorded goal, permitted
inputs, proposal, interventions and action, where available. Keep any
disagreement visible. If the brain gave no reason, leave the report
absent. A score, a filter firing or a viewer’s explanation cannot stand
in for the brain’s own account.

In [Schoolyard](schoolyard.md#why-did-the-worker-wait), student B
reports “I’m too tired” despite having no access to tiredness. The
viewer can check the worker’s actual state. A discrepancy alone cannot
establish the brain’s motive or deliberate deception. Showing the
reason to a spectator gives other agents no new information. Sending
it to a rival would require a [declared signal](#can-agents-learn-a-convention)
or another permitted observation.

**Historical basis.** The [August design](#historical-sources) proposed
live inspection and recorded replay. It distinguished the active goal
from the agent’s stated reason (Brain 117–119, 136, 707–755, 1215–1238).
Publishing a reason survived in `00f971ec92f:docs/architecture/BAC.md:243–250`.
The [later trace](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
(353–354) describes scores, filters and selection. Decision 9 restores
the separate report alongside those facts.

### Reusing demonstrations from an earlier run

**John’s decision 10, 20 December 2026 · AU4, BR2, BR8, EX4–5, OB1–2, TR2**

**The primary use is a manual curriculum.** An author can save
demonstrations from one experiment, pick the examples that teach a
particular lesson and decide which learner studies them next. A new
student can train from those examples in a later experiment without
running the original teacher again. Authors can build the curriculum
through declarations without writing code.

[Compiler decision 2](compiler.md#a-new-lesson-during-training)
also permits a newly recorded demonstration during training. Declare
the teaching input in advance and check the recording against it.
Record a manual intervention when the operator adds the lesson.
A [separate human demonstration recorder](visualisation.md#show-a-student-how-to-do-a-shift)
can supply examples under those same checks. Keep general play against
a model outside the current scope.

In [Schoolyard](schoolyard.md#a-manual-curriculum), start with ordinary
choices about working and resting. Then show how a veto changes the
choice. Finally, show what happens when several workers request the
last shift. The author can change the order of these lessons while
leaving the rules of the world alone.

**Other uses.** Teach several students from the same costly simulation
or compare different objectives on identical examples. One student can
imitate the proposal. A second can imitate the executed action. A third
can [learn from the actual consequences](#learning-from-a-corrected-choice).
When the students later face the teacher, use a live teacher that can
react to them. Reusing examples does not require the teacher’s weights or a
resumption of its run.

**Check the lesson before training.** Identify the source run, teacher
and selected decisions. Check that the demonstrations supply compatible
observations, action meanings and the targets each learner needs.
A replay showing a worker waiting and reporting “too tired” cannot
establish what it proposed. If the required information is absent,
explain which lesson and objective are affected. Preserve the
[student’s own input restrictions](#learning-without-observing-the-world).

**Historical basis.** The [August design](#historical-sources) named a
dataset for imitation (Brain 250–252). Its companion draft explicitly
identified previous runs as the source
(`3191cd90c89:docs/architecture/hld/02-brain-as-code.md:302–304`).
[BAC 405–406](../architecture/BAC.md) discusses whose play
trains each learner. [Runtime 512–518](../architecture/RUNTIME.md)
describes recordings for viewing. Decision 10 connects saved teaching
examples to [curriculum design](authoring-from-primitives.md#manual-curricula).

### Teaching one part of a brain

**John’s decision 10a, 20 December 2026 · BR1–2, BR4, BR7, EX4, OB2, TR2**

> I should be able to take the same trained brain, train just the world
> model in one copy and just the decision model in another and run them
> against each other and the original in the same world.

An author can direct a lesson to **any individual trainable component**.
The [curriculum](#reusing-demonstrations-from-an-earlier-run) determines
what the student studies. The author also declares which part may learn.
This applies both to initial training and to further training of a saved brain.

Start both copies from the same saved version of the **whole brain**,
including its rules and all learned components. Each copy learns independently.
Training one must leave the original, the other copy and every frozen
component unchanged. Identify the common starting version and show which
components were allowed to change and which actually changed.

**Check the boundary before training.** If the world model and the decision
model share an encoder, updating it could also change the supposedly frozen
model. Keep shared parameters fixed when training just one component. If
the requested lesson cannot train that component in isolation, the compiler
must identify the conflict before training starts.

In [Schoolyard](schoolyard.md#one-trained-brain-three-workers), all three
workers compete for one remaining shift. A frozen decision model can choose
differently when it receives a different forecast. Each worker also forms
its own memories during the match. Neither observation alone tells us which
weights changed.

**Historical basis.** The [early design](#historical-sources) gave perception,
world prediction, social prediction and action selection separate datasets
and objectives (Brain 195–197, 213–215, 233–235, 250–252). The draft proposed
training those parts separately before joint training
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:170–179, 203–207`).
Decision 10a extends that idea to selective retraining after the brain has
already learned to play.

### Combining parts from separately trained brains

**John’s decision 10b, 20 December 2026 · BR1, BR4, BR7, TR2**

An author can assemble a new brain from compatible components of different
saved brains. In [Schoolyard](schoolyard.md#five-brains-competing-for-one-shift),
take the world model trained in A and the decision model trained in B.
Keep the remaining components and rules from the common original. Call
the result **C**. Run the original, A, B and C together in one world
without further training. B’s decision model now encounters forecasts
from a world model it never trained with.

Preserve the source brains and identify the saved version supplying each
component. Check the declared interfaces and any shared parameters before
use. A predicted increase in tiredness and a predicted final tiredness
can each be one number. They mean different things. Even when the parts
fit, how well they play together is an experimental question.

**Historical basis.** The August draft proposed swapping a world model
and checking its interface before use
(`3191cd90c89:docs/architecture/hld/02-brain-as-code.md:311–315`).
Another draft proposed saving a trained social model and loading it into
a larger brain
(`3191cd90c89:docs/architecture/hld/review/review-11-actionable-next-steps.md:417–421, 439–440`).
Decision 10b explicitly allows several saved sources for one brain.

### Training the combined brain

**John’s decision 10c, 20 December 2026 · BR2, BR4, BR7, EX4, OB2, OB5, TR2**

> I should be able to take a copy of C, train both models together and
> run all five against each other in the same world.

Start **D** from the complete, newly assembled C. Train D’s world model
and decision model together in one learning phase. The author can keep
the other components fixed. D’s training leaves all four earlier brains
intact, including C as it was before the joint lesson.

Bind the original, A, B, C and D to [five workers in one shared world](schoolyard.md#five-brains-competing-for-one-shift).
The four earlier versions each represent a different combination of the
two initial lessons. Comparing C with D shows what happened after further
training together. Record the examples and training budget so an author
can also compare equal amounts of joint and separate practice.

**Historical basis.** The August plan proposed assembling pretrained
components and then training them together
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:170–179, 203–207`).

### Which objectives can change each component?

**John’s decision 10d, 20 December 2026 · BR2, BR4, BR7–8, OB2, OB5**

> I should be able to configure the relative weighting of each objective
> independently for each component, and run the two copies of C against
> each other and the original in the same world.

For each learner and [source of examples](#who-learns-from-whom-during-play),
the author chooses which components each objective may update. Each
objective has its own relative weight **within each component**.
Changing how strongly imitation trains a world model leaves the declared
imitation weight for the decision model alone. In ordinary mixing a
zero weight removes that objective’s contribution to that component.
Other objectives can still train it, and other components can still use
its output. [Decision 16](#can-a-lesson-train-the-model-that-sets-its-weight)
adds an optional training path through the weight itself.

In [Schoolyard](schoolyard.md#two-copies-of-c-with-different-teaching-weights),
start two copies from the same saved C. Both use forecasts and learn to
imitate the teacher. Only C2 lets a disagreement with the teacher also
train its world model. Run both copies and the original as three rivals
in one world. Compare the accuracy of the forecasts, agreement with the
teacher and success at getting work separately.

**Inspect the lesson.** Check before training that the learning method
supports the requested updates, including any shared parameters. Identify
the objective and component if an update is impossible. Show how each
objective contributed to each component. A weight of three does not
guarantee three times the change in learned parameters.

**Historical basis.** The August draft let a policy use forecasts and
proposed joint training (`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:159–163, 203–207`).
Decision 10d adds explicit control over how learning from a choice can
also change the model that supplied the forecast.

### Calculating teaching weights with VFS

**John’s decision 10e, 20 December 2026 · AU4, BR2, EX4, OB2–3, TR1**

**Every objective weight for every component is a VFS function.**
The simplest function is a constant float such as `1.0`. The author can
use that literal directly or compose arithmetic, conditions and bounds
in the same [VFS expression language](../architecture/VFS.md#7-expressions).
See [Schoolyard](schoolyard.md#a-weight-that-changes-during-a-lesson) for
a function of lesson progress.

The learner evaluates the expression on declared training inputs.
The curriculum can still [schedule a change or respond to a measure](#changing-the-balance-during-training).
A changing expression result need not start a new stage. Preserve the
function, its inputs and the effective weight so a resumed learner can
continue the same lesson.

These weights govern learning. They leave world rewards, the teacher’s
behaviour and the student’s acting permissions intact. [Q55](../architecture/CAC.md#3-what-can-drift-the-limits)
still governs changes to reward weights. Keep [experiment measures](../architecture/VFS.md#101-two-different-reductions)
outside the world.

**Application to a night shift · 21 December 2026.** A worker’s
[captured wage](variables.md#one-clock-many-schedules) and actual
completion can determine the brain’s reward. The learner can separately
give a night example more weight when learning to predict fatigue.
Apply that weight to the individual example before reducing the batch.
A fixed multiplier on an already averaged loss cannot distinguish two
examples in the same update. Keep replay sampling corrections, permission
to update a component and any training-only reward transform separate.
An exploration schedule can use authorised training progress without
making that progress visible to the acting worker.

### How much does one example count?

**Open design for teaching objectives.** Two eligible examples have
losses 2 and 6 and constant weights 1 and 0. Their weighted sum is 2.
A mean over eligible examples gives 1. Dividing by the sum of the
weights gives 2. Doubling both weights doubles the first result and
leaves the second unchanged.

Specify the unit being averaged, the eligible set, the denominator
and what happens with an empty set or a zero denominator. For a
recurrent lesson, a mean over sequences can differ from a mean over
their scored decisions. Keep padding and context distinguishable from
a scored example weighted at zero. Show the reduction and whether an
optimiser step occurred.

With a [live weight](#can-a-lesson-train-the-model-that-sets-its-weight),
identify whether learning also passes through a weight used in the
denominator. The same opt-in and [freeze](#does-zero-teaching-weight-pause-the-optimiser)
rules apply to that path. A zero contribution alone establishes
neither a skipped update nor a freeze.

### Weighting an example when it is reused

**John’s decision 10f, 20 December 2026 · BR2, EX4, OB2, TR1**

A VFS weight function can combine the following declared inputs.
Each has a different meaning when replaying a decision.

| Input | Example | When the learner uses the decision again |
| --- | --- | --- |
| Recorded state | The teacher’s tiredness when it chose to wait | Read the same saved value. |
| Current learner state | The error in the student’s forecast of the recorded outcome | Use the student’s current prediction before the update. |
| Training progress | The fraction of the current lesson completed | Use the learner’s progress at this update. |

Two examples in a single update can carry different weights. The same
example can carry a different weight on a later update. In [Schoolyard](schoolyard.md#practising-a-mistake-until-it-gets-easier),
the student gives extra weight to forecasts it still gets wrong when
the teacher is exhausted. The author can keep the sampling frequency
fixed throughout.

Respect the learner’s declared permissions. A value available only for
training under [q64](../architecture/VFS.md) (1208) stays out of
the acting brain’s inputs. Show which recorded facts and current values
produced the weight for a selected example.

### Random weights within a seed

**John’s decision 10g, 20 December 2026 · BR2, EX3, OB2, TR1**

An author can train against a well-trained model and draw a random weight
each turn using the VFS [sampling primitive](../config-schemas/expressions.md#sampling)
`uniform(0.0, 1.0)`. This follows the general rule of
[determinism within a seed](authoring-from-primitives.md#determinism-within-a-seed).

In [Schoolyard](schoolyard.md#a-random-weight-each-turn), the draw belongs
to the opponent’s decision. Reusing that decision reproduces its draw.
A fresh draw on every training update would be a different experiment
with a different event owning the draw. The author should be able to
tell when a draw occurs and which uses share it.

### Learning from imagined experience

**John’s decision 11, 20 December 2026 · BR11, BR2, BR4, BR7, OB2, OB5, TR2**

> I should be able to take the same trained brain and run nine copies
> against each other in the same world, one for each combination of
> learned, authored or disabled world models for training and foresight
> during play.

The author makes two independent choices for each copy.

- **Training.** A world model can generate imagined experience, including
  the consequences of actions the worker never took. Disabling it leaves
  learning from actual experience available.
- **Play.** A world model can predict the consequences of candidate actions
  before the worker chooses. Disabling [foresight](#configurable-foresight)
  leaves the worker free to use everything it learned during training.

Each role can use a learned model, an authored model built from generic
VFS primitives or no model. Each cell is one worker in [one shared
Schoolyard match](schoolyard.md#nine-workers-using-world-models-for-training-and-play).

| World model for training | Learned foresight | Authored foresight | Foresight disabled |
| --- | --- | --- | --- |
| Learned | W1 | W2 | W3 |
| Authored | W4 | W5 | W6 |
| Disabled | W7 | W8 | W9 |

Start all nine from the same saved brain. Each has its own history and
can learn independently. Further training can change their weights.
The author can also keep [learning during the match](#who-learns-from-whom-during-play).
Using a forecast to choose an action does not automatically add the
forecast to training. W7 and W8 plan during play and learn only from
real examples in this comparison.

**Keep predictions identifiable.** Record the starting example, the
world model that generated each imagined sequence and its proposed
actions and predicted outcomes. Let authors [weight this source with VFS](#calculating-teaching-weights-with-vfs)
independently of actual experience. An imagined shift cannot consume a
job, pay a worker or advance the live world’s random streams. A model
used during play must respect the acting brain’s observation permissions.

**Historical basis.** The August draft used forecasts to choose actions
and separately proposed training on predicted sequences
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:159–163, 197–201`).
Decision 11 preserves both uses and extends the choice of [world model
source](#learned-and-authored-world-models) to each independently.

### Confidence in an imagined future

**John’s decision 11a, 20 December 2026 · BR2, BR7, BR11, OB2, OB5**

Both learned and authored world models can supply an optional, inspectable
confidence estimate for each imagined sequence. Keep the estimate with
the forecast and the model that produced it. When the two roles use
different models, each supplies its own estimate.

Authors choose independently how to use confidence in each role.

- **Training.** An [objective’s VFS weight function](#calculating-teaching-weights-with-vfs)
  can use the confidence recorded with an imagined example. The author
  can vary its influence by component, example and training progress.
- **Play.** A separate VFS expression can give an uncertain forecast
  less influence, favour it for exploration or ignore confidence entirely.
  The acting brain still respects its observation permissions, action
  legality and [hard vetoes](#when-a-rule-insists-on-a-forbidden-choice).

In [Schoolyard](schoolyard.md#four-ways-to-use-confidence), four copies of
the same trained brain use confidence during training, during play, in
both or in neither. The author chooses the transformations. Any random
draws follow [the same seed rules](authoring-from-primitives.md#determinism-within-a-seed).

**What to inspect.** Show the estimate available when the model predicted
the outcome and how it affected the lesson or choice. Preserve an absent
estimate as absent. An author can explicitly define what to do when it
is missing. A confidence of zero is a supplied value. Compare confidence
with accuracy where the outcome was observed. A confident model can be
wrong. For an action never taken, the real outcome remains unknown.

**Historical basis.** The August draft attached a confidence estimate and
an optional reason for uncertainty to each imagined sequence
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:119–129`).
The trace distinguished uncertainty and model expectations from the
brain’s [account of its choice](#what-a-decision-trace-can-show)
(Brain 740–750). The estimate can inform a decision even when the brain
offers no explanation.

### What does the worker believe is happening now?

**John’s decision 12, 20 December 2026 · BR12, BR1, BR4, BR7, AG3, OB2, OB5, TR2**

> I should be able to take the same trained brain and run nine copies
> against each other in the same world, one for each combination of
> learned, authored or disabled belief estimation and foresight.

A **belief** is an explicit, inspectable estimate of the current situation.
A worker can remember a signal from earlier, believe the job is still
open now and predict that a rival will get there first. The signal,
the belief and the forecast can each be wrong for different reasons.

An author can choose a learned estimator, compose one from VFS primitives
or turn explicit belief estimation off. An estimate can include confidence.
It can change as new evidence arrives. Each worker uses only its permitted
observations and its own memory. The author can compare a worker’s estimate
with the actual state without exposing the hidden value to the worker.
An [explanation the worker gives](#what-a-decision-trace-can-show) can
also differ from the belief it used.

**One match, nine copies.** Each cell names one worker in the same
[Schoolyard contest](schoolyard.md#nine-workers-estimating-the-present-and-planning-ahead).
Start all nine from the same trained brain. For this comparison keep
learned weights fixed and vary the two settings through declarations.

| Belief about the present | Learned foresight | Authored foresight | Foresight disabled |
| --- | --- | --- | --- |
| Learned | B1 | B2 | B3 |
| Authored | B4 | B5 | B6 |
| Disabled | B7 | B8 | B9 |

B3 and B6 estimate the present without simulating future actions. B7
and B8 can plan from permitted evidence without an explicit belief
estimator. B9 can still use its observations, memory and trained decision
model. Disabling a feature must leave the other choices available.
Keep [imagined training](#learning-from-imagined-experience) and
[predictions of rivals](#choosing-each-prediction-source) fixed here.

**Historical basis.** The [August design](#historical-sources) distinguished
a current belief from memory and forecasts (Brain 348–360). Its companion
sketch proposed an uncertain estimate of hidden state, revised as new
observations arrived
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:43–52, 107–117, 272`).
The same sketch passed the estimate to the world model (54–62).
Decision 12 keeps foresight available when explicit belief estimation
is disabled.

### Which evidence reaches each part of the brain?

**John’s decision 12a, 20 December 2026 · BR13, BR1, BR4, BR12, AG3, OB2, TR2**

> I should be able to take the same trained brain and run four copies
> against each other in the same world, one with the decision model
> receiving observations, one beliefs, one both and one neither.

The author chooses what each component receives independently within
the fixed pipeline. A belief estimator can use a signal while the
decision model sees only the resulting belief. The author can also
give the decision model the signal without the belief, both, or neither.
The choices respect the [brain’s observation limits](#learning-without-observing-the-world).

In the [four-worker match](schoolyard.md#four-decision-models-with-different-inputs),
all four copies keep the same trained weights. All four estimate
whether the job is open. Only the inputs reaching their decision models
differ. Withholding both sources leaves the trained decision model
active. Other evidence, such as memory or predictions, must be accounted
for if the author wants a comparison with no changing inputs.

**Historical basis.** One early experiment gave the decision model
just the estimated belief. The larger design bundled estimates, observed
facts and social cues
(`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:107–117, 155–163, 191–195`).
The [early brain design](#historical-sources) let a rule consult
observations or beliefs (Brain 1129–1133).

### Masking and transforming inputs

**John’s decision 12b, 20 December 2026 · AU6, AG3, BR13, BR10, OB2**

Wherever a value is defined using VFS, the author can use the same
[conditional and list operations](authoring-from-primitives.md#masking-values-with-ordinary-vfs-expressions).
For a brain component, hide an entire input, withhold selected fields
or transform the values the component receives. A condition can change
the result from one decision to the next. Use only permitted inputs
for the condition and the transformation.

In [Schoolyard](schoolyard.md#one-signal-in-place-of-three), fog makes
three distinct reports mean “work available” to one component. Another
can still receive the exact report. Show the author the original value,
the rule that applied and the result each component received. Keep
the treatment of the input separate from whether an action is legal.

### When a result is invalid

**John’s decision 12c, 20 December 2026 · AU4, AU6, BR13, OB2**

The [general VFS rule](authoring-from-primitives.md#a-valid-result-or-a-clear-failure)
applies to every component. Reject a declaration before launch wherever
the compiler can identify a possible invalid result. If a mismatch
occurs during execution, halt with a stack trace and the relevant state.
For a trained brain, preserve the meaning and shape of its inputs.
Use a declared, valid way to withhold information. An unknown signal,
a legitimate zero and a missing observation can mean different things.

### What happens to information already remembered?

**John’s decision 12d, 20 December 2026 · BR14, BR13, AU4, AU6, AG3, OB2, TR2–3**

The author can control three things independently. What arrives now?
What does the agent retain from earlier turns? What can each component
read from that memory? A mask on a new observation leaves earlier
records alone. Hiding a field from a reader leaves the stored field intact.
Changing the record affects later reads even after a mask lifts.

In [Schoolyard](schoolyard.md#what-the-workers-remember-after-the-fog),
three workers receive the same new report. One keeps an earlier count,
one clears the record and one keeps its time and only the fact that work
was available. Each worker has its own record even when all three use
the same trained weights.

Apply the [standing guidance](authoring-from-primitives.md#standing-guidance-for-new-capabilities).
Use VFS to select, withhold or transform a whole record or part of it
under declared conditions. A compatible authored or learned component
can use the result. Preserve the meaning of the fields, the timing of
the change and the representation of missing values when reusing the
brain or taking it into a game. Show the stored value before and after
the change separately from the value each component received.

**Limits of a selective change.** Removing a report cannot undo earlier
learning or guarantee that a separate belief no longer contains the fact.
If a learned memory cannot isolate a requested field, reject that operation
at compile time. Never substitute a reset of the entire state. Apply
[decision 12c](#when-a-result-is-invalid) to any invalid result.

**Historical basis.** The early design carried updated memory to the next
tick separately from the current belief (Brain 348–353, 634–641).
The [August sketch](#historical-sources) passed the earlier state back
into perception (`3191cd90c89:docs/architecture/archive/AGENT_MOONSHOT.md:155–164`).
The control over named records comes from this decision.

### Can learned memory survive an episode reset?

**John’s decision 12e, 20 December 2026 · BR14, BR4, EX1, EX3, OB2, TR3**

> I should be able to take the same trained brain and run two copies
> against each other in the same world, one retaining its memory across
> episodes and the other starting each episode with no memory.

Declare the lifetime of recurrent state independently for each copy.
Both can remember events within an episode. At the boundary, A starts
again with empty memory. B continues with its own state. In the
[Schoolyard match](schoolyard.md#two-rivals-return-for-another-episode)
both keep the same trained weights. The choice also remains separate
from [how an author handles individual records](#what-happens-to-information-already-remembered).

**Follow the same worker.** Identify the world, continuing agent, brain
copy and episodes that the memory connects. A reused slot or identical
weights alone do not establish continuity. On resume, restore B’s state
and initialise A as in uninterrupted play. Give the developer’s plugin
the same lifetime and reset rules. In a fresh held-out match, both copies
begin without the training workers’ memories. Show which episodes share
history when reporting results. If the pairing changes, apply
[the ownership rule for each memory](#who-keeps-a-memory-when-two-brains-swap-workers).

**Historical basis.** The August curriculum asked whether a worker could find a bed again
after it left the worker’s field of view
(`3191cd90c89:docs/architecture/hld/review/review-04-curriculum-design.md:303–331`).
The sketch assumes the worker learns to remember its position. That
outcome needs testing. Its example stays inside one episode.

The [brain guide](../config-schemas/brain.md#memory) (159–171)
and [export design](../architecture/EXPORT.md#the-contract-an-outside-game-must-meet)
(52–53) reset recurrent state between episodes. [VFS](../architecture/VFS.md)
(170, 947–949) already describes stored values with a persistent lifetime.
A saved coordinate and the internal state of a recurrent model can
therefore have different lifetimes.

Decision 12e extends the reset rule for a continuing agent. A world
can still end an episode and settle its rewards.

### Can an earlier episode supply learning context?

**John’s decision 12f, 20 December 2026 · BR2, BR14, EX1, OB2**

Authors choose how much earlier experience each learner uses to
understand a decision. That choice can reach across episode boundaries
and is independent of what the agent remembers during play. The author
can start replay with empty memory, use a selected window or include
the full permitted history. Identify which observations supplied context
and which decisions contributed to the objective.

In [Schoolyard](schoolyard.md#teaching-the-first-move-of-a-new-episode)
two students retain memory during play. They train on the same first
move of a new episode. Only one learner replays the earlier sighting
of the bed. Both score the new move alone. Silently shortening the
history could remove the only evidence that explains that move.

Keep the [terminal rules](../config-schemas/terminals.md)
(3–6) intact. Success or failure ends the return. At a time limit
[BAC 223–228](../architecture/BAC.md) uses the recorded successor.
Neither case substitutes the next episode’s opening state.
[Decision 12i](#can-todays-lesson-train-how-yesterdays-memory-was-formed)
lets the author set how far gradients flow through that context.

**Historical basis.** The earlier learner started each replay sample with empty recurrent
state. It could use some decisions as context while scoring only a later
one (`00f971ec92f:docs/architecture/BAC.md:107–114, 132–137`). The
[learner guide](../config-schemas/learner.md#replay) (187–193)
still distinguishes scoring a window from scoring one designated step.

### Should cost alone limit an experiment?

**John’s decision 12g, 20 December 2026 · AU4–5, BR2, WO1**

This is a [system-wide principle](authoring-from-primitives.md#when-a-valid-experiment-is-expensive).
Warn when a valid experiment is expensive. Show the cause and scale
of the work. Reserve hard limits for technical constraints and explicit
resource budgets. If the experiment cannot run as declared, explain why.
Never silently shorten a learner’s history, remove movement commands or
reduce the population to make a run fit.

### How many dimensions can a world have?

**John’s decision 12h, 20 December 2026 · WO1, AU5, BR1, TR2–3**

Hamlet imposes no fixed upper limit on the number of axes in a grid
or continuous space. The author declares a finite number that the
available resources can support. With paired axis moves, a 100D world
has 200 movement commands before interaction or custom actions. A
101D world has 202. Actual action meanings come from the compiled pack.

The [eight-axis position format](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/architecture-review.md#movement-commands-and-the-eight-axis-limit)
conflicts with the decision. A replacement needs to support small worlds
efficiently and preserve compatible feature transfer across dimensions.
The [last-axis example](authoring-from-primitives.md#spatial-dimensions-without-a-fixed-ceiling)
checks that a worker can distinguish two positions differing only on
axis 100. The encoding remains open.

### Can today’s lesson train how yesterday’s memory was formed?

**John’s decision 12i, 20 December 2026 · BR2, BR14–15, OB2**

For each trainable component, the author can let the error on a scored
choice travel back through none, a selected span or all of the permitted
earlier computation. This is **backpropagation through time**. The author
can set a different span for each component in the same update, including
across an episode boundary when the lesson contains that history.

[Decision 10d](#which-objectives-can-change-each-component) determines
which components an objective may train and how strongly.
[Decision 12f](#can-an-earlier-episode-supply-learning-context) determines
what the learner can reconstruct. In [Schoolyard](schoolyard.md#teaching-a-worker-what-to-remember),
all four copies replay the same 500 steps. In one copy, the training
signal reaches the sighting of the bed through the belief estimator
alone. Another reverses the two components’ spans.

A zero span treats earlier memory as fixed input. The component can
still learn from the scored step. A longer span neither scores extra
actions nor carries reward across a terminal. Show the span actually
used by each component. Check that the required history and gradient
paths exist. Apply the [cost rule](authoring-from-primitives.md#when-a-valid-experiment-is-expensive)
to storing or recomputing intermediate results.

**Historical basis.** The earlier learner connected a scored decision
to earlier steps in its sample while keeping the target network’s
history separate (`00f971ec92f:docs/architecture/BAC.md:107–114, 132–137`).
Independent spans per component are part of this decision.

### Which memory should the learner start from?

**John’s decision 12j, 20 December 2026 · BR2, BR14–15, OB2, TR1**

Choose independently for each compatible component.

- **Recorded memory** restores the state the component held at the
  chosen point in the original experience.
- **Reconstructed memory** runs the permitted history through the
  learner’s current component to rebuild the state at that point.

In [Schoolyard](schoolyard.md#replaying-a-decision-after-the-brain-has-changed)
four copies study one move after further training. The belief estimator
and decision model can each use either source. Show who produced the
state, which component and model version produced it, the episode and
step, and which history the learner used. Check meaning, shape, timing
and permissions. Preserve the choice on resume.

A saved state alone cannot carry a training signal through the steps
that produced it. Check the [requested span](#can-todays-lesson-train-how-yesterdays-memory-was-formed)
against the available computation. Reconstruct the necessary steps
only when that preserves the declared memory source and training
method. Otherwise reject the combination and explain the conflict.
Never substitute the learner’s current memory for the recorded one.

**Historical basis.** The [earlier replay design](#which-experience-trained-the-decision--br1-br2-ob2)
rebuilt the online and target histories separately. This decision adds
a recorded starting point. [Decision 10f](#weighting-an-example-when-it-is-reused)
distinguishes recorded and current inputs to teaching weights.

### When should the author see a warning?

**John’s decision 12k, 20 December 2026 · AU4–5, AU7, OB2, TR1–2**

Apply this [throughout Hamlet](authoring-from-primitives.md#warnings-before-a-run).
Show a warning during compilation as soon as the relevant facts are
available. Before the trainer starts or resumes, show the warnings
that apply to the actual run, including new facts from the chosen
checkpoint or launch settings. Explain the consequence and where to
change it. A valid experiment can proceed.

For instance, an [older compatible memory](schoolyard.md#replaying-a-decision-after-the-brain-has-changed)
may lead to a different decision from a reconstruction. A level may
also [replace the brain](#show-a-different-brain-before-someone-uses-it--au3-br1-tr2)
that the author expects. These warnings matter even when the run is
inexpensive.

### Who keeps a memory when two brains swap workers?

**John’s decision 12l, 20 December 2026 · AG1, AG3, AU7, BR4, BR14, OB2, TR1, TR3**

The author chooses independently for each persistent memory what happens
when an agent and its brain copy separate.

| Choice | Who can use the memory after reassignment, subject to access rules? |
| --- | --- |
| Keep with the agent | The original agent through its new controller |
| Follow the brain copy | The new agent controlled by that particular copy |
| Clear on reassignment | Neither. Initialise that memory as declared when the pairing changes. |

[Decision 12e](#can-learned-memory-survive-an-episode-reset) sets the
memory’s lifetime. [Decision 12d](#what-happens-to-information-already-remembered)
governs changes to its contents and what each reader sees. All three
ownership choices can coexist in [one swap](schoolyard.md#two-brains-swap-workers).
Sharing model weights or reusing a storage slot never transfers memory
by itself.

Check compatibility and permissions for each new recipient. Apply
declared VFS conditions and full or partial masks. Privileged training
inputs remain unavailable during play under [q64–65](../architecture/VFS.md#112-proposed-shape).
Reject an unsupported or forbidden transfer. Never improvise a reset,
mask or alternative owner.

[Warn before the run](#when-should-the-author-see-a-warning) about
previously private information that could change hands. Identify the
memory and affected recipients as soon as the assignment is known.
Record the pairing before and after the swap and each memory’s outcome.
Preserve ownership on resume and in the game interface.

**Historical basis.** [Q2](../architecture/AGENTS.md#4-binding-brains-to-agents-target-not-built)
allows a seeded, recorded reassignment each episode. This decision
settles the fate of acting memory. [Who supplies later training examples](#who-teaches-the-student-after-a-swap)
is a separate choice.

### Who teaches the student after a swap?

**John’s decision 12m, 20 December 2026 · AG1, BR2, BR4, BR8, BR16, OB2, AU7**

> I should be able to have three students in the same world, one
> learning from East, one from brain B and one only from brain B
> when its controlling East.

Choose the source independently for each teaching relationship. Match
the agent, the individual brain copy or both together **at the time
of the decision**. The agent and brain must match on the same example
for the third rule. A different copy with identical weights cannot
substitute for B.

In the [five-worker Schoolyard match](schoolyard.md#three-students-follow-different-teachers-in-one-world),
all three students initially learn from B controlling East. After the
swap, the first follows East with C, the second follows B to West and
the third receives no new examples. When the original pairing returns,
it can supply all three students again.

Keep the original world, episode, decision, agent and controlling brain
with every example. Reassignment never relabels saved experience.
Show the author when a rule may yield no new examples and which examples
actually contributed to each update.

**Historical basis.** [BAC §4.2](../architecture/BAC.md#42-what-a-brain-declaration-must-carry-to-support-binding)
distinguished agent bindings, replay ownership and sources of experience.
[Decision 3b](#who-learns-from-whom-during-play) permits multiple sources
per learner. [Decision 12l](#who-keeps-a-memory-when-two-brains-swap-workers)
governs acting memory. Selecting a teacher changes neither the acting
permissions nor who earns a reward.

#### Can a student replay an earlier lesson during the swap?

Apply the [standing VFS guidance](authoring-from-primitives.md#standing-guidance-for-new-capabilities)
to each teaching relationship. The author can set two independent conditions.

- **When collecting a lesson**, student 3 accepts a decision only if B
  controlled East at the time. The saved example keeps that pairing.
- **Before sampling for replay**, the student can keep using that example
  while B controls West. If the author also requires B to control East
  now, the example becomes eligible again when B returns, provided the
  learner still holds it and has permission to use it.

A pause preserves the original source. [Decision 10](#reusing-demonstrations-from-an-earlier-run)
also allows a saved lesson to outlast its teacher. Under [decision 3b](#who-learns-from-whom-during-play),
replaying it in a new update still counts as learning from that source.
A [zero objective weight](#weighting-an-example-when-it-is-reused) can
leave the example in the batch. An eligibility rule excludes it before
sampling.

### Reward functions belong to brains

**From the [UAC walkthrough](worlds.md#1-define-reward-in-bac-with-vfs) · EX2, BR2, OB3**

UAC defines the play and its consequences for the participants. BAC
defines what each brain values through VFS. Two brains advising one
player can share credit, receive different rewards or combine both.
Two players can use copies of the same model and value a checkmate
differently. Preserve who played, who controlled them at the time and
which brain received each contribution.

Authors can transform the combined reward before delivery. Warn when
that changes the guarantee of potential shaping. Keep the delivered
value in replay and reports distinct from any transformation used only
to train the learner. A [diagnostic reading](worlds.md#a-question-with-no-preferred-answer)
can describe all participants without paying any brain or ranking a run.

### What can a new learner inherit when the reward changes?

**John’s decision 13, 20 December 2026 · BR1, BR2, TR2, TR3, AU7, OB3**

**A weak player can be the intended result.** A worker who keeps taking
paid shifts while exhausted makes a legitimate trade. The new reward
may penalise that choice. “Wrong” here refers only to what the reward
system discourages or leaves unrewarded. The author may deliberately
train a player who makes exactly that trade.

- **Transfer a compatible policy.** Check the observations, actions,
  reward and learning assumptions. Refuse a reward mismatch. Preserve
  the same identity checks on [export](../architecture/EXPORT.md#scope)
  under q36.
- **Initialise a new brain.** With the same observations and actions,
  the author can keep a compatible encoder and choose fresh or inherited
  parameters for the part that scores actions (the Q-head). Check the
  parameter structure and action meanings before copying. Record the
  source and the new reward. [Warn before use](#when-should-the-author-see-a-warning)
  that inherited scores reflect the old reward.

In [Schoolyard](schoolyard.md#training-a-deliberately-weak-player), two
students compete under the same new reward. Measure their play against
the author’s goal as well as reporting the reward. Low reward alone
cannot diagnose a broken experiment. A forbidden action, invalid value
or incompatible interface still invokes the usual checks.

**Historical basis.** The [August design](2026-08-22-token-observation-representation-design.md)
(471–473) distinguished copying the head’s parameters from learning new
action values. [BAC §2.10](../architecture/BAC.md#210-transfer)
describes a reward mismatch blocking even a partial policy transfer.
Decision 13 makes initialisation a separate, explicit choice.

### Can a learned arbiter see the current proposals?

**John’s decision 14, 20 December 2026 · BR1, BR5, AG3, AU6, OB2, TR2**

> I should be able to run two copies of the same trained arbiter in
> the same world, one with access to the current proposals and one
> without.

When several brains compete for the same choice inside one agent, the
arbiter selects **which brain to follow**. The author can expose the
current proposals to that arbiter after the rivals commit and before
the agent acts. The arbiter can also choose from its earlier information
alone. Apply [VFS access and masking](authoring-from-primitives.md#masking-values-with-ordinary-vfs-expressions)
per copy. The same trained model must accept both the supplied inputs
and their declared absence.

This permission covers selection among existing proposals. The rivals
cannot revise their proposals in response. There is no second observation
of the world or extra world action. World legality and hard vetoes still
apply. [Q41 and decision 6](#choosing-a-goal-and-acting-on-it) still delay
a cooperating brain’s read of a new instruction until the next tick.

In [Schoolyard](schoolyard.md#two-copies-of-one-trained-arbiter), East’s
arbiter can see each proposed action. West’s can identify the proposers
but cannot inspect their current choices. Show what each arbiter could
see, which brain it chose, the action the worker took and the outcome
of any contest between workers.

**Historical basis.** [Q44](../architecture/AGENTS.md#41-cooperating-and-competing-brains)
allows an arbiter brain. [BAC §4.4](../architecture/BAC.md#44-cooperating-and-competing-brains)
describes ordinary observations for cooperation and arbitration after
competing proposals. Decision 14 settles what the arbiter can see.
Losing brains still learn off-policy from the executed action under q44.
[Decision 7c](#learning-from-a-corrected-choice) separately allows
imitation of a proposal.

### Does zero teaching weight pause the optimiser?

**John’s decision 15, 20 December 2026 · BR2, AU3–4, EX4, OB2, TR1–2**

> Explicit opt-in, and I should be able to run two copies of the same
> trained brain in the same world, one with the world model frozen and
> the other with all the teaching weights for its world model set to zero.

**Conditional freezing requires [explicit opt-in](#who-enables-a-primitive-inside-a-library).**
Enabling the primitive lets the author use it. The author selects the
component and declares a VFS condition for each copy. A constant true
condition can keep one component frozen throughout a match.

- **Teaching weights** mix [each objective’s contribution](#which-objectives-can-change-each-component).
  Set every weight for a component to the constant zero and it receives
  no new teaching signal. A scheduled optimiser step can still advance its
  counter or change parameters through
  [earlier momentum](compiler-directed-batching.md#one-forward-evaluation-can-need-two-different-backward-passes).
- **An active freeze** blocks every training path that could change that
  component, even with positive teaching weights. Preserve its parameters,
  mutable learning state, optimiser history and step count. Apply
  [decision 10a](#teaching-one-part-of-a-brain) to shared parameters.

Both world models can still supply forecasts. Other components may learn.
Acting memory keeps its own rules. In the [two-copy comparison](schoolyard.md#mixing-a-lesson-down-to-zero-and-freezing-a-component),
show the freeze condition, teaching weights and actual updates separately
for each copy. Preserve that distinction on resume.

**Example trigger.** An author might freeze a model when a worker consults
its forecast. Count the declared use. A cache hit, an unused calculation
or someone opening the viewer must never change whether the freeze fires.

[Simulation turns and learner updates](../architecture/RUNTIME.md#7-learner-cadence-and-the-completion-clock)
can occur at different times. A freeze during play protects the component
during that interval. An author who wants a saved event to affect a
later update can use the recorded fact in a weight or freeze condition
at replay. Several examples may share that update.

### Who enables a primitive inside a library?

**John’s decision 15a, 20 December 2026 · AU1–5**

> B, and that applies to our own libraries as well. The compiler should
> tell the user which primitives need to be enabled, why and how to
> enable them.

Only the experiment author can enable a primitive that requires opt-in.
Apply [the same rule across subsystems](authoring-from-primitives.md#advanced-primitives-and-explicit-enablement).
A versioned starter may introduce a requirement through several nested
libraries. The [compiler’s explanation](authoring-from-primitives.md#example-compiler-message)
must let the author understand the consequence and make the change
without having to edit a library.

[Conditional freezing](#does-zero-teaching-weight-pause-the-optimiser) requires this opt-in.
Setting an ordinary teaching weight to zero does not invoke the freeze primitive.

### Can a lesson train the model that sets its weight?

**John’s decision 16, 20 December 2026 · BR2, BR11, AU3–4, OB2, OB5**

**Training through a live teaching weight requires its own explicit
opt-in.** In [ordinary mixing](#which-objectives-can-change-each-component),
the learner calculates the VFS weight for this update and uses that
number to scale the lesson. A new prediction can change the weight next
time. The lesson sends no training signal through the calculation of
the weight.

With [opt-in](#who-enables-a-primitive-inside-a-library), the author can
also train through a differentiable weight calculation. Select the
objective and components that may learn through it. Other weights in
the same experiment keep their ordinary behaviour. [A component freeze](#does-zero-teaching-weight-pause-the-optimiser)
still takes precedence and this permission never overrides it.

In [Schoolyard](schoolyard.md#learning-to-change-a-confidence-score), a
worker’s current confidence weights the penalty for its forecast error.
The extra path can reward reporting lower confidence even when the
forecast is just as inaccurate. Preserve that experiment. Show the raw
error, reported confidence, weighted loss and which components received
a training signal through the weight.

[Recorded confidence](#confidence-in-an-imagined-future) is a fixed
number. Training through a weight needs a [live calculation](#weighting-an-example-when-it-is-reused)
that can reach an eligible model. A constant zero and a live weight
that happens to evaluate to zero can have different
[gradients](compiler-directed-batching.md#one-forward-evaluation-can-need-two-different-backward-passes).

### Can a student’s loss train a separate teacher?

**John’s decision 17, 20 December 2026 · BR2, BR4, BR8, AG3, AU3–4, OB2**

**Yes, by explicit opt-in for each directed connection.** Name the
source brain and objective, the live calculation carrying the training
signal and the component of the receiving brain that may learn. A
connection in one direction grants no permission in the other direction.

In [Schoolyard](schoolyard.md#only-west-can-train-the-teacher),
a learned teacher supplies a current confidence score to two students.
Both weight their lessons with it. West alone can send a training signal
back through the score. This requires [learning through a weight](#can-a-lesson-train-the-model-that-sets-its-weight)
and permission for West’s forecast loss to train the teacher’s confidence
component. Sharing a reward, example or live value grants neither.

**Each brain keeps its own learner.** Under [q4](../architecture/CHANGES.md)
(300), only the receiving learner applies updates to its parameters and
optimiser state. An [active freeze](#does-zero-teaching-weight-pause-the-optimiser)
still protects that component. Preserve training permissions and acting
observations separately. Record which objective supplied each signal,
which component received it and what its learner actually changed.

[Decision 3b](#who-learns-from-whom-during-play) still allows learning
from another participant’s play without changing that participant.
A saved score alone carries no gradient back to its producer. The
[compiler](authoring-from-primitives.md#what-the-compiler-must-tell-the-author)
must explain any missing opt-in even for a built-in starter.

### Show a different brain before someone uses it · AU3, BR1, TR2

Imagine opening a shared pack. Its starting brain has no memory. A later
level replaces it with a recurrent brain. **Which level changed the brain,
what did it inherit, and what differs?** The recipient needs to know this
before launching, comparing or taking it into a game. The change can be valid.

1. [The August decision](#historical-sources) (PDR-0027, lines 3–8, 23–50)
   requires the artifact to carry the distinction and every loader to
   surface it before use. The choice of display was left open.
2. `390769af44e` reports a load warning. At
   `88343d3123d:docs/config-schemas/brain.md:22–33` the guide promises it.
   The wording survived up to `6530a73502d^`. The rewrite in `6530a73502d`
   removed it.
3. [Inspection](../../src/townlet/universe/inspection.py#L127) now shows
   the optional pack baseline and selected declaration, hashes and origins.
   Use the [selected level](../architecture/BAC.md#212-provenance)
   to decide compatibility. Explain a replacement before use. Even an
   [identity-only setting](../architecture/BAC.md#22-brain-slots)
   can change admission without changing the forward calculation.

**Next head schema, [approved 21 December](../architecture/OPEN_QUESTIONS.md#later-learning-choices).**
For a direct `q` projection with `hidden: []`, reject `head.activation`,
`head.layer_norm` and `head.dropout` at their source. Preserve the
projection without these fields. Require all three when hidden layers
exist, independently of settings in the encoder. For a head supplied by
a library, show the use and definition responsible for any invalid field.
Version the declaration and identity change. Do not discard old fields
silently or reinterpret earlier hashes.

### Keep distinct ways of sharing · AG1, BR2, BR4–6, EX3

The [agent design](../architecture/AGENTS.md#4-binding-brains-to-agents-target-not-built)
(lines 118–155, 164–172, 291–297) starts with one brain per acting agent.
Several agents can use the same parameters. Each still has its own inputs,
actions and memory. The proposal to reject overlapping assignments at that
stage cannot become a permanent ban on several brains inside one agent.

The last column records the wording reviewed on 20 December. See
[current binding and credit rules](../architecture/BAC.md#43-binding-and-scoping)
for the amended design.

| Author's choice | What survives | Earlier wording |
| --- | --- | --- |
| Which agents does this brain control? | All, half, one, an explicit pairing or a random set. Q2 requires a recorded, seeded choice per run or per episode. For a frozen rival, q43 specifies a uniform seeded draw from the last N checkpoints, with N declared. | [BAC 417–433, 494–500](../architecture/BAC.md) leaves each question beside the ruling that answers it. [Decisions 171–176](../architecture/CHANGES.md) confirm both. |
| Who learns? | Q42/54 require an explicit choice. Shared comes first, separate networks next, then cooperating brains, then competing brains within an agent. Q4 gives each trainable brain its own learner, discount and potential shaping. | [BAC 404–406, 514–518](../architecture/BAC.md) offers a common learner or discount across brains. [Decisions 86–89, 300, 352](../architecture/CHANGES.md) distinguish one brain serving many agents from several learners. |
| Who gets credit? | Q3 starts from each agent's own row with team terms only by declaration. Inside one agent, q40 allows shared credit first, individual credit, **and a shared term plus each brain's own**. | [BAC 451–463](../architecture/BAC.md#44-cooperating-and-competing-brains) starts with two alternatives. Its ruling adds the third. The first map missed that third option. |
| When do cooperating decisions interact? | Q41 makes a choice available to the other brain one tick later, with no mid-tick re-encoding. [Decision 6](#choosing-a-goal-and-acting-on-it) allows immediate use of a new goal within one brain. Q64/65 limit privileged reads to declared training use and keep access per variable and observer. | [Agents 234–243, 343–344](../architecture/AGENTS.md) and [BAC 356–360](../architecture/BAC.md) leave openings for a second read in the tick, hidden acting inputs or a blanket rivalry rule. See [VFS 1208–1214](../architecture/VFS.md) and [q41](../architecture/CHANGES.md) (351). |
| Who decides when two brains want the same control? | Q44 starts with fixed priority and allows an arbiter brain. [Decision 14](#can-a-learned-arbiter-see-the-current-proposals) lets each arbiter see or go without current proposals. Losing brains learn off-policy from the action actually taken. | [Agents 248–258](../architecture/AGENTS.md#41-cooperating-and-competing-brains) bundles a vote, highest value and filter placement under the decision. [BAC 465–474](../architecture/BAC.md) still labels placement a proposal. |

**Try the other cooperation example.** A robot has four limbs. Each has four
possible moves. [John's example](../architecture/AGENTS.md#41-cooperating-and-competing-brains)
(201–226) asks for four choices on one tick. Can an author express independent
choices without listing 256 combinations or taking four turns? If two moves
together exceed a limit, what resolves the conflict? Named action heads are a
proposal. Compiling independent choices once could avoid scoring the full
product every tick. Joint constraints still need a faithful result.

**When to deliver the shared case.** John placed two workers sharing
one world in the [first milestone after recovery](../roadmap.md#two-workers-in-one-world)
on 20 December. This establishes the order of delivery without changing
the comparisons authors need to be able to run.

**Count learners from the declared bindings.** Q4 gives each trainable
brain a learner. Q42 and q54 settle the order and require a visible choice.
Start with one shared learner. Separate networks could give one learner
to each agent slot across worlds or to each instance within each world.
For every mutable parameter identify who owns the optimiser state and
which losses can reach it.

**[Owner decision · 21 December 2026](../architecture/OPEN_QUESTIONS.md#later-learning-choices).**
Initially one learner owns updates to each live trainable parameter set.
If two decisions use the same encoder, the author can supply VFS rules
for when and how strongly each permitted objective contributes. Both
contributions can reach the owner under the declared gradient permissions.
Reject a binding that lets two independent optimisers write the same
parameters. Freezing the encoder prevents updates through either path.
Record the owner, actual contributions and update count through resume.
With two independent copies, an update to one leaves the other unchanged.

The [four-worker example](schoolyard.md#who-learns-from-four-workers)
distinguishes these experiments by asking whose next decision can change
after one update. Preserve both readings in the design. The evidence
doesn't establish a new recovery requirement for four independent learners.
The compiler can batch compatible work under either reading.

### Preserve private and shared curiosity · BR2, EX2, EX3

[Q59](../architecture/CHANGES.md) puts [curiosity](../architecture/BAC.md#25-exploration-and-curiosity)
in the learner. The [learner declaration](../config-schemas/learner.md#curiosity)
preserves two scopes. The December review explicitly records
owner approval for private curiosity amid the wider recovery problems
(`6530a73502d:docs/remediation/bac/findings.md:9–19, 56–57, 119`).

Hold world B's actions and local history fixed. Let A visit somewhere new
while the predictors learn. In private mode B's novelty bonus and total
reward must stay bitwise identical. In shared mode A can change what B
finds novel. Preserve the world simulation and its random streams in both
cases. A [shared policy](../architecture/RUNTIME.md) can still
learn from both worlds.

**Implication for a swap.** Keep the learner and the world fixed. After B
moves from East to West, B's learner still owns its novelty predictor.
With private curiosity, look up that learner's predictor for this world.
With shared curiosity, use its predictor across worlds. A rule leaving a
memory with East does not transfer a trained predictor to C. Nor does
[following East for lessons](#who-teaches-the-student-after-a-swap) grant
write access to B's predictor. Sharing predictors across independent
learners would need its own declaration. Q59 establishes no such sharing.

## Experiments to recover for discussion

[Q9](../architecture/OPEN_QUESTIONS.md) (135) retired the three-layer
brain architecture. Keep the [fixed pipeline](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built)
of perception, memory, evaluation, filters and action. The earlier design
still named several of these ideas just before the December rewrite
(`00f971ec92f:docs/architecture/BAC.md:242–260, 281–286`).
Some survive only in the [earlier sources](#historical-sources).

For each variation, look for an efficient composition of generic primitives.
If that fails, isolate the [smallest reusable operation](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/architecture-review.md#conflicting-instructions).
The old file format and predicted results have no special standing.

For example, the old design named a panic threshold. Hold the trained
model fixed and vary the threshold that triggers an urgent request to
rest. Check how [a hard veto](#when-a-rule-insists-on-a-forbidden-choice)
affects that request and whether [the decision trace](#what-a-decision-trace-can-show)
shows what happened. The author can define urgency with VFS.

## Learning and transfer

### Which experience trained the decision? · BR1, BR2, OB2

`00f971ec92f:docs/architecture/BAC.md:107–139` explains the difference between
remembering a sequence and training on it. The rewrite in `16bc0b2b981` left
[BAC 184–185](../architecture/BAC.md#24-the-learner) pointing to
[Runtime 324–334](../architecture/RUNTIME.md#7-learner-cadence-and-the-completion-clock),
which points back to BAC §2.5, now about curiosity, and describes whole
episodes alone. The [learner guide 182–204](../config-schemas/learner.md)
also describes retaining tails of episodes and two training objectives.

Take a sequence of three real decisions followed by padding. When only
the third decision is scored, the first two can still supply the memory
needed to understand it. Scoring all three changes the objective. Padding
contributes to neither. Preserve the recorded successor and its legal actions,
and distinguish how the online and target networks reconstruct history.

A hundred retained transitions need not yield even one eligible full
window. The ending tick may be too early to train on that episode. Show
whether an update happened, which units could be sampled, and how the
chosen objective affects weighting and future priority. This distinguishes a
configuration that never trains from a policy that learns to wait.
[The verdict](../architecture/BAC.md#27-failure-verdicts) at the
declared horizon is a separate issue from a short launch.

### What did the viewer show? · OB1, OB4

`c8becf3fee4:docs/product/roadmap.md:80–88` asked to see the exact model
evaluated. [Runtime 539–544, 559–563](../architecture/RUNTIME.md)
and [Replay](../manual/REPLAY_USAGE.md#sources) distinguish live
refresh from recordings. If a report names save 5 and training has reached
save 9, can the viewer identify or revisit the policy and worlds behind that
result? What remains visible if refresh fails? Keep the question open.
The earlier session protocol was dropped (`6530a73502d:docs/remediation/bac/findings.md:37,157`).

### What survives a retry? · TR1, EX3

The old account (`00f971ec92f:docs/architecture/BAC.md:196–203, 220–227`)
became a pointer at [BAC 232–233](../architecture/BAC.md).
[Runtime 371–424](../architecture/RUNTIME.md#8-custody-and-resume)
covers verification but describes rewind as removing everything newer.
Preserve three distinct outcomes.

- **Refuse a bad continuation** before changing run data. A different training
  seed changes identity. A shorter [launch bound](../config-schemas/run.md)
  (55–66, 84–109) leaves the declared horizon and schedules intact.
- **Retry the same completion** without counting it twice. A changed result
  under that identity is a conflict. The old account limits duplicate
  detection to live history. It promises no permanent log of every event.
- **Rewind deliberately** to a verified save. Restore before removing later
  results. [Recording roots and backups](../config-schemas/run.md)
  (188–196) and [original snapshots and launch logs](../manual/UNIFIED_SERVER_USAGE.md)
  (25–32, 45–53) limit the cleanup. Q34 retains live random state. The
  [execution ruling](execution-and-training.md#save-the-turn-you-just-finished)
adds completed-tick saves alongside episode saves. The
[bank learner](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#stopping-at-transaction-62)
currently recovers by repeating the unfinished batch.

### Which part of a brain can travel? · AG4, TR2–4

| Intended use | What to preserve |
| --- | --- |
| Use the same model in two complete brains | [The 20 December decision](#one-trained-model-two-brains) allows a different decision rule around the same compatible trained model. Identify both the shared model and the two brain declarations. |
| Continue training independent copies of one brain | [Decision 10a](#teaching-one-part-of-a-brain) preserves the original and lets each copy train a different component. |
| Assemble a trainable brain from several saves | [Decision 10b](#combining-parts-from-separately-trained-brains) preserves each source and the assembled brain. [Decision 10c](#training-the-combined-brain) lets an author train those parts together in another copy. |
| Reuse learned features across different worlds | [The August token decision](2026-08-22-token-observation-representation-design.md) (44–48, 466–473, 498–503) allows matching token types across different vocabularies. It distinguishes feature reuse from action values that must be learned again. With matching inputs and actions, [decision 13](#what-can-a-new-learner-inherit-when-the-reward-changes) lets the author retain or reset the head when the reward changes. No immediate competence is promised. |
| Transfer a compatible policy inside Hamlet | [BAC](../architecture/BAC.md#210-transfer) checks both brains, action meanings, drive and learning assumptions even for a partial transfer. Identify the recipient's own retained state. Report changed trait carriers even when names agree, including [effects](item-identity-selector.md#rulings-and-what-remains). |
| Continue learning in the developer's game | The [first export profile](../architecture/EXPORT.md#which-combinations-can-travel) uses a stateless token-set encoder, Q head and one-step DQN. The developer owns the plugin. Reuse transfer checks (q36). Preserve movement, custom `when`, interaction eligibility, resolution `requires`, [policy filters](../architecture/BAC.md#3-target-the-brain-pipeline-target-not-built) and applicable memory timing. Verify a learning update to inherited parameters from new play. |

**Change the available actions.** Preserve compatible learned features under
the August ruling and [decision 10b](#combining-parts-from-separately-trained-brains).
Check what the encoder actually depends on. Reusing it says nothing about
whether the old policy can choose the new actions.

[Decision 13](#what-can-a-new-learner-inherit-when-the-reward-changes)
covers the complementary case. Keep the actions fixed and change the
reward. The author can start a new learner from the old parameters while
preserving the checks for a compatible policy.

## Historical sources

Short source names and line numbers refer to these revisions. For example,
`git show 3191cd90c89:docs/architecture/BRAIN_AS_CODE.md` shows the early design.

- **PDR-0027** · `3191cd90c89:docs/product/decisions/0027-brain-is-level-overridable-and-lineage-divergence-must-be-legible.md`
- **Brain** · `3191cd90c89:docs/architecture/BRAIN_AS_CODE.md`
- **Criteria** · `3191cd90c89:docs/architecture/hld/10-success-criteria.md`.
  `3191cd90c89:docs/product/vision.md:89–97` adopted the controlled comparisons.
- **Curriculum** · `a800da6a:internal/docs/architecture-archive/TOWNLET_CURRICULUM_V4.md`
- **November baseline** · `1499ecf4f25:docs/remediation/bac/2026-11-01-design-baseline.md`
  (local history, may be absent in a fresh clone).
- **December review** · `6530a73502d:docs/remediation/bac/findings.md`

[Return to the capability map](capability-map.md#brains) · [Architecture review](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/architecture-review.md)
