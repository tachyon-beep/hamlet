# Roadmap

This page lists work that is planned and not built. Items link to the page
that holds their design. Later work has no dates and no fixed order.
The [status table](architecture/HLD.md#4-honest-status) says what works now
and the [changelog](../CHANGELOG.md) records what changed.

Numbers such as A45 are stable names for planned activities. Numbers such as
q38 refer to [design decisions](architecture/DECISIONS.md). Defects and
smaller requests are in the [issue tracker](https://github.com/tachyon-beep/hamlet/issues).

## Next

### Two workers in one world

Every world holds one agent today. The next milestone puts a second worker in the
same world, using the same trained brain. This order was decided on 20 December 2026.

1. Declare a [worker group](design/schoolyard.md#one-worker-then-two) with room for two.
   Run it with one active worker, then change only the active count to two. Hold the
   number of worlds fixed. Each worker has its own observation, acting memory, legal
   choices, reward and ending.
2. Let both workers [request one remaining unit](design/schoolyard.md#two-requests-for-one-unit)
   on the same tick. Apply the author's declared rule once. Show who succeeded and what
   changed. A second, independent world must be unaffected.

The milestone needs no particular winner and no learned strategy.

| Activity | What it adds |
| --- | --- |
| **A45** The world axis · q3, q7, q31, q42, q54 | An agent axis inside every world, with each agent's location as a read-only variable. Each group must say what happens to an agent that finishes mid-episode. The first option is that it leaves. Staying without a brain and waiting come later. Reward per agent and declared team terms. One shared network at first. [Reductions](architecture/VFS.md#102-primitive-and-proposed-group-extension) that name a group. |
| **A46** Space and contention · q8, q33, q38, q39, q66 | [Cell capacity](architecture/STRATA.md#10-several-agents-per-world-on-one-stratum-target-not-built) in the stratum. Blocking and spawn separation on the group. A declared tie-break that is seeded and recorded. Sight of other agents filtered by vision. More kinds of reader and writer than engine and agent. A typed self reference in agent expressions ([#145](https://github.com/tachyon-beep/hamlet/issues/145)). |

Both activities add required fields, so existing packs will need edits. A46 also decides whether
[`max_items_in_world`](design/a44-groups-and-capacity.md) becomes a rule about space.

**After the last departure.** The author defines whether the world ends or carries on
[unattended](design/schoolyard.md#after-the-last-worker-leaves). Closing at once is a valid
first example. A world that stays open needs rules for what still advances and for how it
stops or admits someone new.

The [agent design](architecture/AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending)
has the details. Separate brains follow this milestone.

### Teaching quality of the demonstration levels

This is a separate investigation ([#213](https://github.com/tachyon-beep/hamlet/issues/213)).
With exploration off, the trained policies on L0_5 and L1
[waited throughout](architecture/DECISIONS.md#step-b-and-teaching-quality) the
[held-out study](experiments/learning-0.2.1.md). A hand-written policy
[reached the step cap](experiments/teaching-quality-213.md) in every matched episode. Six
later L0_5 runs, three of them with slower exploration decay,
[also waited](experiments/teaching-quality-213-training.md). The cause is open. The
[Low Energy Delirium](config-schemas/drive.md#7-the-delirium-pair) contrast also needs agents
that reach low energy.

## Later work

### Authoring and compiler

- **A47 Settings tiers** (q15, q16). [Mark each field](architecture/EXPERIMENTS.md#5-settings-tiers-and-no-hidden-defaults)
  as part of the experiment, a user choice or a machine setting. The list of reward terms
  defines the experiment and their weights are user choices. Machine settings
  may live outside the pack, and the run records every value.
- **A48 Templates** (q12 to q14, q17, q18, q60, q61). A versioned [library](architecture/PRIMITIVES.md#4-templates-target-not-built)
  and pack-local templates that expand to ordinary declarations. It includes starters, a kit
  for meters, an affordance template and [recipes](https://github.com/tachyon-beep/hamlet/issues/153).
  The compiler refuses hidden defaults and required fields that
  [nothing reads](experiments/required-field-consumers-159.md), in place of today's source lint.
- **Pack constants.** [Typed values](architecture/VFS.md#experiment-values) shared by several
  declarations, with [declared variation by level](design/compiler.md#level-overrides).
- **Sharing.** [Launch a compiled experiment](design/compiler.md#what-the-recipient-gets)
  without its source pack. Publish a fixed original and [fork it](design/compiler.md#what-a-fork-changes).
- **Web editor.** [Edit, preview and launch](design/visualisation.md#make-an-edit-and-check-it)
  through the same compiler.
- **Direct Q heads.** At the next head format, [refuse the three settings](architecture/DECISIONS.md#later-learning-choices)
  that a `q` head with no hidden layers never uses.
- **Failure policy.** Let an author [declare what follows](https://github.com/tachyon-beep/hamlet/issues/110)
  a failure in their own rules. Engine faults always stop the run.
- **Runtime plans.** [Group repeated work](design/compiler-directed-batching.md) at compile time.
  A [Python and PyTorch upgrade](design/python-pytorch-upgrade.md) is proposed, not adopted.

### World rules

- **Object state.** Integer members on items, and [computed members](design/variables.md#one-clock-many-schedules)
  on items and affordances. [Bounds on integers](architecture/VFS.md#52-normalisation), an exact integer quotient and direct publication
  of a count.
- **Clocks and shifts.** An [optional library](design/variables.md#one-clock-many-schedules)
  with several periods at once and a schedule per worker.
- **Captured values.** One way to choose a [live or captured reading](design/variables.md#one-event-with-several-readers)
  in every place that reads it.
- **Choosing a target.** Let the agent [choose among offers](design/schoolyard.md#choosing-a-target-in-one-decision)
  that share a place. Let the author define progress on a job.
- **Inventory library.** [Ordinary declarations](design/authoring-from-primitives.md#inventory-from-vfs-primitives)
  for stacks, splits and partial transfers. Create an object directly in a collection.
  Give the author a point before an object is removed to dispose of its contents.
- **Arrivals.** Let authors write [retry timing and the number of placement tries](design/worlds.md#authoring-retries-and-placement-candidates)
  as separate rules, and read why a request was refused.
- **Effects.** [Compute an effect's strength](design/worlds.md#follow-a-temporary-effect). Read its total
  duration and change its remaining time. Add one end hook that knows the cause. Target a chosen
  affordance from an effect ([#108](https://github.com/tachyon-beep/hamlet/issues/108)). Cancel one
  [pending delayed job](architecture/UAC.md#55-values-at-request-and-delivery) by its own handle.
- **What each observer sees.** [Withhold or change a reading](architecture/UAC.md#111-declared-observation-gates-target-not-built)
  for one observer, such as a blindfold or a sealed box, while others keep it.
- **Groups and records.** Several instances in an affordance group, direct item loops in phase
  rules ([#108](https://github.com/tachyon-beep/hamlet/issues/108)), record arrays and general folds
  ([#115](https://github.com/tachyon-beep/hamlet/issues/115)).
- **Acting on another agent.** An action or rule that [writes to another agent's state](architecture/REFERENCE_EXPERIMENTS.md#what-remains),
  such as a raid or a trade, and an effect that reaches every agent in a world.
- **Several kinds of agent.** Groups with their own state and [action sets](architecture/AGENTS.md#1-the-definition)
  in one world, such as empires and fleets.
- **Relationships.** Sparse, directed [relations between instances](architecture/VFS.md#93-relations-between-instances)
  and a bounded set of [changing needs](architecture/VFS.md#36-abstract-variables-and-generalisation).
- **Repeated work.** [Indexed plans](design/authoring-from-primitives.md#what-the-runtime-would-pay)
  for rules over collections that change.

### Space

- [Direct continuous control](design/space.md#how-hard-to-push) and rules that respond
  [along the path](design/space.md#passing-the-job).
- A one-dimensional grid and [authored networks](design/space.md#which-places-connect).
- An explicitly [aspatial participant](design/space.md#who-is-in-the-yard) in a spatial world.
- Mapless levels without `active_vision` and `vision_range`, which they must declare today.
- Weighted [starting positions](design/space.md#what-the-compiler-can-settle-before-movement),
  and reach and sensing that differ by actor.
- Zones that rules can read, and zones in continuous arenas.
- Walls in continuous arenas (q30).
- [Mixed discrete and continuous axes](architecture/STRATA.md#11-mixed-discrete-and-continuous-axes-target-not-built),
  refused until a reference experiment needs one (q63).

### Brains

These follow the shared world unless one agent is enough to use them.

- **Several brains.** Separate networks, each brain with its own learner and discount (q4), then
  [named brains bound to agents](architecture/AGENTS.md#4-binding-brains-to-agents-target-not-built), including a seeded random assignment per run or per episode (q2).
- **Cooperation and competition.** [Declared credit](architecture/AGENTS.md#41-cooperating-and-competing-brains)
  between cooperating brains (q40) that hear each other one tick later (q41), arbitration
  inside one agent (q44) and play against the last N saved policies (q43).
- **Rules as brains.** A [policy made of rules](design/brains.md#a-non-ml-policy-is-a-complete-brain)
  that can act, teach or serve as a baseline. [Vetoes](design/brains.md#when-a-rule-insists-on-a-forbidden-choice)
  and other filters (q9), an [author's default action](design/brains.md#an-author-specified-default-action)
  and a [decision trace](design/brains.md#what-a-decision-trace-can-show) with an optional self-reported reason.
- **Teaching.** Learn from [demonstrations](design/brains.md#reusing-demonstrations-from-an-earlier-run),
  a [teacher](design/brains.md#learning-from-a-non-ml-policy) or [rivals](design/brains.md#who-learns-from-whom-during-play).
  Set [objectives and freezes](design/brains.md#which-objectives-can-change-each-component) per component
  and [weights](design/brains.md#calculating-teaching-weights-with-vfs) per example.
  One updater owns each set of live parameters.
- **Training-only information** (q64). Let a learner read what the [acting brain cannot](architecture/VFS.md#11-access-control-with-several-agents-and-brains-target-not-built).
  It is declared per brain, never applies when acting, and comes with a learner beyond DQN.
- **Foresight and beliefs.** [Planning](design/brains.md#configurable-foresight),
  [imagined experience](design/brains.md#learning-from-imagined-experience),
  [estimates of the present](design/brains.md#what-does-the-worker-believe-is-happening-now) and
  [predictions of another agent](design/brains.md#anticipating-another-agent).
- **Signals.** [Addressed messages](design/brains.md#choosing-who-receives-a-signal) with declared cost and delay.
- **Inputs and memory.** [Inputs per component](design/brains.md#which-evidence-reaches-each-part-of-the-brain),
  memory that [outlives an episode](design/brains.md#can-learned-memory-survive-an-episode-reset) and a
  [learning span](design/brains.md#can-todays-lesson-train-how-yesterdays-memory-was-formed) per component.
- **Rank scaling** (q25). The `rank_scaled` [normalisation](architecture/VFS.md#52-normalisation)
  is refused today because a world holds nobody to rank against.

### Training and evidence

- **A49 Curriculum plans** (q45, q47 to q49, q51, q55). One learner already
  [advances and retreats](config-schemas/practice.md) between declared stages. Still to build are
  [plans](architecture/CAC.md#2-the-drift-plan) for several learners and controls, population changes
  within capacity, [changes by hand](architecture/CAC.md#7-changing-a-run-by-hand), plans as user settings
  and [scheduled reward weights](architecture/CAC.md#scheduled-reward-changes) with replay rescored per term.
- **A20 Reference packs** (q22). [Schoolyard](../examples/schoolyard/README.md) becomes a reference pack
  checked in CI once two workers can share its world. The [competing empires](architecture/REFERENCE_EXPERIMENTS.md#competing-empires)
  reference still needs a real rival.
- **Runs.** [Saves after a completed tick](design/execution-and-training.md#save-the-turn-you-just-finished),
  [continuing worlds](design/execution-and-training.md#learn-without-resetting-the-world) and
  [recorded external inputs](design/execution-and-training.md#give-the-world-a-recording).
- **Stop requests.** Let a rule read a [pending stop request](architecture/RUNTIME.md#6-one-batch-episode-and-lane-outcomes)
  and finish its work, such as emptying a queue, before the world stops.
- **Studies.** [Declared sets of trials](design/execution-and-training.md#run-a-set-of-trials) and
  [choosing a save on validation worlds](design/execution-and-training.md#choose-which-save-to-test),
  with a history of which worlds a model has met.
- **Measures.** [Samples taken at events](architecture/EXPERIMENTS.md#choosing-when-and-whom-to-measure-target)
  and over a chosen population, including the agents each brain controls.
- **Line-ups.** [Compare who played whom](architecture/EXPERIMENTS.md#8-reference-experiments-as-the-yardstick),
  such as hawk against dove with dove against dove.
- **New lessons.** [Demonstrations added](design/compiler.md#a-new-lesson-during-training) while a run trains.
- **Changed rewards.** Start a new learner from [trained features](design/brains.md#what-can-a-new-learner-inherit-when-the-reward-changes)
  with fresh action scores.
- **Proposed learning control.** Raise exploration again after a plateau. This is not decided.
- **Evolution** (q21). [Selection and variation](architecture/EXPERIMENTS.md#6-evolution-in-the-box-target-not-built)
  with explicit inheritance, after separate learners.

### Viewer

- [Lines, planes, a movable 3D view and slices](design/visualisation.md#find-the-worker-in-space).
- A [standalone replay](design/visualisation.md#share-the-view-you-intended) that holds only the chosen view.
- Recordings triggered by an [authored event](design/visualisation.md), keeping a declared number
  of turns before and after it.
- A recorder for [human demonstrations](design/visualisation.md#show-a-student-how-to-do-a-shift).
- [Questions to a frozen brain](design/visualisation.md#ask-a-frozen-brain-a-question).
- [What changed a value](design/visualisation.md#what-changed-this-value), traced to the rules that applied.
- [Authored sensors and images](design/visualisation.md#give-an-agent-eyes) as inputs to a brain.
- [Leaderboards](design/experiment-questions.md#schoolyard-with-two-workers) with authored criteria.
- [Heat maps](design/visualisation.md#what-does-a-heat-map-count) of visits, with novelty kept separate.

### Export

A studio should be able to [keep training a Hamlet brain](architecture/EXPORT.md#scope) inside its own
game (q36). The [first profile](architecture/EXPORT.md#which-combinations-can-travel) is a stateless
token-set encoder, a Q head and one-step DQN. It counts as working when the developer's plugin updates
the inherited parameters from new play. Neither the package nor the guide exists.

The [same package](architecture/EXPORT.md#one-export-three-uses) lets anyone play a finished brain, or start a
new Hamlet run from it. It holds the weights in a format that cannot carry code.

## Known limits

- One agent per world. An affordance group holds one instance.
- A save happens [between episodes](architecture/RUNTIME.md#82-checkpoints-are-taken-only-at-batch-episode-boundaries).
  Stopping inside an episode repeats it on resume.
- No result shows that the demonstration levels teach a good strategy.
- A [training candidate](config-schemas/candidate.md) is scored on the run's own training
  episodes. Use held-out evaluation before making a claim about it.
- An encoder that joins items to their state [generalised poorly](experiments/a44-encoder-join.md)
  to item slots absent from training.
- A new departure restarts the [replacement deadline](config-schemas/items.md#spawning) for that
  item type. Items that leave faster than the schedule keep putting it off.
- The inference server has [no authentication](manual/UNIFIED_SERVER_USAGE.md). The participant
  view limits what every connection receives and checks nobody's identity.
- Only two-dimensional grids have a [map in the viewer](architecture/VISUALISATION.md#5-space-synthetic-inputs-and-sensors).
