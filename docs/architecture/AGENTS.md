# Agents: instanced variable groups, bound brains and action sets

**Current boundary.** Named groups and fixed capacity are built. Each
world has one agent. The [first milestone after recovery](../../openspec/recovery/recovery-scope.md#the-first-milestone)
adds a second worker in the same world with the same brain. Several
brains, arbitrary bindings and the communication designs below come later.
Read the [amended rulings](OPEN_QUESTIONS.md#recovery-decisions) alongside
q1–q66. Older line references identify `07b865072` or `00f971ec`.

This document owns the agent model. VFS.md owns the storage and reductions underneath it,
BAC.md owns what a brain declaration carries, RUNTIME.md owns how the runtime executes it, and
EXPERIMENTS.md owns how agents and brains are measured, compared and evolved.

---

## Status

| Capability | Status | Evidence |
| --- | --- | --- |
| One agent per world, N worlds per batch (S1) | Built | [Agent capacity](../../src/townlet/config/groups_config.py#L131) and [world isolation](RUNTIME.md#3-the-s1-model-and-what-it-means-for-every-structure) |
| Agent state as `agent`-scope variables, one row per world | Built | `vfs/registry.py:188`; RUNTIME.md §3 table |
| Agent position | Built, but as substrate state, not an agent variable | `environment/vectorized_env.py:578-589`; STRATA.md §8 |
| One brain (network, learner, replay) shared across all worlds of the level | Built | `population/vectorized.py:399-470` |
| Named groups and compile-time capacity for agents, items and affordances | Built in A44 | [VFS §9](VFS.md#9-variable-groups-and-instancing) |
| Several agents per world | First after recovery | [One worker, then two](../../openspec/recovery/schoolyard.md#one-worker-then-two) |
| Several brains in one experiment | Target, not built | `brain` and `learner` are singleton families per level, `universe/families.py:340-346, 420` |
| Brain selectors and explicit pairings | Agreed, pending | [Assignment rules](#4-binding-brains-to-agents-target-not-built) cover both random cadences (q2) |
| Filtered reductions across agents (`*_over` with `where:` and `empty:`, q27) | Built for S1. Step B adds the group argument. | [VFS §10](VFS.md) |

---

## 1. The definition

An **agent** combines an instanced variable group, a bound brain and
an action set.

(John's words: "a coherent group of variables that can be instanced". He confirmed the three-part
form on 11 Dec 2026.)

- **Variable group.** A named set of variable declarations (`health`, `money`, `tiredness`, or a
  single `zyjkl`). The group is the type; each instance is one agent. Nothing in the engine knows
  what the variables mean.
- **Instanced.** A world holds a declared number of instances of the group. Each instance has its
  own row of every member variable. Instance count is a declaration, never implied.
- **Bound brain.** Bind a controller to each active participant.
  Record the particular copy and its permitted inputs. Several brains can
  later cooperate on separate heads or commit proposals for arbitration.
  Sharing a model does not share observations or memory.
- **Action set.** Read movement, interaction, custom and item choices
  from the compiled level. The enabled set, custom `when` and target
  `available_when` affect legality. Today `INTERACT` takes the first
  available offer in authored order that passes `requires`. A legal
  attempt can find no such offer. The [target design](UAC.md#46-affordances)
  keeps this option and lets the author give the policy a choice of
  operation and target in the same decision.

Everything else is the same kind of thing without a brain:

- an **item** is an instanced variable group with no brain;
- an **affordance** is an instanced variable group with no brain that agents act on;
- the **world** has its own variables (`global` scope) in `variables.declarations`.

This is what makes the zyjkl experiment honest: a 0-D stratum, one group with one member
`zyjkl`, one instance, one action, one brain. There is no health, no position and no survival
for the engine to assume.

John chose one group mechanism for agents, items and affordances (q5).

## 2. What exists today

A44 shares the declaration and capacity mechanism (q5, q6). Its
[item-specific restrictions](VFS.md#9-variable-groups-and-instancing)
remain a gap in the general design. The pack declares one named agent group, any item
groups and one group per affordance in the required [groups family](../config-schemas/groups.md).
These groups describe state. A level supplies a single brain, learner and
action space. There is no `bindings` family yet.

The engine still runs N independent single-agent worlds (S1).

- The agent group declares `capacity: 1` and `identity: observed`. A larger
  capacity is refused today. Its name can be any valid, available group
  name. Agent variables are addressed by bare id. Bag reads use `count`.
- World *i*'s agent occupies row *i* of every agent-scope tensor. Position
  remains substrate state. One network, learner, replay buffer and exploration
  schedule serve the batch.
- The observer has a `self` token. There are zero other-agent rows. Its
  members' identity keys have `owner_kind: none`. The key builder can bind a
  group as the owner of another agent's state, without giving a slot index
  a learned identity. No current level publishes such a row.
- Named collections hold item instance ids in the same world.
  Their capacities and the pooled arena size are independent.
  [VFS §9.1](VFS.md#91-capacity-and-storage) describes the storage limits.

## 3. Instancing several agents (target, not built)

The compiler fixes capacity per world (q6). An author can activate
fewer participants than the maximum in the target design. The current
agent group requires capacity one. The first extension needs a separate
count, without prescribing its field name here.

| Per-instance fact | What it controls |
| --- | --- |
| Identity and presence | A participant can leave while the world continues. The first departure policy clears presence until the episode ends (q7). Keep capacity fixed and distinguish a new occupant from the previous one. |
| Location | [Strata](STRATA.md#10-several-agents-per-world-on-one-stratum-target-not-built) owns each located participant’s position and exposes it read-only (q31). A dispatcher can explicitly participate without a position in a spatial world. A mapless world has no positions. |
| Access | Apply declared exposure and spatial visibility for each observer. A shared model receives each participant’s own authorised inputs (q8, q39). |
| Effects and delayed work | Bind a target to the intended instance. Resolve departure and pending work explicitly. A different occupant of the same slot cannot silently inherit an effect. |
| Brain and memory | [On reassignment](../../openspec/recovery/bac-review.md#who-keeps-a-memory-when-two-brains-swap-workers), each persistent memory can stay with the agent, follow the copy or clear. Check permissions again. |

Presence records whether a slot holds an instance. An author can define
`alive` as `health > 0`. The name triggers no engine behaviour. Any
explicitly bound consumer with the required [inputs and permissions](VFS.md#42-what-it-means-today)
can use the predicate, including a legal mask, reward or published reading.

## 4. Binding brains to agents (target, not built)

**First milestone.** The author explicitly binds the level’s one brain
to all active workers and declares `per_agent: shared`. Each worker has
its own input, action, memory and reward row. Team terms enter only by
declaration (q3). The compiler can resolve this binding against the
single level brain. A `bindings` family, its syntax and how it names
controllers are proposals. Several named brains come later.

**Later selectors.** An author can nominate pairings or select all,
half, one or a random set. Both seeded cadences, `per_run` and
`per_episode`, are required by q2 and remain unimplemented. A world
ID such as `w5` identifies a world. A worker in that world also needs
a group and instance identity, including which lifetime occupied a
reused slot. Selecting half the worlds differs from selecting half
the workers in each world.

The proposed checks below apply to a single controller per decision.

| Choice | What must be explicit |
| --- | --- |
| Candidates | Name the population, eligibility instant, order and treatment of vacancies, departures and later arrivals. A slot reserved before spawn needs an explicit rule for assigning its occupant. |
| Selection | Say whether nominations leave the pool before another selection. Require an exact count or an authored rounding rule. Reject impossible draws, overlapping assignments and unassigned active workers. A remainder needs an explicit selector. |
| Compatibility | Check each assignment against the group’s permitted inputs, action meanings, timing and [memory rules](BAC.md#42-what-a-brain-declaration-must-carry-to-support-binding). Check again on reassignment. |
| Identity | Hash the rule, scope, cadence and seed in the applicable experiment and run identities. Record each realised assignment with its run or episode, draw, controller copy and affected participants. Preserve the assignment and draw position through resume. |

For example, give one of three workers to B by name, draw one of
the two remaining workers for C and assign the remainder to D.
If the rules require one worker each, a vacancy makes this impossible.
Show the eligible set and the conflicting declarations. Reordering storage
must preserve the draw. A [swap](../../openspec/recovery/schoolyard.md#two-brains-swap-workers)
can change future decisions without relabelling earlier examples.

### 4.1 Cooperating and competing brains

> **John's ruling (11 Dec 2026):** both cooperating and competing brains stay on the list, and
> **cooperating comes first**. His order:
>
> 1. **one brain per agent;**
> 2. **several brains cooperating inside one agent;**
> 3. **several brains competing inside one agent.**
>
> Competing brains across agents (each brain playing its own agents, the selectors above) also
> stay on the list.

> **John's ruling (11 Dec 2026):** in step 1, "one brain per agent" is **either, and the user
> picks**: one shared network that every agent runs on its own inputs (parameter sharing), or a
> separate network per agent. Under the no-hidden-defaults rule this is an explicit user-tier
> setting with no default; a pack that does not say which is refused.

John: "they both have to be options", with **self-play** as the case for a shared network: one
network plays every side of a game against itself, so each agent's experience improves the same
policy. Shared is also cheaper (one network, replay and learner over every agent row, which is
what RUNTIME.md §13 first describes).

**Separate networks follow shared networks** (q54). Start with one
learner per agent slot across worlds, before cooperation inside an
agent. Even when one declaration supplies both networks, each owner
needs its own weights, target, optimiser, replay, exploration state,
clocks and checkpoint history. A [learner per instance](../../openspec/recovery/schoolyard.md#who-learns-from-four-workers)
would give different results. Initially, [one updater](OPEN_QUESTIONS.md#later-learning-choices)
owns each live trainable parameter set. An author can use VFS to
choose which workers' permitted examples contribute and how much
each counts. The compiler must reject two independent updaters for
the same live parameters. Several workers may share one learner.

**Frozen opponents** (q43) act without training. Draw uniformly from
the last declared N checkpoints with a seed and record the draw in
the run identity. Preserve the eligible versions and selected policy
through rewind. See [binding and scoping](BAC.md#43-binding-and-scoping)
for the short pool case and what must be retained.

The selectors above split *agents* between brains, which is what competing brains need: each
brain plays its own agents. Cooperation as John describes it splits the work *inside* one agent,
or passes information between brains:

- **Sharing the workload:** four brains each control one limb of a large robot. One agent, one
  reward, four brains, each choosing part of what the agent does each tick.
- **Exchanging information:** a specialist brain picks which drink to offer a restaurant
  customer, and another brain pours it. The first brain's choice is the second brain's input.

**Proposed syntax for cooperation.** Bind a controller to each named
part of the action, called a head. Check that every required head has
one final decision maker. Rival proposals need a declared arbiter.

```text
bindings:
  - {brain: arm_left,  select: all, heads: [left_arm]}
  - {brain: arm_right, select: all, heads: [right_arm]}
  - {brain: walker,    select: all, heads: [legs]}
```

The current flat action set yields one choice per agent per decision.
Two arms might each lift a crate but lack the strength to lift both.
Check [joint legality](BAC.md#44-cooperating-and-competing-brains)
when selecting, executing and learning from a combination. Capture
the proposals, constraints and executed combination for replay.

**When information arrives.** One brain can [choose a goal and act on
it](../../openspec/recovery/bac-review.md#choosing-a-goal-and-acting-on-it)
from the same observation. A second cooperating brain first sees a new
instruction at the earliest on the next tick (q41). No second observation or extra
world action is implied.

For a signal, declare [the recipient](../../openspec/recovery/bac-review.md#choosing-who-receives-a-signal),
[the action cost](../../openspec/recovery/bac-review.md#when-sending-consumes-an-action)
and [delivery](../../openspec/recovery/bac-review.md#when-a-signal-arrives)
independently. Delivery can take one tick, a fixed delay or a delay calculated
from VFS. Specify the delay unit, when it is evaluated, the intended
participant lifetime or controller copy and the first readable tick.
Declare what happens on departure, expiry or reassignment. Recheck
permission at delivery. Slot reuse alone never passes on a message.

> **John's ruling (12 Dec 2026, CHANGES.md q40):** Both are allowed, each declared: one shared team reward, a declared reward per brain, or a shared term plus each brain's own. Build shared team reward first. Cooperation still requires multiple controllers.

**Competing inside one agent (third).** Several brains each propose an action for the *same*
head, and something decides which proposal the agent takes.

q44 starts with fixed priority. A [learned arbiter](../../openspec/recovery/bac-review.md#can-a-learned-arbiter-see-the-current-proposals)
can select a brain using either earlier information alone or the current
committed proposals if permitted. Rivals cannot revise their proposals.
Record the proposals, selection, vetoes, executed action and outcome.
Losing brains learn off-policy from what actually happened. A separate
[imitation objective](../../openspec/recovery/bac-review.md#learning-from-a-corrected-choice)
can teach a proposal. Its unobserved consequences are unknown.

Competing brains across agents (the selectors above) stay on the list too.

## 5. The path from S1 (A44 built, multiple agents pending)

> **John's ruling (11 Dec 2026):** several agents per world comes first. Step B below is the next
> step; step A (several brains) follows it. The step names are kept so references elsewhere in the
> set still resolve.

> **John's ruling (11 Dec 2026, after the Gemini review triage):** three things land **before**
> step B: the token type schema change (UAC.md §9) carrying a join key that ties each agent's and
> item's state rows to its own token (VFS.md §9.2), so the schema moves once; the evaluator fixes
> (each report names the terminal that fired and its outcome, and evaluation worlds no longer
> follow the training roster, RUNTIME.md §10); and the learning check (#8) against random and
> constant baselines. Step B follows them; step A follows step B.
>
> (Ruled since, 12 Dec, in v3: items join through the `owner_slot` already in their rows, and
> agents get no key while each world holds one agent. Step B adds the agent key; VFS.md §9.2
> lists the four things the token lane must not build so it can.)

*Status of this gate at main 00f971ec:* the token type schema change landed in #121 and the
learning check in #125 (results in README "Learning check": `L0_0_minimal` beats random and
wait-only; `L0_5_dual_resource` and `L1_full_observability` tie wait-only). In 0.2.1 the
item token's `item_slot` matches `owner_slot` on its exposed state rows in that world
(q53a, [VFS §9.2](VFS.md)). The projected collection slot remains separate. The four
constraints in v3 still hold.

**16 December 2026.** The [held-out study](../experiments/learning-0.2.1.md)
completed the evaluation requirement. The owner
[authorised step B](OPEN_QUESTIONS.md#step-b-and-teaching-quality) and kept
teaching-level quality as a separate investigation.

The [evaluator](../config-schemas/evaluation.md#episode-results)
records matching events, the selected stop and the authored measures.
An ending alone implies no verdict. Keep the evaluation worlds and
protocol with each checkpoint or baseline result.

**Delivery order** (11 December 2026, q1 and q54). Step B ships
the shared network first. Require an explicit sharing setting and
explain why `per_agent: separate` is refused until the
[separate owners](BAC.md#43-binding-and-scoping) follow.

In [Schoolyard](../../openspec/recovery/schoolyard.md#one-worker-then-two),
reserve two places in the target group. Start with one active worker,
then change just the active count to two. Each worker makes an independent
choice in the same world. For [two requests for one unit](../../openspec/recovery/schoolyard.md#two-requests-for-one-unit),
settle the requests once before applying effects that depend on success.
Record delivery, costs and each worker’s reward. The author decides
what happens when an allocation cannot be delivered.

**Step B puts several agents in one world.** Start with one shared
network, replay and learner. The compiler includes the group bound,
contention and participant stopping rules in the experiment identity.

- Address [each participant](RUNTIME.md#131-what-changes-structure-by-structure-target-not-built)
  within its world in state, replay, outcomes and checkpoints.
  [Bind every active participant](#4-binding-brains-to-agents-target-not-built).
- Declare placement or aspatial participation for each group. Apply
  exposure and visibility per observer, including the information
  implied by another worker’s presence or absence (q8, q39).
- Resolve simultaneous requests under the declared policy. Keep each
  worker’s reward and ending distinct from world closure and group
  measures. Extend [filtered reductions](VFS.md) to groups within a
  world, including the empty case for “average health of living workers”.
- Check interaction within a world and isolation between worlds.
  Budget for [per-instance state](RUNTIME.md#135-what-it-costs-target-not-built).

**Step A adds several named brains.** After independent networks
per slot, support cooperation inside an agent, then competition
inside an agent. Different brains can also compete across agents
through [assignment](#4-binding-brains-to-agents-target-not-built)
to distinct participants. Assigning B to worlds `w0..w3` and C
to `w4..w7` gives separate simulations. To meet in one world,
the rivals need different participants in that world.

- Allow multiple named brain and learner declarations in a level.
  Extend [ownership](RUNTIME.md#132-per-brain-selection-and-replay-ownership-target-not-built)
  to each named brain, including checkpoints, telemetry and evaluation.
- Support cooperation on a joint choice and declared arbitration of
  competing proposals as described in [§4.1](#41-cooperating-and-competing-brains).
- Apply access per variable and observer instance. A training-only
  read must never reach an acting brain. Rivalry adds no automatic
  permission or denial (q64–65).

Brain-vs-brain comparison inside one run (EXPERIMENTS.md §4) and evolution (EXPERIMENTS.md §6)
wait for step A. Until then, comparison means run against run.

<a id="51-which-open-questions-now-come-first"></a>

### 5.1 Dependencies for several agents

Group storage (q5–7), exposure (q8, q39), filtered reductions (q27),
location (q31) and declared contention (q38) apply together. For a
seeded tie-break, preserve the draw and its participants. Keep the
[world and participant stopping rules](UAC.md) distinct. Preserve
[resume and random state](RUNTIME.md) across the same boundary as the
decisions they affect.

**After the last departure.** [The owner ruling](OPEN_QUESTIONS.md#evaluation-and-participant-decisions)
allows a world to continue without participants when the author
defines in VFS what still advances and how the world stops or admits
another participant. Diagnose the missing policy if no stop fires
and the world would otherwise be left unattended. A departing worker's
last transition closes once. Later unattended ticks have no actor,
selection draws or new action samples. Keep q7's first departure
option intact. The vacated slot stays absent until episode end.
See [the yard after closing](../../openspec/recovery/schoolyard.md#after-the-last-worker-leaves).

**Who acts and learns?** Distinguish world ticks, decisions due per
participant and samples eligible for learning. A worker waiting for a
turn can still receive reward. Define which payments enter its next
sample, how to discount the interval, which observation and permitted
actions form the successor and what to do if no decision follows.
Keep participant departure, world stop and time limit distinct.
See [a skipped turn](../../openspec/recovery/schoolyard.md#a-skipped-turn).

**Whose draw is it?** Preserve the logical world, episode, participant
lifetime, decision, controller copy, head and draw purpose where
applicable. An absent worker consumes no selection draw. A shared
tie-break belongs to the contest. Store the draw positions with the
[accepted history](../../openspec/recovery/execution-review.md#one-decision-through-recovery).
Check [world isolation](RUNTIME.md#3-the-s1-model-and-what-it-means-for-every-structure)
under fixed actions and selection under fixed observations, memory
and weights. Changing one worker’s action can change a neighbour’s
outcome through a declared rule. A shared learner can later change
both worlds’ policies.

## 6. What an author writes

Start from the [one-worker draft](../../openspec/recovery/examples/schoolyard/README.md).
The target keeps each rule in one place as the population grows.

| Declaration | One worker today | First two-worker target |
| --- | --- | --- |
| Agent group | Health, money and tiredness under `members`, capacity one | Reserve two places. Activate one worker, then two. |
| Job and bed | Declare a group per affordance and interactions in `affordances` | Apply the same rules to either worker. Declare placement, blocking, contention and departure. |
| Brain | One brain per level | Bind the level brain to all active workers with `per_agent: shared`. |

See [VFS §0](VFS.md#0-what-vfs-is) for the student group and
[the reference experiments](REFERENCE_EXPERIMENTS.md) for the
original authoring cost estimate.

## 7. Original questions and rulings

1. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): one group mechanism for agents, items and affordances.** (CHANGES.md q5) Was: Items and affordances as groups in the same declaration as agents, or separate families?
2. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): instance capacity is a maximum fixed at compile; nothing is created at run time past it.** (CHANGES.md q6) Was: Instance capacity fixed per world at compile, or created at run time?
3. **Departure** (12 December 2026, q7). Require a setting per group. Build “leaves” first. Presence clears until the episode ends and capacity stays fixed. Staying brainless and waiting remain later options.
4. **Random assignment** (12 December 2026, q2). Require either `per_run` or `per_episode` with a seeded, recorded draw. Both options are agreed and pending.
5. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): each agent's reward is computed from its own row; team terms only where declared.** (CHANGES.md q3) Was: Does each agent's reward stay its own (step B), and does each brain optimise only its own
   agents' reward (step A)?
6. ~~Step A or step B first?~~ Decided 11 Dec 2026: step B, several agents per world, first (§5).
7. **Contention** (12 December 2026, q38, [amended](OPEN_QUESTIONS.md#recovery-decisions)). Apply the authored rule to simultaneous requests. Seed and record any random choice once.
8. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): as q8: only declared exposure, filtered by the stratum's vision.** (CHANGES.md q39) Was: What does an agent observe of the other agents in its world: everything, a declared subset, or
   only what its stratum's vision allows?
9. **Cooperating brains** (12 December 2026, q40). Support a declared shared team reward first, then a reward per brain or a shared term plus individual terms.
10. **Latency** (12 December 2026, q41). Another cooperating brain can first read a new instruction on the next tick. There is no mid-tick re-encoding.
11. ~~Step 1: one shared network or a network per agent?~~ Decided 11 Dec 2026: either, the user
    picks, as a required user-tier setting with no default (§4.1).
12. **Decided 12 Dec 2026 (John accepted the lean): yes: a binding may name a frozen opponent drawn from a pool of the brain's last N checkpoints, with N declared, sampled uniformly by a seeded draw and recorded in the run identity.** (CHANGES.md q43) Was: Self-play opponents: should a binding be able to name a frozen checkpoint (an opponent pool of
    earlier versions), and how is the pool declared and sampled (§4.1)?
13. **Competing brains** (12 December 2026, q44). Build fixed priority first and allow an arbiter brain later. Losing brains learn off-policy from the executed action.

## 8. Related

- VFS.md §9-11: groups, instancing, reductions, access control with several brains
- BAC.md §4: what a brain declaration carries; competing brains; evolution in the box
- RUNTIME.md §3, §13: the S1 model and what changes to lift it
- STRATA.md §8, §10: position as substrate state; several agents on one stratum
- EXPERIMENTS.md: measures, done, comparison, settings tiers, evolution
- PRIMITIVES.md: which of these are primitives and which are templates
