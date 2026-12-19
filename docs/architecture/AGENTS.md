# Agents: instanced variable groups, bound brains and action sets

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).
**A44 update, 19 December 2026.** Named groups and fixed capacity are built.
§2 describes the single-agent implementation. Additional agents per world
and configurable brain bindings remain **target design**.

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since* notes
mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree, the note is
current.

This document owns the agent model. VFS.md owns the storage and reductions underneath it,
BAC.md owns what a brain declaration carries, RUNTIME.md owns how the runtime executes it, and
EXPERIMENTS.md owns how agents and brains are measured, compared and evolved.

---

## Status

| Capability | Status | Evidence |
| --- | --- | --- |
| One agent per world, N worlds per batch (S1) | Built | S1 ruling (2026-10-25), now the design rule "Worlds are independent" in `CONTRIBUTING.md` (00f971ec; `docs/remediation/` was deleted in #125); RUNTIME.md §3 |
| Agent state as `agent`-scope variables, one row per world | Built | `vfs/registry.py:188`; RUNTIME.md §3 table |
| Agent position | Built, but as substrate state, not an agent variable | `environment/vectorized_env.py:578-589`; STRATA.md §8 |
| One brain (network, learner, replay) shared across all worlds of the level | Built | `population/vectorized.py:399-470` |
| Named groups and compile-time capacity for agents, items and affordances | Built in A44 | [VFS §9](VFS.md#9-variable-groups-and-instancing) |
| Several agents per world | Target, not built (S1 forbids it); next on the path by John's ruling of 11 Dec 2026 | `CONTRIBUTING.md` "Worlds are independent"; §5 |
| Several brains in one experiment | Target, not built | `brain` and `learner` are singleton families per level, `universe/families.py:340-346, 420` |
| Brain scoping (all, half, one, random set) and explicit pairings | Target, not built | none in `src/` |
| Filtered reductions across agents (`*_over` with `where:` and `empty:`, q27) | Built for S1. Step B adds the group argument. | [VFS §10](VFS.md) |

---

## 1. The definition

An agent is not "an embodied unit at a location with this many HP". It is

> **an instanced variable group + a bound brain + an action set.**

(John's words: "a coherent group of variables that can be instanced". He confirmed the three-part
form on 11 Dec 2026.)

- **Variable group.** A named set of variable declarations (`health`, `money`, `tiredness`, or a
  single `zyjkl`). The group is the type; each instance is one agent. Nothing in the engine knows
  what the variables mean.
- **Instanced.** A world holds a declared number of instances of the group. Each instance has its
  own row of every member variable. Instance count is a declaration, never implied.
- **Bound brain.** Each instance is controlled by a declared brain. Which brain is a declared
  binding (§4), not a property of the group. With cooperating brains (§4.1) one instance may be
  controlled by several brains, each owning part of its action set; every part still has exactly
  one brain.
- **Action set.** The actions the brain can choose for that instance: the substrate's movement
  actions (if the stratum has space), the interact action, and the custom actions the pack
  declares. Legality per instance per tick comes from the actions' `available_when`.

Everything else is the same kind of thing without a brain:

- an **item** is an instanced variable group with no brain;
- an **affordance** is an instanced variable group with no brain that agents act on;
- the **world** has its own variables (`global` scope) in `variables.declarations`.

This is what makes the zyjkl experiment honest: a 0-D stratum, one group with one member
`zyjkl`, one instance, one action, one brain. There is no health, no position and no survival
for the engine to assume.

> **Open question for John:** should items and affordances become groups in the same declaration
> as agents (one mechanism, with or without a brain), or stay as separate families? VFS.md §9
> sketched the unified form in the original proposal.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q5):** One group mechanism for agents, items and affordances.

## 2. What exists today

A44 implements q5 and q6. The pack declares one named agent group, any item
groups and one group per affordance in the required [groups family](../config-schemas/groups.md).
These groups describe state. A level supplies a single brain, learner and
action space. There is no `bindings` family yet.

The engine still runs N independent single-agent worlds (S1).

- The agent group declares `capacity: 1` and `identity: observed`. A larger
  capacity is refused until A45. Its name can be any valid, available group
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

The per-world capacity is fixed at compile time. The remaining design must
provide an agent axis and specify how many instances are present at reset.
Schema 5 has no `present_at_reset` field.

What instancing must settle, each as a declaration rather than a default:

| Question | Why it matters |
| --- | --- |
| How many instances per world, and are they all present at reset? | Token capacity and checkpoint shape. |
| Can instances appear or leave mid-episode (spawn, removal by a rule)? | Presence; what "living" means. |
| When an instance is removed, is its brain's episode over for that instance only? | Terminals per instance vs per world (EXPERIMENTS.md §2). |
| What identifies an instance across ticks and episodes? | Bindings, telemetry and replay need a stable id. |
| Where is the instance's location, if the stratum has space? | Today position is substrate state (STRATA.md §8.1). |

"Living" is never an engine concept. Presence ("this slot holds an instance") is an engine fact;
being alive is whatever predicate the designer declares (for example `alive: health > 0`), and
nothing reads it unless a terminal, a reduction, a rule or a measure names it.

> **Open question for John:** is instance capacity fixed per world at compile, or do you want
> instances created at run time beyond a declared cap?

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q6):** Instance capacity is a maximum fixed at compile; nothing is created at run time past it.

## 4. Binding brains to agents (target, not built)

John's requirements:

1. A brain can be scoped to **all**, **half**, **one** or a **random set** of the agents, so one
   experiment can hold several competing brains.
2. The user can **nominate agent/brain pairings** explicitly.
3. No hidden defaults: every agent ends bound to exactly one brain because a declaration says so,
   or is declared brainless.

> **Proposal (not decided):** a `bindings` declaration, compiled and hashed like any family
> (COMPILER.md §12.1). Each entry names a brain and one selector:

```text
bindings:
  - brain: cautious        # declared in brains:
    select: {fraction: 0.5}                     # half of the agents
  - brain: greedy
    select: {random: {count: 3, seed: 17, draw: per_run}}
  - brain: hand_picked
    select: {agents: [w0, w5]}                  # explicit pairing: roster ids today, instance ids later
  - brain: everyone_else
    select: rest                                # explicit "the remainder"; not a default
```

Rules the compiler would enforce:

- every agent instance is bound to exactly one brain; overlaps and unbound agents are refused;
- `fraction` must resolve to a whole number of agents, or the declaration says how to round;
- a random selector carries its own seed or names the run seed explicitly, and how often it is
  drawn;
- the resolved table (agent → brain, and for random sets the seed and draw) is recorded in the
  run identity and in every lane outcome, so a resumed or compared run sees the same pairing;
- each bound brain must accept that group's observation and action space (BAC.md §4.2).

> **Open question for John:** is a random brain set drawn once per run, or redrawn per episode?
> Per episode mixes each brain's experience across every world, which interacts with per-world
> curiosity and per-world RNG streams (RUNTIME.md §13.2).

> **John's ruling (12 Dec 2026, CHANGES.md q2):** A random brain set is drawn by a required setting with no default, `per_run` or `per_episode`, and both are built. The draw is seeded and recorded either way. Per run is the easier one to compare.

> **Open question for John:** does each brain optimise only its own agents' reward? Yes makes
> brains in a shared world competitors; a shared or group reward makes them a team (BAC.md §4.4).

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q3):** Each agent's reward is computed from its own row; team terms only where declared.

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
what RUNTIME.md §13 first describes). Separate gives agents that genuinely differ, at the cost of
a network, optimizer, replay and checkpoint unit per agent. Both must be declarable. A sketch:

```text
brains:
  villager_brain:
    per_agent: shared        # or: separate; required, no default
```

> **Proposal, decided by q43 (below):** self-play usually also needs **frozen snapshots** of the brain's
> earlier versions as opponents (an opponent pool), so the live brain does not only learn to beat
> its current self. That would be a binding to a **checkpoint** rather than a live learner: a
> frozen brain that acts but never trains, drawn from a declared pool (for example "the last k
> checkpoints", sampled with a declared seed and recorded in the run identity like a random
> brain set, §4). It reuses the per-brain checkpoint unit (BAC.md §4.2). When to freeze a
> snapshot into the pool is a declared control in Curriculum as Code (CAC.md §2).

> **John's ruling (12 Dec 2026, CHANGES.md q43):** Yes: a binding may name a frozen opponent drawn from a pool of the brain's last N checkpoints, with N declared, sampled uniformly by a seeded draw and recorded in the run identity.

The selectors above split *agents* between brains, which is what competing brains need: each
brain plays its own agents. Cooperation as John describes it splits the work *inside* one agent,
or passes information between brains:

- **Sharing the workload:** four brains each control one limb of a large robot. One agent, one
  reward, four brains, each choosing part of what the agent does each tick.
- **Exchanging information:** a specialist brain picks which drink to offer a restaurant
  customer, and another brain pours it. The first brain's choice is the second brain's input.

> **Proposal (not decided):** bind brains to **action heads** as well as to agents. An agent
> group declares its action set as named heads (`left_arm`, `right_arm`, `legs`, …); a binding
> entry may name a head as well as a selector, and the compiler refuses any head of any instance
> that ends with no brain or with two. Binding a whole agent is the case of one head.

```text
bindings:
  - {brain: arm_left,  select: all, heads: [left_arm]}
  - {brain: arm_right, select: all, heads: [right_arm]}
  - {brain: walker,    select: all, heads: [legs]}
```

Today an agent takes one action per tick from one flat set, and the brain's head scores that
whole set (BAC.md §2.2). Heads mean an agent takes **one action per head per tick**, combined
into a joint action before physics runs. That is a new primitive, not a template: it changes the
action mask, the replay record and the legality rules (each head gets its own mask from
`available_when`).

> **Proposal (not decided):** **communication is a variable** one brain writes and another reads.
> The drink specialist's action writes `chosen_flavour` on the waiter group; the pouring brain's
> observation exposes it. Access control (VFS.md §11) decides which brain may write it and which
> may read it. No message channel or message scope is added (the old `message` scope was deleted
> under S1; this replaces it with ordinary variables).

What cooperation leaves open, each a declaration rather than a default:

- **Credit assignment.** When the drink is wrong, which brain learns from it? The options are one
  shared team reward that every cooperating brain optimises, a declared reward per brain, or both
  (a shared term plus a brain's own term). Independent DQN learners on a shared reward is the
  simplest that today's learner supports; anything that apportions blame needs more than DQN.
- **Order within a tick.** If both brains act in the same tick, the pourer sees the specialist's
  choice one tick later. Either that latency is accepted, or brains act in a declared order within
  a tick so a later brain sees an earlier brain's write.
- **Exploration.** Several brains exploring at once make each other's experience noisy. Whether
  epsilon is per brain or coordinated is a declaration.

> **John's ruling (12 Dec 2026, CHANGES.md q40):** Both are allowed, each declared: one shared team reward, a declared reward per brain, or a shared term plus each brain's own. The shared team reward is built first; the drink example works with it on today's DQN learner.

**Competing inside one agent (third).** Several brains each propose an action for the *same*
head, and something decides which proposal the agent takes.

> **Proposal, decided by q44 (below):** arbitration is a declared rule on the head: a fixed priority order,
> the proposal with the highest value, a vote, or an arbiter brain whose action is "which brain
> to follow". It would sit in BAC's filter stage, between the heads and selection (BAC.md §3),
> and the decision trace records which brain won each tick. Losing brains still need a learning
> signal; whether they learn from the action taken or from their own proposal is the same credit
> question as above.

> **John's ruling (12 Dec 2026, CHANGES.md q44):** An arbiter brain is the general case, but fixed priority is built first. Losing brains learn off-policy from the action that was executed, not from their own proposal.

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

*Landed since (#176).* The [0.2.1 evaluator](../config-schemas/evaluation.md#episode-results)
identifies the terminal that fired and its outcome. Checkpoints and named baselines now
use one held-out world set per experiment (#88).

> **John's ruling (11 Dec 2026, after the Gemini review triage):** step B's first cut ships the
> **shared network only**. `per_agent` stays a required setting with no default, and
> `per_agent: separate` is refused with a diagnostic saying it is not built yet. **The long-term
> intent is unchanged:** both shared and separate are required options (§4.1, John's ruling of the
> same day), and a separate network per agent (one owner per agent slot, batched across worlds,
> BAC.md §4.4) is the next deliverable after step B's first cut, still on the first rung, before
> any cooperating or competing brains.

This ruling lifts S1 (2026-10-25), which today says every batch is N independent single-agent
worlds. The rule now lives in `CONTRIBUTING.md` ("Worlds are independent"; `docs/remediation/`,
where it was recorded, was deleted in #125), so the change is written there when step B lands.

**Step B, first: several agents per world, one brain.** Agents that meet, all bound to the one
brain the level already declares (shared parameters, one replay, one learner). What it needs:

- named groups with per-world capacity (A44 supplies this declaration for one agent).
- an agent arena in place of "row = world" (RUNTIME.md §13.1);
- simultaneous action resolution and declared contention rules (two agents, one bed);
- per-instance terminals and done, separate from the world's episode end;
- a reward per agent instance, evaluated per agent row, so the one brain learns from each agent's
  own outcome (RUNTIME.md §13.3 keeps this training signal apart from group measures);
- reductions across instances with filters (VFS.md §10; `*_over`, q27), for group measures such
  as "average health of every living agent". Step B extends the existing filter and fallback
  to a group of agents within a world.
- a decision on what each agent observes of the others: one brain sees every agent through its
  own agent's eyes, so the question in VFS.md §11 is about observation, not yet about rival
  brains;
- location per instance (STRATA.md §8.1, §10);
- a second isolation check inside a world, since agents now interact by design; the world-0
  differential check (RUNTIME.md §3) still guards isolation between worlds
  (RUNTIME.md §13.1);
- the binding written down even with one brain: `bindings: [{brain: <the brain>, select: all}]`,
  so no agent is bound by an unstated default (§4).

The cost lands mostly in the runtime: per-instance rows in replay, lane outcomes and custody
(RUNTIME.md §8, §13.5), and the compiler: group capacities, contention and per-instance terminals
become compiled, hashed declarations.

**Step A, second: several brains.** By John's ruling of 11 Dec 2026 (§4.1), several brains come
in this order after one brain per agent: brains **cooperating** inside one agent (several brains
on one agent's action heads, or passing information through variables), then brains
**competing** inside one agent (arbitration on one head). Competing brains across agents, bound
to subsets of the agents in a world or of the world roster (brain A on `w0..w3`, brain B on
`w4..w7`), stay on the list. What step A adds on top of step B:

- `brain` and `learner` declarable more than once per level, with an id each (BAC.md §4.1);
- the population split into per-brain owners: network, optimizer, replay, learner, epsilon and
  clock ledger per brain (RUNTIME.md §13.2);
- per-brain checkpoint and custody units (RUNTIME.md §8, §13.5);
- action heads with one action per head per tick, and bindings to heads (§4.1), for cooperation;
- a declared arbitration rule per head (§4.1), for brains competing inside an agent;
- the full `bindings` selectors (§4), per-brain telemetry and evaluation;
- access control between brains (VFS.md §11): who may write and read a shared variable for
  cooperation, and a boundary between rivals for competition.

Brain-vs-brain comparison inside one run (EXPERIMENTS.md §4) and evolution (EXPERIMENTS.md §6)
wait for step A. Until then, comparison means run against run.

### 5.1 Which open questions now come first

Step B makes these the questions to settle before design work on it starts (numbers are this
document's §7):

1. Instance capacity fixed per world at compile, or created at run time (§7 q2)? It sets token
   capacity and checkpoint shape. Decided 12 Dec 2026 (q6): fixed at compile.
2. **Decided 12 Dec 2026 (John accepted the lean): what happens to an agent instance that finishes mid-episode is a required setting per agent group, with no default. The first option built is "leaves": presence goes false until the episode ends, and capacity stays fixed. Staying brainless and waiting stay on the list as later options.** (CHANGES.md q7) Was: When an instance finishes mid-episode, does it leave, stay brainless or wait (§7 q3)?
3. Are items and affordances groups in the same declaration as agents (§7 q1)? Step B creates
   named agent groups, so this decides whether that mechanism is shared. Decided 12 Dec 2026
   (q5): one group mechanism.
4. How do simultaneous actions on one thing resolve (§7 q7, new)? Decided 12 Dec 2026 (q38): a
   declared tie-break, seeded and recorded.
5. What does an agent observe of the other agents in its world (§7 q8, new)? Decided 12 Dec 2026
   (q8, q39): only declared exposure, filtered by the stratum's vision.

Elsewhere in the set: location as an instanced variable or substrate state keyed by instance
(STRATA.md §10), which of occupancy, collision and spawn separation are stratum defines or group
declarations (STRATA.md §10), `sum_agents` first or general filtered reductions (VFS.md §10;
decided 12 Dec, q27: filtered `*_over` first), and whether exact resume stays a fixed requirement
(decided 11 Dec 2026: re-seed at episode boundaries instead of restoring live generator state,
RUNTIME.md §8.6; revised 13 Dec, q34: live mid-episode custody stays, alongside episode-boundary
re-seeding of effect streams).

John's order (§4.1) starts with one brain per agent, so the ladder begins at step B and climbs:
one brain per agent, several brains cooperating inside an agent, several brains competing inside
an agent. Competing brains across agents stay on the list.

These move later, to step A: random brain sets drawn per run or per episode (§7 q4), per-brain
learners and `gamma` (BAC.md §4), brain-vs-brain comparison (EXPERIMENTS.md §4) and the evolution
operator set (EXPERIMENTS.md §6). The reward question (§7 q5) changes shape: with one brain it is
whether each agent's reward is its own or shared across the world; with rival brains it becomes
whether brains are competitors or a team.

## 6. What an author writes

The high-school test ("declare an agent, health, money, tiredness and then give them a job and a
bed") reads, in the target model, as:

```text
agents:
  student:                     # a variable group with a brain
    count_per_world: 1
    variables: [health, money, tiredness]
affordances:                   # variable groups without a brain
  job:  {...pays money, raises tiredness...}
  bed:  {...lowers tiredness...}
brains:
  starter_brain: {...}         # see EXPERIMENTS.md §5 on starters
bindings:
  - {brain: starter_brain, select: all}
```

That sketch shows intended use. For schema 5, put the student's variables under
`members` in the agent group, declare a group for each affordance and define
their interactions in `affordances`. See [VFS §0](VFS.md#0-what-vfs-is) for
the student group and [the reference experiments](REFERENCE_EXPERIMENTS.md)
for the original authoring cost estimate.

## 7. Open questions for John (collected)

1. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): one group mechanism for agents, items and affordances.** (CHANGES.md q5) Was: Items and affordances as groups in the same declaration as agents, or separate families?
2. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): instance capacity is a maximum fixed at compile; nothing is created at run time past it.** (CHANGES.md q6) Was: Instance capacity fixed per world at compile, or created at run time?
3. **Decided 12 Dec 2026 (John accepted the lean): what happens to an agent instance that finishes mid-episode is a required setting per agent group, with no default. The first option built is "leaves": presence goes false until the episode ends, and capacity stays fixed. Staying brainless and waiting stay on the list as later options.** (CHANGES.md q7) Was: When an instance is removed mid-episode, does its episode end alone?
4. **Decided 12 Dec 2026 (John accepted the lean): a random brain set is drawn by a required setting with no default, `per_run` or `per_episode`, and both are built. The draw is seeded and recorded either way. Per run is the easier one to compare.** (CHANGES.md q2) Was: Random brain set drawn per run or per episode? (Step A; later.)
5. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): each agent's reward is computed from its own row; team terms only where declared.** (CHANGES.md q3) Was: Does each agent's reward stay its own (step B), and does each brain optimise only its own
   agents' reward (step A)?
6. ~~Step A or step B first?~~ Decided 11 Dec 2026: step B, several agents per world, first (§5).
7. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): simultaneous actions on one thing resolve by a declared tie-break, seeded and recorded.** (CHANGES.md q38) Was: How do simultaneous actions on one thing resolve: all at once with a declared tie-break, or in a
   seeded order each tick?
8. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): as q8: only declared exposure, filtered by the stratum's vision.** (CHANGES.md q39) Was: What does an agent observe of the other agents in its world: everything, a declared subset, or
   only what its stratum's vision allows?
9. **Decided 12 Dec 2026 (John accepted the lean): both are allowed, each declared: one shared team reward, a declared reward per brain, or a shared term plus each brain's own. The shared team reward is built first; the drink example works with it on today's DQN learner.** (CHANGES.md q40) Was: Credit assignment between cooperating brains: one shared team reward, a declared reward per
   brain, or both (§4.1)?
10. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): cooperating brains work with one tick of latency, with no re-encoding mid-tick.** (CHANGES.md q41) Was: Cooperating brains in one tick: accept a tick of latency between one brain's write and
    another's read, or act in a declared order within the tick (§4.1)?
11. ~~Step 1: one shared network or a network per agent?~~ Decided 11 Dec 2026: either, the user
    picks, as a required user-tier setting with no default (§4.1).
12. **Decided 12 Dec 2026 (John accepted the lean): yes: a binding may name a frozen opponent drawn from a pool of the brain's last N checkpoints, with N declared, sampled uniformly by a seeded draw and recorded in the run identity.** (CHANGES.md q43) Was: Self-play opponents: should a binding be able to name a frozen checkpoint (an opponent pool of
    earlier versions), and how is the pool declared and sampled (§4.1)?
13. **Decided 12 Dec 2026 (John accepted the lean): an arbiter brain is the general case, but fixed priority is built first. Losing brains learn off-policy from the action that was executed, not from their own proposal.** (CHANGES.md q44) Was: Brains competing inside one agent: what arbitrates (fixed priority, highest value, vote, or an
    arbiter brain), and what do the losing brains learn from (§4.1)?

## 8. Related

- VFS.md §9-11: groups, instancing, reductions, access control with several brains
- BAC.md §4: what a brain declaration carries; competing brains; evolution in the box
- RUNTIME.md §3, §13: the S1 model and what changes to lift it
- STRATA.md §8, §10: position as substrate state; several agents on one stratum
- EXPERIMENTS.md: measures, done, comparison, settings tiers, evolution
- PRIMITIVES.md: which of these are primitives and which are templates
