# Architecture change history

## Recovery amendments

Start with the [recovery decisions](OPEN_QUESTIONS.md#recovery-decisions),
which amend q1–q66. This page keeps the original numbering and reasoning,
and records how each ruling was reached. Later rulings change only the
points they address.

The changes in this section, newest first, reconcile the architecture with
those decisions and the implementation at `2ce7dbc0e27` (21 December).
Entries dated 22 December came later. Recovery closed on 23 December 2026.
The [recovery scope](../roadmap.md) separates
what recovery had to restore from later capabilities.

### Agent rows in loops · 22 December 2026

John ruled that a `for_each` agent row must provably belong to its own
world and that a loop over a null `agent_ref` visits nobody. Numbers no
longer name agents in a loop. See [the ruling](OPEN_QUESTIONS.md#agent-rows-in-loops).

### Move functions · 22 December 2026

John ruled that each command attaches exactly one author-written move
function, which decides the real movement before Strata resolves it. He
accepted four defaults on longer moves, legal moves, helper writes and
tick length. The first amends the movement-cost part of q31. Position
stays with Strata. See [the ruling](OPEN_QUESTIONS.md#move-functions).

Built with authored [`functions`](../config-schemas/functions.md), vector
arithmetic in expressions and the required [`movement`](../config-schemas/movement.md)
declaration. Every spatial pack now attaches a function that returns its input.

### Lessons, useful models and live training · 22 December 2026

Built from John's [ruling on lesson changes](OPEN_QUESTIONS.md#changing-lessons)
and repairs 7 and 8.

- A level can declare [practice](../config-schemas/practice.md): stages that set
  world variables, VFS conditions to advance or retreat, and what a change does to
  replay. Training applies it at accepted batches and resumes it exactly.
- A level can declare a [candidate](../config-schemas/candidate.md): the training
  result that makes a model worth keeping. Every save holds it beside the learner
  to resume, and evaluation can play either.
- The [viewer](VISUALISATION.md) follows one training world through a bounded feed.
  It shows what the agent saw at each decision and which work was discarded.
  Protocol 6.0.0 replaces the earlier messages.
- Older artifacts, checkpoints, databases and recordings are refused. Runs without
  either declaration learn exactly as before.
- The [evidence and limits](../../openspec/changes/archive/2026-12-23-connect-training-controls-and-observation/design.md#what-the-evidence-established)
  are recorded with the change.

### Six corrected lifecycle outcomes · 22 December 2026

Built from John's [ruling on retries and candidates](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#retry-timing-and-candidate-count)
of 21 December and the review's four other findings.

- A world consults an appearance rule's `when` only for its own attempt.
- A refused periodic replacement waits a whole period, and one random
  replacement tries one position whatever `spawn_count` says.
- A Poisson schedule always spends one double precision draw and can refuse
  at any rate. The same seed gives different Poisson arrivals.
- Effect hooks read `elapsed_ticks` and `duration_remaining` as exact ints.
  Write `1.0 * elapsed_ticks` to put a count in a float variable.
- Training reports count completions and interruptions from the resolved
  decisions and no longer divide ticks by a duration.

Compiled format 1.101 and expression semantics `consumer-snapshot-v3` refuse older
artifacts and checkpoints. `items_appearance_hash` now includes the spawn attempt
rules. See the [evidence](../../openspec/changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/design.md#what-the-evidence-established).

### Declared execution limits, starters and templates · 22 December 2026

John ruled that the limits able to stop command execution are declared
experiment settings, with no engine fallback. Starters carry the
documented starting values. A template may default its own settings but
never sets an execution limit. See [the ruling](OPEN_QUESTIONS.md#template-defaults-and-execution-limits).
Built as [`execution_limits`](../config-schemas/effects.md#execution-limits) in the `effects`
declaration, with declaration contract 7.0.0 and compiled format 1.100. Three
starting values equal the engine constants in 0.2.1: a delay of 1,000 ticks,
10,000 pending blocks per world and a cascade depth of 10. 0.2.1 had no limit
on work per tick. The fourth value, 100,000, was an engine constant added on
21 December 2026. Shipped packs play as they did just before this change.
Their `effects_hash` and resume identity move.
`std/time` joins the [candidate templates](PRIMITIVES.md#41-the-standard-library-target-not-built).

### Five repairs after tracing commands and claims · 21 December 2026

John [approved](OPEN_QUESTIONS.md#independent-branches-and-bounded-allocation)
bounded same-tick execution, destination and capacity checks, transitive
conflict analysis, delivery ordering and a general VFS replacement for
typed allocation. This changes the meaning of ordered reads between
`parallel` siblings. Keep an ordinary list for deliberate sequencing.
See [the implementation plan](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#five-approved-repairs).

Compiled format 1.99 requires a rebuild. Consumer snapshot v2 changes
expression identity, resume gates and comparison inputs. Source bindings
also affect action and transition identity. Derived branch read sets are
rebuilt from checked programs. The random draw domain is unchanged.

### Eight decisions after the audits · 21 December 2026

John [accepted all eight recommendations](OPEN_QUESTIONS.md#decisions-from-the-three-audits)
and required authors to be able to define experiment behaviour in VFS.
This includes lesson replay, unattended worlds, case selection, successor
values under a veto, shared updates and evolutionary inheritance. The
next Q head schema will refuse inapplicable fields. The first external
training profile uses a stateless token-set encoder, Q head and one-step
DQN. The [OpenSpec design](../design/authoring-from-primitives.md#authoring-the-eight-decisions)
distinguishes author choices from engine guarantees. These decisions
preserve the recovery schedule and describe work still to implement.

### Cross-chapter clarifications · 21 December 2026

- The [step timeline](VFS.md#62-the-phase-graph-and-the-order-of-a-step)
  names the state available to each reader. [Schoolyard](../design/schoolyard.md#two-requests-for-one-unit)
  extends the example to two requests and one delivery under an authored
  rule. [Two implementation questions](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#two-investigations-before-relying-on-these-operations)
  about typed holders and indirect command writes led to the five repairs above.
- The [recovery example](../design/execution-and-training.md#one-decision-through-recovery)
  links proposed training controls, candidate selection and observation.
  The [replay decision](OPEN_QUESTIONS.md#changing-lessons)
  settles how authors control reuse across the two lessons.

### Experiment state and the compiler · 21 December 2026

The [owner decision](OPEN_QUESTIONS.md#experiment-values-and-level-overrides)
extends the clock and inventory clarifications to **all experiment state**.
VFS supplies values to other subsystems at the point they need them. This
includes fixed settings before allocation, state initialised on creation,
live calculations and values captured for later use. A user can extend a
world clock with a different rota for each worker in ordinary declarations.

The [override ruling](COMPILER.md#constants-and-level-overrides) permits
level-specific values for level products. A shared product can vary only
where supported and explicitly declared. [Exposure stays experiment-wide](VFS.md#44-experiment-wide-exposure-and-per-observer-masks).
A level can change what lies in sight without granting access to private state.

The [compiler quality requirements](../design/compiler.md#compiler-quality)
cover type information, diagnostics, execution cost, libraries and reuse.
These additions describe target behaviour. The recovery revision above
still parses concrete settings before resolving general expressions.

### Earlier recovery amendments

- The [six pillars](HLD.md#2-the-six-pillars-and-the-kit-around-them)
  include CAC (q45). UAC owns facts and stopping, BAC binds the reward
  program, and the author defines the measure. [Experiments](EXPERIMENTS.md)
  covers the information treatment alongside reward comparisons.
- The [primitive test](PRIMITIVES.md#2-what-a-primitive-is) includes
  authoring and repeated cost. The [clock clarification](OPEN_QUESTIONS.md#clocks-and-dates)
  applies it to time of day and dates. [Compiler diagnostics](COMPILER.md#6-diagnostics)
  update q25. Known warnings belong at compile and preflight.
- The [first three repairs](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/first-three-repairs.md)
  changed declaration order, expression reuse and draw isolation.
  [Repairs 4–6](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md) changed spatial
  capacity, interaction timing, payment evidence and reporting. These
  supersede earlier implementation notes, including the old effect ceiling.
- [Visualisation](VISUALISATION.md) now owns the viewer’s account of
  training, checkpoint play, recordings and evaluation. The
  [reference experiments](REFERENCE_EXPERIMENTS.md) distinguish runnable
  packs from the original sketches. Preserve unbuilt experiments in the
  design when a narrower case already works.

### Time in VFS

The [current decision](OPEN_QUESTIONS.md#clocks-and-dates) restores the
explicit scope of the earlier VFS design. The history distinguishes the
appearance of a switch, the loss of design text and changes in execution.

| When | What changed |
| --- | --- |
| October and November 2025 | [An optional 24-tick day](https://github.com/tachyon-beep/hamlet/commit/3d44683f34c7acea91b4200e74032b3c2060d309) added two observation fields. The [7 November VFS guide](https://github.com/tachyon-beep/hamlet/blob/48c1ee2c4ca41cb39bc8faa760a5a1058e8ecda8/docs/vfs-integration-guide.md#L493-L497) already showed global time and weekday. The [15 November design](https://github.com/tachyon-beep/hamlet/commit/7c049b1345b9c2bbd29be9611799cb6695c73800) kept observation width constant for transfer. Stratum support reserved time fields, and the [curriculum switch](https://github.com/tachyon-beep/hamlet/commit/fcf039ee34313c65b3309d14edb050d6ee29fd37) let L0–L2 mask them and [L3 use them](https://github.com/tachyon-beep/hamlet/commit/65dd3b53b3c4a4cc0da4c3c175afabeaaafd7325). |
| 15 May 2026 | The [VFS design](https://github.com/tachyon-beep/hamlet/blob/2ec9290cafc9e95f64c8eda2291824004b93ac5d/docs/architecture/vfs.md#L117-L130) placed time of day, operating hours and multi-tick progress in scoped VFS variables. Its [progress example](https://github.com/tachyon-beep/hamlet/blob/2ec9290cafc9e95f64c8eda2291824004b93ac5d/docs/architecture/vfs.md#L1136-L1144) illustrated an author-defined transition. |
| August 2026 | The [observation decision](../design/2026-08-22-token-observation-representation-design.md) called for the tick as the time input. The [always-on tick](https://github.com/tachyon-beep/hamlet/commit/2d14d5f758e6e46a506f81b4253490071d828f7f) and [declared phase token](https://github.com/tachyon-beep/hamlet/commit/9563dc45bd79f52b73728c55ca7fc23b3d7b3817) implemented the observation path. Windows and other consumers still had separate dependencies. |
| 31 October 2026 | The [progress example was removed](https://github.com/tachyon-beep/hamlet/blob/dcf09db1d96c612d11da3a6fb1c6640659536797/docs/architecture/VFS.md#L1490-L1493) because packs lacked its inputs. The implementation generated the program. The design requirement itself remained. |
| 12–13 December 2026 | [An explicit period](https://github.com/tachyon-beep/hamlet/commit/022e16213912b3bb023bd99eb0172ec3b6286aaf) briefly replaced the fixed 24 in `time_in_window`. q32 chose the level period and [reaffirmed that choice](OPEN_QUESTIONS.md#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec). **On 13 December the [architecture rewrite](https://github.com/tachyon-beep/hamlet/commit/16bc0b2b9811659a317571caf47a5dada95bc9cb) removed the [explicit VFS assignment](https://github.com/tachyon-beep/hamlet/blob/00f971ec92f5a6c01a4ec1cf6337274132b80985/docs/architecture/VFS.md#L171-L172).** No ruling retiring the broader authoring requirement was found. |
| 20–21 December 2026 | [0.2.1](https://github.com/tachyon-beep/hamlet/commit/2d9ea7ef429a33568fc821dcb3e48cb40e64aa42) moved the switch and period from curriculum to level (q46, q62) and implemented q32. [The recovery change](https://github.com/tachyon-beep/hamlet/commit/2ce7dbc0e275780dbeca95d46850290f97e95d74) removed the calendar requirement for multi-tick work. The existing window helper and observer paths still depend on the clock settings. |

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
broadened the earlier ruling. The [clarification](OPEN_QUESTIONS.md#what-belongs-in-a-vfs-library)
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

## Original review of 11 December 2026

**In the repo, 13 Dec 2026.** This file and [OPEN_QUESTIONS](OPEN_QUESTIONS.md) are the decisions
log. It is kept as written on 11-12 Dec: its file:line evidence cites main 07b865072 and its
"Was:" lines record the question as it stood. Rulings made on 13 Dec, after the reconcile against
main 00f971ec, are at the end of OPEN_QUESTIONS; q34 below was revised then (live RNG custody
stays). The other documents were updated for main 00f971ec when they came into the repo.

Read against `main` at 07b865072 (PR #120, telemetry/viewer/RNG, landed 11 Dec). Nothing was
committed, pushed or run: every claim was checked by reading the code, with file:line evidence in
the documents. Things that would need a run are marked *inferred*.

**The [OBVIOUS] tag (John's rule, 11 Dec 2026, borrowed from ELSPETH).** A question is tagged
[OBVIOUS] when its technical answer looks like a no-brainer default but it was surfaced anyway,
because the default quietly settles a policy question. Technical decisions that seem obvious are
often policy decisions in technical clothes. Each tagged question names the obvious default and
the policy it hides, so John can accept the default knowingly or overrule it. 22 of the open
questions below carry the tag; the collected lists in the other documents mark the same
questions and point here.

**Update, later on 11 Dec:** John ruled that several agents per world comes first. AGENTS.md §5
is reordered (step B, then step A) with a new §5.1 on which questions now come first; HLD.md §2.1
and §6 record the ruling; the open questions below are marked to match, with two new ones.
At John's ask the same ruling is now in RUNTIME.md §13 and §14, EXPERIMENTS.md §2, §4, §6 and §8,
and in a copy of the repo's `docs/remediation/STATUS.md` with a new §3 entry under S1. That copy
is in the project folder at `hamlet/remediation/STATUS.md`, mirroring its repo path; only §3, one
line in §7 and the Updated line changed.

**Second update, 11 Dec (brains):** John ruled that cooperating and competing brains both stay on
the list, in this order: one brain per agent; several brains cooperating inside one agent (four
brains on a robot's limbs; a specialist picking a drink and another pouring it); several brains
competing inside one agent. Competing across agents stays on the list. For one brain per agent the
user picks a shared network (self-play) or a network per agent, as a required setting with no
default. Recorded in AGENTS.md (§1, new §4.1, §5, §7), BAC.md §4.4, RUNTIME.md §13 and HLD.md
§2.1. Marked as proposals: binding brains to action heads, communication as a variable under
access control, arbitration for brains competing inside an agent, and frozen-checkpoint opponents
for self-play.

**Third update, 11 Dec (Curriculum as Code):** John's idea of experiment-level control that varies
the configuration during a run, then his "drift plan", is drafted as a proposed sixth pillar,
**CAC, Curriculum as Code** (his name; an earlier draft said EAC), in the new CAC.md. It covers
stages and controls, what can drift inside the compiled envelope (presence and enabled sets) and
what cannot (anything that moves `token_type_schema_hash`, `action_schema_hash` or, for flat
brains, `layout_hash`), capacity derived from the plan, compiling every stage, and recording
every step. It supersedes the `curriculum/` module. EXPERIMENTS.md §7 now points to it; HLD.md §2
lists it as proposed.

**Fourth update, 11 Dec (curriculum.yaml):** John ruled that the level-scoped `curriculum` family
folds into the level, so `curriculum` means only the CAC plan. Recorded in CAC.md §1.1 (with a
proposal for where the fields go), UAC.md §3 (pack anatomy) and COMPILER.md §11 (family list and
tiers). Migration item for existing packs: 72 `curriculum.yaml` files in `configs/`, the family's
DTOs, registry entry, clock-period reference and hash. John then chose **one `level.yaml` per
level** for the fields (same fields, a level-scoped `level` family); recorded in the same three
docs. The `default_curriculum` name stays until John rationalises all the packs later.

**Fifth update, 11 Dec (Gemini review triage):** Gemini's cross-reference review was checked
finding by finding against main `07b865072`; the verdicts are in `hamlet/reviews/gemini-triage.md`
(9 confirmed, 25 partly right, none wholly wrong). Drafted fixes, each marked "triage of the Gemini
review" in the text:
- **CAC.md** §2: a drive term's weight is no longer listed as an in-run action (it contradicted §3).
  §3 gains two notes: replay across a stage change needs a declared choice, and a reward weight
  drifting through a global variable would get round the drive-hash line; and transfer between
  the demonstration levels is refused today.
- **BAC.md** §2.10: transfer refuses `flat_mlp` and any difference in brain, drive, action set or
  curiosity horizon before `parameter_policy` is read. §4.4: a note that "once per agent instance"
  should mean once per agent slot, batched across worlds (proposal).
- **VFS.md** §0 and §4.1: the "normalization is the one default" claim corrected. §9.2 and §11.2:
  the `agent` token has no value lanes, and dynamic tokens need a join key in the pending hash move.
- **UAC.md** §8: two new rows, multi-tick interactions need the day clock, and cascades fire only
  below a threshold capped at 1 on the raw value.
- **REFERENCE_EXPERIMENTS.md** §1: `enabled_actions: null` enables no custom action.
- **RUNTIME.md** §10: the evaluator inherits the training roster and reports no terminal outcome;
  `Episode/Success` skips capped episodes. §12: host syncs in the step path.

New open questions from the triage (also in the triage file):
53. ~~Before step B, land the token hash move (with the agent join key), the evaluator fixes and the #8 learning check first?~~ **Decided: yes.**
54. ~~Ship step B with `per_agent: shared` only, keeping the setting required and refusing `separate` until the next step?~~ **Decided: yes, with the long-term intent (separate networks per agent) kept explicit.**
55. ~~May CAC change a reward weight mid-run?~~ **Decided 12 Dec 2026: yes, as a declared CAC step with the guards in CAC.md §3** (per-term replay rescoring, a ramp, progress judged by a declared measure, a fixed term list).
56. ~~Should evaluation use a held-out world set declared once per experiment?~~ **Decided 12 Dec 2026: yes** (RUNTIME.md §10, EXPERIMENTS.md §4). Whether the run's roster may default to `w0..wN-1` stays open (RUNTIME §14 Q1). **[OBVIOUS]** Obvious default: held-out evaluation worlds declared once per experiment and shared by every compared run. Policy it hides: what counts as a fair comparison, and whether a run is ever scored on worlds it trained on (the case that prompted this tag).
(Question 34, bitwise-exact resume, was the fifth decision: **decided**, see the sixth update.)

**Sixth update, 11 Dec (John's answers to the triage):**
- **Ruling:** the token type schema change with the agent and item join key, the evaluator fixes
  and the learning check (#8) land before step B. Recorded in AGENTS.md §5, HLD.md §4 and
  RUNTIME.md §13.5.
- **Ruling:** step B's first cut ships the shared network only; `per_agent` stays required and
  `separate` is refused as not built yet. Separate networks per agent remain a required option
  and are the next deliverable after that cut, before any cooperating or competing brains.
  See AGENTS.md §5, [BAC §4.3](BAC.md#43-binding-and-scoping), HLD.md §4 and RUNTIME.md §13.5.
- **Ruling:** resume re-seeds every random stream at episode boundaries instead of restoring live
  generator state (question 34). The accompanying proposal was to
  re-seed at every boundary in uninterrupted runs too. **Revised on
  13 December.** See [current RNG custody](RUNTIME.md#85-rng-custody).
- **Ruling (12 Dec, was a proposal):** reward weights may drift mid-run only as a declared CAC step,
  with per-term replay rescoring, a ramp, progress judged by a measure, and a fixed term list
  (CAC.md §3). It replaces the earlier note about drifting a weight through a global variable.
- **Ruling (12 Dec, was a proposal):** evaluation scores every run on a held-out world set declared once
  per experiment (RUNTIME.md §10, EXPERIMENTS.md §4).

**Seventh update, 11 Dec (one list for rulings):** every still-open question is gathered in
`OPEN_QUESTIONS.md` with its default, a lean and the [OBVIOUS] tag where it fits, grouped so the
[OBVIOUS] defaults can be accepted together. Three questions that were inline in the documents
but missing from the list below are added as 57 to 59:
57. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the `q` head declares `activation`, `layer_norm` and `dropout` like the encoder (moves `brain_hash`).** Was: Should the `q` head declare `activation`, `layer_norm` and `dropout` like the encoder (BAC.md §2.2)? **[OBVIOUS]** Obvious default: declare them. Policy it hides: it moves `brain_hash`, so existing checkpoints stop matching; rule purity over backward compatibility.
58. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the training roster may be derived from the world count (`w0..wN-1`), expanded at compile and shown by `inspect`; a value derived visibly from a declared one is not a hidden default.** Was: May the training roster default to `w0..wN-1` from the world count (RUNTIME.md §14 q1, the rest of q56)? **[OBVIOUS]** Obvious default: yes, expanded at compile and shown by `inspect`. Policy it hides: whether a value derived visibly from a declared one counts as a hidden default; the same line decides starters (q17) and plan-derived capacity (q48).
59. **Decided 12 Dec 2026 (John accepted the lean): curiosity moves from the drive to the learner, and stays part of the run's identity.** Was: Curiosity is declared in the drive but is a training device: should it move to the learner (BAC.md §2.1)?
60. *(new, from the molecule ruling)* **Decided 12 Dec 2026 (John accepted the default): a molecule may use another molecule, pinned by version; everything expands in the end to atoms only.** Was: **[OBVIOUS]** Can a molecule (template) use another molecule? Obvious default: yes, pinned by version, everything expanding in the end to atoms. Policy it hides: libraries depend on each other, so one `std/` fix reaches every library built on it (PRIMITIVES.md §4.1).
61. *(new, from the molecule ruling)* **Decided 12 Dec 2026 (John accepted the default): a user's molecule library may be used outside the pack that wrote it, as its own namespace and version, imported by name and hashed as expanded, like `std/`. Where shared libraries live is left for later.** Was: **[OBVIOUS]** Can a user's molecule library be used outside the pack that wrote it? Obvious default: yes, as its own namespace and version, imported by name and hashed as expanded, like `std/`. Policy it hides: a library ecosystem, with someone deciding where shared libraries live and who may publish (PRIMITIVES.md §4.1).
62. *(new, found inline in STRATA.md §1)* **Decided 12 Dec 2026 (John accepted the lean): the space-and-time facts (`active_vision`, `vision_range`, `active_temporal`, `day_length`) are defines, like stratum and arena, and move into `level.yaml` with the fold (q46).** Was: [OBVIOUS] The space-and-time facts the level `curriculum` family carries today (`active_vision`, `vision_range`, `active_temporal`, `day_length`): defines or user settings?
63. *(new, found inline in STRATA.md §11)* **Decided 12 Dec 2026 (John accepted the lean): mixed axes are refused until a reference experiment needs one.** Was: [OBVIOUS] Mixed axes (a continuous plane plus a discrete floor count): how do metrics, movement and partial visibility compose?
64. *(new, found inline in VFS.md §11)* **Decided 12 Dec 2026 (John accepted the lean): privileged reads are allowed for training only, declared per brain, never when acting; not needed while cooperation uses a shared team reward (q40), so they come with a learner beyond DQN.** Was: May a brain get privileged reads beyond its agents' observations (centralised training, a shared team critic)?
65. *(new, found inline in VFS.md §11)* **Decided 12 Dec 2026 (John accepted the lean): competing brains get no access boundary of their own: access stays per variable and per observer instance, and brains act only through agents.** Was: [OBVIOUS] Do competing brains get an access boundary of their own, beyond per-variable access?
66. *(new, found inline in VFS.md §11)* **Decided 12 Dec 2026 (John accepted the lean): a richer actor set is built with step B (several agents per world), not before.** Was: [OBVIOUS] Is a richer actor set (more readers and writers than engine and agent) in scope before agents per world?

**Eighth update, 12 Dec (rulings):** John accepted both proposals (q55 reward drift as a guarded
CAC step, q56 held-out evaluation worlds) and then all 23 [OBVIOUS] defaults (3, 4, 5, 6, 8, 12,
15, 16, 18, 19, 22, 23, 24, 25, 26, 38, 39, 41, 47, 48, 51, 57, 58), saying "a lot of these are
just codifying things we already discussed". Each is marked decided below and in the documents
that hold it. Parts of four compound questions were not covered by the defaults and stay open:
q15 (may operator config live outside the pack?), q18 (remove the affordance and item hidden
defaults before or with the hash move?), q22 (add an A-against-B pair and an items-and-effects
experiment?), q25 (a compile-time advisory channel, or all in `check`?), and RUNTIME.md §14 q1
(a separate world roster file?). `OPEN_QUESTIONS.md` tracks what is left.

**Ninth update, 12 Dec (step B rulings):** John accepted my leans on the four questions that
blocked step B's design: q7 (finishing early is a required per-group setting, "leaves" built
first), q27 (general filtered reductions before `sum_agents`), q31 (location as substrate state,
read-only to rules and observations) and q33 (the stratum declares what space allows, the group
declares blocking and spawning). Recorded in AGENTS.md, EXPERIMENTS.md, VFS.md and STRATA.md.

**Tenth update, 12 Dec (housekeeping rulings):** John accepted my leans on q9 (three-layer design
retired, filter pipeline after 0.2.0), q30 (one `structure` token per blocked region, capped),
q32 (`time_in_window` period from `day_length`), q35 (cache keyed by pack content, level named at
launch), q36 (export reuses transfer's checks) and q37 (docs stand without the `internal/`
audits). Recorded in BAC.md, STRATA.md, COMPILER.md, EXPORT.md and HLD.md.

**Eleventh update, 12 Dec (direction rulings):** John accepted my leans on the 13 direction
questions: q10 (primitive test stands), q11 (object array as a group member first), q13
(affordance as a template, multi-tick progress primitive), q14 (`std/` library plus pack-local
templates), q17 (starters expanded and shown, plus a command that writes them out), q20 (minimal
run-against-run comparison right after the evaluator fix), q28 (neutral meter vocabulary; meters
may be hidden), q29 (exposure per experiment), q45 (CAC is the sixth pillar), q49 (hand changes
logged, run marked hand-steered), q50 (evolution stays out of CAC), q52 (keep YAML for now) and
q59 (curiosity moves to the learner). Recorded in PRIMITIVES.md, EXPERIMENTS.md, CAC.md, UAC.md,
VFS.md, BAC.md, COMPILER.md, REFERENCE_EXPERIMENTS.md and HLD.md.

**Twelfth update, 12 Dec (token identity, from John's local Hamlet session):** John relayed two
answers he gave in his own Claude Code session on Hamlet (repo copy `hamlet-bac-salvage`), recorded
here as his rulings:
- **Slot identity keyed by entity.** Learned slot identity is re-keyed by the entity it binds
  (variable id, affordance name, effect id). That session measured zero-shot transfer error 0.020
  against 0.187 today, as good as designer-declared traits, and it separates effect twins.
  Designer-declared traits also come, "Now, in this lane". Recorded in VFS.md §5.1, §5.3, §9.2,
  UAC.md §9 and BAC.md §2.3.
- **Collisions on the linear, mean-pooled set brain warn.** Always-present identical twins on that
  brain become a `check` warning; only inert collisions refuse ("Warn, refuse only inert"). This
  moves his earlier ruling that `token_set` collisions refuse. Recorded in VFS.md §5.1 and
  COMPILER.md §12.2.

Text that now disagrees and was **not** changed:
- `hamlet/remediation/STATUS.md` §2 ("Meters as variables, owner, 2026-12-08") still says `learned`
  is refused on a linear row encoder under `mean`, and that declared twins among dynamic types stay
  refused under `learned`. It mirrors the repo file, so it is left for the repo's own update.
- VFS.md §5.1's `TOKEN-IDENTITY` refusal under `slot_identity: none` is unchanged; whether it still
  applies to brains other than the linear, mean-pooled one was not part of the relayed answers.
- The agent and item join key (q53, G-1): entity keying names variables, affordances and effects,
  not agent or item instances, so whether it closes G-1 is not confirmed. (Ruled since: see the
  sixteenth update.)

**Thirteenth update, 12 Dec (several brains, molecules, two Gemini follow-ups):**
- **Step A rulings.** John accepted my leans on the five several-brains questions: q2 (random
  brain set drawn by a required `per_run` or `per_episode` setting, both required, seeded and
  recorded), q21 (the evolution set stands, built after per-brain learners), q40 (shared team
  reward, per-brain reward or both, each declared; shared first), q43 (frozen opponents from a
  declared pool of the last N checkpoints, seeded uniform draw) and q44 (arbiter brain is the
  general case, fixed priority first; losers learn off-policy from the executed action). Recorded
  in AGENTS.md, BAC.md, COMPILER.md, RUNTIME.md and EXPERIMENTS.md. 59 of 61 decided.
- **Molecules.** John ruled that a template (his proposed name: molecule) is made only of
  primitives (atoms) and adds no behaviour of its own; users write libraries of molecules in YAML
  or similar markup that is compiled into something fast, never native Python; anything a user
  can't build is a gap in the primitive library. Inventory as a whole is a molecule. It fits q10
  (the primitive test), q13 (affordance as a molecule with multi-tick progress as its atom), q14
  (`std/` is Hamlet's molecule library, pack-local templates are user-written ones) and q52 (keep
  YAML for now). "Atom" and "molecule" are his proposed names; the documents keep "primitive" and
  "template" until he settles them. Recorded in PRIMITIVES.md §1, §2, §4 and §4.1, HLD.md and
  COMPILER.md §12. Two new questions: q60 (may a molecule use another molecule?) and q61 (may a
  user's library be used outside its pack?), both [OBVIOUS].
- **Gemini follow-ups (drafts, not yet seen by John).** CAC.md §3: a drift step refreshes the
  priorities of existing replay rows scored under the old weights (a tidy-up; new rows already
  enter at top priority). EXPORT.md: slot embeddings and owner positions are sized to the
  compiled counts, so a prototype's model won't fit a bigger game; entity keying covers named
  entities but not agent and item instance slots, which is the same open point as G-1.
- **Token gaps, interim (waiting on v3 from John's local session; ruled since, see the sixteenth update).** Twin refusal under
  `slot_identity: none`: flat MLP never refuses; feedforward set brains refuse (measured);
  recurrent set brains open, being measured. Join key: items expected to key by declared item
  profile; agents deferred until several agents per world are declarable. G-1 stays open.
  Recorded in VFS.md §5.1 and §9.2 and OPEN_QUESTIONS.md group G.

**Fourteenth update, 12 Dec (last leans; no backward compatibility):** John accepted the last
seven leans ("yes all good"): q60 (a molecule may use another, pinned by version), q61 (a user's
library may be used outside its pack, named and versioned like `std/`), and the leftover parts of
q15 (operator config may live outside the pack, recorded in the run), q18 (hidden defaults go
with the hash move), q22 (add an A-against-B pair), q25 (all advisories in `check`) and RUNTIME
§14 q1 (world roster kept in the run). All 61 questions are decided; the two token points wait on
v3 from John's local session. He added a standing policy: no backward compatibility until there
is a working product people use ("we start worrying about backwards compatibility when we have a
working product that people are using"), so q18 needs no migration care. Recorded as a design
rule in HLD.md §1, and applied in PRIMITIVES.md §4.1 (no deprecation path yet) and CAC.md §1
(the curriculum fold moves in one step).

A check before regenerating the PDF found five inline "Open question for John" boxes that were
never numbered: q62 (space-and-time facts in the level family: define or user?), q63 (mixed
axes), q64 (privileged reads for training), q65 (an access boundary between competing brains) and
q66 (a richer actor set before agents per world). Numbered here, with leans in
OPEN_QUESTIONS.md group H; open. Other unanswered boxes were marked with the ruling that already
covers them (q15, q18, q19 and q45, q35, q36, q34).

**Fifteenth update, 12 Dec (the five found late):** John accepted all five leans ("Record all
five"): q62 (space-and-time facts are defines, moving into `level.yaml`), q63 (mixed axes refused
until a reference experiment needs one), q64 (privileged reads for training only, declared per
brain, never when acting; comes with a learner beyond DQN), q65 (no separate access boundary for
competing brains) and q66 (a richer actor set is built with step B). All 66 questions are decided;
the two token points still wait on v3 from John's local session. Recorded in STRATA.md, VFS.md and
OPEN_QUESTIONS.md.

**Sixteenth update, 12 Dec (token points ruled in v3):** John settled the two token points in his
local Hamlet session's v3 design:
- **Join key (q53, G-1).** Items: an item token carries no profile, so instances are
  interchangeable to the brain, even across profiles; a profile reaches the brain only through its
  variable rows (keyed by profile and variable, shared by every owner slot), and the join back to
  the item goes through `owner_slot`, not the identity key. Agents: no key while every world holds
  one agent; v3 lists four things the lane must not build so several agents per world can add one
  later. Recorded in VFS.md §9.2. (The four items were added with the seventeenth update.)
- **Twin rule per brain.** Under `slot_identity: none`: flat MLP never refuses; feedforward set
  brains refuse; recurrent set brains compile with a warning and a "history only" stamp. Measured:
  they recover twins from history when the twins' rules differ, 1.25× to 10.5× slower than learned
  identity, and 2 of 5 seeds failed on one setup. Not yet measured: RL training with sequence
  replay (the evidence is supervised learning on one toy dynamic). Recorded in VFS.md §5.1.
- EXPORT.md's limit stands: an item's owner link goes through capacity-normalised `owner_slot`.

**Seventeenth update, 12 Dec (checked against the v3 excerpt):** John sent the v3 excerpt and the
full v3 spec (`hamlet/identity-v3/`). The excerpt's header lists rulings made after v3 was
written; what was recorded here was checked against them:
- **The four "must not build" items** (v3 §2.4) are now listed in VFS.md §9.2: no per-slot
  embedding for a dynamic type; no key containing a slot index; no branching on the names `item`
  or `effect`; no assumption that an agent-scope variable has one owner.
- **Linear + mean corrected.** The earlier wording ("always-present twins warn; only an inert
  collision is refused") was incomplete. Under `none`, twins whose presence varies refuse and
  always-present twins compile; under `learned`, an inert level is refused
  (`BRAIN-SLOT-IDENTITY-INERT`). Ruling B: the `sums_only` stamp fires whenever report R1 fires,
  per token type with two or more value-carrying slots, not only for always-present twins.
  Fixed in VFS.md §5.1, BAC.md §2.3, COMPILER.md §12.2, UAC.md §9 and OPEN_QUESTIONS.md group G.
- **Ruling A named.** Recurrent set brains compile with warning R6 and a `history_only` stamp;
  v3's fallback (refuse) does not apply.
- **Ruling D recorded.** Traits are one root mapping per family, `traits: {role: [entity, ...]}`
  (`traits: {}` when none), replacing v3 §3.1's per-entity list (VFS.md §5.1, UAC.md §9).
- **Item rows.** Item-profile variables are spelled `profile:id`. The key is (profile, variable),
  shared by every owner slot; this was already what VFS.md §9.2 said, and it now notes that this
  replaces v2's `profile.id[k]`.
- Build status in his repo (from the excerpt): steps 1 to 4 committed and under independent check;
  step 5 (trait declaration) in progress. AGENTS.md §5 now notes that step B adds the agent key.
  Nothing here was committed.

---

## The five pillars and HLD

| Document | Lines (old → new) | Fixed | Added |
| --- | --- | --- | --- |
| **HLD.md** | 253 → ~220 | "seven-stage pipeline" (it's nine, no optimization stage); `brain.yaml` as network/optimizer/loss (learner is its own family); the export tracker id; the `internal/` audit as source of truth | Your strategic intent and the three users (students/designers with a future web front end; pro devs with a guide; pro/am researchers with the 20-minute budget); design rules (no hidden defaults and the three tiers, no built-in survival, primitives vs templates); the agent definition; S1; exact resume; `check`; honest status rewritten; a document map of 12 |
| **VFS.md** | 2,908 → ~1,050 | Ten dead names (`ObservationEncoder`, `observation_spec`, field UUIDs, `canonical_variable_schema`, `compute_transition_graph_hash`, `_normalization_payload` …); missing test files and the empty `integration/vfs/` cited as complete; `position` as a registry variable; "TorchScript" kernels (they are eager); write-shape checks called missing (they exist, `vtc.py:564-627`); dead money convention; schema 1.29 (it's 1.85); the §20.3 example that fails at parse; role list with `doctor_role` | Status table; engine dynamics writing around `writable_by` (§4.3) with a new inferred finding: a meter declared `writable_by: []` drains from costs but its own depletion and cascades are never applied; normalisation and composition tables; hash move confirmed not landed; target §9 variable groups and instancing, §10 filtered reductions (`mean_over(villager, health, where: alive, empty: 0.0)`), §11 access control with several brains; your object/object-array ruling |
| **UAC.md** | 272 → ~615 | The deleted `active_mask`; hash counts (now pointers to `families.py`); `brain.yaml` vs `learner:`; schema pages that don't exist; the struck-through gap list | Status table; `rules` and named phases, terminals as the only ending fact, meters as variables, `check`, declaration discovery; **effects and items get their own sections** (built, parses-but-inert, no shipped pack exercises them); effect meter writes now clamped at `clamp_and_validate` since #119 (not at the effect's commit); UAC as the define tier; the high-school authoring test with a friction table and the 20-minute budget; embodied assumptions table; your inventory ruling (§6.4) |
| **COMPILER.md** | 389 → ~500 | CuesCompiler caveat, `feasibility.py`, `OptimizationData`, optimization stage, "seventeen hash fields"; the `create_environment` example (six required arguments, not three); the old `UAC-*`/`DAC-REF-*` codes | Nine stages from `CompilationStage` with file:line; expression type checker and domain errors; `rules` lowering; `check` vs `compile` table; cache and provenance as now; the three places `primary_level` leaks into pack-wide work (#19); what `.defaults-ratchet` really counts (353 lint findings over all of `src/`, blind to annotated Pydantic defaults, with author-facing DTO files blanket-waived); tier mapping (proposal); target: brain pairings as compiled declarations, refusal of inert surface, template expansion stage |
| **STRATA.md** | 315 → ~500 | Deleted `substrate_action_validator.py:51`; the arena example that wouldn't parse (missing `blocked`, `zones`, `zone`); stale line numbers; aspatial + partial vision (refused, not just meaningless) | Status table; walls, character maps, zones (placement only); the 0-D stratum as a first-class case (zyjkl); the `structure` token (not built); position is substrate state, with a proposal to make location an instanced variable; time (24-tick opening hours, `time_in_window` hardcodes 24); several agents per world (six questions) |
| **BAC.md** | 322 → ~435 | The runner *has* adopted bind/begin/commit (`runner.py:1697-1701`); `reset()` signature; the population (not `DemoRunner.run()`) builds replay; the `:876` citation; `brain.md` is live | Status table; curiosity and RNG custody, per-world epsilon draws, zero-update verdict, `NonFiniteRewardError`, fixed q-head (a hidden default), static curriculum, test-only transfer, evaluation/serving/load modes; **vision.md's fixed pipeline is now the target and the three-layer design a short "superseded" note**; §4 brains as bindable units: what a brain declaration must carry, scoping and pairings, competing brains, evolution in the box. Key finding: `brain` and `learner` are singleton families per level (`families.py:340-346, 420`), and scoping brains to subsets of worlds does **not** need S1 lifted |

## New documents

| Document | What it is |
| --- | --- |
| **AGENTS.md** | The agent model (instanced variable group + bound brain + action set; items/affordances as groups without a brain); what exists under S1; instancing; a `bindings` proposal for all/half/one/random/explicit pairings; the path from S1 as **step B** (several agents per world), which John ruled comes first on 11 Dec, then **step A** (several brains); §5.1 lists the questions that now come first; §4.1 covers cooperating and competing brains in John's order (one brain per agent, cooperating inside an agent, competing inside an agent), action heads, communication as a variable, self-play |
| **EXPERIMENTS.md** | The layer above the pillars (changing a run now points to CAC.md); the three users and what each needs; "done" and where survival still leaks in (curriculum clock, adaptive RND, evaluation reports); declared measures (proposal) and the in-world reduction vs experiment measure split; comparing experiments (family-hash diff, cohorts, a `compare` command, proposal); settings tiers and starters; evolution (proposal: training vs selection signal, minimal operator set) |
| **PRIMITIVES.md** | Your rulings on primitives vs value-add (object and object array are primitives; inventory, pick-up/drop, weight, stacks are value-add; items stay core [as entities, clarified above](#items-and-inventory)); a proposed test for what's a primitive; a candidate catalogue; what in core today is value-add (inventory, the bars "needs" vocabulary, opening hours); templates as a namespaced, versioned standard library (`std/inventory@1`), explicit, visible, hashed as expanded |
| **RUNTIME.md** | How one training run executes, covering the ~half of the code no doc described: S1 and the world-0 differential, one tick end to end, batch episodes and lane outcomes, learner cadence, custody and resume (about 8,000 lines of custody-only code), telemetry, evaluation, effects and items at runtime, orphaned code; target section for several agents and brains, including the generation boundary for evolution |
| **EXPORT.md** | Short, per your "just a guide" scope: the observation/action contract an outside game must meet, what exists (token spec, transfer hash, test-only transfer), and what a guide would need (an `export` command with a manifest, a written observation contract) |
| **CAC.md** | Curriculum as Code, a proposed sixth pillar (John's name): the drift plan of stages and controls that changes an experiment during a run; what can drift (presence, enabled sets) and what cannot (anything moving the brain's contract hashes); capacity from the plan; every stage compiled; every step recorded; supersedes `curriculum/` |
| **REFERENCE_EXPERIMENTS.md** | A proposal: Schoolyard (your high-school example), Zyjkl and Stellaris-like, each sketched in today's syntax with a verdict per line. Schoolyard is expressible but takes 16 files, 159 lines and about 200 values (about 38 describe the world; 44 required values are brain/learner/evaluation/run). Zyjkl is expressible (`configs/test/terminal_goal` is nearly it). Stellaris-like is blocked, mostly by S1. The three gaps that touch all three are in the experiment layer, not world physics: no declared measure, no comparison, no starter tier |

---

## Open questions for John, grouped (52 here, 66 with the updates above; all 66 decided)

**Agents and brains**
1. ~~Step A or step B first?~~ **Decided 11 Dec 2026: several agents per world (step B) first.**
   Recorded in AGENTS.md §5 and HLD.md §2.1. Marked below: **(now first)** for questions step B
   needs settled before design starts, **(later, step A)** for questions that wait for several
   brains.
2. **Decided 12 Dec 2026 (John accepted the lean): a random brain set is drawn by a required setting with no default, `per_run` or `per_episode`. Support both. The draw is seeded and recorded either way. Per run is the easier one to compare.** Was: Random brain set drawn once per run or per episode? (Seeded and recorded either way.) **(later, step A)** The original wording “both are built” described the scope of the ruling. [Assignment remains planned](AGENTS.md).
3. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): each agent's reward is computed from its own row; team terms only where declared.** Was: Does each brain optimise only its own agents' reward? **(now first, reshaped)** With one brain the question is whether each agent's reward is its own or shared across the world; rival brains come later. **[OBVIOUS]** Obvious default: each agent's reward is computed from its own row, with team terms only where declared. Policy it hides: whether agents sharing a world are rivals, a team or indifferent to each other: the social design of the experiment.
4. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): one learner per brain, each with its own γ; potential shaping evaluated per brain.** Was: Shared or separate learners per brain? Per-brain `gamma` vs one potential-shaping γ per level? **(later, step A)** **[OBVIOUS]** Obvious default: one learner per brain, each with its own γ, potential shaping evaluated per brain. Policy it hides: whether two minds in one world may value the future differently, and whether such a pair is still one comparable experiment.
5. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): one group mechanism for agents, items and affordances.** Was: Items and affordances as groups in the same declaration as agents, or separate families? **(now first)** **[OBVIOUS]** Obvious default: one group mechanism for agents, items and affordances. Policy it hides: the nouns a student or designer sees; "everything is a group" is simpler for the compiler and may be harder to teach.
6. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): instance capacity is a maximum fixed at compile; nothing is created at run time past it.** Was: Instance capacity fixed per world at compile, or created at run time? **(now first)** **[OBVIOUS]** Obvious default: a maximum fixed at compile. Policy it hides: it withdraws README's promise of variables created at run time, so a world can never grow past what was declared.
7. **Decided 12 Dec 2026 (John accepted the lean): what happens to an agent instance that finishes mid-episode is a required setting per agent group, with no default. The first option built is "leaves": presence goes false until the episode ends, and capacity stays fixed. Staying brainless and waiting stay on the list as later options.** Was: When an agent instance finishes mid-episode, does it leave the world, stay brainless, or wait? **(now first)**
8. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): an agent sees other agents only through declared exposure, filtered by the stratum's vision.** Was: Can a brain read beyond its own agents; should competing brains have an access boundary? **(now first, reshaped)** First as: what does an agent observe of the other agents in its world? The boundary between rival brains waits for step A. **[OBVIOUS]** Obvious default: an agent sees others only through declared exposure, filtered by the stratum's vision. Policy it hides: what information agents are entitled to, which is the core of any partial-observability, deception or fairness experiment.
9. **Decided 12 Dec 2026 (John accepted the lean): the three-layer cognitive-topology design is retired in favour of the fixed pipeline; the filter pipeline comes after 0.2.0.** Was: Confirm the three-layer cognitive-topology design is retired; filter pipeline in 0.2.0 or later?

**Primitives and templates**
10. **Decided 12 Dec 2026 (John accepted the lean): the primitive test stands: a primitive needs its own compiler semantics and cannot be expressed by composing others.** Was: Is the primitive test (own semantics; can't be composed) right?
11. **Decided 12 Dec 2026 (John accepted the lean): an object array starts as a member of a group (an agent's `bag`); an object array as its own group with an owner reference is a later template.** Was: Object array: a member of a group (an agent's `bag`), its own group with an owner, or either?
12. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): bars become a template over rules, not a primitive.** Was: Bars (needs with decay and cascades): template over rules, or primitive? **[OBVIOUS]** Obvious default: a template over rules. Policy it hides: whether survival vocabulary (needs, recovery, lethal) stays a first-class part of Hamlet or becomes one optional kit; the no-built-in-survival stance applied to the language itself.
13. **Decided 12 Dec 2026 (John accepted the lean): an affordance is a template over a brainless group, custom actions and legality; multi-tick progress (commitment over several ticks, refunds on interruption) is the primitive part.** Was: Affordance: primitive, or template with multi-tick progress as the primitive part?
14. **Decided 12 Dec 2026 (John accepted the lean): a versioned, namespaced standard library (`std/inventory@1`) ships in the repo, and packs may define local templates, namespaced to the pack and hashed as expanded.** Was: Where does the template library live; can a pack define local templates?

**Experiments, tiers and defaults**
15. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): a tier is a property of each field; operator config may live outside the pack, with every value recorded in the run.** Was: Is a tier a property of a family, a field or a file? May operator config live outside the pack? **[OBVIOUS]** Obvious default: tier is a per-field property. Policy it hides: what a user may change without making it a different experiment, and so what a published result promises.
16. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): drive and terminals are define tier; measures are user settings. With q15 and q55, the drive's term list is define and its weights are user-tier fields that a CAC step may drift.** Was: Are drive, terminals and measures part of the world (define) or the experiment (user settings)? **[OBVIOUS]** Obvious default: drive and terminals are define, measures are user settings. Policy it hides: changing the reward or the ending makes a new experiment while changing what you measure does not, which decides which comparisons are honest.
17. **Decided 12 Dec 2026 (John accepted the lean): both: a pack selects a named, versioned starter in one line, which the compiler expands, records in the artifact and shows in `inspect`; and a command writes the starter's full files into the pack for a student to see and edit. This is the shorter on-ramp.** Was: Starters: named fragments expanded at compile, files written into the pack, or both?
18. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the compiler, not a source lint, enforces no hidden defaults; the affordance and item hidden defaults go with the hash move, so packs break once.** Was: Should the compiler, not a source lint, enforce no hidden defaults? Remove affordance/item hidden defaults before or with the hash move? **[OBVIOUS]** Obvious default: yes, the compiler enforces it. Policy it hides: how strict Hamlet is with beginners: every omitted field becomes an error unless a starter fills it, trading friction for explicitness.
19. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the completion clock and curiosity annealing read a declared measure, not survival time.** Was: Should the curriculum clock and curiosity annealing read a declared measure instead of survival time? Is the curriculum static by design? **[OBVIOUS]** Obvious default: yes, read a declared measure (the no-built-in-survival ruling already points there). Policy it hides: with no built-in idea of success, a run that declares no measure cannot anneal curiosity or advance at all.
20. **Decided 12 Dec 2026 (John accepted the lean): a minimal run-against-run comparison (one declared measure, the experiment's held-out worlds from q56) is built right after the evaluator fix, not left for brain-against-brain.** Was: Build run-vs-run comparison alongside step B, or wait to ship it with brain-vs-brain? (Brain-vs-brain needs step A, which now comes after step B.)
21. **Decided 12 Dec 2026 (John accepted the lean): the evolution set is right (tournament or truncation selection, an elitism count, weight-noise mutation, fitness = a declared measure), and it is built after per-brain learners.** Was: Is the proposed evolution set right (tournament/truncation, elitism, weight noise, fitness = measure), and before or after per-brain learners? **(later, step A)**
22. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the three reference experiments become packs compiled in CI, as the remediation's yardstick, and an A-against-B pair is added.** Was: Are the three reference experiments the right yardstick (add an A-against-B pair?), and should they become packs compiled in CI? **[OBVIOUS]** Obvious default: yes, compile them in CI. Policy it hides: these three become the definition of done for the remediation, and so set what the project works on first.
23. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the front end's schema is generated from the family DTOs.** Was: Should the front end's schema be generated from the family DTOs? **[OBVIOUS]** Obvious default: yes, generate it from the DTOs. Policy it hides: the family DTOs become a public contract the front end depends on, so changing one becomes a breaking change.

**World rules and VFS**
24. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): `writable_by` binds the engine's own dynamics (costs, rates, cascades, effects) as well as agents.** Was: Should `writable_by` bind the engine's own dynamics (costs, rates, effects)? **[OBVIOUS]** Obvious default: yes, the engine obeys declared access too. Policy it hides: declarations are law for the world's own physics, not only for agents: nothing may write around what the author declared.
25. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): surface that parses but never runs is refused at compile or cut. Everything advisory goes in `check`; `compile` only accepts or refuses.** Was: Build out or cut what parses but never runs (five normalisation kinds, `clamp`/`last_write_wins`, `for_each … as:`, item `tags`, budget 0, labels with no emitter)? Compile-time advisory channel, or all in `check`? **[OBVIOUS]** Obvious default: refuse or cut what never runs. Policy it hides: it withdraws features the docs and README advertise, rather than leaving the promises standing.
26. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): thresholds are raw values, and costs may name any bounded variable.** Was: Thresholds as fractions of bounds or raw values? Should costs name any bounded variable? **[OBVIOUS]** Obvious default: raw values, and costs on any bounded variable. Policy it hides: it drops the meter-centred, embodied vocabulary from the author's surface.
27. **Decided 12 Dec 2026 (John accepted the lean): the general filtered reductions (`*_over` with `where:` and `empty:`, e.g. `mean_over(villager, health, where: alive, empty: 0.0)`) come first; #117's narrow `sum_agents` is not built separately.** Was: `sum_agents` (#117) first, or the general filtered `*_over` reductions? **(now first)** Group measures over several agents need one of them.
28. **Decided 12 Dec 2026 (John accepted the lean): the meter vocabulary becomes neutral (per-tick rate, per-action rates keyed by action, authored terminals for lethal, cascades with a comparison), with the token hash move; and a meter may be hidden from the agent, since existence and exposure are separate.** Was: Should the meter vocabulary become neutral, perhaps with the hash move? May a meter be hidden from the agent after it?
29. **Decided 12 Dec 2026 (John accepted the lean): exposure is set per experiment, not per level, because it moves the token schema; levels vary presence, not exposure.** Was: Exposure set per level or per experiment?

**Space and time**
30. **Decided 12 Dec 2026 (John accepted the lean): the `structure` token carries one token per blocked region (a wall run), up to a declared cap; walls for continuous arenas come later.** Was: What does the `structure` token carry? Walls for continuous arenas too?
31. **Decided 12 Dec 2026 (John accepted the lean): location stays substrate state keyed by instance, exposed to rules and observations as a read-only variable of the agent. Only the stratum's movement rules change it, so rules cannot move an agent around movement costs.** **Amended 22 Dec 2026:** the last clause is superseded for [move functions](OPEN_QUESTIONS.md#move-functions). They still cannot set a coordinate or pass a wall, but charging for distance is the author's job. Was: Location: an instanced agent variable, or substrate state keyed by instance? **(now first)**
32. **Decided 12 Dec 2026 (John accepted the lean): `time_in_window` takes its period from the level's `day_length`.** Was: `time_in_window`'s period: from `day_length` or an explicit argument?
33. **Decided 12 Dec 2026 (John accepted the lean): split by owner: the stratum declares what space allows (whether a cell may hold more than one thing, movement and blocking physics); each agent group declares whether its instances block, and how they spawn, including spawn separation.** Was: For several agents per world: which of occupancy, collision, spawn separation and agents-as-obstacles are stratum defines vs agent-group declarations? Mixed axes? **(now first)**

**Runtime, compiler and export**
34. ~~Is bitwise-exact resume with RNG custody a fixed requirement, given its size?~~ **Decided 11 Dec 2026: re-seed at episode boundaries.** *Revised 13 Dec 2026 (OPEN_QUESTIONS, 13 Dec).* [Live mid-episode custody](RUNTIME.md#85-rng-custody) stays. The re-seed ruling meant “nice to have but other priorities”.
35. **Decided 12 Dec 2026 (John accepted the lean): the cache is keyed by pack content alone, and a training run names its level at launch, not at compile.** Was: One artifact per pack: cache key, and does a run name its level at launch?
36. **Decided 12 Dec 2026 (John accepted the lean): export reuses the transfer path's checks, so a model leaves Hamlet with the same identity guarantees; a command for `transfer_artifact` can wait.** Was: Should export reuse the transfer path's checks, or be a plain dump? Should `transfer_artifact` get a command?
37. **Decided 12 Dec 2026 (John accepted the lean): the documents stand without the `internal/` audits; they are not brought into the repo.** Was: Should the `internal/` audits come into the repo, or the docs stand without them (this pass assumes without)?

**New after the step B ruling** (AGENTS.md §7)
38. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): simultaneous actions on one thing resolve by a declared tie-break, seeded and recorded.** Was: How do simultaneous actions on one thing resolve (two agents, one bed): all at once with a declared tie-break, or in a seeded order each tick? **(now first)** **[OBVIOUS]** Obvious default: a declared tie-break, seeded and recorded. Policy it hides: fairness between agents: an implicit slot order quietly favours agent 0 in every symmetric game.
39. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): as q8: only declared exposure, filtered by the stratum's vision.** Was: What does an agent observe of the other agents in its world: everything, a declared subset, or only what its stratum's vision allows? **(now first)** **[OBVIOUS]** Obvious default: as q8: only declared exposure, filtered by vision. Policy it hides: as q8: what information agents are entitled to.

**New after the brains ruling** (AGENTS.md §4.1, §7; BAC.md §4.4)
40. **Decided 12 Dec 2026 (John accepted the lean): both are allowed, each declared: one shared team reward, a declared reward per brain, or a shared term plus each brain's own. The shared team reward is built first; the drink example works with it on today's DQN learner.** Was: Credit assignment between cooperating brains: one shared team reward, a declared reward per brain, or both?
41. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): cooperating brains work with one tick of latency, with no re-encoding mid-tick.** Was: Cooperating brains in one tick: accept a tick of latency between one brain's write and another's read, or act in a declared order within the tick? **[OBVIOUS]** Obvious default: one tick of latency, with no re-encoding mid-tick. Policy it hides: whether cooperating brains act as one mind in a single moment or as separate actors who must wait to hear each other, which changes what a cooperation result means.
42. ~~One shared network or a network per agent?~~ **Decided 11 Dec 2026: either, the user picks**, as a required user-tier setting with no default; self-play is the case for shared.
43. **Decided 12 Dec 2026 (John accepted the lean): yes: a binding may name a frozen opponent drawn from a pool of the brain's last N checkpoints, with N declared, sampled uniformly by a seeded draw and recorded in the run identity.** Was: Self-play opponents: should a binding be able to name a frozen checkpoint from a pool of earlier versions, and how is the pool declared and sampled?
44. **Decided 12 Dec 2026 (John accepted the lean): an arbiter brain is the general case, but fixed priority is built first. Losing brains learn off-policy from the action that was executed, not from their own proposal.** Was: Brains competing inside one agent: what arbitrates (fixed priority, highest value, vote, or an arbiter brain), and what do the losing brains learn from?

**New with Curriculum as Code** (CAC.md §9)
45. **Decided 12 Dec 2026 (John accepted the lean): CAC is a sixth pillar, with its own compile step (every stage compiled) and its own record.** Was: CAC as a sixth subsystem, or a section of EXPERIMENTS.md?
46. ~~What happens to today's level-scoped `curriculum` family?~~ **Decided 11 Dec 2026: fold it into the level**, so `curriculum` means only the plan. Then decided: **one `level.yaml` per level.** The `default_curriculum` name is left to the later rationalisation of all packs.
47. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): a drift plan may change anything inside the compiled envelope and nothing that moves the brain's contract hashes.** Was: Is the drift limit right (anything inside the compiled envelope, nothing that moves the brain's contract hashes), or may contract changes happen with the brain left to adapt? **[OBVIOUS]** Obvious default: yes, nothing may move the brain's contract. Policy it hides: how much a run may change and still be one experiment with one result.
48. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): as q6: a maximum fixed at compile, derived from the drift plan.** Was: Capacity for growth: a maximum derived from the plan at compile, or created at run time? (Same as q6, seen from CAC.) **[OBVIOUS]** Obvious default: as q6: a maximum fixed at compile, derived from the plan. Policy it hides: as q6.
49. **Decided 12 Dec 2026 (John accepted the lean): yes: a person may change a running experiment by hand, logged as a manual stage in the run record, and the run is marked hand-steered so it is not compared as if it were not.** Was: Should a person be able to change a running experiment by hand, and how is it logged?
50. **Decided 12 Dec 2026 (John accepted the lean): no: evolution's selection operators stay their own (EXPERIMENTS.md §6); CAC may schedule generation boundaries.** Was: Should evolution move into CAC?
51. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): drift plans are user tier, and no stage may change a define. Drive weights are user-tier fields (q16), so reward drift (q55) is not a define change.** Was: Which tier does a drift plan belong to, and may a stage change a define? **[OBVIOUS]** Obvious default: user tier, and no stage may change a define. Policy it hides: whether an experiment may change the world's physics mid-run; a yes makes "same world" claims unsafe.

**Authoring format** (COMPILER.md §12.5)
52. **Decided 12 Dec 2026 (John accepted the lean): keep YAML for now. The DTOs are the contract and the web front end will write most configs, so a format change waits until people hand-author large packs.** Was: YAML may stop fitting as complexity grows (John). Keep YAML, move to another format such as a typed configuration language, or accept several that lower to the same DTOs? The artifact, not the YAML, is the contract: declaration hashes are over resolved values, so the format can change behind the parser.

---

## Noticed outside `docs/architecture/` (not changed)

**Status on 23 December 2026.** Each item now says whether it is resolved. Two are
still open: the name of `default_curriculum`, and code that only tests call.

*Status at 00f971ec (13 Dec):* the curriculum fold is still not started (80 `curriculum.yaml`,
no `level.yaml`); `variables.md` now cites schema 1.93 and `rules.md` points at VFS §6.5 (fixed
with this move); `docs/remediation/STATUS.md` was deleted in #125; the two VFS.md tests were run
and pass (three rule examples needed `clamp: null` after #121's write-order check). The code
docstrings and orphans below are unchanged.

- **Migration for the curriculum fold (John's ruling, 11 Dec):** 72 `curriculum.yaml` files under
  `configs/` become `level.yaml`, `config/curriculum_config.py`, the `curriculum` entry in `universe/families.py`, its
  clock lowering in `universe/clocks.py`. Not started. The `default_curriculum` name is part of
  John's later rationalisation of all the packs.
  **Migration resolved in 0.2.1.** Every level under `configs/` has a `level.yaml`, none has a
  `curriculum.yaml` and `config/curriculum_config.py` is gone. The compiler refuses a
  `curriculum:` declaration and names `level:` instead. **The name is still open.**

- `docs/config-schemas/variables.md:629` says artifacts require schema 1.29 (it's 1.85).
  **Resolved.** The page no longer cites a version.
- `docs/config-schemas/rules.md` cites VFS.md sections (§14.3, §16.4, §20.7, §16.3) that no longer
  exist in the revised VFS.md (the examples are now in §6.5).
  **Resolved.** It cites §6.3 and §6.5.
- `universe/token_hashes.py:9, 118` docstrings say `compute_vfs_hash` has four terms; it has five.
  **Resolved 23 December 2026.**
- `vfs/registry.py:151-152` docstring still shows `position` as a `VariableDef`.
  **Resolved 23 December 2026.**
- `docs/remediation/STATUS.md` §7.4 says effect and item generators draw from the global stream;
  they are now keyed by seed, world id and episode.
  **Resolved.** The file was deleted in #125.
- New orphans: `EFFECT_OBS_SLOTS` (never read); the manual stepping path (`bind_manual_execution`,
  tests only); several `AgentRuntimeRegistry` getters with no caller in `src/`.
  **`EFFECT_OBS_SLOTS` resolved 23 December 2026:** the constant was removed. **The other two are
  still open.** Only tests call `bind_manual_execution`, `get_owned_batch`, `get_curriculum_stage`,
  `get_curriculum_stage_tensor`, `get_survival_time` and `get_survival_time_tensor`.
- Two repo tests read VFS.md (`test_vfs_doc_transition_rule_examples.py` extracts its seven rule
  examples; `tests/test_townlet/unit/universe/test_verify_r12_repairs.py` checks the "Illustrative names" lines). The revised
  VFS.md keeps those blocks byte-for-byte; the tests were not run.
  **Resolved.** Both pass on 23 December 2026. Run them after any edit to those blocks.
